import os
"""Rigid-track adapter for T1/T2. Point coordinates stay in reference world axes.

Owner 0 runs the original motion model. Owner 1 is the M2 single target.
Owners 2..K reapply M2 B's membership rule and full rotations on new points. Re-bind owner
indices after every change to the topology, including checkpoint restore.
"""
from hashlib import sha256
import ast
from pathlib import Path
from types import ModuleType
import json
import math

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import torch


BASE = Path(os.environ.get('V2X_MULTICAR_ROOT', './data/multicar'))
PROTOCOL_SHA = 'c66cf1ef1149a89eb254f5ca4cd28487c6c0ee1c8f30e66f222a6c87a93fa219'
YAW_SHA = '63fbb013870672b1481a559430c8ce7b676f500e159dee891fa1bdca6b6085a2'


def _verified(name, expected):
    raw = (BASE / name).read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f'Unexpected hash for {name}')
    return raw


def _module(name, expected):
    # Neither write to the old workspace nor import the old GPU training loop.
    source = _verified(name, expected)
    module = ModuleType(Path(name).stem)
    module.__file__ = str(BASE / name)
    exec(compile(source, module.__file__, 'exec'), module.__dict__)
    return module


def _load(scene):
    if scene not in ('occ', 'turn'):
        raise ValueError('Only the two TUMTraf training fragments are supported')
    digest = json.loads(_verified('protocol.json', PROTOCOL_SHA))['hashes']
    allow = json.loads(_verified('m0/allow.json', digest['m0/allow.json']))
    if not allow['ok']:
        raise ValueError('M0 whitelist not approved')
    train = json.loads(_verified(f'm0/{scene}/train.json', allow['train_sha'][scene]))
    roster = json.loads(_verified('m0/roster.json', digest['m0/roster.json']))
    if (not roster['ok'] or roster['allow_sha'] != digest['m0/allow.json']
            or train['short'] != scene):
        raise ValueError('M0 ownership plan is not from this scene or split')
    target = train['track']
    reference = next(r for r in train['groups'] if r['group'] == train['reference_group'])
    # These IDs are fixed before coarse training. Empty tracks keep their ID,
    # so a topology-changing prune cannot alter the pose of any surviving car.
    ids = [k for k in roster['scenes'][scene]['ids'] if k in reference['boxes']]
    refs = [(target['id'], target['reference'])] + [(k, reference['boxes'][k]) for k in ids]
    if (target['id'] != train['target_id'] or not set(ids) <= set(train['moving_ids'])
            or len({k for k, _ in refs}) != len(refs)
            or reference['boxes'][target['id']] != target['reference']):
        raise ValueError('Actor IDs and their training reference boxes disagree')
    return train, refs, reference, digest


def _membership_rules(digest):
    # Use exactly the two M2 B selectors. Load just box_members from multi.py
    # to avoid importing its GPU training dependencies in this adapter.
    raw = _verified('multi.py', digest['multi.py'])
    func, = [n for n in ast.parse(raw).body
             if isinstance(n, ast.FunctionDef) and n.name == 'box_members']
    scope = dict(np=np, cKDTree=cKDTree)
    exec(compile(ast.Module([func], []), str(BASE/'multi.py'), 'exec'), scope)
    return scope['box_members'], _module('geometry.py', digest['geometry.py']).box_hits


def _extra_pose(ref, pose):
    """Rightmost column is presence. Other columns are R, p and scalar-first q."""
    if pose is None:
        return np.r_[np.eye(3).ravel(), np.zeros(3), 1., 0., 0., 0., 0.]
    R, center = pose
    delta = R @ np.asarray(ref['rotation']).T
    quat = np.roll(Rotation.from_matrix(delta).as_quat(), 1)
    return np.r_[delta.ravel(), center - delta @ ref['center'], quat, 1.]


def _place(xyz, quat, transforms):
    """Column-vector rotation in world axes, q_delta left-multiplies q_rest."""
    A = transforms[:, :9].reshape(-1, 3, 3)
    trans = transforms[:, 9:12]
    a, b = transforms[:, 12:13], transforms[:, 13:16]
    w, v = quat[:, :1], quat[:, 1:]
    xyz = torch.bmm(A, xyz.unsqueeze(-1)).squeeze(-1) + trans
    quat = torch.cat((a*w - (b*v).sum(1, keepdim=True),
                       a*v + w*b + torch.cross(b, v, dim=1)), dim=1)
    return xyz, quat


def _lookup_anchor_rows(seeds, groups, anchors):
    """Exact float32 XYZ lookup. A coarse split may produce many siblings."""
    if (seeds.dtype != np.float32 or seeds.ndim != 2 or seeds.shape[1] != 3
            or not len(seeds) or groups.dtype != np.int16 or groups.shape != (len(seeds),)
            or anchors.dtype != np.float32 or not np.isfinite(seeds).all()
            or not np.isfinite(anchors).all()):
        raise ValueError('Invalid FP32 lineage or int16 source groups')
    # Sort packed triples as 12 bytes, without casting coordinates to a grid.
    packed = np.ascontiguousarray(seeds).view('V12').reshape(-1)
    keys = np.ascontiguousarray(anchors).view('V12').reshape(-1)
    perm = np.argsort(packed)
    sorted_keys = packed[perm]
    if np.any((sorted_keys[1:] == sorted_keys[:-1]) & (groups[perm[1:]] != groups[perm[:-1]])):
        raise ValueError('Same initial position assigned to multiple source groups')
    loc = np.searchsorted(sorted_keys, keys)
    if np.any(loc == len(seeds)) or not np.array_equal(sorted_keys[loc], keys):
        raise ValueError('A coarse point is missing its exact FP32 parent')
    return perm[loc]


def _to_reference(owner, ref, source):
    """Invert the same pose family that will be used in the live renderer."""
    if owner == 1:
        R = Rotation.from_euler('z', ref['yaw'] - source['yaw']).as_matrix()
    else:
        R = np.asarray(ref['rotation']) @ np.asarray(source['rotation']).T
    q = np.roll(Rotation.from_matrix(R).as_quat(), 1)
    return np.r_[R.ravel(), ref['center'] - R @ source['center'], q, 1.]


class ActorBank:
    def __init__(self, scene, device):
        self.scene = scene
        self.train, self.refs, self.reference, digest = _load(scene)
        self._members, self._hits = _membership_rules(digest)
        self.device = torch.empty(0, device=device).device
        self._target = _module('code/scene/instance_motion.py', YAW_SHA).FixedYawTrack(self.train['track'])
        self._poses = _module('poses.py', digest['poses.py'])
        self._center = torch.tensor(self._target.ref_center, device=self.device, dtype=torch.float32)
        self.tables = {}
        self._group = {}
        self.precompute(self.train['cameras'])

    @torch.no_grad()
    def initial_owners(self, xyz):
        """Reclassify the fresh shared coarse positions using M2 B's geometry."""
        if xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.dtype != torch.float32:
            raise ValueError('Expected FP32 coarse positions')
        # The previous B file was for different coarse weights. The fresh run
        # uses the identical two filters but never loads those row indices.
        cpu_xyz = xyz.detach().cpu()
        x = cpu_xyz.double().numpy()
        primary = self._target.membership(cpu_xyz).numpy()
        owners = primary.astype(np.int64)
        boxes = self.reference['boxes']
        members, _, _ = self._members(x, self.reference, primary)
        poses = {k: (np.asarray(b['rotation']), np.asarray(b['center'])) for k, b in boxes.items()}
        hits = self._hits(x, boxes, poses, self.train['moving_ids'])
        for i, (tid, _) in enumerate(self.refs[1:], 2):
            valid = np.intersect1d(members[tid], hits[tid]['i'])
            if np.any(owners[valid]) or np.any(x[valid, 2] <= hits[tid]['road_m']+.20):
                raise ValueError('Overlapping or non-vehicle actor point')
            owners[valid] = i
        return torch.from_numpy(owners).to(self.device)

    def _group_owners(self, x, group):
        """Every box blocks overlap. Only whitelisted vehicles can own a point."""
        x = x.astype(np.float64, copy=False)
        zeros = np.zeros(len(x), dtype=np.int64)
        members, _, _ = self._members(x, group, zeros.astype(bool))
        boxes = group['boxes']
        poses = {k: (np.asarray(b['rotation']), np.asarray(b['center'])) for k, b in boxes.items()}
        hits = self._hits(x, boxes, poses, {tid for tid, _ in self.refs})
        for i, (tid, _) in enumerate(self.refs, 1):
            if tid in hits:
                selected = np.intersect1d(members[tid], hits[tid]['i'])
                if np.any(zeros[selected]):
                    raise ValueError('Overlapping source-time vehicle points')
                zeros[selected] = i
        return zeros

    @torch.no_grad()
    def canonicalize(self, model, lineage):
        """Bind once at fresh fine init. Transform model XYZ and scalar-first q in place.

        Original coarse anchors stay in sensor-world coordinates. Never run
        this on a resumed fine model, which is already in the reference gauge.
        """
        if hasattr(model, 'owners'):
            raise ValueError('This model is already bound to a rigid scene')
        means, q, anchors = model._xyz, model._rotation, model.bg_xyz_anchor
        if (means.shape != (len(means), 3) or q.shape != (len(means), 4)
                or anchors.shape != means.shape or anchors.requires_grad
                or any(v.dtype != torch.float32 or v.device != self.device for v in (means, q, anchors))):
            raise ValueError('Expected aligned FP32 XYZ, detached anchors and raw quaternions')
        seeds, groups = lineage['xyz'], lineage['group']
        origin = _lookup_anchor_rows(seeds, groups, anchors.detach().cpu().numpy())
        rows = {g['group']: g for g in self.train['groups']}
        if not set(np.unique(groups)).issubset(rows):
            raise ValueError('A lineage group is outside this training split')
        now = means.detach().cpu().numpy()
        owner = np.zeros(len(means), dtype=np.int64)
        lookup = np.zeros(len(means), dtype=np.int64)
        source = groups[origin]
        rest = []
        seed_owner = np.zeros(len(seeds), dtype=np.int64)
        for g, row in rows.items():
            idx = np.flatnonzero(source == g)
            if not len(idx):
                continue
            # Use each original source point once for initial ground estimates,
            # even if coarse growth created multiple descendants.
            seed_idx = np.flatnonzero(groups == g)
            seed_owner[seed_idx] = self._group_owners(seeds[seed_idx], row)
            before = seed_owner[origin[idx]]
            after = self._group_owners(now[idx], row)
            shared = (before > 0) & (before == after)
            for i in np.unique(before[shared]):
                selected = idx[shared & (before == i)]
                owner[selected] = i
                if g != self.reference['group']:
                    tid, ref = self.refs[i-1]
                    rest.append(_to_reference(i, ref, row['boxes'][tid]))
                    lookup[selected] = len(rest)
        if rest:
            moved = np.flatnonzero(lookup)
            idx = torch.from_numpy(moved).to(self.device)
            transform_id = torch.from_numpy(lookup[moved]-1).to(self.device)
            transforms = means.new_tensor(np.stack(rest))[transform_id]
            means[idx], q[idx] = _place(means[idx], q[idx], transforms)
        return torch.from_numpy(owner).to(self.device)

    @torch.no_grad()
    def precompute(self, rows):
        """Rows may be train or metadata-only queries. Only group/time are used."""
        for row in rows:
            t, group = float(row['capture_time']), int(row['group'])
            if not math.isfinite(t):
                raise ValueError('Invalid exposure time')
            if t in self.tables:
                if self._group[t] != group:
                    raise ValueError('An exposure cannot belong to two time groups')
                continue
            # The single original track already used endpoint holds in M2.
            # Retain that behavior and the old subtraction order, even for
            # unsupported query times of the extra six-degree-of-freedom tracks.
            rot, center, yaw = self._target.pose(t, self._center)
            data = [_extra_pose(ref, self._poses.track_at(self.train, tid, t, group))
                    for tid, ref in self.refs[1:]]
            local = self._center.new_tensor(np.asarray(data).reshape(-1, 17))
            vis = torch.ones(len(self.refs)+1, device=self.device, dtype=torch.bool)
            vis[2:] = local[:, 16].bool()
            self.tables[t] = (rot, center, math.cos(yaw/2), math.sin(yaw/2), local, vis)
            self._group[t] = group

    @torch.no_grad()
    def bind(self, owners):
        """Rebuild sparse indices after prune, densification or resume."""
        if (owners.ndim != 1 or owners.dtype != torch.long or owners.device != self.device
                or torch.any((owners < 0) | (owners > len(self.refs)))):
            raise ValueError('Invalid actor owner IDs')
        self.owners = owners
        self.mask = owners.ne(0)
        self._principal, = torch.where(owners == 1)
        self._extras, = torch.where(owners > 1)
        self._row = owners[self._extras]-2
        return self

    def visible(self, capture_time):
        """Temporal eligibility only, to be intersected with raster visibility."""
        return self.tables[capture_time][-1][self.owners]

    def apply(self, means, rotations, opacity, dx, capture_time):
        """Opacity here is pre-sigmoid. Life weights are applied by the renderer."""
        if means.shape != dx.shape or means.shape != (self.mask.numel(), 3):
            raise ValueError('Stale actor ownership or incorrect displacement tensor')
        if rotations.shape != (len(means), 4) or opacity.shape != (len(means), 1):
            raise ValueError('Expected scalar-first quaternions and opacity logits')
        R, center, c, s, poses, vis = self.tables[capture_time]
        dx = dx.masked_fill(self.mask[:, None], 0.)
        placed = means + dx
        q = rotations.clone()
        p = self._principal
        placed[p] = (means[p] - self._center) @ R.T + center
        w, x, y, z = rotations[p].unbind(1)
        q[p] = torch.stack((c*w-s*z, c*x-s*y, c*y+s*x, c*z+s*w), dim=1)
        out = self._extras
        placed[out], q[out] = _place(means[out], rotations[out], poses[self._row])
        op = opacity.masked_fill(~vis[self.owners, None], -torch.inf)
        return placed, q, op, dx
