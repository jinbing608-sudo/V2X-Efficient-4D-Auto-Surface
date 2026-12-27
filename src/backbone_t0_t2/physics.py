"""T2 physical priors on canonical TUMTraf Gaussians (R6 constants).

'python physics.py --prepare' is the only path that reads PCDs. Guard uses
the sealed priors in this directory. The training loop owns topology updates,
including inheritance of owners, bg_xyz_anchor and bg_dc_anchor.
"""
import json
import math
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

PRIORS = Path(__file__).resolve().parent / 'priors'
RADIUS = 128
HARD = (.20, .14, .14)
SOFT = (.12, .08, .08)


def _sha(path):
    return sha256(path.read_bytes()).hexdigest()


def _floor_cells(points, z0):
    # A lower envelope downweights poles and shrubs. Use one vote per m².
    p = points[(np.abs(points[:, 2]-z0) < 2.5) &
               (np.abs(points[:, :2]) < RADIUS).all(1)]
    xy = np.floor(p[:, :2]).astype('i4') + RADIUS
    key = xy[:, 0] * (2*RADIUS) + xy[:, 1]
    order = np.lexsort((p[:, 2], key))
    _, first, n = np.unique(key[order], return_index=True, return_counts=True)
    take = first + ((n - 1) * .20).astype('i4')
    return p[order[take[n >= 3]]]


def _fit_grid(cells):
    """Fit local tangent planes on a 1 m grid, never using image colors."""
    from scipy.spatial import cKDTree
    xy, z = cells[:, :2], cells[:, 2]
    a = np.column_stack((xy, np.ones(len(cells))))
    # Coarse robust road trend, then local residual regression.
    plane = np.linalg.lstsq(a, z, rcond=None)[0]
    for eps in (1., .8, .6, .5, .4, .3, .25, .25):
        ok = np.abs(a @ plane - z) < eps
        if ok.sum() < 100:
            raise ValueError("Insufficient training road support")
        plane = np.linalg.lstsq(a[ok], z[ok], rcond=None)[0]
    residual = z - a @ plane
    good = np.abs(residual) < .75
    xy, residual = xy[good], residual[good]
    tree = cKDTree(xy)
    uv = np.arange(-RADIUS, RADIUS, dtype='f8') + .5
    centers = np.stack(np.meshgrid(uv, uv, indexing='ij'), axis=-1).reshape(-1, 2)
    grid = np.broadcast_to(plane, (len(centers), 3)).copy()
    for start in range(0, len(centers), 4096):
        idx = slice(start, start+4096)
        d, nn = tree.query(centers[idx], k=48)
        local = xy[nn] - centers[idx, None]
        A = np.concatenate((local, np.ones_like(local[..., :1])), -1)
        b = residual[nn]
        w0 = 1 / (4. + d**2)
        w = w0
        for _ in range(3):
            AtW = A.transpose(0, 2, 1) * w[:, None, :]
            mat = AtW @ A + np.diag([1., 1., .0001])
            coef = np.linalg.solve(mat, AtW @ b[..., None])
            delta = (A @ coef).squeeze(-1) - b
            w = w0 / (1. + (delta/.10)**2)
        change = coef[..., 0]
        # Far outside observed strips, return smoothly to the global plane.
        change *= np.exp(-(d[:, :1]/10.)**2)
        change[:, 2] -= (centers[idx]*change[:, :2]).sum(1)
        grid[idx] += change
    return plane, grid


def _training_poses(train, refs, poses):
    """Training boxes and eligible training camera exposures only."""
    result = []
    for i, (tid, ref) in enumerate(refs, 1):
        half = np.asarray(ref['size']) / 2.
        values = []
        for row in train['groups']:
            b = row['boxes'].get(tid)
            if b:
                values.append([*b['center'], b['yaw']])
        for cam in train['cameras']:
            t = cam['capture_time']
            if i == 1:
                track = train['track']
                center = [np.interp(t, track['times'], x)
                          for x in np.asarray(track['centers']).T]
                angle = np.interp(t, track['times'], track['yaw'])
            else:
                pose = poses.track_at(train, tid, t, cam['group'])
                if pose is None:
                    continue
                rot, center = pose
                angle = math.atan2(rot[1, 0], rot[0, 0])
            values.append([*center, angle])
        for x, y, z, yaw in np.unique(np.asarray(values), axis=0):
            result.append([i, x, y, z, math.cos(yaw), math.sin(yaw), *half])
    return np.asarray(result)


def _grid_error(x, grid):
    cell = np.floor(x[:, :2]).astype('i4') + RADIUS
    coeff = grid[cell[:, 0]*(2*RADIUS)+cell[:, 1]]
    return np.abs(x[:, 2] - (x[:, :2]*coeff[:, :2]).sum(1) - coeff[:, 2])


def prepare(scene):
    """Offline M0 train-only whitelist, with hashed sidecar provenance."""
    from actors import _load, _module, _verified
    train, refs, _, hashes = _load(scene)
    allow = json.loads(_verified('m0/allow.json', hashes['m0/allow.json']))
    geo = _module('geometry.py', hashes['geometry.py'])
    poses = _training_poses(train, refs, _module('poses.py', hashes['poses.py']))
    inputs, xyz = [], []
    for g in train['groups']:
        record = g['R']
        if allow['checked'].get(record['path']) != record['sha256']:
            raise ValueError('Missing training whitelist row')
        # This loader checks type, directory, symlinks and raw content digest.
        points = geo.load_pcd(g, 'R')[0]
        xyz.append(geo.exclude(points, g['boxes']))
        inputs.append(dict(group=g['group'], path=record['path'], sha256=record['sha256']))
    z0 = np.median([b['center'][2] - b['size'][2]/2 for _, b in refs])
    cells = _floor_cells(np.concatenate(xyz), z0)
    x, y = np.floor(cells[:, :2]).astype('i4').T
    hold = (x + 2*y) % 5 == 0
    single, probe = _fit_grid(cells[~hold])
    trial = cells[hold]
    # This is a floor-candidate consistency check, not a height GT claim.
    dist = np.abs(trial[:, 2] - trial[:, :2]@single[:2] - single[2])
    quant = lambda v: np.quantile(v, [.5, .75, .90, .95]).tolist()
    check = dict(n_cells=len(cells), n_probe=len(trial), quantiles=[.5, .75, .90, .95],
                 global_abs_m=quant(dist), local_abs_m=quant(_grid_error(trial, probe)))
    plane, grid = _fit_grid(cells)
    if not (np.isfinite(grid).all() and np.isfinite(poses).all()):
        raise ValueError('Invalid prior')
    PRIORS.mkdir(exist_ok=True)
    dst = PRIORS/f'{scene}.npz'
    meta = PRIORS/f'{scene}.json'
    if meta.exists() or dst.exists():
        raise FileExistsError(f'Prior already exists: {scene}')
    np.savez(dst, planes=grid.astype('f4'), poses=poses)
    audit = dict(scene=scene, train_sha=allow['train_sha'][scene],
                 actors=[k for k, _ in refs], whitelist_sha=hashes['m0/allow.json'],
                 poses=len(poses), z0=z0, plane=plane.tolist(), radius=RADIUS,
                 inputs=inputs, check=check, sha256=_sha(dst))
    meta.write_text(json.dumps(audit, indent=2, allow_nan=False)+'\n')
    print(scene, len(poses), check, _sha(meta), flush=True)


if __name__ == '__main__' and __import__('sys').argv[1:] == ['--prepare']:
    for _scene in ('occ', 'turn'):
        prepare(_scene)


PRIOR_SHA = {
    'occ': '4c81aab1e561056e7fc238debbc7ffa995bcd1928de955882178621aa3056f55',
    'turn': 'c45f83226ad6245a1bb288dedebe0e22e6050dd7a34fbd05581ef5be1d6b7a6e',
}


def local_normal_components(q, normal):
    """R(q).T @ n, q in scalar-first order, without materializing Nx3x3."""
    q = q / torch.linalg.vector_norm(q, dim=1, keepdim=True).clamp_min(1.e-12)
    v = q[:, 1:]
    cross = torch.cross(v, normal.expand_as(v), dim=1)
    return normal + 2*(torch.cross(v, cross, dim=1) - q[:, :1]*cross)


class _Sweep:
    """Exact point-in-union test using conservative XY tiles for acceleration.

    A tile whose four corners are inside one padded rectangle has a guaranteed
    top. Only points above that bound but below a candidate top need exact
    rectangle tests. A padded empty border catches points outside the grid.
    """
    def __init__(self, tracks, like, near):
        self.empty = len(tracks) == 0
        if self.empty:
            return
        p = np.copy(tracks[:, 1:])
        p[:, 5:7] += (.50, .50) if near else (.20, .14)
        p[:, 2] += p[:, 7] + (.35 if near else .15)
        self.data = like.new_tensor(p[:, :7])
        size = np.linalg.norm(p[:, 5:7], axis=1)[:, None]
        lo = np.floor(2*(p[:, :2]-size)).min(0).astype(int) - 2
        hi = np.ceil(2*(p[:, :2]+size)).max(0).astype(int) + 2
        self.x0, self.y0 = map(int, lo)
        self.nx, self.ny = map(int, hi-lo)
        n = self.nx*self.ny
        full = np.full(n, -np.inf)
        top = np.full(n, -np.inf)
        cuts = []
        for j, (x, y, z, c, s, a, b, _) in enumerate(p):
            w = abs(a*c) + abs(b*s)
            h = abs(a*s) + abs(b*c)
            u = np.arange(math.floor(2*(x-w))-1, math.ceil(2*(x+w))+1)
            v = np.arange(math.floor(2*(y-h))-1, math.ceil(2*(y+h))+1)
            loc = ((u[:, None]-self.x0)*self.ny + v-self.y0).ravel()
            dx, dy = (u[:, None]+.5)*.5-x, (v+.5)*.5-y
            padding = .25*(abs(c)+abs(s)) + 1.e-4
            edge = np.maximum(np.abs(c*dx+s*dy)-a, np.abs(c*dy-s*dx)-b).ravel()
            inside, mixed = loc[edge < -padding], loc[np.abs(edge) <= padding]
            full[inside] = np.maximum(full[inside], z)
            top[mixed] = np.maximum(top[mixed], z)
            cuts.append(np.stack((mixed, np.full_like(mixed, j)), 1))
        tile, idx = np.concatenate(cuts).T
        valid = p[idx, 2] > full[tile]
        tile, idx = tile[valid], idx[valid]
        order = np.argsort(tile)
        tile, idx = tile[order], idx[order]
        _, inv, first = np.unique(tile, return_inverse=True, return_index=False,
                                  return_counts=True)
        rank = np.arange(len(tile)) - np.repeat(np.cumsum(first)-first, first)
        self.width = max(1, int(first.max(initial=0)))
        # Compact lists for boundary tiles, plus one dummy row and dummy pose.
        table = np.full((len(first)+1, self.width), len(p), dtype=np.int32)
        table[inv, rank] = idx
        index = np.full(n, len(first), dtype=np.int32)
        index[tile] = inv
        self.data = torch.cat((self.data, like.new_tensor([[0., 0., -math.inf, 1., 0., 0., 0.]])))
        self.index = torch.as_tensor(index, device=like.device)
        self.table = torch.as_tensor(table, device=like.device)
        self.full = like.new_tensor(full)
        self.top = like.new_tensor(top)

    def mask(self, xyz, eligible):
        if self.empty:
            return torch.zeros_like(eligible)
        x, y, z = xyz.unbind(-1)
        i = (torch.floor(2*x).int()-self.x0).clamp_(0, self.nx-1)
        j = (torch.floor(2*y).int()-self.y0).clamp_(0, self.ny-1)
        tile = i*self.ny + j
        result = eligible & (z <= self.full[tile])
        todo, = torch.where(eligible & ~result & (z <= self.top[tile]))
        # One compacted query, not an Nx(track x time) dense array.
        for rows in todo.split(max(1, 500000//self.width)):
            indices = self.table[self.index[tile[rows]]]
            u, v, t, c, s, a, b = self.data[indices].unbind(-1)
            dx, dy = x[rows, None]-u, y[rows, None]-v
            inside = ((dx*c + dy*s).abs() <= a) & ((dy*c - dx*s).abs() <= b)
            result[rows] = (inside & (z[rows, None] <= t)).any(1)
        return result


class _RestNorm(torch.autograd.Function):
    """Exact squared norm on background SH, no Nx15x3 gather saved for backward."""
    @staticmethod
    def forward(ctx, rest, bg):
        ctx.save_for_backward(rest, bg)
        return (rest.square().sum((1, 2))*bg).sum()

    @staticmethod
    def backward(ctx, grad):
        rest, bg = ctx.saved_tensors
        return rest * (grad * 2. * bg)[:, None, None], None


class Guard:
    def __init__(self, model, scene, refs):
        meta, src = PRIORS/f'{scene}.json', PRIORS/f'{scene}.npz'
        if scene not in PRIOR_SHA or _sha(meta) != PRIOR_SHA[scene]:
            raise ValueError('Training prior sidecar digest mismatch')
        record = json.loads(meta.read_bytes())
        if (record['scene'] != scene or _sha(src) != record['sha256']
                or [k for k, _ in refs] != record['actors'] or record['radius'] != RADIUS):
            raise ValueError('Training priors and actor roster disagree')
        with np.load(src, allow_pickle=False) as data:
            self._setup(model, refs, data['planes'], data['poses'])

    @torch.no_grad()
    def _setup(self, model, refs, planes, poses):
        self.model = model
        self.bound = None
        self.active = None
        self.poses = poses
        self.grid = model._xyz.new_tensor(planes)
        self.refs = refs
        vec = model._xyz.new_tensor
        self.origins = vec([b['center'] for _, b in refs])
        self.rotations = vec([b['rotation'] for _, b in refs])
        half = vec([b['size'] for _, b in refs]) * .5
        self.soft = half + vec(SOFT)
        self.hard = half + vec(HARD) - 1.e-4
        self.actor_limit = vec([.30 if b['class_name'].upper() in ('TRUCK', 'TRAILER', 'BUS')
                                else .25 for _, b in refs])
        self._sync()

    @torch.no_grad()
    def _sync(self):
        m = self.model
        if self.bound is m.owners:
            return
        if (m.bg_xyz_anchor.shape != m._xyz.shape or m.bg_dc_anchor.shape != m._features_dc.shape
                or m.bg_dc_anchor.requires_grad or m.bg_xyz_anchor.requires_grad
                or m.owners.shape != (len(m._xyz),) or m.owners.dtype != torch.long):
            raise ValueError('Broken owner/anchor lineage')
        self.bg = m.owners == 0
        self.ids, = torch.where(~self.bg)
        self.which = m.owners[self.ids] - 1
        active = tuple(sorted(set(m.owners[self.ids].cpu().tolist())))
        if active and (active[0] < 1 or active[-1] > len(self.refs)):
            raise ValueError('Invalid actor owner')
        if active != self.active:
            present = self.poses[np.isin(self.poses[:, 0], active)]
            self.near = _Sweep(present, m._xyz, near=True)
            self.cabin = _Sweep(present, m._xyz, near=False)
            self.active = active
        self.center = self.origins[self.which]
        self.rot = self.rotations[self.which]
        self.actor_soft = self.soft[self.which]
        self.actor_hard = self.hard[self.which]
        anc = m.bg_xyz_anchor
        ij = (anc[:, :2].floor().int() + RADIUS).clamp_(0, 2*RADIUS-1)
        self.plane = self.grid[ij[:, 0]*(2*RADIUS) + ij[:, 1]]
        self.h = self._height(anc)
        road, high = (self.h <= .25), (self.h > 3.)
        self.low = self.bg & ~high
        self.road, = torch.where(self.bg & road)
        n = -self.plane[self.road]
        n[:, 2] = 1.
        self.normal = torch.nn.functional.normalize(n, dim=1)
        band = torch.where(road, .08, torch.where(high, .50, .25))
        self.lower = torch.where(high, (self.h - band).clamp_min(3.), self.h - band)
        self.upper = self.h + band
        self.dead = torch.where(road, .04, torch.where(high, .25, .10))
        self.penalty = torch.where(road, .20/1e4, torch.where(high, .02/1e4, .05/1e4))*self.bg
        self.scale_cap = torch.where(high, math.log(2.)-1.e-7, math.log(.5)-1.e-7)
        self.scale_cap[self.ids] = self.actor_limit[self.which].log() - 1.e-7
        self.bound = m.owners

    def _height(self, xyz):
        a, b, c = self.plane.unbind(-1)
        x, y, z = xyz.unbind(-1)
        return z - (x*a + y*b + c)

    def _local(self):
        return torch.bmm((self.model._xyz[self.ids]-self.center).unsqueeze(1), self.rot).squeeze(1)

    def _flat(self):
        m = self.model
        n = local_normal_components(m._rotation[self.road], self.normal)
        s = m._scaling[self.road]
        return n, s, (n*s.exp()).square().sum(1)

    def loss(self):
        self._sync()
        m = self.model
        vehicle = (.5/max(1, self.ids.numel())) * (self._local().abs()-self.actor_soft).relu().square().sum()
        diff = (self._height(m._xyz)-self.h).abs()
        height = ((diff-self.dead).relu().square()*self.penalty).sum()
        sigma = (self._flat()[2]+1.e-12).sqrt()
        flat = (.50/1e4)*(sigma-.025).relu().square().sum()
        dc = m._features_dc
        color = .28209479177387814 * dc + .5
        dc_loss = (.03/1e6)*(dc-m.bg_dc_anchor).square()
        dc_loss += (.20/1e6)*((color-1.).relu().square()+(-color).relu().square())
        color_loss = (dc_loss*self.bg[:, None, None]).sum()
        color_loss += (.20/1e6)*_RestNorm.apply(m._features_rest, self.bg)
        return vehicle + height + flat + color_loss

    @torch.no_grad()
    def enforce(self, check_background=False):
        """Hard projection after the optimizer. Prune cabins at requested boundaries."""
        self._sync()
        m = self.model
        height = self._height(m._xyz)
        shift = height.clamp(self.lower, self.upper) - height
        m._xyz[:, 2].add_(shift.masked_fill(~self.bg, 0.))
        eligible = self.bg & (self._height(m._xyz) > .20)
        removed = 0
        if check_background:
            victims = self.cabin.mask(m._xyz, eligible)
            removed = int(victims.sum())
            if removed:
                m.prune_points(victims)
                self._sync()
                eligible = self.bg & (self._height(m._xyz) > .20)
        local = self._local()
        outside = (local.abs() > self.actor_hard).any(1, keepdim=True)
        projected = torch.bmm(self.rot, local.clamp(-self.actor_hard, self.actor_hard).unsqueeze(-1))
        m._xyz[self.ids] = torch.where(outside, projected.squeeze(-1)+self.center, m._xyz[self.ids])
        near = self.near.mask(m._xyz, eligible)
        caps = self.scale_cap.masked_fill(near, math.log(.30)-1.e-7)
        m._scaling.copy_(torch.minimum(m._scaling, caps[:, None]))
        normal, log_s, variance = self._flat()
        max_log = math.log(.04/math.sqrt(3.)) - normal.abs().clamp_min(1.e-6).log() - 1.e-7
        m._scaling[self.road] = torch.where((variance > .04**2)[:, None],
                                            torch.minimum(log_s, max_log), log_s)
        # For upper-tier points h_now>=3 just enforced, so h_now<=2 or
        # h_anchor<=3 is exactly the cached h_anchor<=3 condition.
        rest = m._features_rest
        norm = torch.linalg.vector_norm(rest, dim=1, keepdim=True)
        gain = (.05 / norm.clamp_min(1.e-12)).clamp_max_(1.)
        rest.mul_(gain.masked_fill_(~self.low[:, None, None], 1.))
        return removed

    @torch.no_grad()
    def audit(self):
        """Synchronizing checkpoint audit. No new observations are loaded."""
        self._sync()
        m = self.model
        h = self._height(m._xyz)
        eligible = self.bg & (h > .20)
        near = self.near.mask(m._xyz, eligible)
        cabin = self.cabin.mask(m._xyz, eligible)
        mid, high = self.low & (self.h > .25), self.bg & (self.h > 3.)
        axis = m._scaling.amax(dim=1).exp()
        delta = (h-self.h).abs()
        max_or_zero = lambda x: float(x.amax()) if x.numel() else 0.
        local = self._local()
        overshoot = (local.abs() > self.actor_hard+1.e-4).any(1)
        report = dict(
            points=len(h), active_tracks=len(self.active), actor_points=len(self.ids),
            actor_outside=int(overshoot.sum()),
            max_actor_scale=max_or_zero(axis[self.ids]),
            actor_scale_excess=max_or_zero((axis[self.ids]-self.actor_limit[self.which]).relu()),
            cabin_hits=int(cabin.sum()), near_bg=int(near.sum()),
            max_near_scale=max_or_zero(axis[near]),
            tier1=len(self.road), tier2=int(mid.sum()), tier3=int(high.sum()),
            max_tier1_dh=max_or_zero(delta[self.road]),
            max_tier2_dh=max_or_zero(delta[mid]), max_tier3_dh=max_or_zero(delta[high]),
            min_tier3_h=float(h[high].amin()) if high.any() else None,
            max_low_scale=max_or_zero(axis[self.low]), max_high_scale=max_or_zero(axis[high]),
            max_sigma_n=max_or_zero(self._flat()[2].sqrt()),
            max_low_sh_norm=max_or_zero(torch.linalg.vector_norm(m._features_rest, dim=1)[self.low]),
        )
        limits = dict(max_tier1_dh=.08, max_tier2_dh=.25, max_tier3_dh=.50,
                      max_low_scale=.50, max_high_scale=2., max_near_scale=.30,
                      actor_scale_excess=0., max_low_sh_norm=.05, max_sigma_n=.04)
        report['ok'] = bool(
            not report['actor_outside'] and not report['cabin_hits'] and
            all(report[k] <= v+1.e-5 for k, v in limits.items()) and
            (report['min_tier3_h'] is None or report['min_tier3_h'] >= 2.99999))
        if not report['ok']:
            raise ValueError(f'Physical constraint violation: {report}')
        return report
