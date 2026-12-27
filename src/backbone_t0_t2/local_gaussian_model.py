"""Opt-in StreamSplat-inspired offline prototype on the official Gaussian model.

The official model/trainer remain unchanged. Local motion is continuous piecewise
linear displacement in calibrated world coordinates; it is not a pretrained
feed-forward network or an online map. Lifetime pruning is safe for the complete
training time interval, rather than expiring objects at a randomly sampled time.
"""
import json
import math
import os
import torch
from torch import nn
from scene.gaussian_model import GaussianModel
from utils.general_utils import build_rotation
from utils.local_motion import (local_displacement, lifetime_weight,
                                max_lifetime_weight, coverage_admission)


class _Bounds(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('aabb', torch.zeros(2, 3))

    def set_aabb(self, xyz_max, xyz_min):
        self.aabb.copy_(torch.as_tensor([xyz_max.tolist(), xyz_min.tolist()], device=self.aabb.device))


class _NoHexPlane(nn.Module):
    def __init__(self):
        super().__init__()
        self.deformation_net = _Bounds()

    @property
    def get_aabb(self):
        return self.deformation_net.aabb

    def get_mlp_parameters(self):
        return []

    def get_grid_parameters(self):
        return []


class LocalGaussianModel(GaussianModel):
    def __init__(self, sh_degree, args, config):
        # Preserve the official initialization RNG consumption for paired coarse runs.
        super().__init__(sh_degree, args)
        self.config = dict(config)
        if config['motion_model'] == 'local':
            self._deformation = _NoHexPlane()
        self.extra = {}
        self.transient = None
        self.next_admission = None
        self.time_start, self.time_end = 0., 1.
        self.stage, self.iteration, self.sample_time = 'coarse', 0, 0.
        self.audit_path = None
        self.profiler = None
        self._pending_parents = None
        self._pending_clone = False

    def set_time_domain(self, times):
        start, end = min(times), max(times)
        if not math.isfinite(start + end) or end <= start:
            raise ValueError('Need at least two finite training timestamps')
        self.time_start, self.time_end = float(start), float(end)

    def _init_extra(self):
        n, device = len(self._xyz), self._xyz.device
        if self.config['motion_model'] == 'local':
            self.extra['motion'] = nn.Parameter(torch.zeros(n, self.config['motion_windows'], 3, device=device))
        if self.config['lifecycle']:
            life = torch.zeros(n, 2, device=device)
            life[:, 0] = (self.time_start + self.time_end) / 2
            width = self.config['lifetime_width'] * (self.time_end - self.time_start)
            life[:, 1] = math.log(math.expm1(width)) if width < 20 else width
            self.extra['life'] = nn.Parameter(life)
        self.transient = torch.zeros(n, dtype=torch.bool, device=device)
        self.next_admission = torch.zeros(n, dtype=torch.long, device=device)

    def create_from_pcd(self, *args, **kwargs):
        super().create_from_pcd(*args, **kwargs)
        self.bg_xyz_anchor = self._xyz.detach().clone()
        self.bg_dc_anchor = self._features_dc.detach().clone()
        self._init_extra()

    def training_setup(self, training_args):
        super().training_setup(training_args)
        if self.transient is None:
            self._init_extra()
        # Empty network groups are not point tensors and must never be concatenated.
        self.optimizer.param_groups[:] = [g for g in self.optimizer.param_groups if len(g['params'])]
        for name, value in self.extra.items():
            lr = (training_args.deformation_lr_init * self.spatial_lr_scale
                  if name == 'motion' else self.config['lifetime_lr'])
            self.optimizer.add_param_group({'params': [value], 'name': name, 'lr': lr})

    def update_learning_rate(self, iteration):
        super().update_learning_rate(iteration)
        for group in self.optimizer.param_groups:
            if group['name'] == 'motion':
                group['lr'] = self.deformation_scheduler_args(iteration)

    def query(self, means, scales, rotations, opacity, shs, time, capture_time=None):
        if self.config['motion_model'] == 'local':
            dx = local_displacement(self.extra['motion'], float(time), self.time_start, self.time_end)
            # Static SH3 appearance remains trainable; no per-time SH residual tensor.
            if hasattr(self, 'bank'):
                xyz, rotations, opacity, dx = self.bank.apply(means, rotations, opacity, dx, float(capture_time))
            else:
                xyz = means + dx
            result = (xyz, scales, rotations, opacity, shs, dx, means.new_zeros(()))
        else:
            # Preserve the official timestamp dtype/construction in the control.
            times = torch.tensor(time).to(means.device).repeat(len(means), 1)
            result = self._deformation(means, scales, rotations, opacity, shs, times)
        return result

    def temporal_opacity(self, opacity, time):
        if not self.config['lifecycle']:
            return opacity
        span = self.time_end - self.time_start
        return opacity * lifetime_weight(self.extra['life'], self.transient, float(time),
                                         self.config['lifetime_softness'] * span)

    def compute_regulation(self, *args):
        if self.config['motion_model'] == 'hexplane':
            return super().compute_regulation(*args)
        # Local velocity discontinuity replaces HexPlane grid regularization.
        offsets = self.extra['motion']
        if offsets.shape[1] == 1 or self.config['motion_smoothness'] == 0:
            return self._xyz.new_zeros(())
        # Query only the adjacent three endpoints; avoid a full NxK temporary.
        from utils.local_motion import window_coordinates
        k, _ = window_coordinates(self.sample_time, self.time_start, self.time_end, offsets.shape[1])
        k = max(1, k)
        left = offsets[:, k - 2] if k > 1 else 0.
        acceleration = offsets[:, k] - 2 * offsets[:, k - 1] + left
        return acceleration.abs().mean() * self.config['motion_smoothness']

    def _refresh_extra(self):
        for group in self.optimizer.param_groups:
            if group['name'] in self.extra:
                self.extra[group['name']] = group['params'][0]

    def cat_tensors_to_optimizer(self, tensors_dict):
        if self._pending_parents is None:
            raise RuntimeError('New points require explicit parent mapping')
        parents = self._pending_parents
        for name, param in self.extra.items():
            values = param.detach()[parents].clone()
            if name == 'life' and self._pending_clone and self.stage == 'fine':
                values[:, 0] = self.sample_time
                width = self.config['lifetime_width'] * (self.time_end - self.time_start)
                values[:, 1] = math.log(math.expm1(width)) if width < 20 else width
            tensors_dict[name] = values
        result = super().cat_tensors_to_optimizer(tensors_dict)
        self._refresh_extra()
        return result

    def densification_postfix(self, *args):
        # Same point/Adam concatenation as official, with aligned extra tensors.
        xyz, dc, rest, opacity, scale, rotation, table = args
        parents = self._pending_parents
        if parents is None or len(parents) != len(xyz):
            raise RuntimeError('Invalid parent mapping during densification')
        child_transient = self.transient[parents].clone()
        if self._pending_clone and self.stage == 'fine' and self.config['lifecycle']:
            child_transient.fill_(True)
        if hasattr(self, 'bank'):
            child_transient &= self.owners[parents] == 0
        cooldown = self.next_admission[parents].clone()
        d = dict(xyz=xyz, f_dc=dc, f_rest=rest, opacity=opacity, scaling=scale, rotation=rotation)
        result = self.cat_tensors_to_optimizer(d)
        for attr, key in [('_xyz', 'xyz'), ('_features_dc', 'f_dc'), ('_features_rest', 'f_rest'),
                          ('_opacity', 'opacity'), ('_scaling', 'scaling'), ('_rotation', 'rotation')]:
            setattr(self, attr, result[key])
        self._deformation_table = torch.cat([self._deformation_table, table])
        self.transient = torch.cat([self.transient, child_transient])
        self.next_admission = torch.cat([self.next_admission, cooldown])
        n, device = len(self._xyz), self._xyz.device
        self.xyz_gradient_accum = torch.zeros(n, 1, device=device)
        self._deformation_accum = torch.zeros(n, 3, device=device)
        self.denom = torch.zeros(n, 1, device=device)
        self.max_radii2D = torch.zeros(n, device=device)
        self.bg_xyz_anchor = torch.cat((self.bg_xyz_anchor, self.bg_xyz_anchor[parents]))
        self.bg_dc_anchor = torch.cat((self.bg_dc_anchor, self.bg_dc_anchor[parents]))
        if hasattr(self, 'bank'):
            self.owners = torch.cat((self.owners, self.owners[parents]))
            self.bank.bind(self.owners)
        self._pending_parents = None

    def prune_points(self, mask):
        transient, cooldown = self.transient[~mask], self.next_admission[~mask]
        super().prune_points(mask)
        self.bg_xyz_anchor = self.bg_xyz_anchor[~mask]
        self.bg_dc_anchor = self.bg_dc_anchor[~mask]
        if hasattr(self, 'bank'):
            self.owners = self.owners[~mask]
            self.bank.bind(self.owners)
        self._refresh_extra()
        self.transient, self.next_admission = transient, cooldown

    def _audit(self, kind, **values):
        if self.audit_path:
            with open(self.audit_path, 'a') as f:
                f.write(json.dumps(dict(stage=self.stage, step=self.iteration, kind=kind,
                                        count=len(self._xyz), **values)) + '\n')

    def densify_and_clone(self, grads, grad_threshold, scene_extent, box3ds, *args, **kwargs):
        ior = torch.zeros(len(self._xyz), dtype=torch.bool, device=self._xyz.device)
        for box in box3ds:
            bounds = torch.stack([torch.as_tensor(v, device=self._xyz.device) for v in box])
            ior |= ((self._xyz > bounds[:3]) & (self._xyz < bounds[3:])).all(dim=1)
        scores = torch.norm(grads, dim=-1)
        small = self.get_scaling.max(dim=1).values <= self.percent_dense * scene_extent
        gradient = scores >= grad_threshold
        selected = (gradient & small) | ior
        proposed = int(selected.sum())
        if self.config['admission'] and self.stage == 'fine':
            # IoR can lower the gradient threshold, never bypass it entirely.
            selected = small & (gradient | (ior & (scores >= grad_threshold * .5)))
            selected &= self.denom[:, 0] > 0  # observed training screen-space gradient
            selected &= self.next_admission <= self.iteration
            selected = coverage_admission(self._xyz.detach(), selected, scores,
                                          self.config['admission_voxel_size'],
                                          self.config['admission_capacity'])
        parents = torch.nonzero(selected, as_tuple=False).flatten()
        self._audit('clone', proposed=proposed, accepted=len(parents),
                    gradient_only=int((gradient & small & ~ior).sum()),
                    ior_only=int((ior & ~(gradient & small)).sum()),
                    overlap=int((ior & gradient & small).sum()))
        if self.config['admission'] and self.stage == 'fine':
            self.next_admission[parents] = self.iteration + self.config['admission_cooldown']
        self._pending_parents, self._pending_clone = parents, True
        self.densification_postfix(self._xyz[parents], self._features_dc[parents],
                                   self._features_rest[parents], self._opacity[parents],
                                   self._scaling[parents], self._rotation[parents], self._deformation_table[parents])

    def densify_and_split(self, grads, grad_threshold, scene_extent, box3ds, N=2):
        padded = self._xyz.new_zeros(len(self._xyz))
        padded[:len(grads)] = grads.reshape(-1)
        selected = (padded >= grad_threshold) & (self.get_scaling.max(dim=1).values > self.percent_dense * scene_extent)
        parents = torch.nonzero(selected, as_tuple=False).flatten().repeat(N)
        if not len(parents):
            return
        stds = self.get_scaling[selected].repeat(N, 1)
        samples = torch.normal(mean=torch.zeros_like(stds), std=stds)
        rots = build_rotation(self._rotation[selected]).repeat(N, 1, 1)
        xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self._xyz[parents]
        self._pending_parents, self._pending_clone = parents, False
        self.densification_postfix(xyz, self._features_dc[parents], self._features_rest[parents],
                                   self._opacity[parents], torch.log(self.get_scaling[parents] / (.8 * N)),
                                   self._rotation[parents], self._deformation_table[parents])
        self.prune_points(torch.cat([selected, torch.zeros(len(parents), dtype=torch.bool, device=selected.device)]))
        self._audit('split', children=len(parents), removed=len(parents) // N)

    @torch.no_grad()
    def retire_negligible(self, threshold=.005):
        if not self.config['lifecycle'] or self.stage != 'fine':
            return
        peak = self.get_opacity * max_lifetime_weight(
            self.extra['life'], self.transient, self.time_start, self.time_end,
            self.config['lifetime_softness'] * (self.time_end - self.time_start))
        # Never remove a past-visible object solely because it is absent "now".
        remove = self.transient & (peak[:, 0] < threshold)
        count = int(remove.sum())
        if count:
            self.prune_points(remove)
        self._audit('retire', removed=count)

    def capture(self):
        return dict(version=1, config=self.config, base=super().capture(),
                    bg_xyz_anchor=self.bg_xyz_anchor, bg_dc_anchor=self.bg_dc_anchor,
                    owners=getattr(self, 'owners', None),
                    extra={k: v.detach() for k, v in self.extra.items()},
                    transient=self.transient, next_admission=self.next_admission,
                    time_domain=(self.time_start, self.time_end),
                    deformation_accum=self._deformation_accum)

    def import_coarse(self, state):
        """Share geometry/SH and RNG across ablations; fine Adam starts fresh,
        exactly as in the official coarse -> fine stage transition.
        """
        if state.get('format') != 'local-v2x-v1' or state['stage'] != 'coarse' or state['step'] != 5000:
            raise ValueError('Shared initialization must be a completed 5000-step coarse checkpoint')
        saved = state['model']
        if saved['config']['motion_model'] != 'hexplane' or saved['config']['lifecycle'] or saved['config']['admission']:
            raise ValueError('Shared coarse checkpoint must come from the control configuration')
        base = saved['base']
        self.bg_xyz_anchor = saved['bg_xyz_anchor']
        self.bg_dc_anchor = saved['bg_dc_anchor']
        self.active_sh_degree, self.spatial_lr_scale = base[0], base[13]
        for attr, index in [('_xyz', 1), ('_features_dc', 4), ('_features_rest', 5),
                            ('_scaling', 6), ('_rotation', 7), ('_opacity', 8)]:
            setattr(self, attr, nn.Parameter(base[index].detach().clone()))
        if self.config['motion_model'] == 'hexplane':
            self._deformation.load_state_dict(base[2])
        self._deformation_table = base[3].clone()
        self.max_radii2D = base[9].clone()
        self.time_start, self.time_end = saved['time_domain']
        self.extra = {}
        self._init_extra()

    def restore(self, state, training_args):
        if not isinstance(state, dict) or state.get('version') != 1 or state['config'] != self.config:
            raise ValueError('Checkpoint representation/config differs; use a matching experiment')
        if tuple(state['time_domain']) != (self.time_start, self.time_end):
            raise ValueError('Training time domain changed')
        self.extra = {k: nn.Parameter(v.detach()) for k, v in state['extra'].items()}
        self.transient, self.next_admission = state['transient'], state['next_admission']
        self.bg_xyz_anchor = state['bg_xyz_anchor']
        self.bg_dc_anchor = state['bg_dc_anchor']
        if state['owners'] is not None:
            self.owners = state['owners']
        super().restore(state['base'], training_args)
        for group in self.optimizer.param_groups:
            if not group.get('capturable', False):
                for param in group['params']:
                    saved = self.optimizer.state.get(param, {})
                    if torch.is_tensor(saved.get('step')):
                        saved['step'] = saved['step'].cpu()
        self._deformation_accum = state['deformation_accum']

    def save_deformation(self, path):
        super().save_deformation(path)
        torch.save(dict(version=1, config=self.config, time_domain=(self.time_start, self.time_end),
                        extra={k: v.detach() for k, v in self.extra.items()}, transient=self.transient),
                   os.path.join(path, 'local_motion.pth'))

    def load_model(self, path):
        state = torch.load(os.path.join(path, 'local_motion.pth'), map_location=self._xyz.device)
        if state['version'] != 1 or state['config'] != self.config:
            raise ValueError('Saved representation/config differs')
        self.time_start, self.time_end = state['time_domain']
        self.extra = {k: nn.Parameter(v) for k, v in state['extra'].items()}
        self.transient = state['transient']
        self.next_admission = torch.zeros(len(self._xyz), dtype=torch.long, device=self._xyz.device)
        super().load_model(path)
