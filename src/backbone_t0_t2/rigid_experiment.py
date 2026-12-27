"""Calibrated, disjoint camera split for the matched rigid-vehicle experiment."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor


class RigidCameras:
    def __init__(self, entries):
        self.entries = entries

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        from scene.cameras import Camera
        from utils.graphics_utils import focal2fov

        if index >= len(self.entries):
            raise IndexError(index)
        row = self.entries[index]
        with Image.open(row['path']) as image:
            tensor = to_tensor(image.convert('RGB'))
        r, t = np.asarray(row['r']), np.asarray(row['t'])
        k = np.asarray(row['k'], dtype=np.float32)
        # CUDA's ndc2Pix subtracts half a pixel; use integer pixel centers.
        k[:2, 2] += .5
        camera = Camera(row['uid'], r, t, focal2fov(k[0, 0], tensor.shape[2]),
                        focal2fov(k[1, 1], tensor.shape[1]), tensor, None,
                        Path(row['path']).name, row['uid'], time=row['group']/50, F=torch.from_numpy(k))
        camera.capture_time = row['capture_time']
        camera.rigid_group = row['group']
        return camera


def load_rigid_experiment(root):
    root = Path(root)
    raw = (root/'rigid_experiment.json').read_bytes()
    plan = json.loads(raw)
    # M1 never imports an old scene or constructs a held-out camera. Check the
    # exact authorized order before any image path from the scene can be opened.
    work = Path(__file__).resolve().parents[2]
    short = plan['short']
    if (plan['schema'] != 't012-registered-all-train-v1' or short not in ('occ', 'turn')
            or root.resolve() != work/'coarse'/short/'data'):
        raise ValueError('Unsupported training root')
    def verified(path, digest):
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError('M0 split, image or reference PLY changed')
        return content
    allow = json.loads(verified(work/'m0/allow.json', plan['allow_sha256']))
    if allow['ok'] is not True or allow['train_sha'][short] != plan['train_sha256']:
        raise ValueError('Unaudited M0 split')
    locked = json.loads(verified(work/'m0'/short/'train.json', plan['train_sha256']))
    if any(plan[k] != locked[k] for k in ('scene','short','reference_group','cameras','track','time_origin_ns')):
        raise ValueError('Changed M0 training data')
    expected = [entry['group'] for entry in locked['groups']]
    ref = plan['reference_group']
    train = plan['cameras']
    if (len(set(expected)) != {'occ':28, 'turn':27}[short] or ref not in expected
            or plan['clouds'] != [dict(row['F'],group=row['group']) for row in locked['groups']]
            or not set(plan['track']['groups']).issubset(expected)
            or [(row['group'],row['uid']) for row in train] != [(g,u) for g in sorted(set(expected)) for u in (1,2,3)]):
        raise ValueError('Invalid training group, track or camera order')
    verified(root/'lidar_downsampled.ply', plan['ply_sha256'])
    verified(root/'lineage.npz', plan['lineage_sha256'])
    for row in plan['clouds']:
        if allow['checked'].get(row['path']) != row['sha256']:
            raise ValueError('Non-training LiDAR')
        verified(Path(row['path']),row['sha256'])
    for row in train:
        if row['split'] != 'train' or allow['checked'].get(row['path']) != row['sha256']:
            raise ValueError('Unauthorized camera')
        verified(Path(row['path']),row['sha256'])
    poses = [SimpleNamespace(R=np.asarray(row['r']), T=np.asarray(row['t'])) for row in train]
    return plan, hashlib.sha256(raw).hexdigest(), RigidCameras(train), RigidCameras([]), poses
