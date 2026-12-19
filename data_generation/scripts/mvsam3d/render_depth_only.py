import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR', '1')

import numpy as np
import torch
import gsplat
import cv2
from plyfile import PlyData


N_FRAMES = 25


def load_ply(ply_path, pointmap_scale, pointmap_shift):
    ply = PlyData.read(str(ply_path))
    el = ply.elements[0]
    xyz = np.stack([el['x'], el['y'], el['z']], axis=1)
    xyz = xyz * pointmap_scale + pointmap_shift
    xyz[:, 0] = -xyz[:, 0]
    means = torch.tensor(xyz, dtype=torch.float32)
    quats = torch.tensor(np.stack([el['rot_0'], el['rot_1'], el['rot_2'], el['rot_3']], axis=1),
                         dtype=torch.float32)
    scales = torch.exp(torch.tensor(
        np.stack([el['scale_0'], el['scale_1'], el['scale_2']], axis=1),
        dtype=torch.float32)) * float(pointmap_scale.mean())
    opacities = torch.sigmoid(torch.tensor(el['opacity'], dtype=torch.float32))
    colors = torch.tensor(np.stack([el['f_dc_0'], el['f_dc_1'], el['f_dc_2']], axis=1),
                          dtype=torch.float32)
    colors = torch.clamp(colors * 0.2820947917738781 + 0.5, 0, 1)
    return means, quats, scales, opacities, colors


def render_depth(means, quats, scales, opacities, colors, w2c, K, width, height, device):
    viewmat = torch.eye(4, dtype=torch.float32, device=device)
    viewmat[:3, :] = torch.tensor(w2c, dtype=torch.float32, device=device)
    Ks = torch.tensor(K, dtype=torch.float32, device=device).unsqueeze(0)
    render_colors, _, _ = gsplat.rasterization(
        means=means.to(device), quats=quats.to(device),
        scales=scales.to(device), opacities=opacities.to(device),
        colors=colors.to(device),
        viewmats=viewmat.unsqueeze(0), Ks=Ks,
        width=width, height=height, packed=False,
        backgrounds=torch.ones(1, 3, device=device),
        render_mode='RGB+D',
    )
    depth = render_colors[0, ..., 3].cpu().numpy()
    return depth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sample_dir', required=True)
    ap.add_argument('--gpu', type=int, default=0)
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)

    sample_dir = Path(args.sample_dir).resolve()
    mvsam3d_dir = sample_dir / 'mvsam3d'
    ply_path = mvsam3d_dir / 'result.ply'
    params_path = mvsam3d_dir / 'params.npz'
    cameras_path = mvsam3d_dir / 'cameras.npz'
    depth_dir = mvsam3d_dir / 'depth'

    for p in [ply_path, params_path, cameras_path]:
        if not p.exists():
            print(f'[err] missing cache: {p}')
            sys.exit(1)

    depth_dir.mkdir(parents=True, exist_ok=True)

    last_exr = depth_dir / f'depth_{N_FRAMES-1:02d}.exr'
    meta_path = depth_dir / '_meta.json'
    if last_exr.exists() and meta_path.exists():
        print(f'[skip] {sample_dir.name}: depth files already exist')
        return

    cam = np.load(cameras_path)
    w2cs = cam['w2cs']
    K_da3 = cam['K_da3']
    H_da3 = int(cam['render_size'][0])
    W_da3 = int(cam['render_size'][1])

    if 'pointmap_scale' in cam.files:
        pms, psh = cam['pointmap_scale'], cam['pointmap_shift']
    else:
        params = np.load(params_path)
        pms = params['pointmap_scale'][0]
        psh = params['pointmap_shift'][0]

    device = torch.device('cuda:0')
    means, quats, scales, opacities, colors = load_ply(ply_path, pms, psh)

    print(f'=== {sample_dir.name}: render {len(w2cs)}f depth @ {W_da3}x{H_da3} ===')

    depths = []
    for w2c in w2cs:
        d = render_depth(means, quats, scales, opacities, colors,
                         w2c, K_da3, W_da3, H_da3, device)
        depths.append(d)
    depths = np.array(depths, dtype=np.float32)

    fg_mask = depths > 0
    valid = depths[fg_mask]
    if valid.size > 0:
        d_min = float(valid.min())
        d_max = float(valid.max())
    else:
        d_min, d_max = 0.0, 1.0

    for i, d in enumerate(depths):
        cv2.imwrite(str(depth_dir / f'depth_{i:02d}.exr'), d.astype(np.float32))
        if d_max > d_min:
            d_norm = np.clip((d - d_min) / (d_max - d_min) * 65535.0, 0, 65535).astype(np.uint16)
        else:
            d_norm = np.zeros_like(d, dtype=np.uint16)
        cv2.imwrite(str(depth_dir / f'depth_{i:02d}.png'), d_norm)

    meta = {
        'depth_min': d_min,
        'depth_max': d_max,
        'n_frames': int(len(depths)),
        'shape_HW': [H_da3, W_da3],
        'unit': 'DA3 pointmap (post pointmap_scale/shift)',
        'bg_value': 0.0,
        'png_normalization': '(depth - depth_min) / (depth_max - depth_min) * 65535, clip [0, 65535], uint16',
        'exr_format': 'float32, absolute depth',
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f'-> saved: {depth_dir}/ ({N_FRAMES} EXR + {N_FRAMES} PNG + _meta.json)')


if __name__ == '__main__':
    main()
