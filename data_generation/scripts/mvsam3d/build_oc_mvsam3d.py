import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import gsplat
from PIL import Image
from plyfile import PlyData


MV_SAM3D_ROOT = Path(os.environ.get('PIPE_MVSAM_ROOT', str(Path(__file__).resolve().parents[2] / 'ext/MV-SAM3D')))
DA3_RUN = MV_SAM3D_ROOT / 'scripts' / 'run_da3.py'
MVSAM3D_RUN = MV_SAM3D_ROOT / 'run_inference_weighted.py'
FFMPEG = os.environ.get('PIPE_FFMPEG', 'ffmpeg')

OUT_W, OUT_H = 832, 480
N_FRAMES = 25
FPS = 8
N_VIEWS = 4
WHITE_THRESH = 240

TOTAL_ORBIT_FRAMES = 100
FILL_RATIO = 0.80
ELEVATION_DEG = 15
OBJ_NAME = 'object'


def threshold_mask(rgb: np.ndarray) -> np.ndarray:
    return rgb.min(axis=2) <= WHITE_THRESH


def make_mask_prompt_inputs(mv_dir: Path, work_dir: Path, obj_name: str) -> None:
    img_dir = work_dir / 'images'
    mask_dir = work_dir / obj_name
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    for i in range(N_VIEWS):
        src = mv_dir / f'view{i}.png'
        arr = np.array(Image.open(src).convert('RGBA'))
        rgb = arr[..., :3]
        Image.fromarray(rgb).save(img_dir / f'{i}.png')
        fg = threshold_mask(rgb)
        rgba = np.zeros((*fg.shape, 4), dtype=np.uint8)
        rgba[..., :3] = 255
        rgba[..., 3] = fg.astype(np.uint8) * 255
        Image.fromarray(rgba).save(mask_dir / f'{i}_mask.png')


def run_da3(work_dir: Path, da3_out_dir: Path, process_res: int = 504) -> None:
    cmd = [
        sys.executable, str(DA3_RUN),
        '--image_dir', str(work_dir / 'images'),
        '--output_dir', str(da3_out_dir),
        '--process_res', str(process_res),
        '--no_vis',
    ]
    subprocess.run(cmd, cwd=str(MV_SAM3D_ROOT), env=os.environ.copy(), check=True)


def run_mvsam3d(work_dir: Path, obj_name: str, da3_npz: Path,
                stage1_steps: int = 50, stage2_steps: int = 25) -> None:
    cmd = [
        sys.executable, str(MVSAM3D_RUN),
        '--input_path', str(work_dir),
        '--mask_prompt', obj_name,
        '--da3_output', str(da3_npz),
        '--stage1_steps', str(stage1_steps),
        '--stage2_steps', str(stage2_steps),
    ]
    subprocess.run(cmd, cwd=str(MV_SAM3D_ROOT), env=os.environ.copy(), check=True)


def find_mvsam3d_output(work_dir_name: str, obj_name: str) -> Path:
    vis_dir = MV_SAM3D_ROOT / 'visualization' / work_dir_name / obj_name
    plys = sorted(vis_dir.rglob('result.ply'))
    if not plys:
        raise FileNotFoundError(f'result.ply not found under {vis_dir}')
    return plys[-1]


def load_ply(ply_path: Path, pointmap_scale, pointmap_shift):
    ply = PlyData.read(str(ply_path))
    el = ply.elements[0]
    xyz = np.stack([el['x'], el['y'], el['z']], axis=1)
    xyz = xyz * pointmap_scale + pointmap_shift
    xyz[:, 0] = -xyz[:, 0]
    means = torch.tensor(xyz, dtype=torch.float32)
    quats = torch.tensor(np.stack([el['rot_0'], el['rot_1'], el['rot_2'], el['rot_3']], axis=1), dtype=torch.float32)
    scales = torch.exp(torch.tensor(np.stack([el['scale_0'], el['scale_1'], el['scale_2']], axis=1), dtype=torch.float32)) * float(pointmap_scale.mean())
    opacities = torch.sigmoid(torch.tensor(el['opacity'], dtype=torch.float32))
    colors = torch.tensor(np.stack([el['f_dc_0'], el['f_dc_1'], el['f_dc_2']], axis=1), dtype=torch.float32)
    colors = torch.clamp(colors * 0.2820947917738781 + 0.5, 0, 1)
    return means, quats, scales, opacities, colors


def render_frame_gsplat(means, quats, scales, opacities, colors, w2c, K, width, height, device):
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
    rgb = (render_colors[0, ..., :3].cpu().numpy() * 255).astype(np.uint8)
    depth = render_colors[0, ..., 3].cpu().numpy()
    return rgb, depth


def make_w2c(cam_pos, look_at, world_up, right_base):
    forward = look_at - cam_pos
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, world_up)
    if np.linalg.norm(right) < 1e-6:
        right = right_base
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    R = np.stack([right, up, forward], axis=0)
    t = -R @ cam_pos
    w2c = np.zeros((3, 4))
    w2c[:3, :3] = R
    w2c[:3, 3] = t
    return w2c


def build_orbit_cameras(da3, ply_xyz_world, obj_center, K_da3, H_da3, W_da3, max_extent_pct=95, fill_ratio=FILL_RATIO):
    cam_ups = []
    cam_positions = []
    for w2c in da3['extrinsics']:
        w2c_4x4 = np.eye(4); w2c_4x4[:3, :] = w2c
        c2w = np.linalg.inv(w2c_4x4)
        cam_ups.append(-c2w[:3, 1])
        cam_positions.append(c2w[:3, 3])
    cam_positions = np.array(cam_positions)

    world_up = np.array([0., 0., -1.])

    f_avg = (K_da3[0, 0] + K_da3[1, 1]) / 2
    distances = np.linalg.norm(ply_xyz_world - obj_center, axis=1)
    max_extent = float(np.percentile(distances, max_extent_pct))
    radius = float(f_avg * max_extent / (min(W_da3, H_da3) / 2 * fill_ratio))

    cam_height = radius * np.tan(np.radians(ELEVATION_DEG))

    arbitrary = np.array([1., 0., 0.])
    if abs(np.dot(world_up, arbitrary)) > 0.9:
        arbitrary = np.array([0., 1., 0.])
    right_base = np.cross(world_up, arbitrary); right_base /= np.linalg.norm(right_base)
    forward_base = np.cross(right_base, world_up); forward_base /= np.linalg.norm(forward_base)

    ref_to_view0 = cam_positions[0] - obj_center
    ref_horiz = ref_to_view0 - np.dot(ref_to_view0, world_up) * world_up
    if np.linalg.norm(ref_horiz) < 1e-6:
        ref_horiz = forward_base
    else:
        ref_horiz /= np.linalg.norm(ref_horiz)
    start_azimuth = float(np.arctan2(np.dot(ref_horiz, forward_base),
                                     np.dot(ref_horiz, right_base)))

    all_w2cs = []
    for i in range(TOTAL_ORBIT_FRAMES):
        azimuth = start_azimuth - 2 * np.pi * i / TOTAL_ORBIT_FRAMES
        cam_pos = (obj_center
                   - world_up * cam_height
                   + radius * np.cos(azimuth) * right_base
                   + radius * np.sin(azimuth) * forward_base)
        all_w2cs.append(make_w2c(cam_pos, obj_center, world_up, right_base))

    sample_idx = np.linspace(0, TOTAL_ORBIT_FRAMES - 1, N_FRAMES, dtype=int)
    return [all_w2cs[i] for i in sample_idx], world_up, radius, cam_height, start_azimuth


def write_h264(frames, out_path: Path, fps=FPS):
    H, W = frames[0].shape[:2]
    proc = subprocess.Popen(
        [FFMPEG, '-y', '-loglevel', 'error',
         '-f', 'rawvideo', '-vcodec', 'rawvideo',
         '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(fps),
         '-i', '-',
         '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18',
         str(out_path)],
        stdin=subprocess.PIPE,
    )
    for f in frames:
        proc.stdin.write(np.ascontiguousarray(f.astype(np.uint8)).tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f'ffmpeg rc={rc} for {out_path}')


def compute_fps_mapping_visual(rendered_frames, mv_dir: Path):
    view_masks = []
    for i in range(N_VIEWS):
        v = np.array(Image.open(mv_dir / f'view{i}.png').convert('RGB'))
        if v.shape[:2] != (OUT_H, OUT_W):
            v = np.array(Image.fromarray(v).resize((OUT_W, OUT_H), Image.LANCZOS))
        view_masks.append(threshold_mask(v))
    orbit_masks = [threshold_mask(f) for f in rendered_frames]
    iou = np.zeros((N_VIEWS, N_FRAMES), dtype=np.float32)
    for vi in range(N_VIEWS):
        for oi in range(N_FRAMES):
            inter = float((view_masks[vi] & orbit_masks[oi]).sum())
            union = float((view_masks[vi] | orbit_masks[oi]).sum())
            iou[vi, oi] = inter / max(union, 1.0)
    mapping = {}
    used = set()
    for vi in range(N_VIEWS):
        best_oi, best_iou = -1, -1.0
        for oi in range(N_FRAMES):
            if oi in used:
                continue
            if iou[vi, oi] > best_iou:
                best_iou = float(iou[vi, oi])
                best_oi = oi
        mapping[vi] = best_oi
        used.add(best_oi)
    return mapping, iou


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sample_dir', required=True,
                    help='<dataset>/<sid_full>')
    ap.add_argument('--gpu', type=int, default=0)
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)

    sample_dir = Path(args.sample_dir).resolve()
    sid_full = sample_dir.name
    mv_dir = sample_dir / 'multiview'
    if not mv_dir.is_dir():
        mv_dir = sample_dir / 'refs'
    mvsam3d_dir = sample_dir / 'mvsam3d'
    da3_out_dir = mvsam3d_dir / 'da3_output'

    cond_mp4 = sample_dir / 'cond_mvsam3d.mp4'

    work_dir = MV_SAM3D_ROOT / 'data' / sid_full
    vis_root = MV_SAM3D_ROOT / 'visualization' / sid_full

    print(f'\n=== {sid_full} (gpu={args.gpu}) ===')
    if not all((mv_dir / f'view{i}.png').exists() for i in range(N_VIEWS)):
        raise FileNotFoundError(f'view{{0..3}}.png missing in {mv_dir}')

    mvsam3d_dir.mkdir(parents=True, exist_ok=True)

    print('[0] threshold mask + work_dir setup ...')
    if work_dir.exists():
        shutil.rmtree(work_dir)
    make_mask_prompt_inputs(mv_dir, work_dir, OBJ_NAME)

    da3_npz = da3_out_dir / 'da3_output.npz'
    if da3_npz.exists():
        print('[1] DA3 already done, skip.')
    else:
        print('[1] DA3 4-view ...')
        run_da3(work_dir, da3_out_dir)

    ply_path = mvsam3d_dir / 'result.ply'
    params_path = mvsam3d_dir / 'params.npz'
    if ply_path.exists() and params_path.exists():
        print('[2] MVSAM3D already done, skip.')
    else:
        print('[2] MVSAM3D weighted inference ...')
        run_mvsam3d(work_dir, OBJ_NAME, da3_npz)
        src_ply = find_mvsam3d_output(sid_full, OBJ_NAME)
        src_params = src_ply.parent / 'params.npz'
        shutil.copy(str(src_ply), str(ply_path))
        shutil.copy(str(src_params), str(params_path))

    print('[3] orbit cameras (yaw, da3avg, adaptive radius) ...')
    da3 = np.load(da3_npz)
    K_da3 = da3['intrinsics'].mean(0).astype(np.float32)
    H_da3, W_da3 = int(da3['depth'].shape[1]), int(da3['depth'].shape[2])

    params = np.load(params_path)
    canonical_fallback = 'pointmap_scale' not in params.files
    if canonical_fallback:
        print('    params.npz has no pointmap_scale/shift -> canonical coordinates, realigned after rendering')
        pointmap_scale, pointmap_shift = np.float32(1.0), np.zeros(3, np.float32)
    else:
        pointmap_scale = params['pointmap_scale'][0]
        pointmap_shift = params['pointmap_shift'][0]

    ply_data = PlyData.read(str(ply_path))
    el = ply_data.elements[0]
    xyz_ply = np.stack([el['x'], el['y'], el['z']], axis=1)
    xyz_world = xyz_ply * pointmap_scale + pointmap_shift

    center_approx = np.median(xyz_world, axis=0)
    dist_from_approx = np.linalg.norm(xyz_world - center_approx, axis=1)
    inlier_mask = dist_from_approx < 3.0 * dist_from_approx.std()
    obj_center = xyz_world[inlier_mask].mean(0) if inlier_mask.sum() > 100 else center_approx

    orbit_w2cs, world_up, radius, cam_height, start_azimuth = build_orbit_cameras(
        da3, xyz_world, obj_center, K_da3, H_da3, W_da3)
    print(f'    radius={radius:.3f}  cam_height={cam_height:.3f}  start_az={np.degrees(start_azimuth):.1f} deg')
    print(f'    world_up={world_up.round(3).tolist()}')

    print(f'[4] gsplat render {N_FRAMES}f @ {W_da3}x{H_da3} -> resize to {OUT_W}x{OUT_H} ...')
    device = torch.device('cuda:0')
    means, quats, scales_g, opacities, colors = load_ply(ply_path, pointmap_scale, pointmap_shift)
    rendered = []
    depths = []
    for w2c in orbit_w2cs:
        rgb_native, depth = render_frame_gsplat(means, quats, scales_g, opacities, colors,
                                                w2c, K_da3, W_da3, H_da3, device)
        rgb = np.array(Image.fromarray(rgb_native).resize((OUT_W, OUT_H), Image.LANCZOS))
        rendered.append(rgb)
        depths.append(depth)

    frames_dir = mvsam3d_dir / 'frames'
    frames_dir.mkdir(exist_ok=True)
    for i, f in enumerate(rendered):
        Image.fromarray(f).save(frames_dir / f'frame_{i:02d}.png')

    fps_mapping, iou_matrix = compute_fps_mapping_visual(rendered, mv_dir)
    print('    fps mapping (visual IoU): ' + ' '.join(
        f'view{v}->f{f}(iou={iou_matrix[v, f]:.2f})' for v, f in fps_mapping.items()))

    if canonical_fallback:
        k = int(fps_mapping[0])
        iou0 = float(iou_matrix[0, k])
        print(f'    view0 <-> frame{k} (IoU={iou0:.2f}); rolling by {k}')
        if iou0 < 0.30:
            print(f'    warning: low view0 IoU={iou0:.2f}; the canonical pose may be off')
        rendered = rendered[k:] + rendered[:k]
        depths = depths[k:] + depths[:k]
        orbit_w2cs = list(orbit_w2cs[k:]) + list(orbit_w2cs[:k])
        start_azimuth = float(start_azimuth - 2 * np.pi * k / N_FRAMES)
        for i, f in enumerate(rendered):
            Image.fromarray(f).save(frames_dir / f'frame_{i:02d}.png')
        fps_mapping, iou_matrix = compute_fps_mapping_visual(rendered, mv_dir)
        print(f'    after roll: view0->f{fps_mapping[0]}(iou={iou_matrix[0, fps_mapping[0]]:.2f})')

    print(f'[5] write {cond_mp4.name} (libx264 yuv420p, fps={FPS}) ...')
    write_h264(rendered, cond_mp4)

    np.savez(str(mvsam3d_dir / 'cameras.npz'),
             w2cs=np.array(orbit_w2cs),
             K_da3=K_da3,
             obj_center=obj_center,
             radius=float(radius),
             world_up=world_up,
             pointmap_scale=pointmap_scale,
             pointmap_shift=pointmap_shift,
             ply_path=str(ply_path),
             render_size=np.array([H_da3, W_da3]),
             output_size=np.array([OUT_H, OUT_W]),
             start_azimuth=float(start_azimuth),
             elevation_deg=float(ELEVATION_DEG),
             fill_ratio=float(FILL_RATIO),
             fps_mapping=np.array([fps_mapping[i] for i in range(N_VIEWS)]))

    shutil.rmtree(work_dir, ignore_errors=True)
    shutil.rmtree(vis_root, ignore_errors=True)

    print('\n=== DONE ===')
    print(f'-> saved: {cond_mp4}')


if __name__ == '__main__':
    main()
