import argparse
import os
import subprocess
from multiprocessing import Pool
from pathlib import Path

REPO = Path(os.environ.get("PIPE_REPO", str(Path(__file__).resolve().parents[2])))
DATASET_BASE = Path(os.environ.get("PIPE_OUT", str(REPO/"output"))) / "dataset"
DEPTH_SCRIPT = REPO / "scripts/mvsam3d/render_depth_only.py"
PYTHON = os.environ.get('PIPE_MVSAM', 'python')

N_FRAMES = 25


def has_cache(sample_dir: Path) -> bool:
    md = sample_dir / 'mvsam3d'
    return all((md / f).exists() for f in ['result.ply', 'cameras.npz', 'params.npz'])


def has_depth(sample_dir: Path) -> bool:
    dd = sample_dir / 'mvsam3d' / 'depth'
    return (dd / '_meta.json').exists() and (dd / f'depth_{N_FRAMES-1:02d}.exr').exists()


def process_one(job):
    sample_dir = Path(job['sample_dir'])
    gpu = job['gpu']
    sid_full = sample_dir.name

    if has_depth(sample_dir):
        return ('skip', sid_full)

    log_dir = sample_dir / 'mvsam3d'
    log_path = log_dir / 'depth_dispatcher.log'

    cmd = [
        PYTHON, str(DEPTH_SCRIPT),
        '--sample_dir', str(sample_dir),
        '--gpu', str(gpu),
    ]

    try:
        with open(log_path, 'w') as lf:
            r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=os.environ.copy())
        if r.returncode != 0:
            return ('err', f'{sid_full}: rc={r.returncode} (see {log_path})')
        return ('ok', sid_full)
    except Exception as e:
        return ('err', f'{sid_full}: exception {e}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--batch', required=True, help='batch name under $PIPE_OUT/dataset')
    ap.add_argument('--sids_file', required=True, help='one sid_full per line')
    ap.add_argument('--gpus', default='0 1', help='space-sep GPU ids')
    ap.add_argument('--per_gpu', type=int, default=4)
    args = ap.parse_args()

    batch_dir = DATASET_BASE / args.batch
    sids = [ln.strip() for ln in open(args.sids_file) if ln.strip()]
    samples, skipped = [], {'no_cache': 0}
    for sid in sids:
        d = batch_dir / sid
        if not has_cache(d):
            skipped['no_cache'] += 1
            continue
        samples.append(d)

    print(f'total candidates: {len(samples)} (skipped no_cache={skipped["no_cache"]})')

    if not samples:
        return

    gpu_list = [int(x) for x in args.gpus.split()]
    workers = [g for g in gpu_list for _ in range(args.per_gpu)]
    n_workers = len(workers)
    print(f'workers: {len(gpu_list)} GPUs x {args.per_gpu} per_gpu = {n_workers}')

    jobs = [{'sample_dir': str(d), 'gpu': workers[i % n_workers]}
            for i, d in enumerate(samples)]

    counters = {'ok': 0, 'skip': 0, 'err': 0}
    errors = []
    with Pool(n_workers) as pool:
        for status, msg in pool.imap_unordered(process_one, jobs):
            counters[status] += 1
            done = sum(counters.values())
            print(f'[{done:>4}/{len(jobs)}] [{status}] {msg}', flush=True)
            if status == 'err':
                errors.append(msg)

    print(f'\n=== DONE === ok={counters["ok"]} skip={counters["skip"]} err={counters["err"]}')
    if errors:
        print('\nFirst 10 errors:')
        for e in errors[:10]:
            print(f'  {e}')
    print('\n-> saved per-sample: <batch>/<sid>/mvsam3d/depth/depth_NN.{exr,png} + _meta.json')


if __name__ == '__main__':
    main()
