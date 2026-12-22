import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path

from seed1_ppo_queue import phase_args, run_phase, timestamp


def run_job(job, root, environment):
    name = job['name']
    initial = phase_args(job, 'phase_1_args', root)
    warm = phase_args(job, 'phase_2_args', root)
    print(f'{timestamp()} {name} phase=1 started', flush=True)
    run_phase(name, initial, environment)
    checkpoint = Path(warm[warm.index('--init-model') + 1])
    prior = json.loads((checkpoint.parent / 'summary.json').read_text())
    assert prior['seed'] == 2 and prior['total_steps'] == 1_998_848
    print(f'{timestamp()} {name} phase=2 started', flush=True)
    run_phase(name, warm, environment)
    summary_path = Path(warm[warm.index('--out') + 1]) / name / 'summary.json'
    final = json.loads(summary_path.read_text())
    assert final['seed'] == 2 and final['cumulative_steps'] == 3_997_696
    print(f'{timestamp()} {name} complete at {final["cumulative_steps"]} steps', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('device', choices=('Mac', 'Windows'))
    parser.add_argument('results_root', type=Path)
    args = parser.parse_args()
    plan = json.loads(Path(__file__).with_name('hard_noise_ppo_plan.json').read_text())
    assert plan['seed'] == 2 and len(plan['runs']) == 12
    jobs = [j for j in plan['runs'] if j['device'] == args.device]
    assert len(jobs) == 6
    root = args.results_root.resolve()
    for phase in ('initial', 'warm'):
        (root / phase).mkdir(parents=True, exist_ok=False)
    environment = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                       MKL_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
    print(f'{timestamp()} {args.device} planned={len(jobs)} parallel={len(jobs)}', flush=True)
    failed = []
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        pending = {pool.submit(run_job, j, root, environment): j['name'] for j in jobs}
        for task in as_completed(pending):
            try:
                task.result()
            except Exception as exc:
                failed.append(pending[task])
                print(f'{timestamp()} {pending[task]} failed: {exc!r}', flush=True)
    print(f'{timestamp()} finished failed={failed}', flush=True)
    return bool(failed)


if __name__ == '__main__':
    raise SystemExit(main())
