import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path

from seed1_ppo_queue import phase_args, run_phase, timestamp

PHASE_STEPS = 1_998_848


def run_job(job, root, environment):
    name = job['name']
    initial = phase_args(job, 'phase_1_args', root)
    warm = phase_args(job, 'phase_2_args', root)
    print(f'{timestamp()} {name} phase=1 started', flush=True)
    run_phase(name, initial, environment)

    checkpoint = Path(warm[warm.index('--init-model') + 1])
    config = json.loads((checkpoint.parent / 'config.json').read_text())
    prior = json.loads((checkpoint.parent / 'summary.json').read_text())
    assert config['seed'] == prior['seed'] == 3 and prior['total_steps'] == PHASE_STEPS
    assert (config['agent'], config['distractors'], config['noise_frac'], config['alpha']) == (
        job['model'], job['distractors'], job['noise_frac'], job['alpha'])
    assert config['door_color'] and config['center_modal'] and config['center_events']
    print(f'{timestamp()} {name} phase=2 started', flush=True)
    run_phase(name, warm, environment)

    summary_path = Path(warm[warm.index('--out') + 1]) / name / 'summary.json'
    final = json.loads(summary_path.read_text())
    assert final['seed'] == 3 and final['cumulative_steps'] == 2 * PHASE_STEPS
    print(f'{timestamp()} {name} complete at {final["cumulative_steps"]} steps', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('device', choices=('Mac','Windows'))
    parser.add_argument('results_root', type=Path)
    args = parser.parse_args()
    plan = json.loads(Path(__file__).with_name('seed3_ppo_plan.json').read_text())
    assert plan['seed'] == 3 and len(plan['runs']) == 48
    jobs = [j for j in plan['runs'] if j['device'] == args.device]
    parallel = plan['parallel'][args.device]
    assert len(jobs) == plan['device_counts'][args.device]
    root = args.results_root.resolve()
    root.mkdir(exist_ok=True)
    for phase in ('initial','warm'):
        (root / phase).mkdir(exist_ok=True)
    environment = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                       MKL_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
    print(f'{timestamp()} {args.device} planned={len(jobs)} parallel={parallel}', flush=True)
    failed = []
    with ThreadPoolExecutor(max_workers=parallel) as workers:
        pending = {workers.submit(run_job, j, root, environment): j['name'] for j in jobs}
        for future in as_completed(pending):
            try:
                future.result()
            except Exception as exc:
                failed.append(pending[future])
                print(f'{timestamp()} {pending[future]} failed: {exc!r}', flush=True)
    print(f'{timestamp()} finished failed={failed}', flush=True)
    return bool(failed)


if __name__ == '__main__':
    raise SystemExit(main())
