import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path

from seed1_ppo_queue import run_phase, timestamp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('device', choices=('Mac', 'Windows'))
    parser.add_argument('results_root', type=Path)
    parser.add_argument('--parallel', required=True, type=int)
    args = parser.parse_args()
    stage = Path(__file__).resolve().parent
    plan = json.loads((stage / 'ppo_seed2_run_plan.json').read_text(encoding='utf-8'))
    assert plan['seed'] == 2 and len(plan['runs']) == 36
    jobs = [job for job in plan['runs'] if job['device'] == args.device]
    assert len(jobs) == plan['device_counts'][args.device]
    output = args.results_root.resolve() / 'runs_ppo_seed2_doorcolor_200w'
    output.mkdir(exist_ok=False)
    environment = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                       MKL_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')

    def train(job):
        command = list(job['args'])
        assert command[command.index('--seed') + 1] == '2'
        assert '--init-model' not in command and '--door-color' in command
        command[command.index('--out') + 1] = str(output)
        name = job['name']
        print(f'{timestamp()} {name} started', flush=True)
        run_phase(name, command, environment)
        summary = json.loads((output / name / 'summary.json').read_text(encoding='utf-8'))
        assert summary['seed'] == 2 and summary['total_steps'] == 1_998_848
        print(f'{timestamp()} {name} complete at {summary["total_steps"]}', flush=True)

    print(f'{timestamp()} {args.device} planned={len(jobs)} parallel={args.parallel}', flush=True)
    failed = []
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        pending = {pool.submit(train, job): job['name'] for job in jobs}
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
