import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def phase_args(job, key, results_root):
    args = list(job[key])
    for option in ('--out', '--init-model'):
        if option in args:
            index = args.index(option) + 1
            args[index] = str(results_root / args[index])
    return args


def run_phase(name, args, environment):
    output = Path(args[args.index('--out') + 1])
    run = output / name
    done = run / 'done'
    model = run / 'model_final.pt'
    with (output / f'{name}.log').open('a', encoding='utf-8', buffering=1) as log:
        for attempt in range(1, 5):
            if done.is_file() and model.is_file():
                return
            log.write(f'{timestamp()} start attempt={attempt}\n')
            code = subprocess.call([sys.executable, '-u', '-B', '-m', 'langexp.tangram_ppo', *args],
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                   env=environment)
            complete = done.is_file() and model.is_file()
            log.write(f'{timestamp()} exit={code} done={complete}\n')
            if code == 0 and complete:
                return
            if attempt == 4 or not (run / 'ckpt.pt').is_file():
                raise RuntimeError(f'{name} exited with {code}; see {output / (name + ".log")}')
            time.sleep(15)


def run_job(job, results_root, environment):
    name = job['name']
    first = phase_args(job, 'phase_1_args', results_root)
    second = phase_args(job, 'phase_2_args', results_root)
    print(f'{timestamp()} {name} phase=1 started', flush=True)
    run_phase(name, first, environment)
    init = Path(second[second.index('--init-model') + 1])
    config = json.loads((init.parent / 'config.json').read_text(encoding='utf-8'))
    summary = json.loads((init.parent / 'summary.json').read_text(encoding='utf-8'))
    expected = int(second[second.index('--initial-steps') + 1])
    assert config['seed'] == summary['seed'] == 1
    assert config['agent'] == job['model'] and config['distractors'] == job['distractors']
    assert config['noise_frac'] == job['noise_frac'] and config['door_color']
    assert summary['total_steps'] == expected
    print(f'{timestamp()} {name} phase=2 started after {expected} steps', flush=True)
    run_phase(name, second, environment)
    final_path = Path(second[second.index('--out') + 1]) / name / 'summary.json'
    final = json.loads(final_path.read_text(encoding='utf-8'))
    assert final['seed'] == 1 and final['cumulative_steps'] == expected + final['total_steps']
    print(f'{timestamp()} {name} complete at {final["cumulative_steps"]} steps', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('device', choices=('Mac', 'Windows'))
    parser.add_argument('results_root', type=Path)
    parser.add_argument('--parallel', required=True, type=int)
    args = parser.parse_args()
    if args.parallel < 1:
        parser.error('--parallel must be positive')
    stage = Path(__file__).resolve().parent
    plan = json.loads((stage / 'ppo_seed1_run_plan.json').read_text(encoding='utf-8'))
    assert plan['seed'] == 1 and len(plan['runs']) == 36
    jobs = [job for job in plan['runs'] if job['device'] == args.device]
    assert len(jobs) == plan['device_counts'][args.device]
    jobs.sort(key=lambda job: job['model'] in ('A', 'B'))
    for job in jobs:
        for key in ('phase_1_args', 'phase_2_args'):
            options = job[key]
            assert options[options.index('--seed') + 1] == '1'
            assert '--door-color' in options

    root = args.results_root.resolve()
    first = root / 'runs_ppo_seed1_doorcolor_200w'
    second = root / 'runs_ppo_seed1_doorcolor_warm_400w'
    if first.exists() or second.exists():
        parser.error('Seed 1 output directory already exists')
    first.mkdir()
    second.mkdir()
    (root / 'runs_ppo_seed1_plan.json').write_text(json.dumps(plan, indent=2) + '\n', encoding='utf-8')
    environment = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                       MKL_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
    print(f'{timestamp()} {args.device} planned={len(jobs)} parallel={args.parallel}', flush=True)
    failed = []
    with ThreadPoolExecutor(max_workers=args.parallel) as workers:
        tasks = {workers.submit(run_job, job, root, environment): job['name'] for job in jobs}
        for task in as_completed(tasks):
            try:
                task.result()
            except Exception as exc:
                failed.append(tasks[task])
                print(f'{timestamp()} {tasks[task]} failed: {exc!r}', flush=True)
    print(f'{timestamp()} finished failed={failed}', flush=True)
    return bool(failed)


if __name__ == '__main__':
    sys.exit(main())
