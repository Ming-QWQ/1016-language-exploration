import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

from round4_ppo import make_plan, run_queue, timestamp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--parallel', type=int, default=11)
    args = parser.parse_args()
    if args.parallel < 1:
        parser.error('--parallel must be positive')
    output = args.output.resolve()
    stage = Path(__file__).resolve().parent
    provenance = json.loads((stage / 'initial_weights_manifest.json').read_text())
    plan = make_plan('mac', output) + make_plan('win', output)
    plan.sort(key=lambda job: job['model'] in ('A', 'B'))
    assert len(plan) == len(provenance) == 36
    for job in plan:
        source = stage / 'initial_models' / job['name']
        model = source / 'model_final.pt'
        previous = json.loads((source / 'summary.json').read_text())
        metadata = provenance[job['name']]
        assert sha256(model.read_bytes()).hexdigest() == metadata['sha256'], job['name']
        job.update(initial_checkpoint=str(model), initial_steps=previous['total_steps'], **metadata)
        job['args'].extend(('--init-model', str(model), '--initial-steps', str(previous['total_steps'])))

    output.mkdir(exist_ok=False)
    (output / 'plan.json').write_text(json.dumps(dict(device='mac', parallel=args.parallel, jobs=plan), indent=2) + '\n')
    print(f'{timestamp()} mac planned={len(plan)} parallel={args.parallel}', flush=True)
    return run_queue(plan, output, args.parallel, None)


if __name__ == '__main__':
    sys.exit(main())
