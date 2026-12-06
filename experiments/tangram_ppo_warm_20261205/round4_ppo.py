import argparse
from collections import deque
from datetime import datetime, timezone
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
import time

NOISE_LEVELS = ("0", "0.3", "0.6")
ASSIGNMENTS = {
    "mac": (("E", 0), ("BE", 0), ("E", 6), ("BE", 6), ("A", 0), ("B", 0)),
    "win": (("E", 3), ("BE", 3), ("A", 3), ("B", 3), ("A", 6), ("B", 6)),
}
OPTIONS = (
    "--paper", "--center-events", "--center-modal", "--proj-dim", "128",
    "--learned-proj", "--wrong-penalty", "0", "--total-steps", "2000000",
    "--seed", "0", "--ckpt-every", "50000", "--eval-every", "25000",
    "--eval-episodes", "100", "--threads", "1", "--door-color",
)

def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def make_plan(device, out):
    plan = []
    for (agent, distractors), noise in product(ASSIGNMENTS[device], NOISE_LEVELS):
        name = f"{agent}_ppo_s0_D{distractors}_N{noise.replace('.', 'p')}"
        args = [*OPTIONS, "--agent", agent, "--distractors", str(distractors),
                "--noise-frac", noise, "--out", str(out), "--name", name]
        if noise != "0":
            args.extend(("--alpha", "0", "--noise-mode", "calibrated"))
        plan.append(dict(name=name, model=agent, distractors=distractors,
                         noise_frac=float(noise), args=args))
    return plan

def reserved_slots(prior_launcher):
    if prior_launcher is None:
        return 0
    args = subprocess.check_output(["ps", "-axww", "-o", "args="], text=True).splitlines()
    prefix = f"{sys.executable} -B {prior_launcher} "
    return sum(command.startswith(prefix) for command in args)

def run_queue(plan, output, parallel, prior_launcher):
    pending = deque((job, 1) for job in plan)
    active = {}
    failures = []
    environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                       OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    while pending or active:
        for name, (job, attempt, process) in list(active.items()):
            code = process.poll()
            if code is None:
                continue
            del active[name]
            directory = output / name
            done = (directory / "done").is_file()
            with (output / f"{name}.log").open("a", encoding="utf-8") as log:
                log.write(f"{timestamp()} exit={code} done={done}\n")
            print(f"{timestamp()} {name} exit={code} done={done}", flush=True)
            if not done:
                if attempt < 4 and (directory / "ckpt.pt").is_file():
                    pending.append((job, attempt + 1))
                else:
                    failures.append(name)

        available = max(0, parallel - reserved_slots(prior_launcher) - len(active))
        for _ in range(min(available, len(pending))):
            job, attempt = pending.popleft()
            name = job["name"]
            with (output / f"{name}.log").open("a", encoding="utf-8") as log:
                log.write(f"{timestamp()} start attempt={attempt}\n")
                log.flush()
                process = subprocess.Popen([sys.executable, "-u", "-B", "-m", "langexp.tangram_ppo",
                                            *job["args"]], stdin=subprocess.DEVNULL,
                                           stdout=log, stderr=subprocess.STDOUT, env=environment)
            active[name] = (job, attempt, process)
            print(f"{timestamp()} {name} pid={process.pid} attempt={attempt}", flush=True)
        if pending or active:
            time.sleep(5)

    print(f"{timestamp()} finished; failed={failures}", flush=True)
    return bool(failures)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("device", choices=ASSIGNMENTS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--parallel", type=int, required=True)
    parser.add_argument("--reserve-for", type=Path)
    args = parser.parse_args()
    if args.parallel < 1:
        parser.error("--parallel must be positive")
    output = args.output.resolve()
    output.mkdir(exist_ok=False)
    plan = make_plan(args.device, output)
    manifest = dict(device=args.device, parallel=args.parallel, jobs=plan)
    (output / "plan.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"{timestamp()} {args.device} planned={len(plan)} parallel={args.parallel}", flush=True)
    return run_queue(plan, output, args.parallel, args.reserve_for)

if __name__ == "__main__":
    sys.exit(main())
