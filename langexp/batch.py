"""Resumable batch runner: runs every (config, seed) that has no `done` marker.

    python -m langexp.batch --seeds 0-5 --workers 6        # Windows laptop
    python -m langexp.batch --seeds 6-9 --workers 4        # MacBook Pro

Each training run is its own process using 1 CPU thread. Interrupt any time
(Ctrl+C) and run the same command again: finished runs are skipped and
unfinished ones resume from their last checkpoint (see train.py). Jobs go seed by seed, so if time runs
out you have every configuration for the lower seeds.

Extra arguments after `--` go to every training run, e.g.
    python -m langexp.batch --seeds 0 -- --total-steps 50000
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

from .configs import AGENTS, main_configs, run_name


# One seed per config: the 10 configs are split so both laptops finish in one wave.
# Windows (6 workers) takes the slower language-state agents; Mac (4 workers) the rest.
MACHINE_SPLIT = {
    "win": ["C_easy", "C_hard", "Cp_none", "D_easy", "D_hard", "A_none"],
    "mac": ["B_easy", "B_hard", "E_none", "E2_none"],
}


def parse_seeds(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            out += list(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return out


def default_workers() -> int:
    # logical cores / 2 ~ physical cores on SMT machines; leave 2 free
    return max(1, (os.cpu_count() or 4) // 2 - 2)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", required=True, help="e.g. 0-5 or 0,1,2")
    ap.add_argument("--workers", type=int, default=default_workers())
    ap.add_argument("--out", default="runs")
    ap.add_argument("--agents", default=",".join(AGENTS), help="subset, e.g. A,B,E")
    ap.add_argument("--vocabs", default="easy,hard")
    ap.add_argument("--only", default=None,
                    help="comma list of configs to run, e.g. A_none,B_easy (overrides --agents/--vocabs)")
    ap.add_argument("--machine", choices=["win", "mac"], default=None,
                    help="preset split of the 10 configs between the two laptops")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    agents = set(a.agents.split(","))
    configs = [(ag, v) for ag, v in main_configs(tuple(a.vocabs.split(","))) if ag in agents]
    only = a.only.split(",") if a.only else (MACHINE_SPLIT[a.machine] if a.machine else None)
    if only:
        configs = [(ag, v) for ag, v in main_configs() if f"{ag}_{v}" in only]
    jobs = []
    for seed in parse_seeds(a.seeds):
        for ag, v in configs:
            name = run_name(ag, v, seed)
            if os.path.exists(os.path.join(a.out, name, "done")):
                continue
            jobs.append((name, [sys.executable, "-m", "langexp.train", "--agent", ag, "--vocab", v,
                                "--seed", str(seed), "--out", a.out, *extra]))
    print(f"[batch] {len(jobs)} runs to do, {a.workers} at a time; configs: "
          f"{', '.join(f'{ag}_{v}' for ag, v in configs)}")
    if a.dry_run:
        for n, cmd in jobs:
            print("  ", n)
        return

    os.makedirs(os.path.join(a.out, "logs"), exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    running: dict[str, tuple] = {}
    pending = list(jobs)
    failed, finished = [], 0
    t0 = time.time()
    try:
        while pending or running:
            while pending and len(running) < a.workers:
                name, cmd = pending.pop(0)
                log = open(os.path.join(a.out, "logs", name + ".log"), "a")
                running[name] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), log)
                print(f"[batch] start {name}", flush=True)
            time.sleep(2)
            for name in list(running):
                p, log = running[name]
                if p.poll() is not None:
                    log.close()
                    del running[name]
                    if p.returncode == 0:
                        finished += 1
                    else:
                        failed.append(name)
                    el = (time.time() - t0) / 60
                    print(f"[batch] {'done' if p.returncode == 0 else 'FAILED'} {name} "
                          f"({finished}/{len(jobs)} finished, {len(failed)} failed, {el:.1f} min)", flush=True)
    except KeyboardInterrupt:
        print("[batch] interrupted; stopping running jobs (they will restart next time)")
        for p, log in running.values():
            p.terminate()
        for p, log in running.values():
            p.wait()
            log.close()
        sys.exit(1)
    if failed:
        print(f"[batch] failed runs (see {a.out}/logs): {', '.join(failed)}")
        sys.exit(1)
    print("[batch] all runs finished")


if __name__ == "__main__":
    main()
