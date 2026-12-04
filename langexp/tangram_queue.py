"""Run a queue of tangram runs, keeping at most --max-procs tangram trainings alive on this machine.

Counts every running `langexp.tangram` process (via psutil when available, so runs launched
by hand count too); without psutil it counts only its own children. Finished runs (a `done`
file in the run dir) are skipped, so the queue can be restarted after an interruption.

    python -m langexp.tangram_queue --agents A B C --max-procs 14
    python -m langexp.tangram_queue --agents Cp D E2 --max-procs 9 --dry-run
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time


def n_running(children):
    try:
        import psutil
        runs = {}
        for p in psutil.process_iter(["pid", "ppid", "cmdline"]):
            cl = p.info.get("cmdline") or []
            if "langexp.tangram" in cl and "langexp.tangram_queue" not in cl:
                runs[p.info["pid"]] = p.info["ppid"]
        # a Windows venv launcher python.exe starts a second python.exe with the same args: count the pair once
        return sum(ppid not in runs for ppid in runs.values())
    except Exception:
        return sum(c.poll() is None for c in children)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", nargs="+", default=["A", "B", "C", "Cp", "D", "E2"])
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.0, 1.0, 0.5, 0.25, 0.75])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--conds", nargs="+", default=None,
                    help="noise conditions as alpha:frac (e.g. none 1:1 0:0.3 0:0.1); 'none' = clean; overrides --alphas")
    ap.add_argument("--n-actions", type=int, default=7, choices=[4, 7])
    ap.add_argument("--iso", action="store_true", help="isotropic-noise control instead of human-shaped noise")
    ap.add_argument("--max-procs", type=int, default=12)
    ap.add_argument("--out", default="runs_tangram")
    ap.add_argument("--extra", default="", help="extra args passed to langexp.tangram")
    ap.add_argument("--suffix", default="", help="run-name suffix the extra args produce, e.g. _kcS5R3 for --layout corridor --room-size 5 --rows 3")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    jobs = []
    conds = ([(None, 1.0) if c == "none" else (float(c.split(":")[0]), float(c.split(":")[1])) for c in a.conds]
             if a.conds else [(x, 1.0) for x in a.alphas])
    act = "" if a.n_actions == 7 else f"_act{a.n_actions}"
    def cmd_args(ag, al, s, fr):
        return (["-m", "langexp.tangram", "--agent", ag] + ([] if al is None else ["--alpha", str(al)]) + ["--seed", str(s),
                "--out", a.out, "--force", "--noise-frac", str(fr), "--n-actions", str(a.n_actions)]
                + (["--iso"] if a.iso else []) + a.extra.split())

    try:  # argument lists of tangram runs already alive on this machine (started by any queue or by hand)
        import psutil
        live_args = set()
        for p in psutil.process_iter(["cmdline"]):
            cl = p.info.get("cmdline") or []
            if "langexp.tangram" in cl:
                live_args.add(tuple(cl[1:]))
    except Exception:
        live_args = None
    for al, fr in conds:           # all agents at one noise level before the next level
        for s in a.seeds:
            for ag in a.agents:
                name = f"{ag}_a{'none' if al is None else al}{'' if fr == 1.0 else f'_f{fr}'}{'_iso' if a.iso else ''}{act}{a.suffix}_seed{s}"
                rd = os.path.join(a.out, name)
                if os.path.exists(os.path.join(rd, "done")):
                    continue
                if live_args is not None and tuple(cmd_args(ag, al, s, fr)) in live_args:
                    print(f"[queue] {name} is already running (same args), not starting it", flush=True)
                    continue
                ev = os.path.join(rd, "eval.csv")
                if os.path.exists(ev) and time.time() - os.path.getmtime(ev) < 15 * 60:
                    print(f"[queue] {name} looks active (eval.csv written <15 min ago), not starting it", flush=True)
                    continue
                cmd = [sys.executable] + cmd_args(ag, al, s, fr)
                jobs.append((name, cmd))
    print(f"[queue] {len(jobs)} runs to do: {', '.join(n for n, _ in jobs)}", flush=True)
    if a.dry_run:
        return
    os.makedirs(os.path.join(a.out, "logs"), exist_ok=True)
    children = []
    while jobs:
        if n_running(children) < a.max_procs:
            name, cmd = jobs.pop(0)
            log = open(os.path.join(a.out, "logs", name + ".log"), "w")
            children.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT))
            print(f"[queue] {time.strftime('%H:%M:%S')} start {name} pid {children[-1].pid} "
                  f"({len(jobs)} left)", flush=True)
            time.sleep(3)
        else:
            time.sleep(20)
    for c in children:
        c.wait()
    bad = [c.args for c in children if c.returncode != 0]
    print(f"[queue] {time.strftime('%H:%M:%S')} all done, {len(bad)} failed", flush=True)
    for b in bad:
        print("  failed:", " ".join(b))


if __name__ == "__main__":
    main()
