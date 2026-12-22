import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
import time

OPTIONS = [
    "--paper", "--center-events", "--center-modal", "--proj-dim", "128",
    "--learned-proj", "--wrong-penalty", "0", "--total-steps", "2000000",
    "--seed", "0", "--ckpt-every", "50000", "--eval-every", "25000",
    "--threads", "1", "--eval-episodes", "100",
    "--alpha", "0", "--noise-frac", "0.3", "--noise-mode", "calibrated",
]

def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def run(agent, distractors, output):
    name = f"{agent}_ppo_s0_D{distractors}"
    directory = output / name
    complete = directory / "done"
    checkpoint = directory / "ckpt.pt"
    command = [sys.executable, "-u", "-B", "-m", "langexp.tangram_ppo", *OPTIONS,
               "--agent", agent, "--distractors", str(distractors),
               "--out", str(output), "--name", name]
    flags = subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0
    output.mkdir(parents=True, exist_ok=True)
    with (output / f"{name}.log").open("a", encoding="utf-8", buffering=1) as log:
        for attempt in range(1, 5):
            if complete.is_file():
                return True
            log.write(f"{timestamp()} start attempt={attempt}\n")
            code = subprocess.call(command, stdin=subprocess.DEVNULL, stdout=log,
                                   stderr=subprocess.STDOUT, creationflags=flags)
            log.write(f"{timestamp()} exit={code} done={complete.is_file()}\n")
            if complete.is_file():
                return True
            if not checkpoint.is_file() or attempt == 4:
                return False
            time.sleep(30)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("jobs", nargs="+")
    settings = parser.parse_args()
    failed = False
    for job in settings.jobs:
        agent, distractors = job.split(":")
        if not run(agent, int(distractors), settings.output):
            failed = True
    return int(failed)

if __name__ == "__main__":
    sys.exit(main())
