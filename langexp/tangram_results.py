"""Merge the per-machine summary_all.csv files into the 6 agents x 6 noise x 6 metrics results table.

    python -m langexp.tangram_results --win summary_win.csv --mac summary_mac.csv --out results/

Writes
  tangram_runs.csv        one row per expected run (60 = 6 agents x 5 noise x 2 seeds), with status
                          (done / running / queued) and where its files are
  tangram_conditions.csv  one row per (agent, noise): mean over seeds and each seed's value for the
                          6 metrics, status, machine and run folder
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

AGENTS = ["A", "B", "C", "Cp", "D", "E2"]
NOISES = ["none", "0x0.1", "0x0.3", "0", "1"]
SEEDS = [0, 1]
METRICS = ["last5_success", "last5_length", "last5_return", "steps_to_50", "steps_to_70", "auc"]
ROOT = {"win": r"C:\Users\11709\OneDrive\Desktop\1016proj\runs_tangram" + "\\",
        "mac": "/Users/ming/Desktop/1016_proj/runs_tangram/"}



def machine(agent, noise):
    if noise == "none" and not ACT:  # 7-action clean runs: E2 ran on Windows
        return "win" if agent in ("A", "B", "C", "E2") else "mac"
    return "win" if agent in ("A", "B", "C") else "mac"


ACT = ""  # "_act4" for the 4-action runs (set by --act)


def run_name(agent, noise, seed):
    if agent == "A" and noise == "none" and not ACT:
        return f"tangram_anone_seed{seed}"
    if noise == "none":
        return f"{agent}_anone{ACT}_seed{seed}"
    al, _, fr = noise.partition("x")
    return f"{agent}_a{float(al)}{f'_f{float(fr)}' if fr else ''}{ACT}_seed{seed}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--win", required=True)
    ap.add_argument("--mac", default=None)
    ap.add_argument("--out", default="results")
    ap.add_argument("--n-actions", type=int, default=7, choices=[4, 7])
    ap.add_argument("--total-steps", type=int, default=300_000)
    a = ap.parse_args(argv)
    global ACT
    ACT = "" if a.n_actions == 7 else f"_act{a.n_actions}"
    frames = []
    for m, p in (("win", a.win), ("mac", a.mac)):
        if p and os.path.exists(p):
            d = pd.read_csv(p)
            d["machine_seen"] = m
            frames.append(d)
    got = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["run"])
    got = got.drop_duplicates("run", keep="last").set_index("run")

    runs = []
    for ag in AGENTS:
        for nz in NOISES:
            for s in SEEDS:
                name = run_name(ag, nz, s)
                mc = machine(ag, nz)
                r = dict(agent=ag, noise=nz, seed=s, run=name, machine=mc, folder=ROOT[mc] + name)
                if name in got.index:
                    g = got.loc[name]
                    done = str(g.get("done")).lower() == "true"
                    r["status"] = "done" if done else "running"
                    r["last_step"] = int(g.last_step)
                    r["progress"] = round(int(g.last_step) / a.total_steps, 3)
                    for k in METRICS + ["final_success", "final_wrong", "final_length", "final_return", "wall_min"]:
                        r[k] = g.get(k)
                else:
                    r["status"] = "queued"
                    r["last_step"] = 0
                    r["progress"] = 0.0
                runs.append(r)
    R = pd.DataFrame(runs)
    os.makedirs(a.out, exist_ok=True)
    R.to_csv(os.path.join(a.out, "tangram_runs.csv"), index=False)

    rows = []
    for (ag, nz), g in R.groupby(["agent", "noise"], sort=False):
        st = g.status.tolist()
        status = "done" if all(x == "done" for x in st) else ("queued" if all(x == "queued" for x in st) else "running")
        row = dict(agent=ag, noise=nz, status=status, seeds_done=int(sum(x == "done" for x in st)),
                   progress=round(float(g.progress.mean()), 3), machine=g.machine.iloc[0],
                   folder=" ; ".join(g.folder))
        for k in METRICS:
            v = pd.to_numeric(g.get(k), errors="coerce") if k in g else pd.Series([np.nan] * len(g))
            row[k] = round(float(v.mean()), 4) if v.notna().any() else None
            for s, x in zip(g.seed, v):
                row[f"{k}_s{s}"] = None if pd.isna(x) else round(float(x), 4)
        rows.append(row)
    C = pd.DataFrame(rows)
    C.to_csv(os.path.join(a.out, "tangram_conditions.csv"), index=False)
    print(C[["agent", "noise", "status", "progress"] + METRICS].to_string(index=False))


if __name__ == "__main__":
    main()
