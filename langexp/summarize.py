"""Collect per-run metrics into one CSV (merge both machines' runs/ folders first).

    python -m langexp.summarize --runs runs

Writes runs/summary_runs.csv (one row per finished run) and prints a per-config
table (mean and IQM over seeds) of the primary metric, success-rate AUC.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd


def run_metrics(rdir: str) -> dict:
    cfg = json.load(open(os.path.join(rdir, "config.json")))
    ev = pd.read_csv(os.path.join(rdir, "eval.csv"))
    cov = pd.read_csv(os.path.join(rdir, "coverage.csv"))
    ep = pd.read_csv(os.path.join(rdir, "train_episodes.csv"))
    x, y = ev.global_step.values, ev.success_rate.values
    auc = float(np.trapezoid(y, x) / (x[-1] - x[0])) if len(x) > 1 else float("nan")
    last = ev[ev.global_step >= 0.9 * x[-1]]
    hit = np.where((y[:-1] >= 0.8) & (y[1:] >= 0.8))[0]
    return dict(run=cfg["run"], agent=cfg["agent"], vocab=cfg["vocab"], seed=cfg["seed"],
                machine=cfg["machine"], total_steps=cfg["total_steps"],
                auc=auc, final_success=float(last.success_rate.mean()),
                steps_to_80=float(x[hit[0] + 1]) if len(hit) else np.nan,
                reached_80=int(len(hit) > 0),
                final_return=float(last.mean_return.mean()),
                distinct_states=int(cov.distinct_states.iloc[-1]),
                distinct_events=int(cov.distinct_events.iloc[-1]),
                visit_entropy=float(cov.visit_entropy.iloc[-1]),
                int_return_raw_mean=float(ep.int_return_raw.mean()),
                int_return_scaled_mean=float(ep.int_return_scaled.mean()),
                wall_minutes=cfg.get("wall_seconds", np.nan) / 60)


def iqm(v):
    v = np.sort(np.asarray(v))
    n = len(v)
    return float(v[int(np.floor(n * 0.25)):int(np.ceil(n * 0.75))].mean()) if n else np.nan


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    a = ap.parse_args(argv)
    rows = [run_metrics(os.path.dirname(d)) for d in sorted(glob.glob(os.path.join(a.runs, "*", "done")))]
    if not rows:
        print("no finished runs")
        return
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.runs, "summary_runs.csv"), index=False)
    g = df.groupby(["agent", "vocab"])
    tab = pd.DataFrame({"n_seeds": g.size(), "auc_mean": g.auc.mean(), "auc_iqm": g.auc.agg(iqm),
                        "final_success": g.final_success.mean(), "states": g.distinct_states.mean(),
                        "events": g.distinct_events.mean(), "int_ret_scaled": g.int_return_scaled_mean.mean(),
                        "minutes": g.wall_minutes.mean()})
    pd.set_option("display.width", 200)
    print(tab.round(3).to_string())
    print(f"\nwrote {os.path.join(a.runs, 'summary_runs.csv')}")


if __name__ == "__main__":
    main()
