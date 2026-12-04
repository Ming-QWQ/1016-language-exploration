"""Summarise tangram runs: final performance and learning speed, from the logs alone.

Works for every run dir under --runs (clean runs started before summary.json existed too).
Per run:
  final_success / final_wrong / final_length / final_return   last eval row
  last5_success / last5_length / last5_return                 mean of the last 5 evals
  steps_to_50 / steps_to_70     first eval step where the 3-eval moving average of success >= 0.5 / 0.7
                                (empty if never reached)
  auc                           mean eval success over all evals (area under the curve / total steps)
  train_success_last1000 / train_length_last1000 / train_return_last1000
  wall_min                      minutes from config.json to the `done` file (or to the last log write)
Returns: MiniGrid gives 1 - 0.9 * length / max_steps on success, 0 otherwise; when a log has no
ext_return column it is rebuilt from success and length.
Then a table of mean +- sd over seeds per (agent, noise). The no-noise control is alpha = none
(clean instructions). alpha = 0 is NOT clean: it is the easy-human noise level.

    python -m langexp.tangram_summarize --runs runs_tangram --out runs_tangram/summary_all.csv
"""
from __future__ import annotations

import argparse
import json
import os
import re

import numpy as np
import pandas as pd


def first_step(ev, thr, k=3):
    ma = ev.success.rolling(k, min_periods=k).mean()
    hit = ev.global_step[ma >= thr]
    return int(hit.iloc[0]) if len(hit) else np.nan


def one(rdir, max_steps=100):
    ev = pd.read_csv(os.path.join(rdir, "eval.csv"))
    cfg = json.load(open(os.path.join(rdir, "config.json")))
    if "ext_return" not in ev:
        ev["ext_return"] = ev.success * (1 - 0.9 * ev.length / max_steps)  # approx: length averages all episodes
    tr = pd.read_csv(os.path.join(rdir, "train_episodes.csv"))
    if "ext_return" not in tr:
        tr["ext_return"] = tr.success * (1 - 0.9 * tr.length / cfg.get("max_steps", max_steps))
    t1000 = tr.tail(1000)
    t0 = os.path.getmtime(os.path.join(rdir, "config.json"))
    done = os.path.join(rdir, "done")
    t1 = os.path.getmtime(done) if os.path.exists(done) else os.path.getmtime(os.path.join(rdir, "eval.csv"))
    last, l5 = ev.iloc[-1], ev.tail(5)
    name = os.path.basename(rdir.rstrip("/\\"))
    agent = cfg.get("agent") or "A"
    alpha = cfg.get("alpha")
    return dict(run=name, agent=agent, noise=("none" if alpha is None else f"{float(alpha):g}"
                + ("" if float(cfg.get("noise_frac", 1.0)) == 1.0 else f"x{float(cfg['noise_frac']):g}")
                + ("_iso" if cfg.get("iso") else "")) + ("" if int(cfg.get("n_actions", 7)) == 7 else f"_act{cfg['n_actions']}")
                + (f"_kcS{cfg['room_size']}R{cfg['rows']}" if cfg.get("layout") == "corridor" else ""),
                seed=cfg.get("seed"), done=os.path.exists(done), last_step=int(last.global_step),
                final_success=last.success, final_wrong=last.wrong, final_length=last.length, final_return=last.ext_return,
                last5_success=l5.success.mean(), last5_length=l5.length.mean(), last5_return=l5.ext_return.mean(),
                steps_to_50=first_step(ev, 0.5), steps_to_70=first_step(ev, 0.7), auc=ev.success.mean(),
                train_success_last1000=t1000.success.mean(), train_length_last1000=t1000.length.mean(),
                train_return_last1000=t1000.ext_return.mean(), wall_min=round((t1 - t0) / 60, 1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs_tangram")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    rows = []
    for d in sorted(os.listdir(a.runs)):
        p = os.path.join(a.runs, d)
        if os.path.isfile(os.path.join(p, "eval.csv")) and os.path.isfile(os.path.join(p, "config.json")):
            try:
                rows.append(one(p))
            except Exception as e:  # half-written logs of a run that just started
                print(f"skip {d}: {e}")
    df = pd.DataFrame(rows)
    out = a.out or os.path.join(a.runs, "summary_all.csv")
    df.to_csv(out, index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(df.drop(columns=["run"]).round(3).to_string(index=False))
    cols = ["final_success", "last5_success", "last5_length", "last5_return", "steps_to_50", "steps_to_70", "auc", "wall_min"]
    g = df.groupby(["agent", "noise"])[cols]
    m, sd = g.mean(), g.std()
    tab = pd.DataFrame({c: [f"{x:.3g} ± {y:.2g}" if pd.notna(y) else f"{x:.3g}" for x, y in zip(m[c], sd[c])]
                        for c in cols}, index=m.index)
    tab["n"] = g.size()
    print("\nmean ± sd over seeds (steps_to_* averages only seeds that reached it)")
    print(tab.to_string())
    tab.to_csv(out.replace(".csv", "_by_condition.csv"))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
