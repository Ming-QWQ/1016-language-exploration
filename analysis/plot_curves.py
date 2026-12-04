"""Plot eval success curves and write a per-run summary for every runs_* folder under results/windows_runs.

Usage: python analysis/plot_curves.py
"""
import csv, glob, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(__file__), "..", "results", "windows_runs")
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "figures")
os.makedirs(OUT, exist_ok=True)

def read(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return [float(r["global_step"]) for r in rows], [float(r["success"]) for r in rows]

rows_out = []
for exp in sorted(glob.glob(os.path.join(ROOT, "runs_*"))):
    runs = sorted(glob.glob(os.path.join(exp, "*", "eval.csv")))
    if not runs:
        continue
    name = os.path.basename(exp)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for p in runs:
        run = os.path.basename(os.path.dirname(p))
        x, y = read(p)
        if not x:
            continue
        try:
            total = json.load(open(os.path.join(os.path.dirname(p), "config.json"))).get("total_steps")
        except Exception:
            total = None
        done = os.path.exists(os.path.join(os.path.dirname(p), "summary.json")) or (total is not None and x[-1] >= total)
        ax.plot([v / 1000 for v in x], y, lw=1.2, ls="-" if done else "--", label=run)
        steps = x[1:] if len(x) > 1 else x
        auc = sum(y[1:]) / max(1, len(y) - 1)
        rows_out.append(dict(experiment=name, run=run, last_step=int(x[-1]), finished=done,
                             final_success=round(y[-1], 3),
                             last5_success=round(sum(y[-5:]) / len(y[-5:]), 3),
                             mean_success_auc=round(auc, 3)))
    ax.set_xlabel("environment steps (k)")
    ax.set_ylabel("eval success rate")
    ax.set_ylim(0, 1)
    ax.set_title(name + " (dashed = unfinished)")
    if len(runs) <= 12:
        ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=120)
    plt.close(fig)

with open(os.path.join(OUT, "..", "windows_runs_summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
    w.writeheader(); w.writerows(rows_out)
print(len(rows_out), "runs summarised")
