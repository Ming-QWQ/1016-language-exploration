"""Human colour-name distributions for the Zettersten & Lupyan colours, from the
XKCD colour survey (Munroe 2010; ~3.4M free-text names of random RGB swatches).

For each Z&L colour we take every XKCD answer whose swatch lies within
--radius CIELAB Delta-E (CIE76) of the Z&L RGB, and count the names given.
If fewer than --min-n answers fall inside, the radius grows in steps of 1
until it does (the radius used is reported).

    python keyfeas/xkcd_counts.py --dump third_party/xkcd/mainsurvey_sqldump.txt \
        --repo third_party/color-rule --out keyfeas_out/naming_counts.csv
"""
from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd


def srgb_to_lab(rgb):
    c = np.asarray(rgb, float) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    M = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


ROW = re.compile(r"INSERT INTO \"?answers\"? VALUES\((\d+),\s*(\d+),\s*([\d.]+),\s*(\d+),\s*(\d+),\s*(\d+),\s*'((?:[^']|'')*)'\);")


def clean(name: str) -> str:
    n = name.replace("''", "'").strip().lower()
    n = re.sub(r"[^a-z' -]", " ", n)
    n = re.sub(r"\s+", " ", n).strip()
    return n


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True, help="mainsurvey_sqldump.txt from xkcd colorsurvey.tar.gz")
    ap.add_argument("--repo", default="third_party/color-rule")
    ap.add_argument("--out", default="keyfeas_out/naming_counts.csv")
    ap.add_argument("--radius", type=float, default=5.0)
    ap.add_argument("--min-n", type=int, default=300)
    a = ap.parse_args(argv)

    rgb, names = [], []
    with open(a.dump, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = ROW.search(line)
            if m:
                rgb.append((int(m[4]), int(m[5]), int(m[6])))
                names.append(clean(m[7]))
    rgb = np.array(rgb)
    names = np.array(names, dtype=object)
    keep = names != ""
    rgb, names = rgb[keep], names[keep]
    lab = srgb_to_lab(rgb)
    print(f"[xkcd] {len(names)} answers parsed")

    cp = pd.read_csv(f"{a.repo}/data/color_properties.csv")
    rows, info = [], []
    for _, r in cp.iterrows():
        target = srgb_to_lab([int(x) for x in r.RGB.strip("[]").split(",")])
        d = np.linalg.norm(lab - target, axis=1)
        rad = a.radius
        while (d <= rad).sum() < a.min_n and rad < 30:
            rad += 1
        sel = names[d <= rad]
        vc = pd.Series(sel).value_counts()
        for name, n in vc.items():
            rows.append(dict(dim="colour", set=r.colorSet, stimulus=r.colorName, response=name, count=int(n)))
        p = vc.to_numpy(float) / vc.sum()
        info.append(dict(set=r.colorSet, stimulus=r.colorName, nameability=r.nameability, radius=rad, n=len(sel),
                         xkcd_modal=vc.index[0], xkcd_modal_share=round(float(p[0]), 3),
                         xkcd_simpson=round(float((p ** 2).sum()), 3),
                         zl_modal=r.modal_response, zl_modal_share=round(float(r.modal_response_agreement), 3),
                         zl_simpson=round(float(r.simpson_diversity), 3)))
    pd.DataFrame(rows).to_csv(a.out, index=False)
    inf = pd.DataFrame(info)
    inf.to_csv(a.out.replace(".csv", "_info.csv"), index=False)
    pd.set_option("display.width", 200)
    print(inf.to_string(index=False))
    x, y = inf.xkcd_simpson.rank(), inf.zl_simpson.rank()
    print(f"[xkcd] Spearman(XKCD Simpson, Z&L Simpson) = {np.corrcoef(x, y)[0, 1]:.3f}")


if __name__ == "__main__":
    main()
