"""Radulescu et al. (2022)-style CLIP nameability check, one factor at a time: labels (modal human labels vs basic list), render, model."""
from __future__ import annotations
import argparse, os, sys
import numpy as np
import pandas as pd
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from key_nameability import COLOR_LABELS, SHAPE_LABELS, SIZE, find_shapes, load_colors, mask_from_file, render

LOGIT = 100.0

def modal_label(s):
    return str(s).split(",")[0].replace(".", " ").strip()

def spearman(x, y):
    x, y = pd.Series(list(x)).rank(), pd.Series(list(y)).rank()
    return float(np.corrcoef(x, y)[0, 1])

class Clip:
    def __init__(self, name, device):
        import open_clip, torch
        self.torch = torch
        self.model, _, self.pre = open_clip.create_model_and_transforms(name, pretrained="openai")
        self.tok = open_clip.get_tokenizer(name)
        self.model = self.model.to(device).eval()
        self.device = device
    def images(self, ims):
        t = self.torch
        with t.no_grad():
            out = []
            for i in range(0, len(ims), 32):
                f = self.model.encode_image(t.stack([self.pre(im) for im in ims[i:i + 32]]).to(self.device)).float()
                out.append(f / f.norm(dim=-1, keepdim=True))
            return t.cat(out)
    def texts(self, labels):
        t = self.torch
        with t.no_grad():
            f = self.model.encode_text(self.tok(labels).to(self.device)).float()
            return f / f.norm(dim=-1, keepdim=True)
    def entropy(self, img_feats, labels):
        p = (LOGIT * img_feats @ self.texts(labels).T).softmax(-1).cpu().numpy()
        return -(p * np.log(p + 1e-12)).sum(-1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="third_party/color-rule")
    ap.add_argument("--out", default="keyfeas_out")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--models", default="ViT-B-32-quickgelu,RN50x16")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.device == "auto":
        import torch
        a.device = "cuda" if torch.cuda.is_available() else "cpu"
    colors = load_colors(a.repo)
    cp = pd.read_csv(os.path.join(a.repo, "data", "color_properties.csv"))
    cp["rgb"] = cp.RGB.apply(lambda s: tuple(int(x) for x in s.strip("[]").split(",")))
    sp = pd.read_csv(os.path.join(a.repo, "data", "shape_properties.csv"))
    files = find_shapes(a.repo)
    masks = {k: mask_from_file(v) for k, v in files.items()}
    print(f"[radulescu] {len(cp)} colour rows, {len(masks)} shapes found")
    sp = sp[sp["shape"].isin(masks)].reset_index(drop=True)
    color_sets = {cs: cp[cp.colorSet == cs].reset_index(drop=True) for cs in sorted(cp.colorSet.unique())}
    shape_sets = {e: sp[sp[e] == "yes"].reset_index(drop=True) for e in ("exp3A", "exp3B")}
    shape_sets["all16"] = sp
    patch = lambda rgb: Image.new("RGB", (SIZE, SIZE), tuple(rgb))
    sil = lambda s: render(masks[s], (0, 0, 0))
    rows = []
    for mname in a.models.split(","):
        clip = Clip(mname, a.device)
        for cs, d in color_sets.items():
            modal = list(dict.fromkeys(modal_label(x) for x in d.modal_response))
            f_patch = clip.images([patch(r) for r in d.rgb])
            f_shapes = [clip.images([render(masks[s], r) for s in masks]) for r in d.rgb]
            for ln, labels in (("modal", modal), ("basic", COLOR_LABELS)):
                Hp = clip.entropy(f_patch, labels)
                Ho = np.array([clip.entropy(f, labels).mean() for f in f_shapes])
                for rn, H in (("patch", Hp), ("on_shapes", Ho)):
                    rows.append(dict(dim="colour", set=cs, model=mname, labels=ln, render=rn, n_labels=len(labels),
                                     H_high=H[(d.nameability == "high").values].mean(), H_low=H[(d.nameability == "low").values].mean(),
                                     spearman=spearman(H, d.simpson_diversity)))
        for e, d in shape_sets.items():
            modal = list(dict.fromkeys(modal_label(x) for x in d.modal_response))
            f_sil = clip.images([sil(s) for s in d["shape"]])
            f_col = [clip.images([render(masks[s], r) for r in colors.rgb]) for s in d["shape"]]
            for ln, labels in (("modal", modal), ("basic", SHAPE_LABELS)):
                Hs = clip.entropy(f_sil, labels)
                Hc = np.array([clip.entropy(f, labels).mean() for f in f_col])
                for rn, H in (("silhouette", Hs), ("coloured", Hc)):
                    rows.append(dict(dim="shape", set=e, model=mname, labels=ln, render=rn, n_labels=len(labels),
                                     H_high=H[(d.nameability == "high").values].mean(), H_low=H[(d.nameability == "low").values].mean(),
                                     spearman=spearman(H, d.simpson_diversity)))
        print(f"[radulescu] {mname} done")
    df = pd.DataFrame(rows)
    df["agrees"] = (df.H_low > df.H_high) & (df.spearman < 0)
    df.to_csv(os.path.join(a.out, "radulescu_check.csv"), index=False)
    pd.set_option("display.width", 200)
    print(df.round(3).to_string(index=False))

if __name__ == "__main__":
    main()
