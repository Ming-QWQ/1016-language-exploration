"""Feasibility check for the multi-key design (see docstring in project copy)."""
from __future__ import annotations
import argparse, glob, itertools, os
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

COLOR_LABELS = ["black", "white", "red", "green", "yellow", "blue", "brown", "purple", "pink", "orange", "grey"]
SHAPE_LABELS = ["circle", "square", "triangle", "star", "heart", "cross", "oval", "diamond", "crescent", "arrow", "blob",
                "bear", "swan", "frog", "duck", "lizard", "tree", "bird", "dolphin", "person", "face", "bat", "letter e"]
LOGIT_SCALE = 100.0
SIZE = 224

def load_colors(repo):
    c = pd.read_csv(os.path.join(repo, "data", "color_properties.csv"))
    c["rgb"] = c.RGB.apply(lambda s: tuple(int(x) for x in s.strip("[]").split(",")))
    c = c.drop_duplicates("rgb").reset_index(drop=True)
    c["color_id"] = c.colorSet.str.replace("colorset", "s") + "_" + c.colorName
    return c[["color_id", "colorName", "nameability", "rgb", "simpson_diversity", "modal_response", "modal_response_agreement"]]

def find_shapes(repo):
    props = pd.read_csv(os.path.join(repo, "data", "shape_properties.csv"))
    files = [f for f in glob.glob(os.path.join(repo, "**", "*"), recursive=True)
             if f.lower().endswith((".png", ".jpg", ".jpeg", ".gif", ".bmp"))]
    out = {}
    for name in props["shape"]:
        hits = [f for f in files if os.path.splitext(os.path.basename(f))[0].lower() in (name.lower(), name.lower().replace(".", "-"))]
        hits = hits or [f for f in files if name.lower() in os.path.basename(f).lower()]
        if hits:
            out[name] = hits[0]
    return out

def mask_from_file(path):
    im = Image.open(path).convert("RGBA")
    a = np.asarray(im).astype(float)
    alpha = a[..., 3] / 255
    dark = 1 - a[..., :3].mean(-1) / 255
    m = (alpha > 0.5) & (dark > 0.5) if alpha.min() < 0.99 else dark > 0.5
    ys, xs = np.nonzero(m)
    m = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    side = max(m.shape)
    sq = np.zeros((side, side), bool)
    oy, ox = (side - m.shape[0]) // 2, (side - m.shape[1]) // 2
    sq[oy:oy + m.shape[0], ox:ox + m.shape[1]] = m
    img = Image.fromarray(sq.astype(np.uint8) * 255).resize((int(SIZE * 0.7),) * 2, Image.NEAREST)
    full = np.zeros((SIZE, SIZE), bool)
    o = (SIZE - img.size[0]) // 2
    full[o:o + img.size[1], o:o + img.size[0]] = np.asarray(img) > 127
    return full

def rf_masks(n=10, seed=0):
    rng = np.random.default_rng(seed)
    freqs = [3, 5, 7]
    phases = rng.uniform(0, 2 * np.pi, len(freqs))
    out = {}
    for amp in np.linspace(0, 0.35, n):
        th = np.linspace(0, 2 * np.pi, 360, endpoint=False)
        r = 1 + amp * sum(np.sin(f * th + p) / (i + 1) for i, (f, p) in enumerate(zip(freqs, phases)))
        r = r / r.max() * SIZE * 0.35
        pts = [(SIZE / 2 + ri * np.cos(t), SIZE / 2 + ri * np.sin(t)) for ri, t in zip(r, th)]
        im = Image.new("L", (SIZE, SIZE), 0)
        ImageDraw.Draw(im).polygon(pts, fill=255)
        out[f"rf_amp{amp:.2f}"] = np.asarray(im) > 127
    return out

def render(mask, rgb):
    a = np.full((SIZE, SIZE, 3), 255, np.uint8)
    a[mask] = rgb
    return Image.fromarray(a)

def rgb_to_lab(rgb):
    c = np.asarray(rgb, float) / 255
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = M @ c / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])

def mean_pairwise(items, d):
    return float(np.mean([d(x, y) for x, y in itertools.combinations(items, 2)]))

def clip_probs(images, labels_by_kind, device):
    import open_clip, torch
    model, _, pre = open_clip.create_model_and_transforms("ViT-B-32-quickgelu", pretrained="openai")
    tok = open_clip.get_tokenizer("ViT-B-32-quickgelu")
    model = model.to(device).eval()
    with torch.no_grad():
        feats = []
        for i in range(0, len(images), 64):
            x = torch.stack([pre(im) for im in images[i:i + 64]]).to(device)
            f = model.encode_image(x).float()
            feats.append(f / f.norm(dim=-1, keepdim=True))
        img = torch.cat(feats)
        out = {}
        for kind, labels in labels_by_kind.items():
            prompts = [f"a {l} shape" if kind == "color" else f"a {l}" for l in labels]
            t = model.encode_text(tok(prompts).to(device)).float()
            t = t / t.norm(dim=-1, keepdim=True)
            out[kind] = (LOGIT_SCALE * img @ t.T).softmax(-1).cpu().numpy()
    return out

def entropy(p):
    return -(p * np.log(p + 1e-12)).sum(-1)

def pick(df, order, k=6):
    chosen, cols, shps = [], set(), set()
    for i in order:
        r = df.loc[i]
        if r["color_id"] in cols or r["shape"] in shps:
            continue
        chosen.append(i); cols.add(r["color_id"]); shps.add(r["shape"])
        if len(chosen) == k:
            break
    return chosen

def sheet(df, idx, images, path, title):
    im = Image.new("RGB", (6 * 180, 250), "white")
    d = ImageDraw.Draw(im)
    d.text((10, 5), title, fill="black")
    for j, i in enumerate(idx):
        im.paste(images[i].resize((160, 160)), (j * 180 + 10, 25))
        r = df.loc[i]
        d.text((j * 180 + 10, 190), str(r["color_id"]), fill="black")
        d.text((j * 180 + 10, 205), str(r["shape"]), fill="black")
        d.text((j * 180 + 10, 220), f"H={r['H_total']:.2f}", fill="black")
    im.save(path)

def spearman(x, y):
    x, y = pd.Series(list(x)).rank(), pd.Series(list(y)).rank()
    return float(np.corrcoef(x, y)[0, 1])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="third_party/color-rule")
    ap.add_argument("--out", default="keyfeas_out")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.device == "auto":
        import torch
        a.device = "cuda" if torch.cuda.is_available() else "cpu"
    colors = load_colors(a.repo)
    shape_files = find_shapes(a.repo)
    if len(shape_files) >= 8:
        masks = {k: mask_from_file(v) for k, v in shape_files.items()}
        shape_src = "zettersten_lupyan"
        sp = pd.read_csv(os.path.join(a.repo, "data", "shape_properties.csv")).set_index("shape")
    else:
        masks = rf_masks(); shape_src = "radial_frequency"; sp = None
    print(f"[keyfeas] {len(colors)} colours x {len(masks)} shapes ({shape_src})")
    rows, images = [], []
    for _, c in colors.iterrows():
        for s, m in masks.items():
            images.append(render(m, c["rgb"]))
            rows.append(dict(color_id=c["color_id"], color_nameability=c["nameability"], color_simpson=c["simpson_diversity"],
                             rgb=c["rgb"], shape=s,
                             shape_nameability=(sp.loc[s, "nameability"] if sp is not None else ""),
                             shape_simpson=(sp.loc[s, "simpson_diversity"] if sp is not None else np.nan)))
    df = pd.DataFrame(rows)
    P = clip_probs(images, {"color": COLOR_LABELS, "shape": SHAPE_LABELS}, a.device)
    df["H_color"] = entropy(P["color"]); df["H_shape"] = entropy(P["shape"]); df["H_total"] = df.H_color + df.H_shape
    df["top_color"] = [COLOR_LABELS[i] for i in P["color"].argmax(1)]
    df["top_shape"] = [SHAPE_LABELS[i] for i in P["shape"].argmax(1)]
    df.drop(columns=["rgb"]).to_csv(os.path.join(a.out, "candidates.csv"), index=False)
    order = df.H_total.sort_values().index
    low, high = pick(df, order), pick(df, order[::-1])
    for name, idx in (("easy_low_entropy", low), ("hard_high_entropy", high)):
        df.loc[idx].drop(columns=["rgb"]).to_csv(os.path.join(a.out, f"{name}.csv"), index=False)
        sheet(df, idx, images, os.path.join(a.out, f"{name}.png"), name)
        for i in idx:
            images[i].save(os.path.join(a.out, f"{name}_{df.loc[i, 'color_id']}_{df.loc[i, 'shape']}.png"))
    lab = {i: rgb_to_lab(df.loc[i, "rgb"]) for i in df.index}
    dcol = lambda i, j: float(np.linalg.norm(lab[i] - lab[j]))
    dshp = lambda i, j: float(1 - (masks[df.loc[i, "shape"]] & masks[df.loc[j, "shape"]]).sum() / (masks[df.loc[i, "shape"]] | masks[df.loc[j, "shape"]]).sum())
    pc = df.groupby("color_id").agg(H=("H_color", "mean"), simpson=("color_simpson", "first"), nm=("color_nameability", "first"))
    L = [f"shapes: {shape_src}; candidates: {len(df)}; CLIP ViT-B/32 (OpenAI weights), image zero-shot",
         f"easy (low H) mean H_total {df.loc[low, 'H_total'].mean():.3f} (colour {df.loc[low, 'H_color'].mean():.3f}, shape {df.loc[low, 'H_shape'].mean():.3f})",
         f"hard (high H) mean H_total {df.loc[high, 'H_total'].mean():.3f} (colour {df.loc[high, 'H_color'].mean():.3f}, shape {df.loc[high, 'H_shape'].mean():.3f})",
         f"all candidates H_total: min {df.H_total.min():.3f} median {df.H_total.median():.3f} max {df.H_total.max():.3f}",
         f"max possible: colour {np.log(len(COLOR_LABELS)):.3f}, shape {np.log(len(SHAPE_LABELS)):.3f}",
         f"mean pairwise colour distance (CIELAB dE76): easy {mean_pairwise(low, dcol):.1f} hard {mean_pairwise(high, dcol):.1f}",
         f"mean pairwise shape distance (1 - IoU): easy {mean_pairwise(low, dshp):.3f} hard {mean_pairwise(high, dshp):.3f}",
         "Validation against human naming (Zettersten & Lupyan 2020):",
         f"  colours: CLIP colour H high-nameability {pc[pc.nm == 'high'].H.mean():.3f} vs low {pc[pc.nm == 'low'].H.mean():.3f}; Spearman(CLIP H, human Simpson) = {spearman(pc.H, pc.simpson):.3f} (negative = agrees with humans)"]
    if sp is not None:
        ps = df.groupby("shape").agg(H=("H_shape", "mean"), simpson=("shape_simpson", "first"), nm=("shape_nameability", "first"))
        L.append(f"  shapes: high {ps[ps.nm == 'high'].H.mean():.3f} vs low {ps[ps.nm == 'low'].H.mean():.3f}; Spearman = {spearman(ps.H, ps.simpson):.3f}")
    L.append("easy keys: " + "; ".join(f"{df.loc[i, 'color_id']}+{df.loc[i, 'shape']} (H {df.loc[i, 'H_total']:.2f}, {df.loc[i, 'top_color']}/{df.loc[i, 'top_shape']})" for i in low))
    L.append("hard keys: " + "; ".join(f"{df.loc[i, 'color_id']}+{df.loc[i, 'shape']} (H {df.loc[i, 'H_total']:.2f}, {df.loc[i, 'top_color']}/{df.loc[i, 'top_shape']})" for i in high))
    txt = "\n".join(L)
    open(os.path.join(a.out, "summary.txt"), "w", encoding="utf-8").write(txt + "\n")
    print(txt)

if __name__ == "__main__":
    main()
