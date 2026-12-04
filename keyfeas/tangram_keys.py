"""Tangram keys: steps 1-2 of the tangram-key plan.

Data: KiloGram (Ji et al., EMNLP 2022, github.com/lil-lab/kilogram), dense.json:
74 tangrams with >= 50 free-text "whole" descriptions each, and SND (shape
naming divergence; low = people agree on what it is).

Step 1  pick 6 EASY tangrams (lowest SND, distinct modal descriptions) and
        measure CLIP zero-shot image<->text matching among them; the same for
        the 6 HARDEST tangrams as a reference.
Decoding is reported two ways: among the 6 tangram IMAGES (CLIP zero-shot,
columns acc/H_decode/NMI) and among the 6 clean description TEXT vectors
(columns *_txt: how much target information survives in the instruction
itself, which is what an agent that learns its own mapping can use).

Step 2  fit the description-noise model on CLIP text vectors:
          Sigma_easy = mean over easy tangrams of the covariance of their human
                       descriptions,  Sigma_hard = same over the --n-hard
                       highest-SND tangrams; each low-rank (k) + shrinkage (lam)
          Sigma(a)   = (1 - a) Sigma_easy + a Sigma_hard,  a in 0..1
          instruction = normalize(clean + eps), clean = CLIP text vector of the
                        modal description of the target, eps ~ N(0, Sigma(a))
        plus an isotropic control with the same total variance, and check the
        decoding entropy against the human reference: real descriptions of the
        easy / hard tangrams decoded among their own 6 images.

    python keyfeas/tangram_keys.py --kilogram third_party/kilogram --out keyfeas_out/tangram
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

PERSON = {"person", "man", "woman", "human", "boy", "girl", "people", "lady", "guy"}
SIZE = 224


def norm_desc(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^a-z' -]", " ", s)
    s = re.sub(r"^(a|an|the)\s+", "", s.strip())
    return re.sub(r"\s+", " ", s).strip()


def head_class(s: str) -> str:
    w = s.split()
    return "person" if any(x in PERSON for x in w) else (w[-1] if w else s)


def render_svg(path: str, size: int = SIZE, margin: float = 0.1) -> Image.Image:
    """Black tangram silhouette on white, from the KiloGram SVG polygons."""
    txt = open(path, encoding="utf-8").read()
    polys = [np.array([float(v) for v in re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", pts)]).reshape(-1, 2)
             for pts in re.findall(r'points="([^"]+)"', txt)]
    allp = np.concatenate(polys)
    lo, hi = allp.min(0), allp.max(0)
    scale = size * (1 - 2 * margin) / max(hi - lo)
    off = (size - (hi - lo) * scale) / 2
    im = Image.new("RGB", (size, size), "white")
    dr = ImageDraw.Draw(im)
    for p in polys:
        q = (p - lo) * scale + off
        dr.polygon([(float(x), float(y)) for x, y in q], fill="black")
    return im


class Clip:
    def __init__(self, name, device, fake=False):
        self.fake = fake
        if fake:
            self.rng = np.random.default_rng(0)
            self.cache = {}
            return
        import open_clip
        import torch
        self.t = torch
        self.m, _, self.pre = open_clip.create_model_and_transforms(name, pretrained="openai")
        self.m = self.m.to(device).eval()
        self.tok = open_clip.get_tokenizer(name)
        self.device = device

    def _fake(self, keys):
        out = []
        for k in keys:
            if k not in self.cache:
                v = self.rng.normal(size=512)
                self.cache[k] = v / np.linalg.norm(v)
            out.append(self.cache[k])
        return np.array(out)

    def text(self, texts):
        if self.fake:
            return self._fake(["T:" + x for x in texts])
        out = []
        with self.t.no_grad():
            for i in range(0, len(texts), 256):
                f = self.m.encode_text(self.tok(texts[i:i + 256]).to(self.device)).float()
                out.append((f / f.norm(dim=-1, keepdim=True)).cpu().numpy())
        return np.concatenate(out).astype(np.float64)

    def image(self, ims, keys):
        if self.fake:
            return self._fake(["I:" + k for k in keys])
        with self.t.no_grad():
            f = self.m.encode_image(self.t.stack([self.pre(im) for im in ims]).to(self.device)).float()
        return (f / f.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float64)


def softmax_stats(z, cands, true_idx, logit):
    lg = logit * z @ cands.T
    lg -= lg.max(1, keepdims=True)
    p = np.exp(lg)
    p /= p.sum(1, keepdims=True)
    H = -(p * np.log(p + 1e-12)).sum(1)
    pred = p.argmax(1)
    return pred, H, p


def nmi(true, pred, n):
    m = np.zeros((n, n))
    for t, q in zip(true, pred):
        m[t, q] += 1
    p = m / m.sum()
    pt, pp = p.sum(1), p.sum(0)
    nz = p > 0
    mi = (p[nz] * np.log(p[nz] / np.outer(pt, pp)[nz])).sum()
    h = lambda q: -(q[q > 0] * np.log(q[q > 0])).sum()
    return float(mi / max(np.sqrt(h(pt) * h(pp)), 1e-12))


def lowrank_shrink(S, k, lam):
    d = len(S)
    ev, U = np.linalg.eigh(S)
    o = np.argsort(ev)[::-1][:k]
    tr = float(np.trace(S))
    return dict(U=U[:, o], L=(1 - lam) * np.clip(ev[o], 0, None), floor=lam * tr / d, tr=tr)


def sample(rng, mu, parts, n, iso=False):
    """parts: list of (weight, lowrank dict); Sigma = sum w * (U L U^T + floor I)."""
    d = len(mu)
    eps = np.zeros((n, d))
    if iso:
        tr = sum(w * p["tr"] for w, p in parts)
        eps = rng.normal(size=(n, d)) * np.sqrt(tr / d)
    else:
        for w, p in parts:
            if w <= 0:
                continue
            eps += np.sqrt(w) * ((rng.normal(size=(n, len(p["L"]))) * np.sqrt(p["L"])) @ p["U"].T
                                 + rng.normal(size=(n, d)) * np.sqrt(p["floor"]))
    z = mu[None] + eps
    return z / np.linalg.norm(z, axis=1, keepdims=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--kilogram", default="third_party/kilogram")
    ap.add_argument("--out", default="keyfeas_out/tangram")
    ap.add_argument("--model", default="ViT-B-32-quickgelu")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--n-keys", type=int, default=6)
    ap.add_argument("--n-hard", type=int, default=20, help="highest-SND tangrams used for Sigma_hard")
    ap.add_argument("--templates", default="{}|a tangram that looks like {}|a black silhouette of {}")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--logit", type=float, default=100.0)
    ap.add_argument("--samples", type=int, default=1000)
    ap.add_argument("--noise-scale", type=float, default=1.0,
                    help="multiply both covariances (calibration knob; 1 = as fitted)")
    ap.add_argument("--fake-clip", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    if a.device == "auto" and not a.fake_clip:
        import torch
        a.device = "cuda" if torch.cuda.is_available() else "cpu"
    clip = Clip(a.model, a.device, a.fake_clip)
    rng = np.random.default_rng(0)

    dense = json.load(open(os.path.join(a.kilogram, "dataset", "dense.json"), encoding="utf-8"))
    rows = []
    for tid, v in dense.items():
        descs = [norm_desc(x["whole"]["wholeAnnotation"]) for x in v["annotations"]]
        descs = [x for x in descs if x]
        c = Counter(descs)
        rows.append(dict(tangram=tid, snd=v["snd"], n=len(descs), modal=c.most_common(1)[0][0],
                         modal_share=c.most_common(1)[0][1] / len(descs), descs=descs))
    df = pd.DataFrame(rows).sort_values("snd").reset_index(drop=True)

    easy, used = [], set()
    for _, r in df.iterrows():
        hc = head_class(r.modal)
        if hc in used:
            continue
        easy.append(r)
        used.add(hc)
        if len(easy) == a.n_keys:
            break
    easy = pd.DataFrame(easy).reset_index(drop=True)
    hard_all = df.tail(a.n_hard).reset_index(drop=True)
    hard6 = df.tail(a.n_keys).reset_index(drop=True)

    svg = lambda t: os.path.join(a.kilogram, "dataset", "tangrams-svg", f"{t}.svg")
    os.makedirs(os.path.join(a.out, "images"), exist_ok=True)

    def img_feats(group):
        ims = [render_svg(svg(t)) for t in group.tangram]
        for t, im in zip(group.tangram, ims):
            im.save(os.path.join(a.out, "images", f"{t}.png"))
        return clip.image(ims, list(group.tangram))

    I_easy, I_hard6 = img_feats(easy), img_feats(hard6)

    # ---------------- step 1: zero-shot matching
    zs = []
    for tpl in a.templates.split("|"):
        for gname, g, I in (("easy", easy, I_easy), ("hard", hard6, I_hard6)):
            T = clip.text([tpl.format(m) for m in g.modal])
            n = len(g)
            pred, H, _ = softmax_stats(I, T, None, a.logit)          # image -> which modal text
            pred_t, H_t, _ = softmax_stats(T, I, None, a.logit)      # modal text -> which image
            # every human description -> which of the 6 images (the listener's task)
            hd, ht = [], []
            for i, r in g.reset_index(drop=True).iterrows():
                v = clip.text([tpl.format(x) for x in r.descs])
                hd.append(v)
                ht += [i] * len(v)
            hp, hH, _ = softmax_stats(np.concatenate(hd), I, None, a.logit)
            zs.append(dict(template=tpl, group=gname, n=n,
                           img2txt_acc=float((pred == np.arange(n)).mean()), img2txt_H=float(H.mean()),
                           txt2img_acc=float((pred_t == np.arange(n)).mean()), txt2img_H=float(H_t.mean()),
                           human_desc_acc=float((hp == np.array(ht)).mean()), human_desc_H=float(hH.mean()),
                           human_desc_NMI=nmi(ht, hp, n), H_max=float(np.log(n))))
    zs = pd.DataFrame(zs)
    zs.to_csv(os.path.join(a.out, "zero_shot.csv"), index=False)

    # ---------------- step 2: noise model (template "{}" for vectors)
    def group_cov(g):
        Ss = []
        for _, r in g.iterrows():
            V = clip.text(list(r.descs))
            D = V - V.mean(0, keepdims=True)
            Ss.append(D.T @ D / len(V))
        return np.mean(Ss, 0)

    S_easy, S_hard = a.noise_scale * group_cov(easy), a.noise_scale * group_cov(hard_all)
    P_easy, P_hard = lowrank_shrink(S_easy, a.k, a.lam), lowrank_shrink(S_hard, a.k, a.lam)
    clean = clip.text(list(easy.modal))

    # human reference: real descriptions decoded among the group's own 6 images
    def human_ref(g, I):
        V, t = [], []
        for i, r in g.reset_index(drop=True).iterrows():
            v = clip.text(list(r.descs))
            V.append(v)
            t += [i] * len(v)
        V, t = np.concatenate(V), np.array(t)
        C = clip.text(list(g.modal))
        out = {}
        for space, cand in (("img", I), ("txt", C)):
            p, H, _ = softmax_stats(V, cand, None, a.logit)
            out[space] = (float((p == t).mean()), float(H.mean()), nmi(t, p, len(g)))
        return out

    ref = {"easy": human_ref(easy, I_easy), "hard": human_ref(hard6, I_hard6)}
    ev = []
    for name, r in ref.items():
        ev.append(dict(condition=f"human_{name}_descriptions", alpha=np.nan, noise="human data",
                       acc=r["img"][0], H_decode=r["img"][1], NMI=r["img"][2],
                       acc_txt=r["txt"][0], H_txt=r["txt"][1], NMI_txt=r["txt"][2], total_var=np.nan))
    pred, H, _ = softmax_stats(clean, I_easy, None, a.logit)
    ev.append(dict(condition="clean_instruction", alpha=np.nan, noise="none",
                   acc=float((pred == np.arange(len(easy))).mean()), H_decode=float(H.mean()), NMI=np.nan,
                   acc_txt=1.0, H_txt=np.nan, NMI_txt=1.0, total_var=0.0))
    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
        for iso in (False, True):
            parts = [(1 - alpha, P_easy), (alpha, P_hard)]
            true, preds, Hs, preds_t, Hs_t = [], [], [], [], []
            for i in range(len(easy)):
                z = sample(rng, clean[i], parts, a.samples, iso)
                p, H, _ = softmax_stats(z, I_easy, None, a.logit)
                pt, Ht, _ = softmax_stats(z, clean, None, a.logit)
                true += [i] * a.samples
                preds += list(p)
                preds_t += list(pt)
                Hs.append(H.mean())
                Hs_t.append(Ht.mean())
            ev.append(dict(condition=f"noise_{int(alpha * 100)}%", alpha=alpha,
                           noise="isotropic" if iso else "human-shaped",
                           acc=float(np.mean(np.array(true) == np.array(preds))), H_decode=float(np.mean(Hs)),
                           NMI=nmi(true, preds, len(easy)),
                           acc_txt=float(np.mean(np.array(true) == np.array(preds_t))), H_txt=float(np.mean(Hs_t)),
                           NMI_txt=nmi(true, preds_t, len(easy)),
                           total_var=(1 - alpha) * P_easy["tr"] + alpha * P_hard["tr"]))
    # ---- calibrated version (direction = easy-group human covariance, strength fitted to human decoding)
    def acc_txt_at(scale, iso=False, n=None):
        n = n or a.samples
        crng = np.random.default_rng(1)
        P = dict(U=P_easy["U"], L=P_easy["L"] * scale, floor=P_easy["floor"] * scale, tr=P_easy["tr"] * scale)
        hits = []
        for i in range(len(easy)):
            z = sample(crng, clean[i], [(1.0, P)], n, iso)
            pt, _, _ = softmax_stats(z, clean, None, a.logit)
            hits.append((pt == i).mean())
        return float(np.mean(hits))

    def solve(target):
        lo, hi = np.log(0.01), np.log(10_000.0)  # acc falls as scale grows
        for _ in range(30):
            mid = (lo + hi) / 2
            if acc_txt_at(np.exp(mid)) > target:
                lo = mid
            else:
                hi = mid
        return float(np.exp((lo + hi) / 2))

    s_easy, s_hard = solve(ref["easy"]["txt"][0]), solve(ref["hard"]["txt"][0])
    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
        sc = float(np.exp((1 - alpha) * np.log(s_easy) + alpha * np.log(s_hard)))
        P = dict(U=P_easy["U"], L=P_easy["L"] * sc, floor=P_easy["floor"] * sc, tr=P_easy["tr"] * sc)
        for iso in (False, True):
            true, preds, Hs, preds_t, Hs_t = [], [], [], [], []
            for i in range(len(easy)):
                z = sample(rng, clean[i], [(1.0, P)], a.samples, iso)
                p, H, _ = softmax_stats(z, I_easy, None, a.logit)
                pt, Ht, _ = softmax_stats(z, clean, None, a.logit)
                true += [i] * a.samples
                preds += list(p)
                preds_t += list(pt)
                Hs.append(H.mean())
                Hs_t.append(Ht.mean())
            ev.append(dict(condition=f"calibrated_{int(alpha * 100)}%", alpha=alpha,
                           noise="isotropic" if iso else "human-shaped",
                           acc=float(np.mean(np.array(true) == np.array(preds))), H_decode=float(np.mean(Hs)),
                           NMI=nmi(true, preds, len(easy)),
                           acc_txt=float(np.mean(np.array(true) == np.array(preds_t))), H_txt=float(np.mean(Hs_t)),
                           NMI_txt=nmi(true, preds_t, len(easy)), total_var=P["tr"]))
    print(f"[calibration] scale_easy {s_easy:.2f} (target acc_txt {ref['easy']['txt'][0]:.3f}), "
          f"scale_hard {s_hard:.2f} (target {ref['hard']['txt'][0]:.3f})")
    ev = pd.DataFrame(ev)
    ev.to_csv(os.path.join(a.out, "noise_eval.csv"), index=False)

    easy.drop(columns="descs").to_csv(os.path.join(a.out, "easy_keys.csv"), index=False)
    hard_all.drop(columns="descs").to_csv(os.path.join(a.out, "hard_group.csv"), index=False)
    np.savez_compressed(os.path.join(a.out, "tangram_keys.npz"),
                        tangrams=np.array(easy.tangram), modal=np.array(easy.modal),
                        image_vecs=I_easy, clean_text_vecs=clean,
                        easy_U=P_easy["U"], easy_L=P_easy["L"], easy_floor=P_easy["floor"], easy_tr=P_easy["tr"],
                        hard_U=P_hard["U"], hard_L=P_hard["L"], hard_floor=P_hard["floor"], hard_tr=P_hard["tr"],
                        calib_scale_easy=s_easy, calib_scale_hard=s_hard)
    with open(os.path.join(a.out, "info.json"), "w") as f:
        json.dump(dict(model=a.model, k=a.k, lam=a.lam, logit=a.logit, n_hard=a.n_hard,
                       data="KiloGram dense.json (Ji et al. 2022)"), f, indent=2)

    pd.set_option("display.width", 220)
    print("== easy keys ==")
    print(easy.drop(columns="descs").round(3).to_string(index=False))
    print("== hard reference (6 highest SND) ==")
    print(hard6.drop(columns="descs").round(3).to_string(index=False))
    print("== step 1: zero-shot ==")
    print(zs.round(3).to_string(index=False))
    print(f"== step 2: noise (trace easy {P_easy['tr']:.3f}, hard {P_hard['tr']:.3f}) ==")
    print(ev.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
