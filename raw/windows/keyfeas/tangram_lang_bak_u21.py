"""CLIP text tables for the language agents (B, C, C', D) in the tangram-key task.

Event descriptions (NovelD items for B / D), id order:
    0..5    "you saw the {name} key"
    6..11   "you picked up the {name} key"
Scene phrases (state branch for C / D), id = tangram * 6 + region_dist, then:
    36      "nothing in view"
{name} is the modal KiloGram description of each easy tangram (clean names).

    python keyfeas/tangram_lang.py --keys keyfeas_out/tangram/tangram_keys.npz
writes tangram_lang.npz next to the keys file.
"""
from __future__ import annotations

import argparse
import os

import numpy as np

REGIONS = ["ahead", "to the left", "to the right"]
DISTANCES = ["near", "far"]


def texts(names, rooms=False):
    ev = [f"you saw the {n} key" for n in names] + [f"you picked up the {n} key" for n in names]
    ph = [f"the {n} key {DISTANCES[rd % 2]}, {REGIONS[rd // 2]}" for n in names for rd in range(6)]
    ph.append("nothing in view")
    if rooms:  # four-rooms layout: distractor balls / boxes (12..23), room entries (24..27); phrases 37.., doors 109..
        from minigrid.core.constants import IDX_TO_COLOR
        ev += [f"you saw a {IDX_TO_COLOR[c]} {t}" for t in ("ball", "box") for c in range(6)]
        ev += [f"you entered the {p} room" for p in ("top-left", "top-right", "bottom-left", "bottom-right")]
        ph += [f"a {IDX_TO_COLOR[c]} {t} {DISTANCES[rd % 2]}, {REGIONS[rd // 2]}"
               for t in ("ball", "box") for c in range(6) for rd in range(6)]
        ph += [f"a door {DISTANCES[rd % 2]}, {REGIONS[rd // 2]}" for rd in range(6)]
    return ev, ph


MINIGRID_RGB = {"red": (255, 0, 0), "green": (0, 255, 0), "blue": (0, 0, 255), "purple": (112, 39, 195),
                "yellow": (255, 255, 0), "grey": (100, 100, 100)}


def var_tables(a, tangram_ids, enc):
    """Variable descriptions: every episode each key gets the description of a random KiloGram annotator
    (sampled by frequency, Ji et al. 2022), and each distractor colour a random XKCD survey name for that
    MiniGrid RGB (Munroe 2010; top-k names by frequency). Room texts stay fixed.
    Returns var_texts / var_vecs plus, per base event, the candidate var ids and their probabilities."""
    import json
    import sys
    from collections import Counter
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from minigrid.core.constants import IDX_TO_COLOR
    from keyfeas.tangram_keys import norm_desc
    from keyfeas.xkcd_counts import ROW, clean, srgb_to_lab
    dense = json.load(open(os.path.join(a.kilogram, "dataset", "dense.json"), encoding="utf-8"))
    vt, cand, prob = [], [], []
    idx = {}
    def tid(t):
        if t not in idx:
            idx[t] = len(vt); vt.append(t)
        return idx[t]
    key_descs = []
    for t in tangram_ids:
        c = Counter(x for x in (norm_desc(q["whole"]["wholeAnnotation"]) for q in dense[str(t)]["annotations"]) if x)
        key_descs.append(c)
    for verb in ("saw", "picked up"):
        for c in key_descs:
            ds, n = zip(*c.most_common())
            cand.append([tid(f"you {verb} the {d} key") for d in ds]); prob.append(np.array(n, float) / sum(n))
    rgb, names = [], []
    with open(a.xkcd_dump, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = ROW.search(line)
            if m:
                rgb.append((int(m[4]), int(m[5]), int(m[6]))); names.append(clean(m[7]))
    rgb, names = np.array(rgb), np.array(names, dtype=object)
    keep = names != ""
    lab, names = srgb_to_lab(rgb[keep]), names[keep]
    colour_names = {}
    for ci in range(6):
        col = IDX_TO_COLOR[ci]
        d = np.linalg.norm(lab - srgb_to_lab(MINIGRID_RGB[col]), axis=1)
        rad = 5.0
        while (d <= rad).sum() < 300 and rad < 30:
            rad += 1
        c = Counter(names[d <= rad]).most_common(a.top_colour_names)
        colour_names[ci] = c
        print(f"  {col}: radius {rad}, " + ", ".join(f"{k} {v}" for k, v in c))
    for t in ("ball", "box"):
        for ci in range(6):
            ns, n = zip(*colour_names[ci])
            cand.append([tid(f"you saw a {x} {t}") for x in ns]); prob.append(np.array(n, float) / sum(n))
    for p in ("top-left", "top-right", "bottom-left", "bottom-right"):
        cand.append([tid(f"you entered the {p} room")]); prob.append(np.ones(1))
    L = max(len(c) for c in cand)
    C = np.full((len(cand), L), -1, np.int64); P = np.zeros((len(cand), L))
    for i, (c, p) in enumerate(zip(cand, prob)):
        C[i, :len(c)], P[i, :len(p)] = c, p
    print(f"  {len(vt)} variable event texts")
    return dict(var_texts=np.array(vt), var_vecs=enc(vt).astype(np.float32), var_cand=C, var_prob=P)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", default="keyfeas_out/tangram/tangram_keys.npz")
    ap.add_argument("--model", default="ViT-B-32-quickgelu")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--fake-clip", action="store_true")
    ap.add_argument("--rooms", action="store_true", help="add the four-rooms texts, write tangram_rooms_lang.npz")
    ap.add_argument("--var", action="store_true",
                    help="rooms only: also write variable human descriptions (KiloGram annotations for keys, XKCD colour "
                         "names for distractors) -> tangram_rooms_lang_var.npz")
    ap.add_argument("--kilogram", default="third_party/kilogram")
    ap.add_argument("--xkcd-dump", default="third_party/xkcd/mainsurvey_sqldump.txt")
    ap.add_argument("--top-colour-names", type=int, default=10)
    a = ap.parse_args(argv)
    names = [str(x) for x in np.load(a.keys, allow_pickle=True)["modal"]]
    ev, ph = texts(names, a.rooms)
    if a.fake_clip:
        rng = np.random.default_rng(0)
        enc = lambda t: (lambda v: v / np.linalg.norm(v, axis=1, keepdims=True))(rng.normal(size=(len(t), 512)))
    else:
        import open_clip
        import torch
        dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
        m, _, _ = open_clip.create_model_and_transforms(a.model, pretrained="openai")
        m = m.to(dev).eval()
        tok = open_clip.get_tokenizer(a.model)

        def enc(t):
            with torch.no_grad():
                f = m.encode_text(tok(t).to(dev)).float()
            return (f / f.norm(dim=-1, keepdim=True)).cpu().numpy()
    out = os.path.join(os.path.dirname(a.keys), "tangram_rooms_lang.npz" if a.rooms else "tangram_lang.npz")
    extra = {}
    if a.var:
        assert a.rooms, "--var needs --rooms"
        extra = var_tables(a, np.load(a.keys, allow_pickle=True)["tangrams"], enc)
        out = out.replace(".npz", "_var.npz")
    np.savez_compressed(out, event_texts=np.array(ev), phrase_texts=np.array(ph),
                        event_vecs=enc(ev).astype(np.float32), phrase_vecs=enc(ph).astype(np.float32), **extra)
    print(f"wrote {out}: {len(ev)} events, {len(ph)} phrases")
    for t in ev[:2] + ph[:2]:
        print("  ", t)


if __name__ == "__main__":
    main()
