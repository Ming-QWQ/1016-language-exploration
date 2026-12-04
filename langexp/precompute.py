"""Precompute CLIP text embeddings and run the nameability manipulation check.

Run once (uses the GPU if there is one) and copy the output folder to every
machine that trains:

    python -m langexp.precompute --out runs/shared --device auto

Writes:
  descriptions.csv        every description with its easy / hard string
  clip_easy.npy, clip_hard.npy
                          (n_desc, 512) float32, L2-normalised CLIP ViT-B/32 text embeddings
  clip_random.npy         one fixed random unit vector per description (control C')
  nameability_check.csv   manipulation checks in long format (vocab, check, item, value)
  nameability_summary.txt human-readable pass/fail summary
"""
from __future__ import annotations

import argparse
import csv
import os

import numpy as np

from . import vocab as V

BASIC_COLORS = ["black", "white", "red", "green", "yellow", "blue", "brown",
                "purple", "pink", "orange", "grey"]
BASIC_OBJECTS = ["key", "ball", "box", "door", "square", "cup", "chair", "table",
                 "book", "bottle", "phone", "lamp", "shoe", "hat", "bag",
                 "spoon", "clock", "pen", "bowl", "toy"]
CLIP_LOGIT_SCALE = 100.0


def pick_device(name: str) -> str:
    import torch
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_clip(device: str):
    import open_clip
    model, _, _ = open_clip.create_model_and_transforms("ViT-B-32-quickgelu", pretrained="openai")
    tok = open_clip.get_tokenizer("ViT-B-32-quickgelu")
    return model.to(device).eval(), tok


def encode(model, tok, texts, device, bs=256) -> np.ndarray:
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            t = tok(texts[i:i + bs]).to(device)
            e = model.encode_text(t).float()
            e = e / e.norm(dim=-1, keepdim=True)
            out.append(e.cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def entropy_check(model, tok, device, terms: dict, labels: list) -> list:
    """Zero-shot classify each term against basic labels; return (term, entropy, top label, top p)."""
    lab = encode(model, tok, labels, device)
    names = list(terms.values())
    emb = encode(model, tok, names, device)
    logits = CLIP_LOGIT_SCALE * emb @ lab.T
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    ent = -(p * np.log(p + 1e-12)).sum(1)
    return [(k, float(h), labels[int(pi.argmax())], float(pi.max()))
            for k, h, pi in zip(terms, ent, p)]


def min_cos_dist(emb: np.ndarray) -> float:
    s = emb @ emb.T
    np.fill_diagonal(s, -np.inf)
    return float(1 - s.max())


def probe_accuracy(emb: np.ndarray, labels: list, seed=0) -> float:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    clf = LogisticRegression(max_iter=2000)
    return float(cross_val_score(clf, emb, labels, cv=5).mean())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/shared")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--fake-clip", action="store_true",
                    help="TESTING ONLY: random vectors instead of CLIP (no download needed)")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    device = pick_device(args.device)
    print(f"[precompute] device={device}")

    rows = V.description_table()
    with open(os.path.join(args.out, "descriptions.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    if args.fake_clip:
        rng = np.random.default_rng(0)
        for v in V.VOCABS + ("random",):
            t = rng.standard_normal((len(rows), 512)).astype(np.float32)
            np.save(os.path.join(args.out, f"clip_{v}.npy"), t / np.linalg.norm(t, axis=1, keepdims=True))
        print("[precompute] FAKE tables written (testing only, not CLIP)")
        return
    model, tok = load_clip(device)
    tables = {}
    for v in V.VOCABS:
        tables[v] = encode(model, tok, [r[v] for r in rows], device)
        np.save(os.path.join(args.out, f"clip_{v}.npy"), tables[v])
        print(f"[precompute] clip_{v}.npy {tables[v].shape}")
    rng = np.random.default_rng(12345)
    rand = rng.standard_normal(tables["easy"].shape).astype(np.float32)
    rand /= np.linalg.norm(rand, axis=1, keepdims=True)
    np.save(os.path.join(args.out, "clip_random.npy"), rand)

    # ---------------- manipulation checks
    out = []  # (vocab, check, item, value)
    summary = []
    n_ev = V.N_EVENTS
    obj_phr = [i for i, k in enumerate(V.PHRASES) if k[0] == "obj"]
    for v in V.VOCABS:
        ce = entropy_check(model, tok, device, V.COLOR_WORDS[v], BASIC_COLORS)
        oe = entropy_check(model, tok, device, V.NOUN_WORDS[v], BASIC_OBJECTS)
        for kind, res in (("color_entropy", ce), ("noun_entropy", oe)):
            for term, h, top, p in res:
                out.append((v, kind, term, h))
                out.append((v, kind + "_top_label", term, f"{top}:{p:.3f}"))
        mc = np.mean([r[1] for r in ce])
        mo = np.mean([r[1] for r in oe])
        out.append((v, "mean_color_entropy", "", mc))
        out.append((v, "mean_noun_entropy", "", mo))
        ev_emb = tables[v][:n_ev]
        ph_emb = tables[v][n_ev:][obj_phr]
        col_words = encode(model, tok, list(V.COLOR_WORDS[v].values()), device)
        noun_words = encode(model, tok, list(V.NOUN_WORDS[v].values()), device)
        dists = {"min_cos_dist_colors": min_cos_dist(col_words),
                 "min_cos_dist_nouns": min_cos_dist(noun_words),
                 "min_cos_dist_events": min_cos_dist(ev_emb)}
        for k, d in dists.items():
            out.append((v, k, "", d))
        ents = [V.PHRASES[i][1] for i in obj_phr]
        acc_c = probe_accuracy(ph_emb, [e.color for e in ents])
        acc_o = probe_accuracy(ph_emb, [e.obj + e.state for e in ents])
        out.append((v, "probe_acc_color", "", acc_c))
        out.append((v, "probe_acc_object", "", acc_o))
        summary.append(f"{v:6s} colour entropy {mc:.3f}  noun entropy {mo:.3f}  "
                       f"min cos dist colours {dists['min_cos_dist_colors']:.3f} nouns "
                       f"{dists['min_cos_dist_nouns']:.3f} events {dists['min_cos_dist_events']:.3f}  "
                       f"probe colour {acc_c:.2f} object {acc_o:.2f}")

    with open(os.path.join(args.out, "nameability_check.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["vocab", "check", "item", "value"])
        w.writerows(out)

    max_h = {"color": np.log(len(BASIC_COLORS)), "noun": np.log(len(BASIC_OBJECTS))}
    txt = ["Nameability manipulation check (CLIP ViT-B/32 text encoder)",
           f"max possible entropy: colours {max_h['color']:.3f}, nouns {max_h['noun']:.3f}", ""]
    txt += summary
    get = {(v, c): val for v, c, i, val in out if i == ""}
    ok = (get[("hard", "mean_color_entropy")] > get[("easy", "mean_color_entropy")] and
          get[("hard", "mean_noun_entropy")] > get[("easy", "mean_noun_entropy")])
    txt += ["", "PASS: hard words have higher entropy than easy words" if ok else
            "FAIL: hard words are not less nameable than easy words; revise vocab.py",
            "Also check: min cos dist should not be near 0, and probe accuracy should be near 1.0."]
    with open(os.path.join(args.out, "nameability_summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(txt) + "\n")
    print("\n".join(txt))


if __name__ == "__main__":
    main()
