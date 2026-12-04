"""Diagnose why clean tangram agents time out: replay the final model on the 50 eval episodes.

Reproduces evaluate() in langexp/tangram.py (env seeds 1_000_000+k, eps 0.05 with the same RNG
stream default_rng(10_000 + seed), max_steps 100) and records per-step position, direction,
action and what is in view.

    python keyfeas/tangram_timeouts.py
"""
from __future__ import annotations

import os
import sys
from collections import Counter

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from minigrid.core.constants import COLOR_NAMES, COLOR_TO_IDX  # noqa: E402

from langexp.tangram import KEY_IDX, Instructions, TangramKeyEnv, TangramQNet  # noqa: E402

ACTIONS = ["left", "right", "forward", "pickup", "drop", "toggle", "done"]
DIRS = ">v<^"  # MiniGrid: 0 right, 1 down, 2 left, 3 up
KEYS = "keyfeas_out/tangram/tangram_keys.npz"
RUNS = [("A", "runs_tangram/tangram_anone_seed0", 0), ("E2", "runs_tangram/E2_anone_seed1", 1)]
N_EP, EPS, MAX_STEPS = 50, 0.05, 100


def episode(env, q, ins, k, erng):
    obs, _ = env.reset(seed=1_000_000 + k)
    iv = ins.sample(env.target, erng)
    tcol = COLOR_TO_IDX[COLOR_NAMES[env.target]]
    steps, info, ret, done = [], {}, 0.0, False
    while not done:
        img = obs["image"]
        in_view = bool(((img[..., 0] == KEY_IDX) & (img[..., 1] == tcol)).any())
        fc = env.grid.get(*env.front_pos)
        facing_target = fc is not None and fc.type == "key" and fc.color == COLOR_NAMES[env.target]
        rand = erng.random() < EPS
        if rand:
            act = int(erng.integers(7))
        else:
            with torch.no_grad():
                act = int(q(torch.as_tensor(img[None]), torch.tensor([obs["direction"]]),
                            torch.as_tensor(iv[None])).argmax(1))
        steps.append(dict(pos=tuple(int(x) for x in env.agent_pos), dir=int(env.agent_dir), act=act, rand=rand,
                          in_view=in_view, facing_target=facing_target))
        obs, r, term, trunc, info = env.step(act)
        ret += r
        done = term or trunc
    outcome = "success" if ret > 0 else ("wrong" if info.get("wrong", False) else "timeout")
    return dict(k=k, outcome=outcome, steps=steps, n_keys=len(env.placed), target=env.target)


def main():
    torch.set_num_threads(1)
    ins = Instructions(KEYS, None, False, 0)
    key_proj = ins.project(ins.images)
    for agent, rdir, seed in RUNS:
        q = TangramQNet(key_proj)
        q.load_state_dict(torch.load(os.path.join(rdir, "model_final.pt"), map_location="cpu"))
        q.eval()
        env = TangramKeyEnv(len(ins.clean), 6, 2, 3, MAX_STEPS)
        erng = np.random.default_rng(10_000 + seed)
        eps = [episode(env, q, ins, k, erng) for k in range(N_EP)]
        cnt = Counter(e["outcome"] for e in eps)
        print(f"\n===== {agent}  ({rdir}, eval seed stream {10_000 + seed})")
        print(f"(a) success {cnt['success']}  wrong {cnt['wrong']}  timeout {cnt['timeout']}  (of {N_EP})")
        to = [e for e in eps if e["outcome"] == "timeout"]
        if to:
            h = Counter(ACTIONS[s["act"]] for e in to for s in e["steps"])
            tot = sum(h.values())
            print("(b) timeout action histogram (all steps, incl. 5% random):  "
                  + "  ".join(f"{a} {h[a]} ({h[a] / tot:.0%})" for a in ACTIONS))
            hg = Counter(ACTIONS[s["act"]] for e in to for s in e["steps"] if not s["rand"])
            totg = sum(hg.values())
            print("    greedy-only:  " + "  ".join(f"{a} {hg[a]} ({hg[a] / totg:.0%})" for a in ACTIONS))
            cells = [len({s["pos"] for s in e["steps"]}) for e in to]
            print(f"    distinct cells visited per timeout episode: mean {np.mean(cells):.1f}, "
                  f"min {min(cells)}, max {max(cells)} (room interior has 16 cells)  {cells}")
            seen = [sum(s["in_view"] for s in e["steps"]) for e in to]
            ever = sum(x > 0 for x in seen)
            fac = [sum(s["facing_target"] for s in e["steps"]) for e in to]
            fac_np = [sum(s["facing_target"] and ACTIONS[s["act"]] != "pickup" for s in e["steps"]) for e in to]
            print(f"(c) target key in 7x7 view: in {ever}/{len(to)} timeout episodes; "
                  f"mean {np.mean(seen):.1f} of 100 steps per episode")
            print(f"    standing directly in front of the target: in {sum(x > 0 for x in fac)}/{len(to)} timeout "
                  f"episodes; total {sum(fac)} steps, of which {sum(fac_np)} without pickup")
            print("    (pickup while facing the target would have ended the episode as a success)")
            for e in to[:3]:
                tr = " ".join(f"{s['pos'][0]}{s['pos'][1]}{DIRS[s['dir']]}:{ACTIONS[s['act']][:2]}"
                              f"{'*' if s['rand'] else ''}{'!' if s['facing_target'] else ''}"
                              for s in e["steps"][:30])
                print(f"(d) ep {e['k']} ({e['n_keys']} keys, target {e['target']}): {tr}")
            print("    legend: xy=position, >v<^ = facing, action le/ri/fo/pi/dr/to/do, * = random action, "
                  "! = facing the target key")
        succ = [len(e["steps"]) for e in eps if e["outcome"] == "success"]
        if succ:
            print(f"(e) steps to pickup in successes: mean {np.mean(succ):.1f}, median {np.median(succ):.0f}, "
                  f"min {min(succ)}, max {max(succ)}")


if __name__ == "__main__":
    main()
