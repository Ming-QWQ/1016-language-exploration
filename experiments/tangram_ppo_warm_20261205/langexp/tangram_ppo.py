"""PPO + LSTM trainer for the tangram rooms task (replaces the DQN learner in tangram.py).

Why: NovelD's bonus is non-stationary (the RND predictor keeps learning), so rewards stored in a
100k-step replay buffer go stale. Mu et al. (NeurIPS 2022) trained L-NovelD with on-policy IMPALA;
here we use PPO (Schulman et al. 2017) with an LSTM policy, following CleanRL's ppo_atari_lstm.py
(Huang et al. 2022): clipped objective, GAE, minibatches split by environment so LSTM sequences stay whole.

Everything else is imported unchanged from tangram.py: the environment (make_env), instructions and the
shared text/image projection (Instructions, --proj-dim), the per-frame encoder (TangramQNet.encode),
event detection and the NovelD / official state-NovelD bonus with per-episode normalisation.
Agents A / B / E / BE mean the same as in tangram.py.

Intrinsic reward is computed when the step happens, with the current RND, and enters the return
right away (r = r_ext + r_int); no stored stale bonus. One value head on the summed reward by default
(as IMPALA in Mu et al. 2022); --two-heads gives separate extrinsic / intrinsic value heads (Burda et al. 2019).

Flags for review suggestions NOT yet approved (all off by default):
  --beta-anneal          beta decays linearly to 0 over training
  --freeze-norm-step S   intrinsic normaliser stops updating after S env steps
  --no-distractor-events B/BE: drop "you saw a {colour} {ball|box}" events
  --no-spawn-bonus       B/BE: events already visible at the episode's first frame give no bonus

    python -m langexp.tangram_ppo --agent A --layout rooms --room-size 7 --rows 2 --cols 2 --distractors 6 \
        --max-steps 240 --n-actions 4 --proj-dim 128 --total-steps 1000000 --seed 0 --out runs_ppo
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from minigrid.core.constants import COLOR_NAMES

from .tangram import (AGENTS, BALL_IDX, BOX_IDX, KEY_IDX, EV_ROOM, LANG, N_TANGRAMS, PROJ_DIM, Instructions, TangramQNet, make_env, room_of,
                      visible_distractors, visible_tangrams)
from .intrinsic import NovelD, NovelDObs, full_obs_key


# ------------------------------------------------------------------ network
def _init(m, std=np.sqrt(2), bias=0.0):
    nn.init.orthogonal_(m.weight, std)
    nn.init.constant_(m.bias, bias)
    return m


class PPONet(nn.Module):
    """Per-frame encoder of the DQN agents (TangramQNet.encode) -> LSTM(128) -> policy / value heads."""

    def __init__(self, key_proj, n_actions, obj_color=True, hidden=128, two_heads=False, learned_P=None,
                 key_raw=None, door_color=True):
        super().__init__()
        self.enc = TangramQNet(key_proj, n_actions=n_actions, lang_table=None, obj_color=obj_color,
                               door_color=door_color)
        self.learned = learned_P is not None
        if self.learned:  # ONE trainable 512 -> proj_dim layer for instruction text AND key images,
            # initialised at the fixed random projection P (so step 0 equals the fixed-projection agent)
            self.proj = nn.Linear(learned_P.shape[0], learned_P.shape[1], bias=False)
            with torch.no_grad():
                self.proj.weight.copy_(torch.as_tensor(learned_P.T, dtype=torch.float32))
            raw = torch.zeros(self.enc.key_tab.shape[0], learned_P.shape[0])
            from minigrid.core.constants import COLOR_TO_IDX
            for i in range(len(key_raw)):
                raw[COLOR_TO_IDX[COLOR_NAMES[i]]] = torch.as_tensor(key_raw[i], dtype=torch.float32)
            self.register_buffer("key_raw", raw)
        d = self.enc.head[0].in_features
        del self.enc.head
        self.hidden = hidden
        self.lstm = nn.LSTM(d, hidden)
        for name, p in self.lstm.named_parameters():
            if "bias" in name:
                nn.init.constant_(p, 0)
            elif "weight" in name:
                nn.init.orthogonal_(p, 1.0)
        self.actor = nn.Sequential(_init(nn.Linear(hidden, 128)), nn.Tanh(), _init(nn.Linear(128, n_actions), 0.01))
        self.critic = nn.Sequential(_init(nn.Linear(hidden, 128)), nn.Tanh(), _init(nn.Linear(128, 2 if two_heads else 1), 1.0))

    def zero_state(self, n):
        return torch.zeros(1, n, self.hidden), torch.zeros(1, n, self.hidden)

    def _encode(self, img, d, ins):
        if not self.learned:
            return self.enc.encode(img, d, ins)
        e = self.enc  # same as TangramQNet.encode, with key and instruction vectors through the learned layer
        img = img.long()
        obj = F.one_hot(img[..., 0].clamp(max=10), 11).float()
        st = F.one_hot(img[..., 2].clamp(max=2), 3).float()
        key_tab = self.proj(self.key_raw)
        keyv = key_tab[img[..., 1]] * (img[..., 0] == KEY_IDX).unsqueeze(-1).float()
        insp = self.proj(ins)[:, None, None, :].expand(-1, 7, 7, -1)
        parts = [obj, st, keyv, insp]
        if e.obj_color or e.door_color:
            parts.append(e.color_features(img))
        x = torch.cat(parts, -1).permute(0, 3, 1, 2)
        return torch.cat([e.conv(x), F.one_hot(d.long(), 4).float()], 1)

    def _core(self, img, d, ins, hc, done):
        """img [T*N,...] flattened time-major; done [T*N] = 1 where the step is the first of a new episode."""
        x = self._encode(img, d, ins)
        n = hc[0].shape[1]
        x = x.view(-1, n, x.shape[-1])
        done = done.view(-1, n)
        out = []
        for t in range(x.shape[0]):
            keep = (1.0 - done[t]).view(1, -1, 1)
            h, hc = self.lstm(x[t:t + 1], (hc[0] * keep, hc[1] * keep))
            out.append(h)
        return torch.cat(out).flatten(0, 1), hc

    def act(self, img, d, ins, hc, done, greedy=False):
        h, hc = self._core(img, d, ins, hc, done)
        logits = self.actor(h)
        dist = torch.distributions.Categorical(logits=logits)
        a = logits.argmax(-1) if greedy else dist.sample()
        return a, dist.log_prob(a), self.critic(h), hc

    def evaluate(self, img, d, ins, hc, done, a):
        h, _ = self._core(img, d, ins, hc, done)
        dist = torch.distributions.Categorical(logits=self.actor(h))
        return dist.log_prob(a), dist.entropy(), self.critic(h)

    def value(self, img, d, ins, hc, done):
        h, _ = self._core(img, d, ins, hc, done)
        return self.critic(h)


# ------------------------------------------------------------------ NovelD over parallel envs
class VecNovelD:
    """One shared RND / normaliser (an intrinsic.NovelD or NovelDObs), with the per-episode state
    (first-seen set, N_prev, episode raw sum) kept separately for each parallel environment.
    The per-item rule is exactly NovelD.step; the predictor is trained every `update_every` env steps
    on the items seen since, as before."""

    def __init__(self, nd, n, agg="sum", raw=False):
        self.nd, self.n, self.agg, self.raw = nd, n, agg, raw
        self.seen = [set() for _ in range(n)]
        self.prev = np.zeros(n)
        self.ep_raw = np.zeros(n)
        self.frozen = None

    def start(self, i, key=None, x=None):
        self.seen[i], self.prev[i], self.ep_raw[i] = set(), 0.0, 0.0
        if key is not None:  # official state NovelD: first obs counts as seen and sets N_prev
            self.seen[i].add(key)
            self.prev[i] = float(self.nd.novelty(np.asarray(x)[None])[0])

    def mark_seen(self, i, keys):
        self.seen[i].update(keys)

    def end(self, i):  # episode finished: feed its raw sum to the normaliser (as NovelD.reset_episode)
        nd = self.nd
        if self.frozen is None:
            nd.ep_sum_total += self.ep_raw[i]
            if nd.window:
                nd.recent = (nd.recent + [float(self.ep_raw[i])])[-nd.window:]
            nd.n_eps += 1

    def freeze(self):
        if self.frozen is None:
            self.frozen = self.nd.scale

    @property
    def scale(self):
        return self.frozen if self.frozen is not None else self.nd.scale

    def step(self, items):
        """items: per env (keys, xs) or None. Returns normalised bonus per env."""
        nd = self.nd
        xs_all = [x for it in items if it is not None and len(it[0]) for x in it[1]]
        nov = nd.novelty(np.stack(xs_all)) if xs_all else np.zeros(0)
        raw = np.zeros(self.n)
        j = 0
        for i, it in enumerate(items):
            if it is None or not len(it[0]):
                self.prev[i] = 0.0
            else:
                keys, xs = it
                nk = nov[j:j + len(keys)]
                j += len(keys)
                for k, v in zip(keys, nk):
                    if k not in self.seen[i]:
                        raw[i] += max(float(v) - nd.alpha * self.prev[i], 0.0)
                        self.seen[i].add(k)
                if self.agg == "mean":  # Mu et al. footnote 5: average NovelD over the step's messages
                    raw[i] /= len(keys)
                    self.prev[i] = float(nk.mean())
                else:
                    self.prev[i] = float(nk.max())
                nd.pending.append(np.asarray(xs))
            nd.rs.update(raw[i])
            nd.steps += 1
            if nd.steps % nd.update_every == 0 and nd.pending:
                nd._train()
        self.ep_raw += raw
        if self.raw:  # paper: raw NovelD value, weighted by a fixed coefficient outside
            return raw
        sc = max(self.scale, 1e-8)
        return np.minimum(raw / sc, nd.clip)


# ------------------------------------------------------------------ paper-style language (Mu et al. 2022, App. C.1, G.1)
def babyai_messages(names):
    """BabyAI-grammar messages possible in this env (no toggle / putnext with 4 actions, doors start open):
    go to / pick up the <tangram> key, go to / pick up the <colour> ball|box, go to the <colour> door.
    A key's 'colour' word is its tangram's modal KiloGram name."""
    msgs = []
    for verb in ("go to the", "pick up the"):
        msgs += [f"{verb} {n} key" for n in names]
        msgs += [f"{verb} {c} {t}" for t in ("ball", "box") for c in COLOR_NAMES]
    msgs += [f"go to the {c} door" for c in COLOR_NAMES]
    return msgs


class _GRUEnc(nn.Module):
    def __init__(self, vocab, emb=64, hid=256, extra=False):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=0)
        self.gru = nn.GRU(emb, hid, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, hid)) if extra else nn.Identity()

    def forward(self, tok):  # tok [n, L] word ids, 0 = pad; messages are left-padded so the last state is the message's
        _, h = self.gru(self.emb(tok))
        return self.head(h[-1])


class NovelDMsgGRU(NovelD):
    """L-NovelD message novelty as in Mu et al. (2022): RND whose target and predictor each embed the message
    with a word-level GRU (embedding 64, hidden 256, as their student); novelty = L2 prediction error."""

    def __init__(self, msgs, alpha=1.0, lr=1e-4, update_every=16, seed=0, max_steps=240, window=0, max_batch=256):
        super().__init__(1, alpha, lr, update_every, max_batch, 10.0, seed, "episode", max_steps, window)
        words = sorted({w for m in msgs for w in m.split()})
        self.w2i = {w: i + 1 for i, w in enumerate(words)}
        L = max(len(m.split()) for m in msgs)
        self.tok = np.zeros((len(msgs), L), np.int64)
        for k, m in enumerate(msgs):
            ids = [self.w2i[w] for w in m.split()]
            self.tok[k, L - len(ids):] = ids
        torch.manual_seed(seed)
        self.target = _GRUEnc(len(words) + 1)
        self.predictor = _GRUEnc(len(words) + 1)
        for p_ in self.target.parameters():
            p_.requires_grad_(False)
        self.rnd = None
        self.opt = torch.optim.Adam(self.predictor.parameters(), lr=lr)

    def _err(self, xs):
        t = torch.as_tensor(np.asarray(xs, dtype=np.int64))
        return torch.norm(self.predictor(t) - self.target(t), dim=1)

    @torch.no_grad()
    def novelty(self, xs):
        return self._err(xs).numpy()

    def _train(self):
        x = np.concatenate(self.pending)
        self.pending = []
        if len(x) > self.max_batch:
            x = x[self.rng.choice(len(x), self.max_batch, replace=False)]
        loss = self._err(x).mean()
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.last_loss = float(loss.detach())


# ------------------------------------------------------------------ run
def run_name(a):
    sfx = ""
    if a.layout == "rooms":
        sfx += f"_rmS{a.room_size}R{a.rows}C{a.cols}D{a.distractors}"
    if a.alpha is not None:
        sfx += f"_noise{a.alpha:g}f{a.noise_frac:g}_{a.noise_mode}"
        if a.iso:
            sfx += "_iso"
    if a.center_events and AGENTS[a.agent][0] in LANG:
        sfx += "_ctr"
    if a.int_norm_window:
        sfx += f"_w{a.int_norm_window}"
    if a.state_novelty == "official" and a.agent in ("E", "BE"):
        sfx += "_sobs"
    if a.no_pickup_event and AGENTS[a.agent][0] in LANG:
        sfx += "_np"
    if a.wrong_penalty is not None:
        sfx += f"_wp{a.wrong_penalty:g}"
    if a.proj_dim != PROJ_DIM:
        sfx += f"_pd{a.proj_dim}"
    if a.learned_proj:
        sfx += "_lp"
    if a.center_modal:
        sfx += "_cm"
    if a.door_color is not False:
        sfx += "_doorcolor"
    if a.paper:
        sfx += "_paper" + ("_gru" if a.lang_encoder == "gru" else "")
    else:
        for flag, tag in ((a.lang_events == "babyai", "_msgbabyai"), (a.lang_encoder == "gru", "_gru"),
                          (a.int_mode == "raw", "_raw"), (a.msg_agg == "mean", "_mean")):
            if flag:
                sfx += tag
    if a.int_mode == "raw":
        sfx += f"_cs{a.state_coef:g}_cl{a.lang_coef:g}"
    for flag, tag in ((a.beta_anneal, "_banneal"), (a.freeze_norm_step, f"_fz{a.freeze_norm_step}"),
                      (a.no_distractor_events, "_nodist"), (a.no_spawn_bonus, "_nospawn"), (a.two_heads, "_2h")):
        if flag:
            sfx += tag
    return f"{a.agent}_ppo{sfx}_seed{a.seed}"


def run(a):
    rdir = os.path.join(a.out, a.name or run_name(a))
    if os.path.exists(os.path.join(rdir, "done")) and not a.force:
        print(f"{rdir} done, skipping")
        return
    os.makedirs(rdir, exist_ok=True)
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    ckpt_path = os.path.join(rdir, "ckpt.pt")
    ck = None
    if a.ckpt_every > 0 and not a.no_resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, weights_only=False)
        saved_door_color = ck.get("door_color", False)
        if a.door_color is not None and a.door_color != saved_door_color:
            raise ValueError("Cannot resume a checkpoint with a different door-color setting")
        a.door_color = saved_door_color
        print(f"[{os.path.basename(rdir)}] resuming from checkpoint at step {ck['step']}", flush=True)
    if a.door_color is None:
        a.door_color = True
    if a.wrong_penalty is not None and a.wrong_penalty < 0:
        a.wrong_penalty = None  # old rule: wrong key ends the episode with 0
    ins = Instructions(a.keys, a.alpha, a.iso, a.seed, a.noise_mode, a.noise_frac, a.proj_dim)
    train_seed_offset = 2_000_000 if a.init_model is not None else 0
    if train_seed_offset:
        ins.rng = np.random.default_rng(a.seed + 12345 + train_seed_offset)
    tmean = ins.clean.mean(0) if a.center_modal else 0.0  # per-modality means of the 6 clean texts / 6 images
    imean = ins.images.mean(0) if a.center_modal else 0.0
    key_proj = ins.project(ins.images - imean)
    tmean_p = ins.project(tmean) if a.center_modal else 0.0
    ins_dim = ins.clean.shape[1] if a.learned_proj else a.proj_dim

    def instr(target, rng=None):
        if a.learned_proj:
            return (ins.sample_raw(target, rng) - tmean).astype(np.float32)
        return (ins.sample(target, rng) - tmean_p).astype(np.float32)  # projection is linear: P(z) - P(mean)
    NE = a.num_envs
    envs = [make_env(a, len(ins.clean)) for _ in range(NE)]
    intr, _ = AGENTS[a.agent]
    assert _ is None, "PPO trainer supports agents without a language state branch (A, B, E, E2, BE)"
    use_lang = intr in ("lang", "lang+state", "eventid")
    use_state = intr in ("state", "lang+state")
    vl = vs = None
    ev_vecs = None
    if a.paper:  # Mu et al. (2022) MiniGrid settings, App. C.1: alpha 1, raw NovelD x 0.5 (state) and x 0.5 (lang)
        a.lang_events, a.msg_agg, a.alpha_noveld = "babyai", "mean", 1.0
        # intrinsic scale (Ming 2026-12-04 19:22 UTC): per-episode normaliser set over the first 20k steps, then frozen,
        # x beta 0.2 (raw x0.5 of the paper does not transfer to CLIP message vectors); --int-mode raw restores it
        if a.int_mode != "raw" and not a.freeze_norm_step:
            a.freeze_norm_step = 20_000
        # message encoder stays CLIP (Ming 2026-12-04 18:45 UTC: item 6 reverted); --lang-encoder gru = paper's GRU
    raw_mode = a.int_mode == "raw"
    msgs = msg_id = None
    if use_lang and a.lang_events == "babyai":
        msgs = babyai_messages([str(x) for x in ins.names])
        msg_id = {m: k for k, m in enumerate(msgs)}
    if use_lang and a.lang_encoder == "gru":
        if msgs is None:
            msgs = [str(x) for x in np.load(a.lang, allow_pickle=True)["event_texts"]]
        ndl = NovelDMsgGRU(msgs, a.alpha_noveld, 1e-4, 16, seed=a.seed + 1, max_steps=a.max_steps,
                           window=a.int_norm_window)
        ev_vecs = ndl.tok
        vl = VecNovelD(ndl, NE, a.msg_agg, raw_mode)
    elif use_lang and msgs is not None:  # BabyAI messages, CLIP text vectors (same ViT-B/32 as tangram_lang.py)
        M = np.load(a.msg_vecs, allow_pickle=True)
        row = {str(t): k for k, t in enumerate(M["msg_texts"])}
        ev_vecs = M["msg_vecs"][[row[m] for m in msgs]].astype(np.float32)
        if a.center_events:
            ev_vecs = ev_vecs - ev_vecs.mean(0, keepdims=True)
            ev_vecs = (ev_vecs / np.linalg.norm(ev_vecs, axis=1, keepdims=True)).astype(np.float32)
        vl = VecNovelD(NovelD(ev_vecs.shape[1], a.alpha_noveld, 1e-4, 16, clip=10.0, seed=a.seed + 1,
                              norm="episode", max_steps=a.max_steps, window=a.int_norm_window), NE, a.msg_agg, raw_mode)
    elif use_lang:
        L = np.load(a.lang, allow_pickle=True)
        ev_vecs = L["event_vecs"].astype(np.float32)
        if a.center_events and intr in LANG:
            ev_vecs = ev_vecs - ev_vecs.mean(0, keepdims=True)
            ev_vecs = (ev_vecs / np.linalg.norm(ev_vecs, axis=1, keepdims=True)).astype(np.float32)
        if intr == "eventid":
            ev_vecs = np.eye(len(ev_vecs), dtype=np.float32)
        vl = VecNovelD(NovelD(ev_vecs.shape[1], a.alpha_noveld, 1e-4, 16, clip=10.0, seed=a.seed + 1,
                              norm="episode", max_steps=a.max_steps, window=a.int_norm_window), NE, a.msg_agg, raw_mode)
    if use_state:
        assert a.state_novelty == "official", "PPO trainer implements the official state NovelD only"
        vs = VecNovelD(NovelDObs(a.alpha_noveld, 1e-4, 16, clip=10.0, seed=a.seed + 3, max_steps=a.max_steps,
                                 window=a.int_norm_window), NE, "sum", raw_mode)
    if raw_mode:  # r_int = state_coef * NovelD_s + lang_coef * NovelD_l, raw values, no beta (paper eq. 7)
        w_lang, w_state = a.lang_coef, a.state_coef
    else:
        w_lang, w_state = (a.lambda_lang, a.state_scale) if (use_lang and use_state) else (1.0, 1.0)

    net = PPONet(key_proj, a.n_actions, obj_color=a.layout == "rooms", two_heads=a.two_heads,
                 learned_P=ins.P if a.learned_proj else None, key_raw=ins.images - imean, door_color=a.door_color)
    if ck is None and a.init_model is not None:
        weights = torch.load(a.init_model, map_location="cpu", weights_only=True)
        net.load_state_dict(weights)
        del weights
        print(f"[{os.path.basename(rdir)}] initialized from final weights at {a.initial_steps} prior steps", flush=True)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, eps=1e-5)

    # ---------------- per-env episode state
    obs_img = np.zeros((NE, 7, 7, 3), np.uint8)
    obs_dir = np.zeros(NE, np.int64)
    obs_ins = np.zeros((NE, ins_dim), np.float32)
    cur_room = [-1] * NE
    ep_len, ep_ext, ep_int, ep_wrong = np.zeros(NE, int), np.zeros(NE), np.zeros(NE), np.zeros(NE, int)

    def msg_of(o):
        if o is None:
            return None
        if o.type == "key":
            return f"{ins.names[COLOR_NAMES.index(o.color)]} key"
        if o.type in ("ball", "box", "door"):
            return f"{o.color} {o.type}"
        return None

    def babyai_events(i, act, front_before):
        """Messages for actions completed this step (BabyAI GoTo = facing the object; PickUp = picked it up,
        even if the env then puts it back: distractors, or a wrong key under --wrong-penalty)."""
        e = envs[i]
        evs = []
        m = msg_of(e.grid.get(*e.front_pos))
        if m is not None:
            evs.append(msg_id["go to the " + m])
        if act == e.actions.pickup and front_before is not None and front_before.type in ("key", "ball", "box"):
            if e._picked_flag:
                evs.append(msg_id["pick up the " + msg_of(front_before)])
        return evs

    def lang_events(i, img, carried_before):
        e = envs[i]
        evs = list(visible_tangrams(img))
        if carried_before is None and e.carrying is not None and not a.no_pickup_event:
            evs.append(N_TANGRAMS + COLOR_NAMES.index(e.carrying.color))
        if a.layout == "rooms":
            if not a.no_distractor_events:
                evs += visible_distractors(img)
            rm = room_of(e)
            if rm != cur_room[i]:
                evs.append(EV_ROOM + rm)
                cur_room[i] = rm
        return evs

    def reset_env(i, seed=None):
        e = envs[i]
        ob, _ = e.reset(seed=seed)
        obs_img[i], obs_dir[i], obs_ins[i] = ob["image"], ob["direction"], instr(e.target)
        cur_room[i] = room_of(e) if a.layout == "rooms" else -1
        ep_len[i] = ep_ext[i] = ep_int[i] = ep_wrong[i] = 0
        if vl is not None:
            vl.start(i)
            if a.no_spawn_bonus and msg_id is not None:
                m = msg_of(e.grid.get(*e.front_pos))
                if m is not None:
                    vl.mark_seen(i, [msg_id["go to the " + m]])
            elif a.no_spawn_bonus:
                vl.mark_seen(i, [x for x in visible_tangrams(ob["image"])] +
                             ([] if a.no_distractor_events or a.layout != "rooms" else visible_distractors(ob["image"])))
        if vs is not None:
            vs.start(i, full_obs_key(e), ob["image"])

    for i in range(NE):
        reset_env(i, seed=a.seed * 1000 + train_seed_offset + i)

    # ---------------- evaluation (fixed 1e6+k layouts, as tangram.py)
    def evaluate(step):
        n = a.eval_episodes
        es = [make_env(a, len(ins.clean)) for _ in range(n)]
        erng = np.random.default_rng(10_000 + a.seed)
        img = np.zeros((n, 7, 7, 3), np.uint8)
        dr = np.zeros(n, np.int64)
        iv = np.zeros((n, ins_dim), np.float32)
        for k, e in enumerate(es):
            ob, _ = e.reset(seed=1_000_000 + k)
            img[k], dr[k], iv[k] = ob["image"], ob["direction"], instr(e.target, erng)
        alive = np.ones(n, bool)
        res = np.zeros((n, 6))
        hc = net.zero_state(n)
        g = torch.Generator().manual_seed(10_000 + a.seed)
        first = torch.ones(n)
        while alive.any():
            with torch.no_grad():
                h, hc = net._core(torch.as_tensor(img), torch.as_tensor(dr), torch.as_tensor(iv), hc, first)
                logits = net.actor(h)
                acts = (logits.argmax(-1) if a.eval_greedy
                        else torch.multinomial(F.softmax(logits, -1), 1, generator=g).squeeze(1)).numpy()
            first = torch.zeros(n)
            for k in np.nonzero(alive)[0]:
                ob, r, term, trunc, info = es[k].step(int(acts[k]))
                img[k], dr[k] = ob["image"], ob["direction"]
                res[k, 2] += 1
                res[k, 4] += r
                res[k, 5] += int(info.get("wrong", False))
                if term or trunc:
                    alive[k] = False
                    res[k, 0] = info["success"] if "success" in info else r > 0
                    res[k, 1] = res[k, 5] > 0
                    res[k, 3] = len(es[k].placed)
        return dict(global_step=step, success=res[:, 0].mean(), wrong=res[:, 1].mean(), wrong_picks=res[:, 5].mean(),
                    timeout=1 - res[:, 0].mean() - (0 if a.wrong_penalty is not None else res[:, 1].mean()),
                    length=res[:, 2].mean(), ext_return=res[:, 4].mean(),
                    success_2keys=res[res[:, 3] == 2, 0].mean() if (res[:, 3] == 2).any() else np.nan,
                    success_3keys=res[res[:, 3] == 3, 0].mean() if (res[:, 3] == 3).any() else np.nan)

    EV_COLS = ["global_step", "success", "wrong", "wrong_picks", "timeout", "length", "ext_return",
               "success_2keys", "success_3keys"]
    EP_COLS = ["global_step", "episode", "success", "wrong", "wrong_picks", "length", "n_keys", "target",
               "ext_return", "int_return"]
    UP_COLS = ["global_step", "sps", "pg_loss", "v_loss", "entropy", "approx_kl", "clipfrac", "lr", "beta",
               "int_scale_lang", "int_scale_state", "mean_r_int", "mean_r_ext"]
    with open(os.path.join(rdir, "config.json"), "w") as f:
        json.dump(dict(vars(a), algo="ppo", tangrams=[str(x) for x in ins.names]), f, indent=2)

    def reopen(name, cols, upto):  # keep only rows written up to the checkpoint
        path = os.path.join(rdir, name)
        old = []
        if upto is not None and os.path.exists(path):
            with open(path, newline="") as f:
                old = [r for r in csv.DictReader(f) if int(float(r["global_step"])) <= upto]
        fh = open(path, "w", newline="")
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows(old)
        return fh, w

    upto = ck["step"] if ck else None
    evf, evw = reopen("eval.csv", EV_COLS, upto)
    epf, epw = reopen("train_episodes.csv", EP_COLS, upto)
    upf, upw = reopen("updates.csv", UP_COLS, upto)
    if ck is None:
        evals = [evaluate(0)]
        evw.writerow(evals[-1]); evf.flush()

    # ---------------- rollout storage
    T = a.num_steps
    S_img = torch.zeros((T, NE, 7, 7, 3), dtype=torch.uint8)
    S_dir = torch.zeros((T, NE), dtype=torch.long)
    S_ins = torch.zeros((T, NE, ins_dim))
    S_act = torch.zeros((T, NE), dtype=torch.long)
    S_logp = torch.zeros((T, NE))
    S_rext = torch.zeros((T, NE))
    S_rint = torch.zeros((T, NE))
    S_done = torch.zeros((T, NE))     # 1 = this step starts a new episode (LSTM reset before it)
    S_term = torch.zeros((T, NE))     # 1 = episode ended after this step (no bootstrap)
    S_val = torch.zeros((T, NE, 2 if a.two_heads else 1))
    hc = net.zero_state(NE)
    next_first = torch.ones(NE)
    n_updates = a.total_steps // (NE * T)
    step, ep, t0 = 0, 0, time.time()
    next_eval = a.eval_every
    tail = []
    wp_mode = a.wrong_penalty is not None
    start_upd = 1
    if ck is not None:  # restore learner, NovelD modules and counters; envs start fresh episodes (not picklable)
        net.load_state_dict(ck["net"]); opt.load_state_dict(ck["opt"])
        vl, vs = ck["vl"], ck["vs"]
        step, ep, next_eval, evals, tail = ck["step"], ck["ep"], ck["next_eval"], ck["evals"], ck["tail"]
        ins.rng = ck["ins_rng"]
        np.random.set_state(ck["np_rng"]); torch.set_rng_state(ck["torch_rng"])
        t0 = time.time() - ck["elapsed"]
        start_upd = ck["upd"] + 1
        for i in range(NE):
            reset_env(i, seed=a.seed * 1000 + train_seed_offset + i + 7919 * start_upd)
        del ck
    next_ckpt = (step // a.ckpt_every + 1) * a.ckpt_every if a.ckpt_every > 0 else None

    def save_ckpt(upd):
        tmp = ckpt_path + ".tmp"
        torch.save(dict(step=step, upd=upd, ep=ep, next_eval=next_eval, evals=evals, tail=tail, net=net.state_dict(),
                        door_color=a.door_color,
                        opt=opt.state_dict(), vl=vl, vs=vs, ins_rng=ins.rng, np_rng=np.random.get_state(),
                        torch_rng=torch.get_rng_state(), elapsed=time.time() - t0), tmp)
        os.replace(tmp, ckpt_path)
        for fh in (evf, epf, upf):
            fh.flush()

    for upd in range(start_upd, n_updates + 1):
        frac = 1.0 - (upd - 1) / n_updates
        lr = a.lr * frac if a.anneal_lr else a.lr
        for g_ in opt.param_groups:
            g_["lr"] = lr
        beta = a.beta * (frac if a.beta_anneal else 1.0)
        if a.freeze_norm_step and step >= a.freeze_norm_step:
            for v in (vl, vs):
                if v is not None:
                    v.freeze()
        hc0 = (hc[0].clone(), hc[1].clone())
        for t in range(T):
            step += NE
            S_img[t], S_dir[t], S_ins[t], S_done[t] = (torch.as_tensor(obs_img), torch.as_tensor(obs_dir),
                                                      torch.as_tensor(obs_ins), next_first)
            with torch.no_grad():
                act, logp, val, hc = net.act(S_img[t], S_dir[t], S_ins[t], hc, next_first)
            S_act[t], S_logp[t], S_val[t] = act, logp, val
            acts = act.numpy()
            carried = [e.carrying for e in envs]
            fronts = [e.grid.get(*e.front_pos) for e in envs]
            steps_out = []
            for i, e in enumerate(envs):
                ob, r, term, trunc, info = e.step(int(acts[i]))
                # did a pickup happen (the env may have put the object straight back)?
                e._picked_flag = bool(info.get("touched") or info.get("wrong") or info.get("success")
                                      or (carried[i] is None and e.carrying is not None))
                steps_out.append((ob, r, term, trunc, info))
            # intrinsic bonus for this step (computed now, with the current RND)
            r_int = np.zeros(NE)
            if vl is not None:
                items = []
                for i, (ob, *_r) in enumerate(steps_out):
                    evs = (babyai_events(i, int(acts[i]), fronts[i]) if msg_id is not None
                           else lang_events(i, ob["image"], carried[i]))
                    items.append((evs, ev_vecs[evs]) if evs else None)
                r_int += w_lang * vl.step(items)
            if vs is not None:
                items = [([full_obs_key(envs[i])], ob["image"][None]) for i, (ob, *_r) in enumerate(steps_out)]
                r_int += w_state * vs.step(items)
            if not raw_mode:
                r_int *= beta
            first = torch.zeros(NE)
            for i, (ob, r, term, trunc, info) in enumerate(steps_out):
                S_rext[t, i] = r
                S_rint[t, i] = r_int[i]
                ep_len[i] += 1
                ep_ext[i] += r
                ep_int[i] += r_int[i]
                ep_wrong[i] += int(info.get("wrong", False))
                if term or trunc:
                    if trunc and not term:  # time limit: bootstrap from the value of the last observation
                        with torch.no_grad():
                            hci = (hc[0][:, i:i + 1], hc[1][:, i:i + 1])
                            v_last = net.value(torch.as_tensor(ob["image"][None]), torch.tensor([ob["direction"]]),
                                               torch.as_tensor(obs_ins[i:i + 1]), hci, torch.zeros(1))[0]
                        S_rext[t, i] += a.gamma * float(v_last[0])
                        if a.two_heads:
                            S_rint[t, i] += a.gamma * float(v_last[1])
                        else:  # single head: v_last already predicts ext+int
                            pass
                    S_term[t, i] = 1.0
                    succ = int(info["success"] if "success" in info else r > 0)
                    epw.writerow(dict(global_step=step, episode=ep, success=succ,
                                      wrong=int(ep_wrong[i] > 0), wrong_picks=int(ep_wrong[i]), length=int(ep_len[i]),
                                      n_keys=len(envs[i].placed), target=envs[i].target,
                                      ext_return=round(float(ep_ext[i]), 5), int_return=round(float(ep_int[i]), 5)))
                    tail = (tail + [(succ, int(ep_len[i]), float(ep_ext[i]))])[-1000:]
                    ep += 1
                    for v in (vl, vs):
                        if v is not None:
                            v.end(i)
                    reset_env(i)
                    first[i] = 1.0
                else:
                    S_term[t, i] = 0.0
                    obs_img[i], obs_dir[i] = ob["image"], ob["direction"]
            next_first = first

        # ---------------- GAE
        with torch.no_grad():
            next_v = net.value(torch.as_tensor(obs_img), torch.as_tensor(obs_dir), torch.as_tensor(obs_ins),
                               hc, next_first)
        if a.two_heads:
            rews = torch.stack([S_rext, S_rint], -1)
        else:
            rews = (S_rext + S_rint).unsqueeze(-1)
        adv = torch.zeros_like(S_val)
        last = torch.zeros_like(next_v)
        for t in reversed(range(T)):
            nv = next_v if t == T - 1 else S_val[t + 1]
            nonterm = (1.0 - S_term[t]).unsqueeze(-1)
            delta = rews[t] + a.gamma * nv * nonterm - S_val[t]
            last = delta + a.gamma * a.gae_lambda * nonterm * last
            adv[t] = last
        ret = adv + S_val
        A_ = adv.sum(-1) if not a.two_heads else adv[..., 0] * a.ext_coef + adv[..., 1] * a.int_coef

        # ---------------- PPO update, minibatches = groups of whole env sequences
        env_ids = np.arange(NE)
        per_mb = NE // a.num_minibatches
        clipfracs, stats = [], {}
        for _ in range(a.update_epochs):
            np.random.shuffle(env_ids)
            for s in range(0, NE, per_mb):
                mb = torch.as_tensor(env_ids[s:s + per_mb])
                f = lambda X: X[:, mb].flatten(0, 1)
                newlogp, ent, newv = net.evaluate(f(S_img), f(S_dir), f(S_ins), (hc0[0][:, mb], hc0[1][:, mb]),
                                                  f(S_done), f(S_act))
                ratio = (newlogp - f(S_logp)).exp()
                mA = f(A_)
                if a.norm_adv:
                    mA = (mA - mA.mean()) / (mA.std() + 1e-8)
                pg = torch.max(-mA * ratio, -mA * ratio.clamp(1 - a.clip_coef, 1 + a.clip_coef)).mean()
                v_loss = 0.5 * ((newv - f(ret)) ** 2).sum(-1).mean()
                e_loss = ent.mean()
                loss = pg - a.ent_coef * e_loss + a.vf_coef * v_loss
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), a.max_grad_norm)
                opt.step()
                with torch.no_grad():
                    lr_ = (newlogp - f(S_logp))
                    stats = dict(pg_loss=float(pg), v_loss=float(v_loss), entropy=float(e_loss),
                                 approx_kl=float(((ratio - 1) - lr_).mean()))
                    clipfracs.append(float(((ratio - 1).abs() > a.clip_coef).float().mean()))
        el = time.time() - t0
        upw.writerow(dict(global_step=step, sps=round(step / el), **{k: round(v, 5) for k, v in stats.items()},
                          clipfrac=round(float(np.mean(clipfracs)), 4), lr=lr, beta=beta,
                          int_scale_lang=round(vl.scale, 6) if vl else "", int_scale_state=round(vs.scale, 6) if vs else "",
                          mean_r_int=round(float(S_rint.mean()), 6), mean_r_ext=round(float(S_rext.mean()), 6)))
        if step >= next_eval or upd == n_updates:
            next_eval += a.eval_every
            row = evaluate(step)
            evals.append(row)
            evw.writerow(row); evf.flush(); epf.flush(); upf.flush()
            tl = np.array(tail[-200:]) if tail else np.zeros((1, 3))
            pass
        if next_ckpt is not None and step >= next_ckpt and upd < n_updates:
            next_ckpt += a.ckpt_every
            save_ckpt(upd)
        if evals and evals[-1]["global_step"] == step:
            row = evals[-1]
            tl = np.array(tail[-200:]) if tail else np.zeros((1, 3))
            print(f"[{os.path.basename(rdir)}] step {step} eval succ {row['success']:.2f} wrong {row['wrong']:.2f} "
                  f"ret {row['ext_return']:.3f} | train succ {tl[:, 0].mean():.2f} len {tl[:, 1].mean():.0f} "
                  f"| ent {stats['entropy']:.2f} kl {stats['approx_kl']:.4f} r_int/step {float(S_rint.mean()):.4f} "
                  f"| {step / el:.0f} sps", flush=True)
    torch.save(net.state_dict(), os.path.join(rdir, "model_final.pt"))
    for fh in (evf, epf, upf):
        fh.close()
    last5 = evals[-5:]
    tl = np.array(tail, dtype=float) if tail else np.zeros((1, 3))
    summ = dict(agent=a.agent, algo="ppo", seed=a.seed, total_steps=step, episodes=ep,
                wall_sec=round(time.time() - t0, 1),
                final_eval={k: float(v) for k, v in evals[-1].items()},
                last5_eval={k: float(np.nanmean([e[k] for e in last5])) for k in evals[-1] if k != "global_step"},
                train_last1000=dict(success=float(tl[:, 0].mean()), length=float(tl[:, 1].mean()),
                                    ext_return=float(tl[:, 2].mean())))
    if a.init_model is not None:
        summ.update(initial_steps=a.initial_steps, cumulative_steps=a.initial_steps + step)
    with open(os.path.join(rdir, "summary.json"), "w") as f:
        json.dump(summ, f, indent=2)
    open(os.path.join(rdir, "done"), "w").close()
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    # task / agent (same meaning and defaults as tangram.py)
    ap.add_argument("--keys", default="keyfeas_out/tangram/tangram_keys.npz")
    ap.add_argument("--lang", default="keyfeas_out/tangram/tangram_rooms_lang.npz")
    ap.add_argument("--proj-dim", type=int, default=PROJ_DIM)
    ap.add_argument("--center-modal", action="store_true",
                    help="subtract the mean clean text vector from instructions and the mean image vector from keys "
                         "before the shared projection (cross-modal retrieval practice)")
    ap.add_argument("--learned-proj", action="store_true",
                    help="train the shared text/image projection (512 -> proj-dim) with the policy, init = fixed P")
    ap.add_argument("--door-color", action=argparse.BooleanOptionalAction, default=None,
                    help="include visible door colors in the policy input (default for new runs; "
                         "resumed runs inherit the checkpoint setting)")
    ap.add_argument("--alpha", type=float, default=None,
                    help="instruction noise level 0..1; omit for clean instructions")
    ap.add_argument("--noise-frac", type=float, default=1.0,
                    help="multiply the calibrated instruction noise variance")
    ap.add_argument("--noise-mode", choices=["calibrated", "interp"], default="calibrated")
    ap.add_argument("--iso", action="store_true", default=None,
                    help="use isotropic instruction noise with the same total variance")
    ap.add_argument("--agent", default="A", choices=["A", "B", "E", "E2", "BE"])
    ap.add_argument("--beta", type=float, default=0.2)
    ap.add_argument("--alpha-noveld", type=float, default=0.5)
    ap.add_argument("--int-norm-window", type=int, default=20)
    ap.add_argument("--state-scale", type=float, default=0.5)
    ap.add_argument("--lambda-lang", type=float, default=0.5)
    ap.add_argument("--state-novelty", default="official", choices=["official"])
    ap.add_argument("--center-events", action="store_true")
    ap.add_argument("--no-pickup-event", action="store_true")
    ap.add_argument("--wrong-penalty", type=float, default=0.0,
                    help="wrong key: -penalty (default 0, Ming 2026-12-04 18:35 UTC), key put back, episode goes on; <0 = old terminal rule")
    ap.add_argument("--layout", default="rooms", choices=["open", "corridor", "rooms"])
    ap.add_argument("--size", type=int, default=6)
    ap.add_argument("--room-size", type=int, default=7)
    ap.add_argument("--rows", type=int, default=2)
    ap.add_argument("--cols", type=int, default=2)
    ap.add_argument("--distractors", type=int, default=6)
    ap.add_argument("--min-keys", type=int, default=2)
    ap.add_argument("--max-keys", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=240)
    ap.add_argument("--n-actions", type=int, default=4, choices=[4, 7])
    # unapproved review suggestions (off by default)
    # paper-style options (Mu et al. 2022); --paper sets all of them
    ap.add_argument("--paper", action="store_true",
                    help="Mu et al. MiniGrid L-NovelD: BabyAI messages, raw NovelD (alpha 1) x 0.5 each, average over a "
                         "step's messages; message encoder stays CLIP unless --lang-encoder gru")
    ap.add_argument("--msg-vecs", default="keyfeas_out/tangram/tangram_babyai_msgs.npz",
                    help="CLIP text vectors of the BabyAI messages (msg_texts, msg_vecs)")
    ap.add_argument("--lang-events", default="see", choices=["see", "babyai"],
                    help="see = saw key/distractor, entered room (ours); babyai = go to / pick up messages (paper)")
    ap.add_argument("--lang-encoder", default="clip", choices=["clip", "gru"],
                    help="language RND input: CLIP text vector (ours) or word-level GRU target/predictor (paper)")
    ap.add_argument("--int-mode", default="norm", choices=["norm", "raw"],
                    help="norm = divide by recent per-episode mean, x beta (ours); raw = raw NovelD x coef (paper)")
    ap.add_argument("--msg-agg", default="sum", choices=["sum", "mean"])
    ap.add_argument("--state-coef", type=float, default=0.5, help="raw mode: weight of state NovelD (paper 0.5)")
    ap.add_argument("--lang-coef", type=float, default=0.5, help="raw mode: weight of language NovelD (paper 0.5)")
    ap.add_argument("--beta-anneal", action="store_true")
    ap.add_argument("--freeze-norm-step", type=int, default=0)
    ap.add_argument("--no-distractor-events", action="store_true")
    ap.add_argument("--no-spawn-bonus", action="store_true")
    # PPO
    ap.add_argument("--total-steps", type=int, default=1_000_000)
    ap.add_argument("--num-envs", type=int, default=16)
    ap.add_argument("--num-steps", type=int, default=128, help="rollout length per env")
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--anneal-lr", type=int, default=1)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--num-minibatches", type=int, default=4)
    ap.add_argument("--update-epochs", type=int, default=4)
    ap.add_argument("--norm-adv", type=int, default=1)
    ap.add_argument("--clip-coef", type=float, default=0.2)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--two-heads", action="store_true", help="separate extrinsic / intrinsic value heads")
    ap.add_argument("--ext-coef", type=float, default=1.0)
    ap.add_argument("--int-coef", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=1)
    # logging
    ap.add_argument("--eval-every", type=int, default=25_000)
    ap.add_argument("--eval-episodes", type=int, default=100)
    ap.add_argument("--eval-greedy", action="store_true", help="argmax actions in eval (default: sample the policy)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs_ppo")
    ap.add_argument("--name", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--ckpt-every", type=int, default=50_000,
                    help="save ckpt.pt (learner, NovelD, logs) every N env steps at an update boundary; rerun to resume")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--init-model", help="initialize policy weights from a model_final.pt on a new run")
    ap.add_argument("--initial-steps", type=int, default=0, help="prior training steps for the warm-start metadata")
    args = ap.parse_args(argv)
    if args.alpha is not None and not 0 <= args.alpha <= 1:
        ap.error("--alpha must be between 0 and 1")
    if not np.isfinite(args.noise_frac) or args.noise_frac < 0:
        ap.error("--noise-frac must be finite and nonnegative")
    run(args)


if __name__ == "__main__":
    main()
