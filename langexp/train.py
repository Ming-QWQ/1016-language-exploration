"""Train one Double DQN agent and log everything the plan's logging spec asks for.

Example:
    python -m langexp.train --agent B --vocab easy --seed 0

Checkpoints: every --ckpt-every steps (default 50k) the full training state
(Q and target nets, optimiser, NovelD/RND, replay buffer, RNG states, coverage
sets, log positions) is written to <run>/checkpoint.pt, and the Q weights alone
to <run>/ckpts/q_<step>.pt. Re-running the same command resumes from the
checkpoint (logs are cut back to that step and appended); the interrupted
episode is dropped and a new one starts. Arguments may be changed on resume
(e.g. --beta); the change is recorded under "resumes" in config.json. To
extend a finished run: add --force --total-steps <bigger number>.
"""
from __future__ import annotations

import argparse
from collections import deque
import csv
import json
import os
import platform
import random
import socket
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import vocab as V
from .configs import AGENTS, run_name
from .env import (EventTracker, carry_code, make_env, scene_phrase_ids, state_key,
                  state_vector, state_vector_dim)
from .intrinsic import NovelD
from .models import QNet

DEFAULTS = dict(
    total_steps=500_000, size=6, n_distractors=1, max_steps=200,
    lr=2.5e-4, buffer_size=100_000, batch_size=64, gamma=0.99,
    target_update=1000, eps_start=1.0, eps_end=0.05, eps_frac=0.2,
    learning_starts=10_000, train_freq=4, grad_clip=10.0, n_step=5,
    beta=0.05, alpha=0.5, rnd_lr=1e-4, rnd_update_every=16, int_clip=10.0,
    eval_every=25_000, eval_episodes=20, eval_eps=0.05, eval_seed_base=1_000_000,
    stats_every=1000, visit_snapshot_every=100_000, ckpt_every=50_000,
)


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", required=True, choices=sorted(AGENTS))
    ap.add_argument("--vocab", default="none", choices=["none", *V.VOCABS])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--shared", default=os.path.join("runs", "shared"), help="folder with clip_*.npy")
    ap.add_argument("--force", action="store_true", help="rerun even if a done marker exists")
    ap.add_argument("--int-norm", default="episode", choices=["episode", "std"])
    ap.add_argument("--device", default="cpu", help="cpu (default, recommended) or cuda / mps")
    ap.add_argument("--no-resume", action="store_true", help="ignore an existing checkpoint and start over")
    ap.add_argument("--no-ckpt-buffer", action="store_true",
                    help="do not store the replay buffer in checkpoints (smaller files; resume refills it)")
    for k, v in DEFAULTS.items():
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    a = ap.parse_args(argv)
    spec = AGENTS[a.agent]
    if spec["uses_vocab"] and a.vocab == "none":
        ap.error(f"agent {a.agent} reads language embeddings: pass --vocab easy|hard")
    if not spec["uses_vocab"]:
        a.vocab = "none"
    return a


def git_commit() -> str:
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=here,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


class CsvLog:
    def __init__(self, path, fields, resume_at=None):
        """resume_at: byte offset saved in a checkpoint; later rows are cut off and we append."""
        if resume_at is None:
            self.f = open(path, "w", newline="", encoding="utf-8")
            self.w = csv.DictWriter(self.f, fieldnames=fields)
            self.w.writeheader()
        else:
            with open(path, "r+b") as f:
                f.truncate(resume_at)
            self.f = open(path, "a", newline="", encoding="utf-8")
            self.w = csv.DictWriter(self.f, fieldnames=fields)
        self.f.flush()

    def tell(self):
        self.f.flush()
        return os.path.getsize(self.f.name)

    def write(self, **row):
        self.w.writerow(row)
        self.f.flush()

    def close(self):
        self.f.close()


class Replay:
    def __init__(self, n):
        self.n, self.i, self.full = n, 0, False
        self.img = np.zeros((n, 7, 7, 3), np.uint8)
        self.dir = np.zeros(n, np.int64)
        self.car = np.zeros(n, np.int64)
        self.nimg = np.zeros((n, 7, 7, 3), np.uint8)
        self.ndir = np.zeros(n, np.int64)
        self.ncar = np.zeros(n, np.int64)
        self.act = np.zeros(n, np.int64)
        self.rew = np.zeros(n, np.float32)
        self.disc = np.zeros(n, np.float32)  # gamma^k, or 0 if the episode terminated

    def add(self, o, a, r, no, disc):
        i = self.i
        self.img[i], self.dir[i], self.car[i] = o
        self.nimg[i], self.ndir[i], self.ncar[i] = no
        self.act[i], self.rew[i], self.disc[i] = a, r, disc
        self.i = (i + 1) % self.n
        self.full = self.full or self.i == 0

    def sample(self, rng, b):
        idx = rng.integers(0, self.n if self.full else self.i, b)
        t = torch.as_tensor
        return (t(self.img[idx]), t(self.dir[idx]), t(self.car[idx]), t(self.act[idx]),
                t(self.rew[idx]), t(self.nimg[idx]), t(self.ndir[idx]), t(self.ncar[idx]),
                t(self.disc[idx]))


KEY_EVENTS = {i for i, e in enumerate(V.EVENTS) if e[0] == "picked_up" and e[1] == "key"}
DOOR_EVENTS = {i for i, e in enumerate(V.EVENTS) if e[0] == "unlocked" and e[1] == "door"}


def obs_tuple(obs, env):
    return obs["image"], int(obs["direction"]), carry_code(env)


@torch.no_grad()
def act(q, o, eps, rng, n_actions=7, device="cpu"):
    if rng.random() < eps:
        return int(rng.integers(n_actions))
    img, d, c = o
    qv = q(torch.as_tensor(img[None], device=device), torch.tensor([d], device=device),
           torch.tensor([c], device=device))
    return int(qv.argmax(1).item())


def evaluate(q, a, step, ep_rows=None):
    env = make_env(a.size, a.n_distractors, a.max_steps)
    tr = EventTracker()
    rng = np.random.default_rng(a.seed * 100_003 + step)
    succ, rets, lens = [], [], []
    for k in range(a.eval_episodes):
        obs, _ = env.reset(seed=a.eval_seed_base + k)
        ret, n, done, key_t, door_t, cells = 0.0, 0, False, -1, -1, set()
        while not done:
            action = act(q, obs_tuple(obs, env), a.eval_eps, rng, device=a.device)
            tr.before(env)
            obs, r, term, trunc, _ = env.step(action)
            evs = tr.after(env, action, obs["image"], term, r)
            ret += r
            n += 1
            cells.add(tuple(env.agent_pos))
            if key_t < 0 and KEY_EVENTS.intersection(evs):
                key_t = n
            if door_t < 0 and DOOR_EVENTS.intersection(evs):
                door_t = n
            done = term or trunc
        succ.append(ret > 0)
        rets.append(ret)
        lens.append(n)
        if ep_rows is not None:
            ep_rows.append(dict(global_step=step, eval_episode=k, env_seed=a.eval_seed_base + k,
                                success=int(ret > 0), ext_return=ret, length=n, key_step=key_t,
                                door_step=door_t, distinct_cells=len(cells)))
    return float(np.mean(succ)), float(np.mean(rets)), float(np.mean(lens))


def main(argv=None):
    a = parse(argv)
    spec = AGENTS[a.agent]
    name = run_name(a.agent, a.vocab, a.seed)
    rdir = os.path.join(a.out, name)
    if os.path.exists(os.path.join(rdir, "done")) and not a.force:
        print(f"[{name}] already done, skipping")
        return
    os.makedirs(rdir, exist_ok=True)
    torch.set_num_threads(1)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    # ---------------- language tables
    tables = {}
    def table(v):
        if v not in tables:
            p = os.path.join(a.shared, f"clip_{v}.npy")
            if not os.path.exists(p):
                sys.exit(f"missing {p}: run `python -m langexp.precompute --out {a.shared}` first")
            tables[v] = np.load(p)
        return tables[v]

    lang_table = None
    if spec["state"] == "clip":
        lang_table = table(a.vocab)[V.N_EVENTS:]
    elif spec["state"] == "random":
        lang_table = table("random")[V.N_EVENTS:]

    env = make_env(a.size, a.n_distractors, a.max_steps)
    env.action_space.seed(a.seed)
    q = QNet(env.action_space.n, lang_table).to(a.device)
    qt = QNet(env.action_space.n, lang_table).to(a.device)
    qt.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=a.lr)

    intr = spec["intrinsic"]
    noveld = None
    if intr == "lang":
        ev_x = table(a.vocab)[:V.N_EVENTS]
    elif intr == "eventid":
        ev_x = np.eye(V.N_EVENTS, dtype=np.float32)
    if intr in ("lang", "eventid"):
        noveld = NovelD(ev_x.shape[1], a.alpha, a.rnd_lr, a.rnd_update_every, clip=a.int_clip, seed=a.seed + 1,
                        norm=a.int_norm, max_steps=a.max_steps)
    elif intr == "state":
        noveld = NovelD(state_vector_dim(a.size), a.alpha, a.rnd_lr, a.rnd_update_every, clip=a.int_clip, seed=a.seed + 1,
                        norm=a.int_norm, max_steps=a.max_steps)
    torch.manual_seed(a.seed)

    ckpt_path = os.path.join(rdir, "checkpoint.pt")
    ck = None
    if os.path.exists(ckpt_path) and not a.no_resume:
        ck = torch.load(ckpt_path, map_location=a.device, weights_only=False)
        print(f"[{name}] resuming from checkpoint at step {ck['step']}", flush=True)

    desc_vocab = a.vocab if a.vocab != "none" else "easy"
    n_params = sum(p.numel() for p in q.parameters() if p.requires_grad)
    cfg = dict(vars(a), run=name, agent_spec=spec, git_commit=git_commit(),
               machine=socket.gethostname(), platform=platform.platform(),
               python=sys.version.split()[0], torch=torch.__version__,
               q_params=n_params, start_time=time.strftime("%Y-%m-%dT%H:%M:%S"), end_time=None)
    if ck is not None:
        old = ck["cfg"]
        changed = {k: (old.get(k), v) for k, v in vars(a).items() if k in old and old.get(k) != v}
        cfg["start_time"] = old["start_time"]
        cfg["resumes"] = old.get("resumes", []) + [dict(step=ck["step"], time=time.strftime("%Y-%m-%dT%H:%M:%S"),
                                                        changed_args={k: list(v) for k, v in changed.items()})]
    with open(os.path.join(rdir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    off = lambda k: ck["log_offsets"][k] if ck is not None else None
    ep_log = CsvLog(os.path.join(rdir, "train_episodes.csv"),
                    ["global_step", "episode", "ext_return", "int_return_raw", "int_return_scaled",
                     "length", "success", "epsilon", "n_events_episode", "new_events_run",
                     "key_step", "door_step", "distinct_cells", "int_norm_return", "int_nonzero_steps"], off("ep"))
    st_log = CsvLog(os.path.join(rdir, "train_stats.csv"),
                    ["global_step", "td_loss", "q_mean", "rnd_loss", "int_raw_mean", "int_raw_std",
                     "int_raw_max", "int_scale", "sps", "td_loss_std", "q_std", "q_max", "q_min",
                     "target_mean", "int_norm_mean", "int_norm_max", "epsilon", "episodes", "buffer_fill"], off("st"))
    ev_log = CsvLog(os.path.join(rdir, "eval.csv"),
                    ["global_step", "success_rate", "mean_return", "mean_length", "n_episodes"], off("ev"))
    eve_log = CsvLog(os.path.join(rdir, "eval_episodes.csv"),
                     ["global_step", "eval_episode", "env_seed", "success", "ext_return", "length",
                      "key_step", "door_step", "distinct_cells"], off("eve"))
    cov_log = CsvLog(os.path.join(rdir, "coverage.csv"),
                     ["global_step", "distinct_states", "distinct_events", "distinct_scenes", "visit_entropy"], off("cov"))
    fs_log = CsvLog(os.path.join(rdir, "events_first_seen.csv"),
                    ["event_id", "event_key", "description", "global_step", "episode"], off("fs"))

    buf = Replay(a.buffer_size)
    nq = deque()
    tracker = EventTracker()
    states_seen, events_seen, scenes_seen = set(), set(), set()
    visits = np.zeros((a.size, a.size), np.int64)
    visit_snaps, visit_steps = [], []

    def log_eval(step):
        rows = []
        sr, mr, ml = evaluate(q, a, step, rows)
        for row in rows:
            eve_log.write(**row)
        ev_log.write(global_step=step, success_rate=sr, mean_return=mr, mean_length=ml,
                     n_episodes=a.eval_episodes)
        return sr

    def log_cov(step):
        p = visits.ravel() / max(visits.sum(), 1)
        p = p[p > 0]
        cov_log.write(global_step=step, distinct_states=len(states_seen), distinct_events=len(events_seen),
                      distinct_scenes=len(scenes_seen), visit_entropy=float(-(p * np.log(p)).sum()))

    start, episode, wall_before = 1, 0, 0.0
    if ck is None:
        obs, _ = env.reset(seed=a.seed)
    else:
        q.load_state_dict(ck["q"])
        qt.load_state_dict(ck["qt"])
        opt.load_state_dict(ck["opt"])
        if noveld:
            noveld = ck["noveld"]
        if ck["buffer"] is not None:
            buf.__dict__.update(ck["buffer"])
        rng = ck["rng"]
        random.setstate(ck["py_random"])
        np.random.set_state(ck["np_random"])
        torch.set_rng_state(ck["torch_random"])
        states_seen, events_seen, scenes_seen = ck["states_seen"], ck["events_seen"], ck["scenes_seen"]
        visits, visit_snaps, visit_steps = ck["visits"], ck["visit_snaps"], ck["visit_steps"]
        start, episode, wall_before = ck["step"] + 1, ck["episode"], ck["wall_seconds"]
        # the environment itself is not saved: the interrupted episode is dropped and a fresh one starts
        obs, _ = env.reset(seed=a.seed * 7919 + ck["step"])
    o = obs_tuple(obs, env)
    if noveld:
        noveld.reset_episode()
    ep_ext, ep_raw, ep_scaled, ep_len, ep_events, ep_new = 0.0, 0.0, 0.0, 0, set(), 0
    ep_key, ep_door, ep_cells, ep_norm, ep_nz = -1, -1, set(), 0.0, 0
    td_hist, q_hist, raw_hist = [], [], []
    qmax_hist, qmin_hist, qstd_hist, tgt_hist, norm_hist = [], [], [], [], []
    t0, last_t, last_step = time.time() - wall_before, time.time(), start - 1
    if ck is None:
        log_eval(0)
        log_cov(0)
    del ck

    def save_ckpt(step):
        os.makedirs(os.path.join(rdir, "ckpts"), exist_ok=True)
        torch.save({"q": q.state_dict(), "step": step}, os.path.join(rdir, "ckpts", f"q_{step:07d}.pt"))
        state = dict(step=step, episode=episode, wall_seconds=time.time() - t0, cfg=cfg,
                     q=q.state_dict(), qt=qt.state_dict(), opt=opt.state_dict(), noveld=noveld,
                     buffer=None if a.no_ckpt_buffer else dict(buf.__dict__),
                     rng=rng, py_random=random.getstate(), np_random=np.random.get_state(),
                     torch_random=torch.get_rng_state(),
                     states_seen=states_seen, events_seen=events_seen, scenes_seen=scenes_seen,
                     visits=visits, visit_snaps=visit_snaps, visit_steps=visit_steps,
                     log_offsets=dict(ep=ep_log.tell(), st=st_log.tell(), ev=ev_log.tell(), eve=eve_log.tell(),
                                      cov=cov_log.tell(), fs=fs_log.tell()))
        tmp = ckpt_path + ".tmp"
        for attempt in range(5):  # OneDrive / antivirus can briefly lock files on Windows
            try:
                torch.save(state, tmp)
                os.replace(tmp, ckpt_path)
                return
            except OSError as e:
                err = e
                time.sleep(2 + 2 * attempt)
        print(f"[{name}] WARNING: checkpoint at step {step} not saved ({err}); training continues", flush=True)

    for step in range(start, a.total_steps + 1):
        eps = max(a.eps_end, a.eps_start - (a.eps_start - a.eps_end) * step / (a.eps_frac * a.total_steps))
        action = act(q, o, eps, rng, device=a.device)
        tracker.before(env)
        obs, r, term, trunc, _ = env.step(action)
        events = tracker.after(env, action, obs["image"], term, r)
        no = obs_tuple(obs, env)
        sk = state_key(env)

        raw = norm = 0.0
        if intr == "state":
            raw, norm = noveld.step([sk], state_vector(env)[None])
        elif intr in ("lang", "eventid"):
            raw, norm = noveld.step(events, ev_x[events] if events else None)
        total_r = r + a.beta * norm
        nq.append((o, action, total_r))
        if term or trunc:
            while nq:  # flush: shorter returns at the end of the episode
                buf.add(nq[0][0], nq[0][1], sum(a.gamma ** i * x[2] for i, x in enumerate(nq)), no,
                        0.0 if term else a.gamma ** len(nq))
                nq.popleft()
        elif len(nq) == a.n_step:
            buf.add(nq[0][0], nq[0][1], sum(a.gamma ** i * x[2] for i, x in enumerate(nq)), no,
                    a.gamma ** a.n_step)
            nq.popleft()

        # coverage bookkeeping
        states_seen.add(sk)
        visits[sk[0], sk[1]] += 1
        scenes_seen.add(scene_phrase_ids(no[0], no[2]))
        for e in events:
            ep_events.add(e)
            if e not in events_seen:
                events_seen.add(e)
                ep_new += 1
                fs_log.write(event_id=e, event_key="|".join(x for x in V.EVENTS[e] if x),
                             description=V.render_event(V.EVENTS[e], desc_vocab),
                             global_step=step, episode=episode)
        ep_ext += r
        ep_raw += raw
        ep_scaled += a.beta * norm
        ep_len += 1
        ep_norm += norm
        ep_nz += int(raw > 0)
        ep_cells.add(tuple(env.agent_pos))
        if ep_key < 0 and KEY_EVENTS.intersection(events):
            ep_key = ep_len
        if ep_door < 0 and DOOR_EVENTS.intersection(events):
            ep_door = ep_len
        raw_hist.append(raw)
        norm_hist.append(norm)
        o = no

        if term or trunc:
            ep_log.write(global_step=step, episode=episode, ext_return=ep_ext, int_return_raw=ep_raw,
                         int_return_scaled=ep_scaled, length=ep_len, success=int(ep_ext > 0),
                         epsilon=eps, n_events_episode=len(ep_events), new_events_run=ep_new,
                         key_step=ep_key, door_step=ep_door, distinct_cells=len(ep_cells),
                         int_norm_return=ep_norm, int_nonzero_steps=ep_nz)
            episode += 1
            obs, _ = env.reset()
            o = obs_tuple(obs, env)
            if noveld:
                noveld.reset_episode()
            ep_ext = ep_raw = ep_scaled = 0.0
            ep_len, ep_events, ep_new = 0, set(), 0
            ep_key, ep_door, ep_cells, ep_norm, ep_nz = -1, -1, set(), 0.0, 0

        # learning
        if step > a.learning_starts and step % a.train_freq == 0:
            img, d, c, ac, rw, nimg, nd, nc, dn = (t.to(a.device) for t in buf.sample(rng, a.batch_size))
            with torch.no_grad():
                na = q(nimg, nd, nc).argmax(1, keepdim=True)
                target = rw + dn * qt(nimg, nd, nc).gather(1, na).squeeze(1)
            qs = q(img, d, c).gather(1, ac[:, None]).squeeze(1)
            loss = F.smooth_l1_loss(qs, target)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(q.parameters(), a.grad_clip)
            opt.step()
            td_hist.append(loss.item())
            q_hist.append(qs.mean().item())
            qd = qs.detach()
            qmax_hist.append(qd.max().item())
            qmin_hist.append(qd.min().item())
            qstd_hist.append(qd.std().item())
            tgt_hist.append(target.mean().item())
        if step % a.target_update == 0:
            qt.load_state_dict(q.state_dict())

        if step % a.stats_every == 0:
            now = time.time()
            rh = np.array(raw_hist) if raw_hist else np.zeros(1)
            st_log.write(global_step=step,
                         td_loss=np.mean(td_hist) if td_hist else float("nan"),
                         q_mean=np.mean(q_hist) if q_hist else float("nan"),
                         rnd_loss=noveld.last_loss if noveld else float("nan"),
                         int_raw_mean=float(rh.mean()), int_raw_std=float(rh.std()), int_raw_max=float(rh.max()),
                         int_scale=noveld.scale if noveld else float("nan"),
                         sps=(step - last_step) / max(now - last_t, 1e-9),
                         td_loss_std=np.std(td_hist) if td_hist else float("nan"),
                         q_std=np.mean(qstd_hist) if qstd_hist else float("nan"),
                         q_max=np.max(qmax_hist) if qmax_hist else float("nan"),
                         q_min=np.min(qmin_hist) if qmin_hist else float("nan"),
                         target_mean=np.mean(tgt_hist) if tgt_hist else float("nan"),
                         int_norm_mean=float(np.mean(norm_hist)) if norm_hist else 0.0,
                         int_norm_max=float(np.max(norm_hist)) if norm_hist else 0.0,
                         epsilon=eps, episodes=episode, buffer_fill=buf.n if buf.full else buf.i)
            td_hist, q_hist, raw_hist = [], [], []
            qmax_hist, qmin_hist, qstd_hist, tgt_hist, norm_hist = [], [], [], [], []
            last_t, last_step = now, step
        if step % a.eval_every == 0:
            sr = log_eval(step)
            log_cov(step)
            el = time.time() - t0
            print(f"[{name}] step {step}/{a.total_steps} eval_success {sr:.2f} "
                  f"states {len(states_seen)} events {len(events_seen)} "
                  f"{step / el:.0f} sps, eta {(a.total_steps - step) * el / step / 60:.1f} min", flush=True)
        if step % a.visit_snapshot_every == 0:
            visit_snaps.append(visits.copy())
            visit_steps.append(step)
        if a.ckpt_every and step % a.ckpt_every == 0 and step < a.total_steps:
            save_ckpt(step)

    if a.total_steps % a.eval_every:
        log_eval(a.total_steps)
        log_cov(a.total_steps)
    visit_snaps.append(visits.copy())
    visit_steps.append(a.total_steps)
    np.save(os.path.join(rdir, "visit_counts.npy"), np.stack(visit_snaps))
    np.save(os.path.join(rdir, "visit_counts_steps.npy"), np.array(visit_steps))
    torch.save({"q": q.state_dict(), "rnd": noveld.rnd.state_dict() if noveld else None},
               os.path.join(rdir, "model_final.pt"))
    if a.ckpt_every:
        save_ckpt(a.total_steps)  # lets a finished run be extended: --force --total-steps N
    for lg in (ep_log, st_log, ev_log, eve_log, cov_log, fs_log):
        lg.close()
    cfg["end_time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    cfg["wall_seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(rdir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    open(os.path.join(rdir, "done"), "w").close()
    print(f"[{name}] finished in {cfg['wall_seconds'] / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
