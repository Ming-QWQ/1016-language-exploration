"""NovelD intrinsic rewards with RND novelty, shared by agents B, D, E and E2.

One rule for every agent, only the input x differs:
  B, D : x = CLIP embedding of each event description emitted this step
  E2   : x = one-hot event id (same events, no language)
  E    : x = one-hot symbolic state (cell, direction, carried object, door)

At each step the agent observes a set of items (events, or one state).
  N(x)        = RND prediction error
  r_raw       = sum over items first seen in this episode of max(N(x) - alpha * N_prev, 0)
  N_prev      = max N over the items of the previous step (0 if none)
With one state per step (agent E) this is exactly NovelD:
  max(N(s_{t+1}) - alpha N(s_t), 0) * 1[first visit of s_{t+1} in the episode].
GUESS: with several events per step we sum over the new ones and use the max
novelty as N_prev; Mu et al. (2022) do not pin this down for multi-event steps.

Scale matching (--int-norm):
  episode (default): r_norm = r_raw / m, where m is the mean per-episode sum of
            r_raw over all finished episodes so far. Every agent then gets the
            same expected bonus per episode (beta), whether its bonus is sparse
            (B: a few events) or dense (E: every new cell). Chosen after the
            smoke test showed std-matching gave E ~15x more bonus per episode.
  std     : r_norm = r_raw / sigma, sigma = running std of r_raw per step.
The agent receives beta * r_norm (clipped to [0, clip]).
"""
from __future__ import annotations

import numpy as np
import torch

from .models import RND


class RunningStd:
    def __init__(self):
        self.n, self.mean, self.m2 = 0, 0.0, 0.0

    def update(self, x: float):
        self.n += 1
        d = x - self.mean
        self.mean += d / self.n
        self.m2 += d * (x - self.mean)

    @property
    def std(self) -> float:
        return float(np.sqrt(self.m2 / self.n)) if self.n > 1 else 1.0


class NovelD:
    def __init__(self, in_dim: int, alpha: float = 0.5, lr: float = 1e-4,
                 update_every: int = 16, max_batch: int = 256, clip: float = 10.0, seed: int = 0,
                 norm: str = "episode", max_steps: int = 200, window: int = 0):
        torch.manual_seed(seed)
        self.rnd = RND(in_dim)
        self.opt = torch.optim.Adam(self.rnd.predictor.parameters(), lr=lr)
        self.alpha, self.update_every, self.max_batch, self.clip = alpha, update_every, max_batch, clip
        self.rs = RunningStd()
        self.norm, self.max_steps = norm, max_steps
        self.window, self.recent = window, []  # window > 0: normalise by the mean raw sum of the last `window` episodes
        self.ep_raw, self.ep_sum_total, self.n_eps = 0.0, 0.0, 0
        self.pending: list[np.ndarray] = []
        self.steps = 0
        self.last_loss = float("nan")
        self.rng = np.random.default_rng(seed)
        self.reset_episode()

    def reset_episode(self):
        if getattr(self, "ep_raw", None) is not None and getattr(self, "steps", 0) > 0:
            self.ep_sum_total += self.ep_raw
            if getattr(self, "window", 0):
                self.recent = (self.recent + [self.ep_raw])[-self.window:]
            self.n_eps += 1
        self.ep_raw = 0.0
        self.seen = set()
        self.prev_n = 0.0

    @torch.no_grad()
    def novelty(self, xs: np.ndarray) -> np.ndarray:
        return self.rnd(torch.as_tensor(xs, dtype=torch.float32)).numpy()

    def step(self, keys: list, xs: np.ndarray | None) -> tuple[float, float]:
        """Return (raw, normalised) intrinsic reward for this step."""
        raw = 0.0
        if keys:
            n = self.novelty(xs)
            for k, nk in zip(keys, n):
                if k not in self.seen:
                    raw += max(float(nk) - self.alpha * self.prev_n, 0.0)
                    self.seen.add(k)
            self.prev_n = float(n.max())
            self.pending.append(xs)
        else:
            self.prev_n = 0.0
        self.rs.update(raw)
        self.steps += 1
        if self.steps % self.update_every == 0 and self.pending:
            self._train()
        self.ep_raw += raw
        norm = min(raw / max(self.scale, 1e-8), self.clip)
        return raw, norm

    @property
    def scale(self) -> float:
        if self.norm == "std":
            return self.rs.std
        if getattr(self, "window", 0) and self.recent:
            return float(np.mean(self.recent))
        if self.n_eps > 0:
            return self.ep_sum_total / self.n_eps
        return self.rs.mean * self.max_steps  # before the first episode ends

    def _train(self):
        x = np.concatenate(self.pending)
        self.pending = []
        if len(x) > self.max_batch:
            x = x[self.rng.choice(len(x), self.max_batch, replace=False)]
        loss = self.rnd(torch.as_tensor(x, dtype=torch.float32)).mean()
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.last_loss = float(loss.detach())


# ---------------------------------------------------------------- official-NovelD state novelty (agents E, BE)
# Follows tianjunz/NovelD (src/models.py, src/algos/bebold.py, src/utils.py), the state term that
# Mu et al. (2022) keep unchanged in L-NovelD:
#   * input: the agent's 7x7x3 partial observation (raw integer codes as floats);
#   * a fixed, never-trained conv encoder (MinigridStateEmbeddingNet: 3x3 conv 32 s1, 3x3 conv 128 s2,
#     3x3 conv 512 s2, ELU, fc 2048-1024-1024 ReLU, orthogonal init) -> 1024-d;
#   * RND target MLP 1024-128-128-128-128 (fixed), predictor MLP 1024-1024-1024-128-128-128 (trained, Adam 1e-4,
#     loss = mean L2 norm, grad-norm clip 40);
#   * novelty N = L2 norm of predictor - target;
#   * bonus = max(N(o_t+1) - scale_fac * N(o_t), 0) * 1[full-grid observation first seen this episode].
# Differences kept from our setup: bonus is normalised by the last-N-episode mean and multiplied by beta (0.2),
# and the predictor is trained every 16 env steps on the observations seen since (not per IMPALA batch).
import torch.nn as nn


def _orth(m, gain):
    nn.init.orthogonal_(m.weight.data, gain=gain)
    nn.init.constant_(m.bias.data, 0)
    return m


class _StateEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        g = nn.init.calculate_gain("relu")
        self.feat_extract = nn.Sequential(
            _orth(nn.Conv2d(3, 32, 3, stride=1, padding=1), g), nn.ELU(),
            _orth(nn.Conv2d(32, 128, 3, stride=2, padding=1), g), nn.ELU(),
            _orth(nn.Conv2d(128, 512, 3, stride=2, padding=1), g), nn.ELU())
        self.fc = nn.Sequential(_orth(nn.Linear(2048, 1024), g), nn.ReLU(), _orth(nn.Linear(1024, 1024), g), nn.ReLU())

    def forward(self, x):  # x [N,7,7,3] raw codes
        x = self.feat_extract(x.float().permute(0, 3, 1, 2))
        return self.fc(x.reshape(x.shape[0], -1))


class NovelDObs(NovelD):
    def __init__(self, scale_fac: float = 0.5, lr: float = 1e-4, update_every: int = 16, clip: float = 10.0,
                 seed: int = 0, max_steps: int = 200, window: int = 0, max_batch: int = 256):
        super().__init__(1, scale_fac, lr, update_every, max_batch, clip, seed, "episode", max_steps, window)
        torch.manual_seed(seed)
        self.enc = _StateEncoder()
        self.target = nn.Sequential(nn.Linear(1024, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(),
                                    nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 128))
        self.predictor = nn.Sequential(nn.Linear(1024, 1024), nn.ReLU(), nn.Linear(1024, 1024), nn.ReLU(),
                                       nn.Linear(1024, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(),
                                       nn.Linear(128, 128))
        for p in list(self.enc.parameters()) + list(self.target.parameters()):
            p.requires_grad_(False)
        self.rnd = None
        self.opt = torch.optim.Adam(self.predictor.parameters(), lr=lr)

    def _err(self, xs):
        e = self.enc(torch.as_tensor(np.asarray(xs)))
        return torch.norm(self.predictor(e) - self.target(e), dim=1, p=2)

    @torch.no_grad()
    def novelty(self, xs: np.ndarray) -> np.ndarray:
        return self._err(xs).numpy()

    def start_episode(self, key, x):
        """Call after reset_episode(): the first observation counts as seen and sets N_prev (as in the official code)."""
        self.seen.add(key)
        self.prev_n = float(self.novelty(np.asarray(x)[None])[0])

    def _train(self):
        x = np.concatenate(self.pending)
        self.pending = []
        if len(x) > self.max_batch:
            x = x[self.rng.choice(len(x), self.max_batch, replace=False)]
        loss = self._err(x).mean()
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.predictor.parameters(), 40.0)
        self.opt.step()
        self.last_loss = float(loss.detach())


def full_obs_key(env) -> bytes:
    """Episodic-count key = the full grid observation (MiniGrid FullyObsWrapper encoding: agent cell = [10, 0, dir])."""
    g = env.grid.encode()
    x, y = env.agent_pos
    g[x, y] = np.array([10, 0, env.agent_dir], dtype=g.dtype)
    return g.tobytes()
