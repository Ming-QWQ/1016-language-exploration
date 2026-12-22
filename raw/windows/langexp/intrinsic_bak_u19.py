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
