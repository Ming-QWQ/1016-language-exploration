"""Q network (with optional frozen language branch) and RND novelty networks."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import vocab as V
from .env import ENT_LUT, RD_LUT


def _carry_feature_table() -> torch.Tensor:
    """carry_code (0..18) -> [type one-hot (4: none/key/ball/box), colour one-hot (6)]."""
    t = torch.zeros(19, 10)
    t[0, 0] = 1
    for c in range(1, 19):
        t[c, 1 + (c - 1) // 6] = 1
        t[c, 4 + (c - 1) % 6] = 1
    return t


class QNet(nn.Module):
    """Spatial encoder (78-d) [+ language branch (64-d)] -> MLP 256-256 -> Q values.

    lang_table: (N_PHRASES, 512) embeddings of the scene phrases, or None.
    The scene embedding is the mean of the phrase embeddings of every object in
    view plus the "carrying ..." phrase, L2-normalised, then Linear(512->64)+ReLU.
    It is computed from the same symbolic observation, so the language branch
    gets no information the spatial branch does not already have.
    """

    def __init__(self, n_actions: int = 7, lang_table: np.ndarray | None = None):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, 2), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 2), nn.ReLU(),
            nn.Conv2d(32, 64, 2), nn.ReLU(), nn.Flatten())
        self.register_buffer("carry_feat", _carry_feature_table())
        in_dim = 64 + 4 + 10
        self.use_lang = lang_table is not None
        if self.use_lang:
            tab = torch.as_tensor(lang_table, dtype=torch.float32)
            self.pad = tab.shape[0]
            tab = torch.cat([tab, torch.zeros(1, tab.shape[1])])
            self.bag = nn.EmbeddingBag.from_pretrained(tab, freeze=True, mode="mean", padding_idx=self.pad)
            self.lang = nn.Linear(tab.shape[1], 64)
            self.register_buffer("ent_lut", torch.as_tensor(ENT_LUT))
            self.register_buffer("rd_lut", torch.as_tensor(RD_LUT))
            in_dim += 64
        self.head = nn.Sequential(
            nn.Linear(in_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, n_actions))

    def phrase_ids(self, img: torch.Tensor, carry: torch.Tensor) -> torch.Tensor:
        img = img.long()
        ent = self.ent_lut[img[..., 0], img[..., 1], img[..., 2].clamp(max=2)]  # (B,7,7)
        rd = self.rd_lut.unsqueeze(0).expand_as(ent)
        pid = torch.where((ent >= 0) & (rd >= 0), ent * V.N_RD + rd, torch.full_like(ent, self.pad))
        pid = pid.flatten(1)
        any_obj = (pid != self.pad).any(1)
        nothing = torch.where(any_obj, torch.full_like(carry, self.pad), torch.full_like(carry, V.NOTHING_PHRASE))
        carry_pid = V.CARRY_NONE_PHRASE + carry
        return torch.cat([pid, nothing.unsqueeze(1), carry_pid.unsqueeze(1)], 1)

    def forward(self, img: torch.Tensor, direction: torch.Tensor, carry: torch.Tensor) -> torch.Tensor:
        x = self.conv(img.float().permute(0, 3, 1, 2))
        feats = [x, F.one_hot(direction.long(), 4).float(), self.carry_feat[carry.long()]]
        if self.use_lang:
            e = self.bag(self.phrase_ids(img, carry.long()))
            e = F.normalize(e, dim=-1)
            feats.append(F.relu(self.lang(e)))
        return self.head(torch.cat(feats, 1))


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o))


class RND(nn.Module):
    """Random network distillation: N(x) = mean squared error of predictor vs fixed target."""

    def __init__(self, in_dim: int, hidden: int = 128, out: int = 64):
        super().__init__()
        self.target = mlp(in_dim, hidden, out)
        self.predictor = mlp(in_dim, hidden, out)
        for p in self.target.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((self.predictor(x) - self.target(x)) ** 2).mean(-1)
