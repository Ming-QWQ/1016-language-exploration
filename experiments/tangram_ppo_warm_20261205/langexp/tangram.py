"""Tangram-key task (step 3 of the tangram plan): pick the key the instruction describes.

Environment (6x6 MiniGrid room, no other objects): each episode places 2-3 keys,
each carrying one of the 6 easy KiloGram tangrams. The instruction is the CLIP
text vector of the target tangram's description; with --alpha the vector is
noised with the human-fitted description noise (keyfeas/tangram_keys.py).
Picking up the target key: reward 1 - 0.9 t / T, episode ends. Picking up any
other key: reward 0, episode ends (counted as a wrong pick). Time out: 0.

What the agent sees
  * the 7x7 egocentric MiniGrid image with the colour channel removed;
  * for every key cell, the CLIP image vector of that key's tangram, put
    through a fixed random projection 512 -> 32 (same projection for text);
  * the projected instruction vector, tiled over the 7x7 map.
Internally each tangram is drawn as a key of its own MiniGrid colour; the
network maps that colour to the tangram's image vector and never sees the
colour itself, so tangram identity is available only through CLIP.

    python -m langexp.tangram --keys keyfeas_out/tangram/tangram_keys.npz --seed 0 --out runs_tangram
"""
from __future__ import annotations

import argparse
from collections import deque
import csv
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from minigrid.core.constants import COLOR_NAMES, COLOR_TO_IDX, IDX_TO_COLOR, OBJECT_TO_IDX
from minigrid.core.grid import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.roomgrid import RoomGrid
from minigrid.core.world_object import Ball, Box, Key
from minigrid.minigrid_env import MiniGridEnv

PROJ_DIM = 32
KEY_IDX = OBJECT_TO_IDX["key"]
# observed colour index -> tangram index (tangram i is drawn as COLOR_NAMES[i])
TANGRAM_OF_COLOR = np.array([COLOR_NAMES.index(IDX_TO_COLOR[c]) for c in range(len(COLOR_NAMES))])
N_TANGRAMS = 6
N_EVENTS = 2 * N_TANGRAMS          # saw i, picked up i
NOTHING_PHRASE = N_TANGRAMS * 6     # phrase id = tangram * 6 + region_dist
# rooms layout extras: distractor kind = (ball 0 / box 1) * 6 + observed colour index
BALL_IDX, BOX_IDX = OBJECT_TO_IDX["ball"], OBJECT_TO_IDX["box"]
EV_DISTRACTOR = 2 * N_TANGRAMS      # 12..23 "you saw a {colour} {ball|box}"
EV_ROOM = EV_DISTRACTOR + 12        # 24.. "you entered the {pos} room"
DISTRACTOR_PHRASE0 = NOTHING_PHRASE + 1  # 37 + kind * 6 + region_dist
DOOR_IDX = OBJECT_TO_IDX["door"]
DOOR_PHRASE0 = DISTRACTOR_PHRASE0 + 12 * 6  # 109 + region_dist: "a door {near|far}, {region}"


def visible_distractors(img: np.ndarray) -> list:
    rd = _rd_lut()
    o = img[..., 0]
    m = ((o == BALL_IDX) | (o == BOX_IDX)) & (rd >= 0)
    return sorted(set(int(EV_DISTRACTOR + (o[x, y] - BALL_IDX) * 6 + img[x, y, 1]) for x, y in zip(*np.nonzero(m))))


def room_of(env) -> int:
    x, y = env.agent_pos
    k = env.room_size - 1
    return int(min(y // k, env.num_rows - 1) * env.num_cols + min(x // k, env.num_cols - 1))

# Agents, as in the DoorKey study:  intrinsic reward source / language state branch
LANG = ("lang", "lang+state")
AGENTS = {"A": (None, None), "B": ("lang", None), "C": (None, "clip"), "Cp": (None, "random"), "D": ("lang", "clip"),
          "E2": ("eventid", None), "E": ("state", None), "BE": ("lang+state", None)}
# E: NovelD on the raw symbolic state (agent cell x direction, one-hot), the non-language baseline of Mu et al. (2022);
#    E2 is then the ablation that keeps language's abstraction (event ids) but drops the text embedding.


def _rd_lut():
    from .env import RD_LUT
    return RD_LUT


def visible_tangrams(img: np.ndarray) -> list:
    rd = _rd_lut()
    m = (img[..., 0] == KEY_IDX) & (rd >= 0)
    return sorted(set(int(TANGRAM_OF_COLOR[c]) for c in img[..., 1][m]))


# ------------------------------------------------------------------ instruction noise
class Instructions:
    def __init__(self, keys_npz: str, alpha: float | None, iso: bool, seed: int, mode: str = "calibrated",
                 frac: float = 1.0, proj_dim: int = PROJ_DIM):
        z = np.load(keys_npz, allow_pickle=True)
        self.clean = z["clean_text_vecs"].astype(np.float64)
        self.images = z["image_vecs"].astype(np.float64)
        self.names = list(z["modal"])
        self.easy = dict(U=z["easy_U"], L=z["easy_L"], floor=float(z["easy_floor"]), tr=float(z["easy_tr"]))
        self.hard = dict(U=z["hard_U"], L=z["hard_L"], floor=float(z["hard_floor"]), tr=float(z["hard_tr"]))
        self.alpha, self.iso, self.mode = alpha, iso, mode
        if mode == "calibrated" and alpha is not None:
            # direction: easy-group human covariance; strength interpolated (log scale) between the scales
            # that reproduce human decoding of easy (alpha 0) and hard (alpha 1) descriptions
            sc = float(np.exp((1 - alpha) * np.log(float(z["calib_scale_easy"]))
                              + alpha * np.log(float(z["calib_scale_hard"])))) * frac  # frac < 1: weaker than human
            self.cal = dict(U=self.easy["U"], L=self.easy["L"] * sc, floor=self.easy["floor"] * sc,
                            tr=self.easy["tr"] * sc)
            self.scale = sc
        self.rng = np.random.default_rng(seed + 12345)
        d = self.clean.shape[1]
        P = np.random.default_rng(2022).normal(size=(d, proj_dim)) / np.sqrt(proj_dim)
        self.P = P  # ONE matrix for instruction text and key images, fixed across runs (--proj-dim sets its width)

    def project(self, v):
        return (np.asarray(v) @ self.P).astype(np.float32)

    def sample_raw(self, target: int, rng=None) -> np.ndarray:
        mu = self.clean[target]
        if self.alpha is None:
            return mu
        rng = self.rng if rng is None else rng
        d = len(mu)
        parts = ([(1.0, self.cal)] if self.mode == "calibrated"
                 else [(1 - self.alpha, self.easy), (self.alpha, self.hard)])
        if self.iso:
            tr = sum(w * p["tr"] for w, p in parts)
            eps = rng.normal(size=d) * np.sqrt(tr / d)
        else:
            eps = np.zeros(d)
            for w, p in parts:
                if w > 0:
                    eps += np.sqrt(w) * ((rng.normal(size=len(p["L"])) * np.sqrt(p["L"])) @ p["U"].T
                                         + rng.normal(size=d) * np.sqrt(p["floor"]))
        z = mu + eps
        return z / np.linalg.norm(z)

    def sample(self, target: int, rng=None) -> np.ndarray:
        return self.project(self.sample_raw(target, rng))


# ------------------------------------------------------------------ environment
class TangramKeyEnv(MiniGridEnv):
    def __init__(self, n_tangrams=6, size=6, min_keys=2, max_keys=3, max_steps=100, **kw):
        self.n_tangrams, self.min_keys, self.max_keys = n_tangrams, min_keys, max_keys
        self.target = 0
        self.placed = []
        super().__init__(mission_space=MissionSpace(mission_func=lambda: "pick up the described key"),
                         grid_size=size, max_steps=max_steps, see_through_walls=False, **kw)

    def _gen_grid(self, w, h):
        self.grid = Grid(w, h)
        self.grid.wall_rect(0, 0, w, h)
        k = int(self._rand_int(self.min_keys, self.max_keys + 1))
        ids = self.np_random.choice(self.n_tangrams, size=k, replace=False)
        self.placed = [int(i) for i in ids]
        for i in self.placed:
            self.place_obj(Key(COLOR_NAMES[i]))
        self.target = int(self._rand_elem(self.placed))
        self.place_agent()
        self.mission = "pick up the described key"

    def step(self, action):
        before = self.carrying
        obs, r, term, trunc, info = super().step(action)
        info["wrong"] = False
        if action == self.actions.pickup and before is None and self.carrying is not None:
            got = COLOR_NAMES.index(self.carrying.color)
            term = True
            if got == self.target:
                r = self._reward()
            else:
                r, info["wrong"] = 0.0, True
        return obs, r, term, trunc, info


class TangramCorridorEnv(RoomGrid):
    """Harder-exploration layout modelled on MiniGrid KeyCorridor (Chevalier-Boisvert et al. 2018), the
    benchmark used for language-guided exploration by Mu et al. (NeurIPS 2022) and for NovelD (Zhang et al. 2021).
    3 columns of rooms: the middle column is one corridor, each side room opens onto it through a door.
    Doors start OPEN (the 4-action agent cannot toggle), so the difficulty is only search: keys sit in
    distinct side rooms, out of view from the corridor; the agent starts in a random corridor cell.
    Same rules as TangramKeyEnv: pick the described key, a wrong key ends the episode with 0 reward."""

    def __init__(self, n_tangrams=6, room_size=5, num_rows=3, min_keys=2, max_keys=3, max_steps=200, **kw):
        self.n_tangrams, self.min_keys, self.max_keys = n_tangrams, min_keys, max_keys
        self.target, self.placed = 0, []
        super().__init__(room_size=room_size, num_rows=num_rows, num_cols=3, max_steps=max_steps,
                         mission_space=MissionSpace(mission_func=lambda: "pick up the described key"), **kw)

    def _gen_grid(self, w, h):
        super()._gen_grid(w, h)
        for j in range(1, self.num_rows):  # open the corridor (middle column) vertically
            self.remove_wall(1, j, 3)
        for j in range(self.num_rows):  # one open door from every side room onto the corridor
            for i, side in ((0, 0), (2, 2)):
                door, _ = self.add_door(1, j, side)
                door.is_open = True
        k = int(self._rand_int(self.min_keys, self.max_keys + 1))
        rooms = [(i, j) for i in (0, 2) for j in range(self.num_rows)]
        pick = self.np_random.choice(len(rooms), size=k, replace=False)
        ids = self.np_random.choice(self.n_tangrams, size=k, replace=False)
        self.placed = [int(t) for t in ids]
        for t, r in zip(self.placed, pick):
            i, j = rooms[int(r)]
            self.place_in_room(i, j, Key(COLOR_NAMES[t]))
        self.target = int(self._rand_elem(self.placed))
        self.place_agent(1, int(self._rand_int(0, self.num_rows)))
        self.mission = "pick up the described key"

    def step(self, action):
        before = self.carrying
        obs, r, term, trunc, info = super().step(action)
        info["wrong"] = False
        if action == self.actions.pickup and before is None and self.carrying is not None:
            got = COLOR_NAMES.index(self.carrying.color)
            term = True
            if got == self.target:
                r = self._reward()
            else:
                r, info["wrong"] = 0.0, True
        return obs, r, term, trunc, info


class TangramRoomsEnv(RoomGrid):
    """Four-rooms style layout (Sutton, Precup & Singh 1999; MiniGrid FourRooms): a rows x cols grid of
    rooms, each wall between neighbouring rooms has one open doorway. Keys sit in distinct rooms, the
    agent starts in a random room, so the target is usually out of view at the start but every room is
    reachable in a few steps. Same rules as TangramKeyEnv."""

    def __init__(self, n_tangrams=6, room_size=5, num_rows=2, num_cols=2, min_keys=2, max_keys=3, max_steps=150,
                 n_distractors=0, **kw):
        self.n_tangrams, self.min_keys, self.max_keys = n_tangrams, min_keys, max_keys
        self.n_distractors = n_distractors
        self.target, self.placed = 0, []
        super().__init__(room_size=room_size, num_rows=num_rows, num_cols=num_cols, max_steps=max_steps,
                         mission_space=MissionSpace(mission_func=lambda: "pick up the described key"), **kw)

    def _gen_grid(self, w, h):
        for _ in range(100):  # redraw until every key is reachable without passing another object
            self._gen_once(w, h)
            if self._keys_reachable():
                return
        raise RuntimeError("could not generate a layout with all keys reachable")

    def _keys_reachable(self):
        start = tuple(self.agent_pos)
        seen, todo, found = {start}, [start], 0
        while todo:
            x, y = todo.pop()
            for q in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if q in seen:
                    continue
                seen.add(q)
                o = self.grid.get(*q)
                if o is not None and o.type == "key":
                    found += 1
                elif o is None or o.can_overlap():
                    todo.append(q)
        return found == len(self.placed)

    def _gen_once(self, w, h):
        RoomGrid._gen_grid(self, w, h)
        for i in range(self.num_cols):
            for j in range(self.num_rows):
                if i + 1 < self.num_cols:
                    self.add_door(i, j, 0)[0].is_open = True
                if j + 1 < self.num_rows:
                    self.add_door(i, j, 1)[0].is_open = True
        k = int(self._rand_int(self.min_keys, self.max_keys + 1))
        rooms = [(i, j) for i in range(self.num_cols) for j in range(self.num_rows)]
        pick = self.np_random.choice(len(rooms), size=k, replace=False)
        ids = self.np_random.choice(self.n_tangrams, size=k, replace=False)
        self.placed = [int(t) for t in ids]
        doors = [(x, y) for x in range(w) for y in range(h)
                 if (o := self.grid.get(x, y)) is not None and o.type == "door"]
        near_door = lambda env, pos: any(abs(pos[0] - dx) + abs(pos[1] - dy) <= 1 for dx, dy in doors)
        for t, r in zip(self.placed, pick):
            i, j = rooms[int(r)]
            room = self.get_room(i, j)
            self.place_obj(Key(COLOR_NAMES[t]), room.top, room.size, reject_fn=near_door, max_tries=1000)
        self.target = int(self._rand_elem(self.placed))
        # task-irrelevant balls / boxes, random colour; at most 2 per room (or n/rooms rounded up when more)
        # and never next to a doorway, so they never block a passage; layouts with unreachable keys are redrawn
        count = {r: 0 for r in rooms}
        cap = max(2, -(-self.n_distractors // len(rooms)))  # 2 per room up to 8 distractors, else spread evenly
        for _ in range(self.n_distractors):
            cls = Ball if self._rand_int(0, 2) == 0 else Box
            free = [r for r in rooms if count[r] < cap]
            i, j = free[int(self._rand_int(0, len(free)))]
            count[(i, j)] += 1
            room = self.get_room(i, j)
            self.place_obj(cls(COLOR_NAMES[int(self._rand_int(0, len(COLOR_NAMES)))]),
                           room.top, room.size, reject_fn=near_door, max_tries=1000)
        ri = int(self._rand_int(0, len(rooms)))
        self.place_agent(*rooms[ri])
        self.mission = "pick up the described key"

    step = None  # replaced below


def _key_step(self, action):
    before = self.carrying
    obs, r, term, trunc, info = RoomGrid.step(self, action)
    info["wrong"] = False
    if self.carrying is not None and self.carrying.type != "key":  # distractors cannot be carried: put it back
        info["touched"] = (self.carrying.type, self.carrying.color)
        fx, fy = self.front_pos
        self.grid.set(fx, fy, self.carrying)
        self.carrying.cur_pos = (fx, fy)
        self.carrying = None
        obs = self.gen_obs()
    info["success"] = False
    if action == self.actions.pickup and before is None and self.carrying is not None:
        got = COLOR_NAMES.index(self.carrying.color)
        pen = getattr(self, "wrong_penalty", None)
        if got == self.target:
            term = True
            r, info["success"] = self._reward(), True
        elif pen is None:  # old rule: a wrong key ends the episode with 0
            term = True
            r, info["wrong"] = 0.0, True
        else:  # --wrong-penalty: -pen, key back where it was, episode goes on
            fx, fy = self.front_pos
            self.grid.set(fx, fy, self.carrying)
            self.carrying.cur_pos = (fx, fy)
            self.carrying = None
            obs = self.gen_obs()
            r, info["wrong"] = -float(pen), True
    return obs, r, term, trunc, info


TangramRoomsEnv.step = _key_step


def make_env(a, n):
    if a.layout == "corridor":
        return TangramCorridorEnv(n, a.room_size, a.rows, a.min_keys, a.max_keys, a.max_steps)
    if a.layout == "rooms":
        e = TangramRoomsEnv(n, a.room_size, a.rows, a.cols, a.min_keys, a.max_keys, a.max_steps, a.distractors)
        e.wrong_penalty = getattr(a, "wrong_penalty", None)
        return e
    assert getattr(a, "wrong_penalty", None) is None, "--wrong-penalty is implemented for --layout rooms only"
    return TangramKeyEnv(n, a.size, a.min_keys, a.max_keys, a.max_steps)


# ------------------------------------------------------------------ network
class TangramQNet(nn.Module):
    def __init__(self, key_proj: np.ndarray, n_actions=7, lang_table: np.ndarray | None = None, obj_color=False,
                 door_color=False):
        super().__init__()
        self.obj_color = obj_color  # rooms layout: colour one-hot for balls / boxes (keys keep the CLIP vector)
        self.door_color = door_color
        pd = int(np.asarray(key_proj).shape[1])  # projection width (PROJ_DIM unless --proj-dim)
        tab = torch.zeros(len(COLOR_NAMES), pd)
        for i in range(len(key_proj)):  # tangram i is drawn as COLOR_NAMES[i]; obs holds COLOR_TO_IDX of it
            tab[COLOR_TO_IDX[COLOR_NAMES[i]]] = torch.as_tensor(key_proj[i], dtype=torch.float32)
        self.register_buffer("key_tab", tab)       # colour index -> projected CLIP image vector
        in_ch = 11 + 3 + pd + pd + (6 if obj_color or door_color else 0)
        self.conv = nn.Sequential(nn.Conv2d(in_ch, 64, 1), nn.ReLU(),   # per-cell matching first
                                  nn.Conv2d(64, 32, 2), nn.ReLU(), nn.MaxPool2d(2),
                                  nn.Conv2d(32, 64, 2), nn.ReLU(), nn.Flatten())
        self.use_lang = lang_table is not None
        extra = 0
        if self.use_lang:  # scene = mean of phrase embeddings of visible keys (or "nothing in view")
            tab = torch.as_tensor(lang_table, dtype=torch.float32)
            self.pad = tab.shape[0]
            self.bag = nn.EmbeddingBag.from_pretrained(torch.cat([tab, torch.zeros(1, tab.shape[1])]),
                                                       freeze=True, mode="mean", padding_idx=self.pad)
            self.lang = nn.Linear(tab.shape[1], 64)
            self.register_buffer("rd", torch.as_tensor(_rd_lut()))
            self.register_buffer("t_of_c", torch.as_tensor(TANGRAM_OF_COLOR))
            extra = 64
        self.head = nn.Sequential(nn.Linear(64 * 2 * 2 + 4 + extra, 256), nn.ReLU(), nn.Linear(256, n_actions))

    def phrase_ids(self, img):
        rd = self.rd.unsqueeze(0).expand(img.shape[0], -1, -1)
        is_key = (img[..., 0] == KEY_IDX) & (rd >= 0)
        pid = torch.where(is_key, self.t_of_c[img[..., 1].clamp(max=5)] * 6 + rd, torch.full_like(rd, self.pad))
        if self.pad > DISTRACTOR_PHRASE0:  # rooms-layout table also describes balls / boxes
            o = img[..., 0]
            is_d = ((o == BALL_IDX) | (o == BOX_IDX)) & (rd >= 0)
            kind = (o - BALL_IDX).clamp(0, 1) * 6 + img[..., 1].clamp(max=5)
            pid = torch.where(is_d, DISTRACTOR_PHRASE0 + kind * 6 + rd, pid)
            is_key = is_key | is_d
        if self.pad > DOOR_PHRASE0:  # doorways between rooms
            is_door = (img[..., 0] == DOOR_IDX) & (rd >= 0)
            pid = torch.where(is_door, DOOR_PHRASE0 + rd, pid)
            is_key = is_key | is_door
        pid = pid.flatten(1)
        nothing = torch.where(is_key.flatten(1).any(1), torch.full_like(pid[:, 0], self.pad),
                              torch.full_like(pid[:, 0], NOTHING_PHRASE))
        return torch.cat([pid, nothing.unsqueeze(1)], 1)

    def color_features(self, img):
        obj = img[..., 0]
        colored = ((obj == BALL_IDX) | (obj == BOX_IDX)) & self.obj_color
        colored = colored | ((obj == DOOR_IDX) & self.door_color)
        return F.one_hot(img[..., 1].clamp(max=5), 6).float() * colored.unsqueeze(-1)

    def encode(self, img, direction, instr):
        img = img.long()
        obj = F.one_hot(img[..., 0].clamp(max=10), 11).float()
        st = F.one_hot(img[..., 2].clamp(max=2), 3).float()
        keyv = self.key_tab[img[..., 1]] * (img[..., 0] == KEY_IDX).unsqueeze(-1).float()
        ins = instr[:, None, None, :].expand(-1, 7, 7, -1)
        parts = [obj, st, keyv, ins]
        if self.obj_color or self.door_color:
            parts.append(self.color_features(img))
        x = torch.cat(parts, -1).permute(0, 3, 1, 2)
        feats = [self.conv(x), F.one_hot(direction.long(), 4).float()]
        if self.use_lang:
            e = F.normalize(self.bag(self.phrase_ids(img)), dim=-1)
            feats.append(F.relu(self.lang(e)))
        return torch.cat(feats, 1)

    def forward(self, img, direction, instr):
        return self.head(self.encode(img, direction, instr))


class TangramRQNet(TangramQNet):
    """Recurrent version (DRQN, Hausknecht & Stone 2015; recurrent agents as in Mu et al. 2022): the same
    per-frame encoder, then an LSTM, then the Q head. Gives the agent memory of where it has been."""

    def __init__(self, key_proj, n_actions=7, lang_table=None, obj_color=False, hidden=128):
        super().__init__(key_proj, n_actions, lang_table, obj_color)
        enc = self.head[0].in_features
        self.hidden = hidden
        self.lstm = nn.LSTMCell(enc, hidden)
        self.head = nn.Sequential(nn.Linear(hidden, 256), nn.ReLU(), nn.Linear(256, n_actions))

    def zero_state(self, n):
        return torch.zeros(n, self.hidden), torch.zeros(n, self.hidden)

    def step(self, img, direction, instr, hc):
        h, c = self.lstm(self.encode(img, direction, instr), hc)
        return self.head(h), (h, c)

    def unroll(self, img, direction, instr, hc, reset):
        """img [B,T,...]; reset [B,T] = 1 where a new episode starts at t (state zeroed before step t)."""
        Bn, T = img.shape[:2]
        z = self.encode(img.flatten(0, 1), direction.flatten(0, 1), instr.flatten(0, 1)).view(Bn, T, -1)
        h, c = hc
        out = []
        for t in range(T):
            keep = (1 - reset[:, t]).unsqueeze(1)
            h, c = self.lstm(z[:, t], (h * keep, c * keep))
            out.append(h)
        return self.head(torch.stack(out, 1))


# ------------------------------------------------------------------ training
def run(a):
    rdir = os.path.join(a.out, a.name or f"{a.agent}_a{'none' if a.alpha is None else a.alpha}"
                        f"{'' if a.noise_frac == 1.0 else f'_f{a.noise_frac}'}{'_iso' if a.iso else ''}{'' if a.n_actions == 7 else f'_act{a.n_actions}'}{f'_kcS{a.room_size}R{a.rows}' if a.layout == 'corridor' else ''}{f'_rmS{a.room_size}R{a.rows}C{a.cols}D{a.distractors}' if a.layout == 'rooms' else ''}{f'_open{a.size}' if a.layout == 'open' and a.size != 6 else ''}{'_ctr' if a.center_events and AGENTS[a.agent][0] in LANG else ''}{f'_ls{a.state_scale:g}_ll{a.lambda_lang:g}' if a.agent == 'BE' and (a.state_scale, a.lambda_lang) != (0.5, 0.5) else ''}{'_dv' if a.desc_var else ''}{f'_w{a.int_norm_window}' if a.int_norm_window else ''}{'_sobs' if getattr(a, 'state_novelty', 'pos') == 'official' and a.agent in ('E', 'BE') else ''}{'_np' if getattr(a, 'no_pickup_event', False) and AGENTS[a.agent][0] in ('lang', 'eventid', 'lang+state') else ''}{f'_wp{a.wrong_penalty:g}' if getattr(a, 'wrong_penalty', None) is not None else ''}{f'_pd{a.proj_dim}' if getattr(a, 'proj_dim', PROJ_DIM) != PROJ_DIM else ''}{'_lstm' if a.recurrent else ''}_seed{a.seed}")
    if os.path.exists(os.path.join(rdir, "done")) and not a.force:
        print(f"{rdir} done, skipping")
        return
    os.makedirs(rdir, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    ins = Instructions(a.keys, a.alpha, a.iso, a.seed, a.noise_mode, a.noise_frac, getattr(a, "proj_dim", PROJ_DIM))
    key_proj = ins.project(ins.images)
    env = make_env(a, len(ins.clean))
    intr, state = AGENTS[a.agent]
    both = intr == "lang+state"
    if both:
        intr = "lang"
    lang_table, ev_vecs, noveld, noveld_s = None, None, None, None
    var_cand = var_prob = None
    if intr == "state":  # one item per step: (x, y, direction) one-hot
        ev_vecs = np.eye(env.width * env.height * 4, dtype=np.float32)
    elif intr or state:
        L = np.load(a.lang, allow_pickle=True)
        ev_vecs = L["event_vecs"].astype(np.float32)
        if a.desc_var and intr:  # variable human descriptions: NovelD items are the sampled description texts
            var_cand, var_prob = L["var_cand"], L["var_prob"]
            ev_vecs = L["var_vecs"].astype(np.float32)
        if a.center_events and intr == "lang":  # All-but-the-top (Mu, Bhat & Viswanath 2018): remove the common
            ev_vecs = ev_vecs - ev_vecs.mean(0, keepdims=True)  # component shared by all event texts, renormalise
            ev_vecs = (ev_vecs / np.linalg.norm(ev_vecs, axis=1, keepdims=True)).astype(np.float32)
        if intr == "eventid":  # E2: same events as B, one-hot id instead of CLIP text
            ev_vecs = np.eye(len(ev_vecs), dtype=np.float32)
        if state == "clip":
            lang_table = L["phrase_vecs"]
        elif state == "random":  # C': one fixed random unit vector per phrase
            r = np.random.default_rng(777).normal(size=L["phrase_vecs"].shape)
            lang_table = (r / np.linalg.norm(r, axis=1, keepdims=True)).astype(np.float32)
    official = getattr(a, "state_novelty", "pos") == "official"
    from .intrinsic import NovelDObs, full_obs_key
    if intr == "state" and official:
        noveld = NovelDObs(a.alpha_noveld, 1e-4, 16, clip=10.0, seed=a.seed + 1, max_steps=a.max_steps,
                           window=a.int_norm_window)
    elif intr in ("lang", "eventid", "state"):
        from .intrinsic import NovelD
        noveld = NovelD(ev_vecs.shape[1], a.alpha_noveld, 1e-4, 16, clip=10.0, seed=a.seed + 1,
                        norm="episode", max_steps=a.max_steps, window=a.int_norm_window)
    if both:
        st_vecs = np.eye(env.width * env.height * 4, dtype=np.float32)
        if official:
            noveld_s = NovelDObs(a.alpha_noveld, 1e-4, 16, clip=10.0, seed=a.seed + 3, max_steps=a.max_steps,
                                 window=a.int_norm_window)
        else:
            from .intrinsic import NovelD
            noveld_s = NovelD(st_vecs.shape[1], a.alpha_noveld, 1e-4, 16, clip=10.0, seed=a.seed + 3,
                              norm="episode", max_steps=a.max_steps, window=a.int_norm_window)
    state_nd = noveld if (intr == "state" and official) else (noveld_s if official else None)

    def start_state_nd(ob):  # official NovelD: first observation of the episode is counted and sets N_prev
        if state_nd is not None:
            state_nd.start_episode(full_obs_key(env), ob["image"])
    drng = np.random.default_rng(a.seed + 2)
    emap = None

    def sample_descs():  # one random human description per object kind for this episode
        if var_cand is None:
            return None
        return np.array([c[drng.choice(int((c >= 0).sum()), p=p[c >= 0])] for c, p in zip(var_cand, var_prob)])

    torch.manual_seed(a.seed)
    oc = a.layout == "rooms"
    Net = TangramRQNet if a.recurrent else TangramQNet
    q, qt = (Net(key_proj, n_actions=a.n_actions, lang_table=lang_table, obj_color=oc),
             Net(key_proj, n_actions=a.n_actions, lang_table=lang_table, obj_color=oc))
    qt.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=a.lr)
    with open(os.path.join(rdir, "config.json"), "w") as f:
        json.dump(dict(vars(a), tangrams=[str(x) for x in ins.names]), f, indent=2)

    N = a.buffer
    B = dict(img=np.zeros((N, 7, 7, 3), np.uint8), d=np.zeros(N, np.int64), ins=np.zeros((N, key_proj.shape[1]), np.float32),
             a=np.zeros(N, np.int64), r=np.zeros(N, np.float32), nimg=np.zeros((N, 7, 7, 3), np.uint8),
             nd=np.zeros(N, np.int64), disc=np.zeros(N, np.float32))
    bi, full = 0, False
    if a.recurrent:  # sequence replay: entries of one episode are stored in order; stored LSTM state per entry
        B.update(ep=np.full(N, -1, np.int64), k=np.zeros(N, np.int64), valid=np.zeros(N, bool),
                 h=np.zeros((N, 2, q.hidden), np.float16))

    def add(o, act, ret, no, disc, iv, k=0, hc=None, valid=True):
        nonlocal bi, full
        B["img"][bi], B["d"][bi], B["ins"][bi], B["a"][bi], B["r"][bi] = o[0], o[1], iv, act, ret
        B["nimg"][bi], B["nd"][bi], B["disc"][bi] = no[0], no[1], disc
        if a.recurrent:
            B["ep"][bi], B["k"][bi], B["valid"][bi] = ep, k, valid
            B["h"][bi] = torch.stack(hc).squeeze(1).numpy().astype(np.float16)
        bi = (bi + 1) % N
        full = full or bi == 0

    def greedy(o, iv):
        with torch.no_grad():
            return int(q(torch.as_tensor(o[0][None]), torch.tensor([o[1]]), torch.as_tensor(iv[None])).argmax(1))

    def rstep(net, o, iv, hc):
        with torch.no_grad():
            qv, hc2 = net.step(torch.as_tensor(o[0][None]), torch.tensor([o[1]]), torch.as_tensor(iv[None]), hc)
        return int(qv.argmax(1)), hc2

    wp_mode = getattr(a, "wrong_penalty", None) is not None

    def evaluate(step):
        e = make_env(a, len(ins.clean))
        erng = np.random.default_rng(10_000 + a.seed)
        res = []
        for k in range(a.eval_episodes):
            obs, _ = e.reset(seed=1_000_000 + k)
            iv = ins.sample(e.target, erng)
            o, done, ret, info = (obs["image"], obs["direction"]), False, 0.0, {}
            n, nw = 0, 0
            ehc = q.zero_state(1) if a.recurrent else None
            while not done:
                if a.recurrent:
                    g, ehc = rstep(q, o, iv, ehc)
                else:
                    g = None
                act = int(erng.integers(a.n_actions)) if erng.random() < 0.05 else (g if g is not None else greedy(o, iv))
                obs, r, term, trunc, info = e.step(act)
                o, ret, n, done = (obs["image"], obs["direction"]), ret + r, n + 1, term or trunc
                nw += int(info.get("wrong", False))
            succ = info["success"] if "success" in info else ret > 0
            res.append((succ, nw > 0, n, len(e.placed), ret, nw))
        res = np.array(res, dtype=float)
        extra = dict(wrong_picks=res[:, 5].mean()) if wp_mode else {}
        return dict(global_step=step, success=res[:, 0].mean(), wrong=res[:, 1].mean(), **extra,
                    timeout=1 - res[:, 0].mean() - (0 if wp_mode else res[:, 1].mean()), length=res[:, 2].mean(), ext_return=res[:, 4].mean(),
                    success_2keys=res[res[:, 3] == 2, 0].mean() if (res[:, 3] == 2).any() else np.nan,
                    success_3keys=res[res[:, 3] == 3, 0].mean() if (res[:, 3] == 3).any() else np.nan)

    EV_COLS = ["global_step", "success", "wrong", "timeout", "length", "ext_return", "success_2keys", "success_3keys"]
    if wp_mode:  # wrong = share of episodes with >= 1 wrong pick; wrong_picks = mean count; timeout = 1 - success
        EV_COLS.insert(3, "wrong_picks")
    EP_COLS = ["global_step", "episode", "success", "wrong", "length", "n_keys", "target", "epsilon",
               "ext_return", "int_return"]
    if wp_mode:
        EP_COLS.insert(4, "wrong_picks")
    ckpt_path = os.path.join(rdir, "ckpt.pt")
    ck = None
    if a.ckpt_every > 0 and not a.no_resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, weights_only=False)
        print(f"[{os.path.basename(rdir)}] resuming from checkpoint at step {ck['step']}", flush=True)

    obs, _ = env.reset(seed=a.seed)
    cur_room = room_of(env) if a.layout == "rooms" else -1
    hc = q.zero_state(1) if a.recurrent else None
    nq, ep, ep_len, ep_int, ep_ext, ep_wrong = deque(), 0, 0, 0.0, 0.0, 0
    evals, tail = [], deque(maxlen=1000)
    if ck is None:
        start = 1
        evf = open(os.path.join(rdir, "eval.csv"), "w", newline="")
        evw = csv.DictWriter(evf, EV_COLS)
        evw.writeheader()
        epf = open(os.path.join(rdir, "train_episodes.csv"), "w", newline="")
        epw = csv.DictWriter(epf, EP_COLS)
        epw.writeheader()
        iv = ins.sample(env.target)
        o = (obs["image"], obs["direction"])
        if noveld is not None:
            noveld.reset_episode()
        if noveld_s is not None:
            noveld_s.reset_episode()
        start_state_nd(obs)
        emap = sample_descs()
        t0 = time.time()
        evals.append(evaluate(0))
        evw.writerow(evals[-1])
    else:  # restore everything saved at an episode boundary, then continue with the reset that came next
        q.load_state_dict(ck["q"]); qt.load_state_dict(ck["qt"]); opt.load_state_dict(ck["opt"])
        for k in B:
            B[k][:] = ck["B"][k]
        bi, full = ck["bi"], ck["full"]
        rng, ins, noveld = ck["rng"], ck["ins"], ck["noveld"]
        noveld_s = ck.get("noveld_s")
        torch.set_rng_state(ck["torch_rng"])
        env.unwrapped._np_random = ck["env_rng"]
        evals, ep = ck["evals"], ck["ep"]
        tail = deque(ck["tail"], maxlen=1000)
        t0 = time.time() - ck["elapsed"]
        start = ck["step"] + 1
        # logs: keep only rows written up to the checkpoint
        evf = open(os.path.join(rdir, "eval.csv"), "w", newline="")
        evw = csv.DictWriter(evf, EV_COLS)
        evw.writeheader()
        for row in evals:
            evw.writerow(row)
        old = []
        p_ep = os.path.join(rdir, "train_episodes.csv")
        if os.path.exists(p_ep):
            with open(p_ep, newline="") as f:
                old = [r for r in csv.DictReader(f) if int(r["global_step"]) <= ck["step"]]
        epf = open(p_ep, "w", newline="")
        epw = csv.DictWriter(epf, EP_COLS)
        epw.writeheader()
        epw.writerows(old)
        obs, _ = env.reset()
        cur_room = room_of(env) if a.layout == "rooms" else -1
        if noveld is not None:
            noveld.reset_episode()
        if noveld_s is not None:
            noveld_s.reset_episode()
        start_state_nd(obs)
        drng = np.random.default_rng(a.seed + 2 + start)
        emap = sample_descs()
        iv = ins.sample(env.target)
        o = (obs["image"], obs["direction"])
        del ck
    ckpt_due = False

    def save_ckpt(step):
        tmp = ckpt_path + ".tmp"
        torch.save(dict(step=step, q=q.state_dict(), qt=qt.state_dict(), opt=opt.state_dict(), B=B, bi=bi, full=full,
                        rng=rng, ins=ins, noveld=noveld, noveld_s=noveld_s, torch_rng=torch.get_rng_state(),
                        env_rng=env.unwrapped._np_random, evals=evals, ep=ep, tail=list(tail),
                        elapsed=time.time() - t0), tmp)
        os.replace(tmp, ckpt_path)
        evf.flush()
        epf.flush()

    def r_update():
        """Sequence update: start each chunk from the stored LSTM state (R2D2, Kapturowski et al. 2019),
        burn in a few steps without gradient, train on the next L steps with n-step double-DQN targets."""
        n_have = N if full else bi
        L, burn, K = a.seq_len, a.burn_in, a.n_step
        T = burn + L + K
        st = rng.integers(0, n_have, a.rbatch)
        if not full:
            st = np.minimum(st, max(0, n_have - T))
        ix = (st[:, None] + np.arange(T)[None]) % N
        epi = B["ep"][ix]
        same = epi == epi[:, :1]
        reset = np.zeros(ix.shape, np.float32)
        reset[:, 1:] = (epi[:, 1:] != epi[:, :-1])
        tb = lambda key: torch.as_tensor(B[key][ix])
        img, d, ins_ = tb("img"), tb("d"), tb("ins")
        h0 = torch.as_tensor(B["h"][st].astype(np.float32))
        hc0 = (h0[:, 0], h0[:, 1])
        resetT = torch.as_tensor(reset)
        qo = q.unroll(img, d, ins_, hc0, resetT)
        with torch.no_grad():
            qtg = qt.unroll(img, d, ins_, hc0, resetT)
        pos = np.arange(burn, burn + L)
        k = B["k"][ix][:, pos]
        tpos = pos[None] + k
        ok = B["valid"][ix][:, pos] & same[:, pos] & (tpos < T)
        ok &= np.take_along_axis(same, np.minimum(tpos, T - 1), 1)
        if not ok.any():
            return
        rows = np.nonzero(ok)
        bt, pt, tt = rows[0], pos[rows[1]], np.minimum(tpos, T - 1)[rows]
        with torch.no_grad():
            na = qo[bt, tt].argmax(1, keepdim=True)
            boot = qtg[bt, tt].gather(1, na).squeeze(1)
            tgt = torch.as_tensor(B["r"][ix][bt, pt]) + torch.as_tensor(B["disc"][ix][bt, pt]) * boot
        qs = qo[bt, pt].gather(1, torch.as_tensor(B["a"][ix][bt, pt])[:, None]).squeeze(1)
        loss = F.smooth_l1_loss(qs, tgt)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(q.parameters(), 10.0)
        opt.step()

    for step in range(start, a.total_steps + 1):
        eps = max(0.05, 1 - 0.95 * step / (a.eps_frac * a.total_steps))
        if a.recurrent:
            hc_before = hc
            g, hc = rstep(q, o, iv, hc)
        else:
            g, hc_before = None, None
        act = int(rng.integers(a.n_actions)) if rng.random() < eps else (g if g is not None else greedy(o, iv))
        carried_before = env.carrying
        obs, r, term, trunc, info = env.step(act)
        ep_wrong += int(info.get("wrong", False))
        no = (obs["image"], obs["direction"])
        r_int = 0.0
        if noveld is not None and intr == "state":
            if official:
                _, norm = noveld.step([full_obs_key(env)], obs["image"][None])
            else:
                evs = [int((env.agent_pos[0] * env.height + env.agent_pos[1]) * 4 + env.agent_dir)]
                _, norm = noveld.step(evs, ev_vecs[evs])
            r_int = a.beta * norm
            ep_int += r_int
        elif noveld is not None:
            evs = list(visible_tangrams(obs["image"]))
            if carried_before is None and env.carrying is not None and not getattr(a, "no_pickup_event", False):
                evs.append(N_TANGRAMS + COLOR_NAMES.index(env.carrying.color))
            if a.layout == "rooms":
                evs += visible_distractors(obs["image"])
                rm = room_of(env)
                if rm != cur_room:
                    evs.append(EV_ROOM + rm)
                    cur_room = rm
            if emap is not None:
                evs = sorted(set(int(emap[e]) for e in evs))
            _, norm = noveld.step(evs, ev_vecs[evs] if evs else None)
            r_int = a.beta * norm
            if noveld_s is not None:
                if official:
                    _, norm_s = noveld_s.step([full_obs_key(env)], obs["image"][None])
                else:
                    sk = [int((env.agent_pos[0] * env.height + env.agent_pos[1]) * 4 + env.agent_dir)]
                    _, norm_s = noveld_s.step(sk, st_vecs[sk])
                r_int = a.beta * (a.state_scale * norm_s + a.lambda_lang * norm)
            ep_int += r_int
        nq.append((o, act, r + r_int, hc_before))
        if not (term or trunc):
            ep_ext += r
        ep_len += 1
        if term or trunc:
            while nq:
                add(nq[0][0], nq[0][1], sum(a.gamma ** i * x[2] for i, x in enumerate(nq)), no,
                    0.0 if term else a.gamma ** len(nq), iv, k=len(nq), hc=nq[0][3])
                nq.popleft()
            if a.recurrent:  # final observation as a non-trained entry, so bootstrap targets stay in the sequence
                add(no, 0, 0.0, no, 0.0, iv, k=0, hc=hc, valid=False)
            ep_succ = int(info["success"] if "success" in info else r > 0)
            epw.writerow(dict(global_step=step, episode=ep, success=ep_succ, wrong=int(ep_wrong > 0 if wp_mode else info.get("wrong", False)),
                              **(dict(wrong_picks=ep_wrong) if wp_mode else {}),
                              length=ep_len, n_keys=len(env.placed), target=env.target, epsilon=round(eps, 4),
                              ext_return=round(ep_ext + r, 5), int_return=round(ep_int, 5)))
            tail.append((ep_succ, ep_len, ep_ext + r))
            ep, ep_len, ep_int, ep_ext, ep_wrong = ep + 1, 0, 0.0, 0.0, 0
            if ckpt_due:  # episode boundary: nothing in flight except the env's rng, which is saved
                save_ckpt(step)
                ckpt_due = False
            obs, _ = env.reset()
            cur_room = room_of(env) if a.layout == "rooms" else -1
            hc = q.zero_state(1) if a.recurrent else None
            if noveld is not None:
                noveld.reset_episode()
            if noveld_s is not None:
                noveld_s.reset_episode()
            start_state_nd(obs)
            emap = sample_descs()
            iv = ins.sample(env.target)
            no = (obs["image"], obs["direction"])
        elif len(nq) == a.n_step:
            add(nq[0][0], nq[0][1], sum(a.gamma ** i * x[2] for i, x in enumerate(nq)), no, a.gamma ** a.n_step, iv,
                k=a.n_step, hc=nq[0][3])
            nq.popleft()
        o = no

        if a.recurrent and step > a.learning_starts and step % a.train_every == 0:
            r_update()
        elif not a.recurrent and step > a.learning_starts and step % 4 == 0:
            idx = rng.integers(0, N if full else bi, a.batch)
            T = {k: torch.as_tensor(v[idx]) for k, v in B.items()}
            with torch.no_grad():
                na = q(T["nimg"], T["nd"], T["ins"]).argmax(1, keepdim=True)
                tgt = T["r"] + T["disc"] * qt(T["nimg"], T["nd"], T["ins"]).gather(1, na).squeeze(1)
            qs = q(T["img"], T["d"], T["ins"]).gather(1, T["a"][:, None]).squeeze(1)
            loss = F.smooth_l1_loss(qs, tgt)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(q.parameters(), 10.0)
            opt.step()
        if step % a.target_update == 0:
            qt.load_state_dict(q.state_dict())
        if a.ckpt_every > 0 and step % a.ckpt_every == 0 and step < a.total_steps:
            ckpt_due = True
        if step % a.eval_every == 0:
            row = evaluate(step)
            evals.append(row)
            evw.writerow(row)
            evf.flush()
            epf.flush()
            el = time.time() - t0
            print(f"[{os.path.basename(rdir)}] step {step} success {row['success']:.2f} wrong {row['wrong']:.2f} "
                  f"{step / el:.0f} sps", flush=True)
    torch.save(q.state_dict(), os.path.join(rdir, "model_final.pt"))
    evf.close()
    epf.close()
    # final numbers Ming asked for: success, steps, reward (last eval, mean of last 5 evals, last 1000 train episodes)
    last5 = evals[-5:]
    tl = np.array(tail, dtype=float) if tail else np.zeros((1, 3))
    summ = dict(agent=a.agent, alpha=a.alpha, noise_frac=a.noise_frac, iso=a.iso, noise_mode=a.noise_mode, seed=a.seed,
                total_steps=a.total_steps, episodes=ep, wall_sec=round(time.time() - t0, 1),
                final_eval={k: float(v) for k, v in evals[-1].items()},
                last5_eval={k: float(np.nanmean([e[k] for e in last5])) for k in evals[-1] if k != "global_step"},
                train_last1000=dict(success=float(tl[:, 0].mean()), length=float(tl[:, 1].mean()),
                                    ext_return=float(tl[:, 2].mean())))
    with open(os.path.join(rdir, "summary.json"), "w") as f:
        json.dump(summ, f, indent=2)
    open(os.path.join(rdir, "done"), "w").close()
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", default="keyfeas_out/tangram/tangram_keys.npz")
    ap.add_argument("--proj-dim", type=int, default=PROJ_DIM,
                    help="width of the shared random projection for instruction text and key images (default 32)")
    ap.add_argument("--lang", default="keyfeas_out/tangram/tangram_lang.npz", help="from keyfeas/tangram_lang.py")
    ap.add_argument("--agent", default="A", choices=sorted(AGENTS))
    ap.add_argument("--beta", type=float, default=0.2, help="intrinsic reward weight (B, D, E2)")
    ap.add_argument("--alpha-noveld", type=float, default=0.5)
    ap.add_argument("--int-norm-window", type=int, default=0, help="NovelD: normalise by the mean raw bonus of the last N episodes (0 = all episodes so far)")
    ap.add_argument("--state-scale", type=float, default=0.5)
    ap.add_argument("--no-pickup-event", action="store_true",
                    help="B/D/E2/BE: drop the 'picked up the X key' event from the language NovelD (keep saw / entered)")
    ap.add_argument("--wrong-penalty", type=float, default=None,
                    help="rooms layout: wrong key gives -P, is put back, episode continues (default: wrong key ends it)")
    ap.add_argument("--state-novelty", default="pos", choices=["pos", "official"],
                    help="E / BE state term: pos = (x, y, dir) one-hot RND (old); official = tianjunz/NovelD "
                         "(7x7 partial obs -> fixed random conv encoder -> RND, L2 novelty, full-grid first-visit)")
    ap.add_argument("--lambda-lang", type=float, default=0.5)
    ap.add_argument("--alpha", type=float, default=None, help="noise level 0..1; omit for clean instructions")
    ap.add_argument("--iso", action="store_true", help="isotropic noise with the same total variance")
    ap.add_argument("--noise-frac", type=float, default=1.0,
                    help="multiply the calibrated noise variance (e.g. 0.1 = 10%% of the easy-human level at alpha 0)")
    ap.add_argument("--noise-mode", default="calibrated", choices=["calibrated", "interp"],
                    help="calibrated: easy-covariance direction, strength fitted to human decoding; "
                         "interp: (1-a) Sigma_easy + a Sigma_hard (original plan)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs_tangram")
    ap.add_argument("--name", default=None)
    ap.add_argument("--n-actions", type=int, default=7, choices=[4, 7],
                    help="4 = left, right, forward, pickup only (drop/toggle/done removed)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--ckpt-every", type=int, default=50_000,
                    help="save a resumable checkpoint (ckpt.pt) at the first episode end after every N steps; 0 = off")
    ap.add_argument("--no-resume", action="store_true", help="ignore an existing ckpt.pt and start from step 0")
    ap.add_argument("--size", type=int, default=6)
    ap.add_argument("--layout", default="open", choices=["open", "corridor", "rooms"],
                    help="open: one size x size room; corridor: KeyCorridor-style side rooms (see TangramCorridorEnv)")
    ap.add_argument("--room-size", type=int, default=5, help="corridor layout: room size incl. walls")
    ap.add_argument("--rows", type=int, default=3, help="corridor/rooms layout: rows of rooms")
    ap.add_argument("--cols", type=int, default=2, help="rooms layout: columns of rooms")
    ap.add_argument("--distractors", type=int, default=0, help="rooms layout: task-irrelevant balls/boxes per episode")
    ap.add_argument("--min-keys", type=int, default=2)
    ap.add_argument("--max-keys", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=100)
    ap.add_argument("--total-steps", type=int, default=300_000)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--buffer", type=int, default=100_000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--n-step", type=int, default=5)
    ap.add_argument("--target-update", type=int, default=1000)
    ap.add_argument("--learning-starts", type=int, default=5_000)
    ap.add_argument("--eps-frac", type=float, default=0.2)
    ap.add_argument("--eval-every", type=int, default=10_000)
    ap.add_argument("--eval-episodes", type=int, default=50)
    ap.add_argument("--center-events", action="store_true",
                    help="B/D: subtract the mean CLIP event vector and renormalise (All-but-the-top, Mu et al. 2018)")
    ap.add_argument("--desc-var", action="store_true",
                    help="rooms: each episode every key / distractor colour gets a random human description "
                         "(KiloGram / XKCD); NovelD items for B, D, E2 are the sampled texts; needs *_lang_var.npz")
    ap.add_argument("--recurrent", action="store_true", help="LSTM Q-network with sequence replay (DRQN / R2D2-style)")
    ap.add_argument("--seq-len", type=int, default=20, help="recurrent: trained steps per sequence")
    ap.add_argument("--burn-in", type=int, default=10, help="recurrent: steps unrolled without loss before them")
    ap.add_argument("--rbatch", type=int, default=16, help="recurrent: sequences per update")
    ap.add_argument("--train-every", type=int, default=8, help="recurrent: env steps per update")
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
