"""DoorKey with distractor objects, plus event detection and state features.

The layout follows MiniGrid's DoorKey: two rooms split by a wall, a locked
yellow door, a yellow key in the left room and the goal square in the bottom
right corner. We add `n_distractors` extra objects (keys, balls, boxes in
non-yellow colours) so that the language describer has more to talk about and
exploration matters. Reward is MiniGrid's default 1 - 0.9 * steps / max_steps
on reaching the goal, 0 otherwise.
"""
from __future__ import annotations

import numpy as np
from minigrid.core.grid import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.world_object import Ball, Box, Door, Goal, Key
from minigrid.minigrid_env import MiniGridEnv

from . import vocab as V

DISTRACTOR_TYPES = {"key": Key, "ball": Ball, "box": Box}
DISTRACTOR_COLORS = [c for c in V.COLORS if c != "yellow"]


class DoorKeyDistractorEnv(MiniGridEnv):
    def __init__(self, size: int = 6, n_distractors: int = 1, max_steps: int = 200, **kwargs):
        self.n_distractors = n_distractors
        self.door = None
        super().__init__(
            mission_space=MissionSpace(mission_func=lambda: "open the door and reach the goal"),
            grid_size=size, max_steps=max_steps, see_through_walls=False, **kwargs)

    def _gen_grid(self, width, height):
        self.grid = Grid(width, height)
        self.grid.wall_rect(0, 0, width, height)
        goal_pos = (width - 2, height - 2)
        self.put_obj(Goal(), *goal_pos)
        split = self._rand_int(2, width - 2)
        self.grid.vert_wall(split, 0)
        self.place_agent(size=(split, height))
        door_y = self._rand_int(1, width - 2)
        self.door = Door("yellow", is_locked=True)
        self.put_obj(self.door, split, door_y)
        self.place_obj(obj=Key("yellow"), top=(0, 0), size=(split, height))

        door_pos = (split, door_y)

        def reject(env, pos):
            # keep the door and goal reachable: no distractor next to either
            for p in (door_pos, goal_pos):
                if abs(pos[0] - p[0]) + abs(pos[1] - p[1]) <= 1:
                    return True
            return False

        for _ in range(self.n_distractors):
            t = self._rand_elem(sorted(DISTRACTOR_TYPES))
            c = self._rand_elem(DISTRACTOR_COLORS)
            try:
                self.place_obj(DISTRACTOR_TYPES[t](c), reject_fn=reject, max_tries=1000)
            except RecursionError:  # tiny grids: drop the spacing rule
                self.place_obj(DISTRACTOR_TYPES[t](c), max_tries=1000)
        self.mission = "open the door and reach the goal"


def make_env(size=6, n_distractors=1, max_steps=200):
    return DoorKeyDistractorEnv(size=size, n_distractors=n_distractors, max_steps=max_steps)


# ------------------------------------------------------------ features
_TYPE_IDX = {"key": 0, "ball": 1, "box": 2}


def carry_code(env) -> int:
    c = env.carrying
    if c is None or c.type not in _TYPE_IDX:
        return 0
    return 1 + _TYPE_IDX[c.type] * 6 + V.COLORS.index(c.color)


def door_state(env) -> int:
    d = env.door
    if d is None:
        return 0
    return 2 if d.is_locked else (0 if d.is_open else 1)


def state_key(env) -> tuple:
    """Symbolic state used for coverage and the non-language novelty (agent E)."""
    x, y = env.agent_pos
    return (int(x), int(y), int(env.agent_dir), carry_code(env), door_state(env))


def state_vector(env) -> np.ndarray:
    """One-hot symbolic state: cell (W*H) + dir (4) + carried type (4) + colour (6) + door (3)."""
    W, H = env.width, env.height
    x, y, d, cc, ds = state_key(env)
    v = np.zeros(W * H + 4 + 4 + 6 + 3, dtype=np.float32)
    v[y * W + x] = 1
    v[W * H + d] = 1
    o = W * H + 4
    if cc == 0:
        v[o] = 1
    else:
        v[o + 1 + (cc - 1) // 6] = 1
        v[o + 4 + (cc - 1) % 6] = 1
    v[o + 10 + ds] = 1
    return v


def state_vector_dim(size: int) -> int:
    return size * size + 17


# ------------------------------------------------------------ language
# Egocentric view: image[i, j] with the agent at (3, 6) facing "up" (j decreasing).
def _region_dist_lut() -> np.ndarray:
    lut = -np.ones((7, 7), dtype=np.int64)
    for i in range(7):
        for j in range(7):
            if (i, j) == (3, 6):
                continue  # agent's own cell (shows the carried object)
            dx, fwd = i - 3, 6 - j
            region = 0 if dx == 0 else (1 if dx < 0 else 2)
            dist = 0 if abs(dx) + fwd <= 2 else 1
            lut[i, j] = region * 2 + dist
    return lut


RD_LUT = _region_dist_lut()


def _entity_lut() -> np.ndarray:
    lut = -np.ones((11, 6, 3), dtype=np.int64)
    for o in range(11):
        for c in range(6):
            for s in range(3):
                e = V.entity_from_cell(o, c, s)
                if e is not None:
                    lut[o, c, s] = V.ENTITY_ID[e]
    return lut


ENT_LUT = _entity_lut()


def visible_entities(image: np.ndarray) -> set:
    """Entity ids visible in a 7x7x3 egocentric image (agent cell excluded)."""
    ent = ENT_LUT[image[..., 0], image[..., 1], np.minimum(image[..., 2], 2)]
    ent = np.where(RD_LUT >= 0, ent, -1)
    return set(int(e) for e in np.unique(ent) if e >= 0)


def scene_phrase_ids(image: np.ndarray, cc: int) -> tuple:
    """Phrase ids describing the scene: one per visible object + carrying phrase."""
    ent = ENT_LUT[image[..., 0], image[..., 1], np.minimum(image[..., 2], 2)]
    pid = np.where((ent >= 0) & (RD_LUT >= 0), ent * V.N_RD + RD_LUT, -1)
    ids = sorted(set(int(p) for p in pid.ravel() if p >= 0))
    if not ids:
        ids = [V.NOTHING_PHRASE]
    return tuple(ids) + (V.carry_phrase_id(cc),)


class EventTracker:
    """Detects language events by comparing the world before and after a step."""

    def before(self, env):
        self._carry = env.carrying
        fx, fy = env.front_pos
        self._front = env.grid.get(fx, fy)
        self._front_state = None
        if isinstance(self._front, Door):
            self._front_state = 2 if self._front.is_locked else (0 if self._front.is_open else 1)

    def after(self, env, action, obs_image, terminated, reward) -> list:
        ev = []
        A = env.actions
        if action == A.pickup and self._carry is None and env.carrying is not None:
            ev.append(("picked_up", env.carrying.type, env.carrying.color, ""))
        if action == A.drop and self._carry is not None and env.carrying is None:
            ev.append(("dropped", self._carry.type, self._carry.color, ""))
        if action == A.toggle and isinstance(self._front, Door):
            d = self._front
            new = 2 if d.is_locked else (0 if d.is_open else 1)
            old = self._front_state
            if old == 2 and new == 0:
                ev.append(("unlocked", "door", d.color, ""))
            elif old == 1 and new == 0:
                ev.append(("opened", "door", d.color, ""))
            elif old == 0 and new == 1:
                ev.append(("closed", "door", d.color, ""))
            elif old == 2 and new == 2:
                ev.append(("tried_locked", "door", d.color, ""))
        if terminated and reward > 0:
            ev.append(("reached", "goal", "green", ""))
        for e in sorted(visible_entities(obs_image)):
            ent = V.ENTITIES[e]
            ev.append(("saw", ent.obj, ent.color, ent.state))
        return [V.EVENT_ID[k] for k in ev]
