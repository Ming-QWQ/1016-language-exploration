"""Vocabularies and the finite set of language descriptions.

Every description is built from structured parts (verb, object, colour, door
state). Two vocabularies render the same parts into strings:

  easy : basic colour terms and basic-level object nouns
  hard : a one-to-one relabelling taken from the literature (see below)

Because the mapping is one-to-one, both vocabularies carry exactly the same
task information; only the nameability of the words differs. CLIP is NOT used
to choose words; it is only the manipulation check (precompute.py).

Word sources
------------
Easy colours: English basic colour terms (Berlin & Kay, 1969). Five of them
  have human naming data in Zettersten & Lupyan (2020, Cognition 196:104135,
  data: github.com/mzettersten/color-rule, data/color_properties.csv):
  modal-response agreement red 83-85%, blue 80-81%, yellow 82%, purple 82%,
  grey 78%. Green is a Berlin & Kay basic term but was not normed there.
Hard colours: the modal human naming response for the LOW-nameability colours
  of Zettersten & Lupyan (2020), same file. These are the labels people
  actually gave to colours they could not agree on (agreement 5-14%):
    red    -> magenta      (pinkpurple, RGB 160,0,80, 12.7%)
    green  -> pale green   (neonyellow, RGB 220,240,150, 5.3%; tied with green)
    blue   -> light blue   (lightgreen, RGB 190,220,210, 14.3%)
    purple -> light purple (pink, RGB 200,160,180, 10.8%)
    yellow -> olive        (mustard, RGB 170,160,40, 6.9%; tied with mustard)
    grey   -> grey green   (darkgreenblue, RGB 70,100,90, 9.8%; tied with grey)
  Each MiniGrid colour is paired with the low-nameability colour closest in
  hue. Radulescu, Vong & Gureckis (2022) likewise used the modal human label
  of each feature as its text for CLIP.
Easy nouns: basic-level object names (Rosch et al., 1976).
Hard nouns: novel words from the word-learning literature (no conventional
  referent): dax (Landau, Smith & Jones, 1988), wug (Berko, 1958), blicket
  (Gopnik & Sobel, 2000), toma and modi (Baldwin, 1993).

Two kinds of descriptions exist:
  event  : used by the language novelty reward (agents B, D, and E2 via id)
  phrase : pieces of the scene description used by the language state
           branch (agents C, D, C').
"""
from __future__ import annotations

from dataclasses import dataclass

# MiniGrid index conventions (minigrid.core.constants)
OBJ_IDX = {"unseen": 0, "empty": 1, "wall": 2, "floor": 3, "door": 4, "key": 5,
           "ball": 6, "box": 7, "goal": 8, "lava": 9, "agent": 10}
COLORS = ["red", "green", "blue", "purple", "yellow", "grey"]  # index order in MiniGrid
DOOR_STATES = ["open", "closed", "locked"]  # MiniGrid state index 0, 1, 2
PICKABLE = ["key", "ball", "box"]

VOCABS = ("easy", "hard")

COLOR_WORDS = {
    "easy": {c: c for c in COLORS},
    "hard": {
        "red": "magenta",
        "green": "pale green",
        "blue": "light blue",
        "purple": "light purple",
        "yellow": "olive",
        "grey": "grey green",
    },
}

NOUN_WORDS = {
    "easy": {"key": "key", "ball": "ball", "box": "box", "door": "door", "goal": "goal square"},
    "hard": {"key": "dax", "ball": "wug", "box": "blicket", "door": "toma", "goal": "modi"},
}

REGIONS = ["ahead", "to the left", "to the right"]
DISTANCES = ["near", "far"]


@dataclass(frozen=True)
class Entity:
    obj: str            # key / ball / box / door / goal
    color: str          # one of COLORS
    state: str = ""     # door state, "" otherwise

    def render(self, vocab: str, article: str = "a") -> str:
        c = COLOR_WORDS[vocab][self.color]
        n = NOUN_WORDS[vocab][self.obj]
        mid = f"{self.state} " if self.state else ""
        art = article
        if article == "a" and (mid or c)[:1] in "aeiou":
            art = "an"
        return f"{art} {mid}{c} {n}"


def all_entities() -> list[Entity]:
    ents = [Entity(o, c) for o in PICKABLE for c in COLORS]
    ents += [Entity("door", c, s) for s in DOOR_STATES for c in COLORS]
    ents.append(Entity("goal", "green"))
    return ents


ENTITIES = all_entities()
ENTITY_ID = {e: i for i, e in enumerate(ENTITIES)}


def entity_from_cell(obj_idx: int, color_idx: int, state_idx: int) -> Entity | None:
    inv = {v: k for k, v in OBJ_IDX.items()}
    name = inv.get(int(obj_idx))
    if name in PICKABLE:
        return Entity(name, COLORS[color_idx])
    if name == "door":
        return Entity("door", COLORS[color_idx], DOOR_STATES[state_idx])
    if name == "goal":
        return Entity("goal", "green")
    return None


# ---------------------------------------------------------------- events
# An event key is a tuple (verb, obj, color, state).
EVENT_VERBS = {
    "saw": lambda e, v: f"saw {e.render(v)}",
    "picked_up": lambda e, v: f"picked up {e.render(v, 'the')}",
    "dropped": lambda e, v: f"dropped {e.render(v, 'the')}",
    "opened": lambda e, v: f"opened {Entity('door', e.color).render(v, 'the')}",
    "unlocked": lambda e, v: f"unlocked {Entity('door', e.color).render(v, 'the')}",
    "closed": lambda e, v: f"closed {Entity('door', e.color).render(v, 'the')}",
    "tried_locked": lambda e, v: f"tried to open {Entity('door', e.color, 'locked').render(v, 'the')}",
    "reached": lambda e, v: f"reached {e.render(v, 'the')}",
}


def all_events() -> list[tuple]:
    ev = [("saw", e.obj, e.color, e.state) for e in ENTITIES]
    ev += [(verb, o, c, "") for verb in ("picked_up", "dropped") for o in PICKABLE for c in COLORS]
    ev += [(verb, "door", c, "") for verb in ("opened", "unlocked", "closed", "tried_locked") for c in COLORS]
    ev.append(("reached", "goal", "green", ""))
    return ev


EVENTS = all_events()
EVENT_ID = {k: i for i, k in enumerate(EVENTS)}


def render_event(key: tuple, vocab: str) -> str:
    verb, obj, color, state = key
    return EVENT_VERBS[verb](Entity(obj, color, state), vocab)


# ---------------------------------------------------------------- phrases
# phrase id = entity_id * 6 + region_dist_id, then the special phrases.
N_RD = len(REGIONS) * len(DISTANCES)


def render_phrase_obj(ent: Entity, rd: int, vocab: str) -> str:
    region, dist = REGIONS[rd // 2], DISTANCES[rd % 2]
    return f"{ent.render(vocab)} {dist}, {region}"


def phrase_list() -> list[tuple]:
    """Structured phrase keys in id order."""
    keys = [("obj", e, rd) for e in ENTITIES for rd in range(N_RD)]
    keys.append(("nothing",))
    keys.append(("carry", None))
    keys += [("carry", Entity(o, c)) for o in PICKABLE for c in COLORS]
    return keys


PHRASES = phrase_list()
NOTHING_PHRASE = len(ENTITIES) * N_RD
CARRY_NONE_PHRASE = NOTHING_PHRASE + 1


def render_phrase(key: tuple, vocab: str) -> str:
    if key[0] == "obj":
        return render_phrase_obj(key[1], key[2], vocab)
    if key[0] == "nothing":
        return "nothing in view"
    if key[1] is None:
        return "carrying nothing"
    return f"carrying {key[1].render(vocab)}"


def carry_phrase_id(carry_code: int) -> int:
    """carry_code: 0 none, else 1 + type_idx*6 + color_idx (type in PICKABLE order)."""
    return CARRY_NONE_PHRASE + int(carry_code)


def description_table() -> list[dict]:
    """All descriptions (events first, then phrases) with strings in every vocab."""
    rows = []
    for i, k in enumerate(EVENTS):
        rows.append({"desc_id": len(rows), "kind": "event", "local_id": i,
                     "key": "|".join(x for x in k if x),
                     **{v: render_event(k, v) for v in VOCABS}})
    for i, k in enumerate(PHRASES):
        rows.append({"desc_id": len(rows), "kind": "phrase", "local_id": i,
                     "key": str(k), **{v: render_phrase(k, v) for v in VOCABS}})
    return rows


N_EVENTS = len(EVENTS)
N_PHRASES = len(PHRASES)
