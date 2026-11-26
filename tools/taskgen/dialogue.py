"""Seeded drafting of one dialogue: turn templates, gold constraints and an oracle pose per turn.

Every candidate turn is solved by a grid search through c5.evaluate predicates (the scoring
module), so the drafted gold is satisfiable by construction; the real pipeline (check-gold,
oracle replay, score) re-checks it afterwards.
"""

from __future__ import annotations

import math
import random

import numpy as np
from core import (
    GRID,
    WALL_YAW,
    WALLS,
    anchor_point,
    facing_yaw,
    half_extents,
    physical_ok,
    quick_ok,
)

from c5 import evaluate as ev
from c5.scene import Box, Room, Scene

NAME = {
    "dining_table": "dining table",
    "tv_stand": "TV stand",
    "round_table": "round table",
    "coffee_table": "coffee table",
    "side_table": "side table",
    "shoe_rack": "shoe rack",
    "coat_stand": "coat stand",
    "toy_box": "toy box",
    "console_table": "console table",
    "meeting_table": "meeting table",
}
PLURAL = {"shelf": "shelves", "bench": "benches"}
BESIDE_OK = {
    "bed",
    "sofa",
    "desk",
    "chair",
    "armchair",
    "wardrobe",
    "dresser",
    "cabinet",
    "sideboard",
    "shelf",
    "tv_stand",
    "bench",
    "nightstand",
    "console_table",
    "shoe_rack",
    "toy_box",
    "lamp",
    "round_table",
}
FRONT_OK = {
    "bed",
    "sofa",
    "desk",
    "armchair",
    "wardrobe",
    "dresser",
    "cabinet",
    "sideboard",
    "shelf",
    "tv_stand",
    "bench",
    "console_table",
    "shoe_rack",
    "chair",
    "toy_box",
}
BEHIND_OK = {"sofa", "armchair", "desk", "bench"}
MOVABLE = {
    "chair",
    "armchair",
    "lamp",
    "plant",
    "nightstand",
    "side_table",
    "round_table",
    "bench",
    "stool",
    "shelf",
    "beanbag",
    "toy_box",
    "coat_stand",
    "cabinet",
    "coffee_table",
    "console_table",
    "shoe_rack",
}
SMALL = {"chair", "lamp", "plant", "side_table", "stool", "coat_stand", "beanbag", "nightstand"}
FACERS = {"chair", "armchair", "sofa", "bench", "beanbag", "tv_stand", "desk"}
WALLABLE = {
    "shelf",
    "cabinet",
    "bench",
    "chair",
    "armchair",
    "nightstand",
    "dresser",
    "tv_stand",
    "sideboard",
    "console_table",
    "shoe_rack",
    "toy_box",
    "desk",
    "sofa",
}
GROUP = {
    "chair": "seat",
    "armchair": "seat",
    "stool": "seat",
    "beanbag": "seat",
    "bench": "seat",
    "lamp": "decor",
    "plant": "decor",
    "coat_stand": "decor",
    "shelf": "store",
    "cabinet": "store",
    "nightstand": "store",
    "side_table": "store",
    "toy_box": "store",
    "shoe_rack": "store",
    "console_table": "store",
    "round_table": "table",
    "coffee_table": "table",
}
FRONT_MOVERS = {
    "chair",
    "armchair",
    "stool",
    "beanbag",
    "bench",
    "coffee_table",
    "round_table",
    "side_table",
}
POS = {"near", "beside", "left_of", "right_of", "in_front_of", "behind", "against_wall"}
CATALOGUE_SIZE = {
    "chair": (0.5, 0.5),
    "lamp": (0.3, 0.3),
    "plant": (0.4, 0.4),
    "side_table": (0.45, 0.45),
    "stool": (0.4, 0.4),
}


def nm(cat: str) -> str:
    return NAME.get(cat, cat.replace("_", " "))


def plural(cat: str) -> str:
    n = nm(cat)
    return PLURAL.get(cat, n + "s")


# ------------------------------------------------------------------ constraints


def con(kind, pred, sid, aid=None, delta=None):
    return {"kind": kind, "predicate": pred, "sid": sid, "aid": aid, "delta": delta}


def value(c, B: dict, A: dict, room: Room) -> bool:
    """Whether c's predicate holds; B and A are the scene before and after, as id -> Box."""
    p, s, a = c["predicate"], c["sid"], c["aid"]
    if p == "exists":
        return s in A
    if p == "absent":
        return s not in A
    a1 = A.get(s)
    if a1 is None:
        return False
    if a is None or a in WALLS:
        b1 = b0 = a
    else:
        b1, b0 = A.get(a), B.get(a)
        if p == "takes_place_of":
            return b0 is not None and ev.takes_place_of(a1, b0)
        if b1 is None:
            return False
    if p in ev.RELATIVE:
        a0 = B.get(s)
        if a0 is None or b0 is None:
            return False
        return ev.relation_holds(p, a1, b1, room, a_before=a0, b_before=b0, delta=c["delta"])
    return ev.relation_holds(p, a1, b1, room)


def met(c, B, A, room) -> bool:
    v = value(c, B, A, room)
    return (not v) if c["kind"] == "forbid" else v


# ------------------------------------------------------------------ state


class State:
    def __init__(self, room: Room, scene: Scene, catalogue: list[str], rng: random.Random):
        self.room, self.scene, self.catalogue, self.rng = room, scene, catalogue, rng
        self.standing: list[dict] = []  # constraints in force, with "cid" and "turn"
        self.id2ref: dict[str, str] = {}
        self.turns: list[dict] = []  # accepted proposals
        self.n = 0
        self.placed: list[tuple[int, str]] = []  # (turn, object id) of every placement

    @property
    def t(self) -> int:
        return len(self.turns)

    def D(self) -> dict[str, Box]:
        return {o.id: o for o in self.scene.objects}

    def ref(self, oid):
        if oid is None or oid in WALLS:
            return oid
        return self.id2ref.get(oid, oid)


# ------------------------------------------------------------------ descriptions


def desc(st: State, oid: str, D: dict | None = None) -> str | None:
    """A phrase that picks out oid uniquely in the current scene, or None."""
    D = D or st.D()
    o = D[oid]
    same = [b for b in D.values() if b.category == o.category and b.id != oid]
    name = nm(o.category)
    if not same:
        return f"the {name}"
    room = st.room
    for w in WALLS:
        if ev.near(o, w, room) and not any(ev.near(b, w, room) for b in same):
            return f"the {name} that is by the {w} wall"
    counts = {}
    for b in D.values():
        counts[b.category] = counts.get(b.category, 0) + 1
    for a in sorted(D.values(), key=lambda b: ev.edge_distance(o, b)):
        if a.id == oid or a.category == o.category or counts[a.category] != 1:
            continue
        if ev.near(o, a, room) and not any(ev.near(b, a, room) for b in same):
            return f"the {name} that is by the {nm(a.category)}"
    for w in WALLS:
        dist = ev.wall_distance(o, w, room)
        if all(ev.wall_distance(b, w, room) - dist >= 0.3 for b in same):
            return f"the {name} closest to the {w} wall"
    return None


def adesc(st: State, a, D=None) -> str | None:
    return f"the {a} wall" if a in WALLS else desc(st, a, D)


def cap(s: str) -> str:
    return s[0].upper() + s[1:]


# ------------------------------------------------------------------ search


def _region(room, w, d, cons, D, cur: Box | None):
    x0, x1, z0, z1 = 0.0, room.width, 0.0, room.depth
    r = math.hypot(w, d) / 2
    for c in cons:
        if c["kind"] == "forbid":
            continue
        p, a = c["predicate"], c["aid"]
        box = None
        if p in POS and a not in WALLS and a is not None and p != "against_wall":
            A = D.get(a)
            if A is None:
                continue
            m = math.hypot(A.width, A.depth) / 2 + 0.5 + r
            box = (A.x - m, A.x + m, A.z - m, A.z + m)
        elif p == "near" and a in WALLS:
            m = 0.5 + r
            box = {
                "north": (0, room.width, 0, m),
                "south": (0, room.width, room.depth - m, room.depth),
                "west": (0, m, 0, room.depth),
                "east": (room.width - m, room.width, 0, room.depth),
            }[a]
        elif p == "against_wall" and a in WALLS:
            m = max(w, d) / 2 + 0.06
            box = {
                "north": (0, room.width, 0, m),
                "south": (0, room.width, room.depth - m, room.depth),
                "west": (0, m, 0, room.depth),
                "east": (room.width - m, room.width, 0, room.depth),
            }[a]
        elif p in ("away_from", "toward", "facing") and cur is not None and len(cons) == 1:
            box = (cur.x - 1.6, cur.x + 1.6, cur.z - 1.6, cur.z + 1.6)
        if box:
            x0, x1, z0, z1 = max(x0, box[0]), min(x1, box[1]), max(z0, box[2]), min(z1, box[3])
    return x0, x1, z0, z1


def search(
    st: State,
    proto: Box,
    cons: list[dict],
    ends: set,
    *,
    D_before=None,
    D_after=None,
    ref=None,
    yaw_default=None,
    need_change=True,
    count=True,
):
    """Poses for proto (an existing or new object) meeting cons and every standing constraint.

    Returns (best Box, slack) or None. Ordered like the solver: displacement from ref, then yaw
    change, then x, then z. Slack counts the physically valid poses on the 0.05 m grid.
    """
    room = st.room
    B = D_before if D_before is not None else st.D()
    base = dict(D_after if D_after is not None else B)
    cur = B.get(proto.id)
    standing = [c for c in st.standing if c["cid"] not in ends]
    walls = [c["aid"] for c in cons if c["predicate"] == "against_wall" and c["kind"] != "forbid"]
    face = [c for c in cons if c["predicate"] == "facing" and c["kind"] != "forbid"]
    if need_change and cur is not None:
        # the instruction must ask for a change: some edit does not hold yet
        if all(met(c, B, B, room) for c in cons if c["kind"] == "edit"):
            return None
    if yaw_default is None:
        yaw_default = [proto.yaw_deg]

    def yaws(x, z):
        if walls:
            return [WALL_YAW[walls[0]]]
        ys = list(yaw_default)
        for c in face:
            tgt = c["aid"]
            tx, tz = anchor_point(tgt if tgt in WALLS else base[tgt], room)
            if abs(tx - x) + abs(tz - z) > 1e-6:
                ys.append(round(facing_yaw(x, z, tx, tz), 4))
        return ys

    x0, x1, z0, z1 = _region(room, proto.width, proto.depth, cons, base, cur)
    xs = np.round(np.arange(math.ceil(x0 / GRID) * GRID, x1 + 1e-9, GRID), 4)
    zs = np.round(np.arange(math.ceil(z0 / GRID) * GRID, z1 + 1e-9, GRID), 4)
    rx, rz = (
        ref if ref is not None else ((cur.x, cur.z) if cur else (room.width / 2, room.depth / 2))
    )
    ryaw = cur.yaw_deg if cur else yaw_default[0]
    passing = []
    pts = [(float(x), float(z)) for x in xs for z in zs]
    if cur is not None:
        pts.append((cur.x, cur.z))
    seen = set()
    for x, z in pts:
        for yaw in yaws(x, z):
            key = (round(x, 4), round(z, 4), round(yaw % 360, 3))
            if key in seen:
                continue
            seen.add(key)
            ex, ez = half_extents(proto.width, proto.depth, yaw)
            if (
                x - ex < -0.01
                or x + ex > room.width + 0.01
                or z - ez < -0.01
                or z + ez > room.depth + 0.01
            ):
                continue
            b = proto.model_copy(update={"x": x, "z": z, "yaw_deg": yaw % 360})
            A = dict(base)
            A[b.id] = b
            if not all(met(c, B, A, room) for c in cons):
                continue
            if not all(met(c, B, A, room) for c in standing):
                continue
            passing.append((math.hypot(x - rx, z - rz), ev.yaw_diff(yaw, ryaw), x, z, b))
    if not passing:
        return None
    passing.sort(key=lambda p: p[:4])
    others = Scene(
        room_id=room.id, objects=[o for i, o in base.items() if i != proto.id], version=0
    )
    best = None
    for *_, b in passing:
        if quick_ok(room, others, b) and physical_ok(room, _scene(others, b)):
            best = b
            break
    if best is None:
        return None
    slack = None
    if count:
        sample = passing if len(passing) <= 80 else st.rng.sample(passing, 80)
        ok = sum(
            1
            for *_, b in sample
            if quick_ok(room, others, b) and physical_ok(room, _scene(others, b))
        )
        slack = ok * len(passing) / len(sample)
    return best, slack


def _scene(others: Scene, b: Box) -> Scene:
    return others.model_copy(update={"objects": [*others.objects, b]})


def slack_level(s: float) -> int:
    return 2 if s <= 15 else 1 if s <= 80 else 0
