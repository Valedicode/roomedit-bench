"""Evaluator: gold models, gold checks, oracle drafts and per-turn scores.

    uv run python -m c5.evaluate check-gold [--tasks-dir tasks]
    uv run python -m c5.evaluate draft-oracle [--tasks-dir tasks] [--force]
    uv run python -m c5.evaluate score <run_dir> [--tasks-dir tasks] [--out scores.csv]
    uv run python -m c5.evaluate sample [--split test] [--n 10] [--seed 1130]
    uv run python -m c5.evaluate agree <other_dir> [--tasks-dir tasks]

Only this module reads gold (``<tasks>/gold/gold_<dialogue_id>.json``, hard rule 2). It
implements every relation, structural check and physical-validity test itself from
docs/relations.md and must not import the checker, solver, executor or geometry modules (hard
rule 3), nor c5.run, c5.agents or c5.llm, which import the checker. File formats and the
scoring decisions follow docs/gold-format.md; the frame follows docs/conventions.md.

Thresholds are the constants below, each taken from relations.md. Where relations.md is silent,
the reading taken is a named constant or a small function in "Reading choices", so it is easy
to change.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, TextIO

import numpy as np
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError
from scipy import ndimage

from c5.scene import (
    MAX_TYPED_ACTIONS,
    NEGATABLE,
    NEGATION,
    Box,
    Door,
    OracleDialogue,
    OracleTurn,
    PosePatch,
    Relation,
    Room,
    Scene,
    Task,
    TurnLog,
    TypedAction,
    TypedReply,
)

# ------------------------------------------------------------------ thresholds (relations.md)

NEAR_M = 0.50  # near: edge-to-edge distance < 0.50 m
FACING_DEG = 15.0  # facing: angle <= 15 deg
WALL_GAP_M = 0.05  # against_wall: both back corners <= 0.05 m from the wall
WALL_ANGLE_DEG = 5.0  # against_wall: front within 5 deg of the wall's inward normal
DELTA_M = 0.10  # away_from / toward: default minimum change
MOVED_M = 0.05  # moved: centre shifted by > 0.05 m
MOVED_DEG = 5.0  # moved: yaw changed by > 5 deg
SAME_PLACE_M = 0.05  # takes_place_of and undo: centre within 0.05 m
SAME_YAW_DEG = 5.0  # undo: yaw within 5 deg
COLLISION_M = 0.02  # collision: interpenetration > 0.02 m
BOUNDS_M = 0.01  # bounds: a corner outside the room by > 0.01 m
PATH_WIDTH_M = 0.80  # door path: width of the path
GRID_M = 0.05  # door path: grid spacing
DOOR_START_M = 0.50  # door path: start point this far into the room from the door's centre

# ------------------------------------------------------------------ reading choices

# Float tolerance: a value within EPS of a threshold counts as exactly on it, so that "<=" and
# ">=" include the boundary and "<" and ">" exclude it despite rounding noise.
EPS = 1e-9
# Door path: a grid point is walkable when a disc of the path's width centred on it touches no
# box (distance >= half the width) and stays inside the room (same clearance from every wall).
PATH_CLEARANCE_M = PATH_WIDTH_M / 2
WALL_CLEARANCE_M = PATH_WIDTH_M / 2
# Grid points sit at multiples of GRID_M from the room's corner origin, edges included; a door's
# start point snaps to the nearest one. Regions are 4-connected (scipy structure of rank 1).
GRID_CONNECTIVITY = 1
SEVERAL_DOORS_SHARE = 0.5  # door path: with two or more doors, half the largest region will do
# Categories without a meaningful front (authoring rule 5). Walls are treated as frontless too:
# beside a wall reduces to near, and directional relations to a wall never hold.
FRONTLESS = frozenset({"lamp", "round_table"})

WALLS: tuple[str, ...] = ("north", "south", "east", "west")
DIRECTIONAL = frozenset({"left_of", "right_of", "in_front_of", "behind"})
RELATIVE = frozenset({"away_from", "toward"})
ONE_TURN = RELATIVE | {"takes_place_of"}  # checked only in their own turn (section 5)
STRUCTURAL = frozenset({"exists", "absent", "takes_place_of"})
# Inward normal of each wall, as the yaw whose front (sin t, cos t) points along it.
INWARD_YAW = {"north": 0.0, "south": 180.0, "west": 90.0, "east": 270.0}

# ------------------------------------------------------------------ geometry

Anchor = Box | str  # a str anchor is a wall name


def yaw_rad(yaw_deg: float) -> float:
    """The one place this module turns degrees into radians."""
    return math.radians(yaw_deg)


def axes(yaw_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """World (x, z) unit vectors of an object's front (local +z) and left (local +x)."""
    t = yaw_rad(yaw_deg)
    return np.array([math.sin(t), math.cos(t)]), np.array([math.cos(t), -math.sin(t)])


def corners(b: Box) -> np.ndarray:
    """Corners as (x, z) rows: back-right, back-left, front-left, front-right."""
    front, left = axes(b.yaw_deg)
    c = np.array([b.x, b.z])
    hf, hl = front * (b.depth / 2), left * (b.width / 2)
    return np.array([c - hf - hl, c - hf + hl, c + hf + hl, c + hf - hl])


def local_xz(a: Box, b: Box) -> tuple[float, float]:
    """a's centre in b's local frame: lx > 0 is b's left, lz > 0 is b's front."""
    front, left = axes(b.yaw_deg)
    d = np.array([a.x - b.x, a.z - b.z])
    return float(d @ left), float(d @ front)


def yaw_diff(a: float, b: float) -> float:
    """Smallest absolute difference of two yaws, in degrees (0..180)."""
    d = (a - b) % 360.0
    return min(d, 360.0 - d)


def shift(a: Box, b: Box) -> float:
    """Distance between two boxes' centres."""
    return math.hypot(a.x - b.x, a.z - b.z)


def penetration(a: Box, b: Box) -> float:
    """Interpenetration depth: the smallest overlap of the two footprints' projections on the
    four edge normals (separating axis test), so the shortest push that separates them. Zero
    when the boxes are apart or only touch."""
    pa, pb = corners(a), corners(b)
    depth = math.inf
    for n in (*axes(a.yaw_deg), *axes(b.yaw_deg)):
        qa, qb = pa @ n, pb @ n
        depth = min(depth, float(min(qa.max(), qb.max()) - max(qa.min(), qb.min())))
    return max(depth, 0.0)


def _point_segment(p: np.ndarray, s0: np.ndarray, s1: np.ndarray) -> float:
    d = s1 - s0
    t = float(np.clip((p - s0) @ d / (d @ d), 0.0, 1.0))
    return float(np.hypot(*(p - s0 - t * d)))


def edge_distance(a: Box, b: Box) -> float:
    """Edge-to-edge distance between two footprints; 0 when they touch or overlap."""
    if penetration(a, b) > 0.0:
        return 0.0
    pa, pb = corners(a), corners(b)
    return min(
        _point_segment(p, q[i], q[(i + 1) % 4])
        for ps, q in ((pa, pb), (pb, pa))
        for p in ps
        for i in range(4)
    )


def into_room(points: np.ndarray, wall: str, room: Room) -> np.ndarray:
    """Signed distance of (x, z) points from a wall's plane, positive on the room's side."""
    x, z = points[..., 0], points[..., 1]
    if wall == "north":
        return z
    if wall == "south":
        return room.depth - z
    if wall == "west":
        return x
    return room.width - x


def wall_distance(a: Box, wall: str, room: Room) -> float:
    """Distance from a's footprint to the wall plane; 0 when it touches or crosses it."""
    return max(float(into_room(corners(a), wall, room).min()), 0.0)


def wall_centre(wall: str, room: Room) -> tuple[float, float]:
    """Midpoint of a wall, used as its centre by ``facing``."""
    return {
        "north": (room.width / 2, 0.0),
        "south": (room.width / 2, room.depth),
        "west": (0.0, room.depth / 2),
        "east": (room.width, room.depth / 2),
    }[wall]


def distance(a: Box, b: Anchor, room: Room) -> float:
    """Edge-to-edge distance to an object, or distance to a wall's plane."""
    return wall_distance(a, b, room) if isinstance(b, str) else edge_distance(a, b)


# ------------------------------------------------------------------ relations (relations.md)


def near(a: Box, b: Anchor, room: Room) -> bool:
    return distance(a, b, room) < NEAR_M - EPS


def left_of(a: Box, b: Box) -> bool:
    lx, lz = local_xz(a, b)
    return lx > EPS and lx >= abs(lz) - EPS


def right_of(a: Box, b: Box) -> bool:
    lx, lz = local_xz(a, b)
    return lx < -EPS and -lx >= abs(lz) - EPS


def in_front_of(a: Box, b: Box) -> bool:
    lx, lz = local_xz(a, b)
    return lz > EPS and lz > abs(lx) + EPS


def behind(a: Box, b: Box) -> bool:
    lx, lz = local_xz(a, b)
    return lz < -EPS and -lz > abs(lx) + EPS


_DIRECTIONAL_FNS = {
    "left_of": left_of, "right_of": right_of, "in_front_of": in_front_of, "behind": behind,
}


def frontless(b: Anchor) -> bool:
    return isinstance(b, str) or b.category in FRONTLESS


def beside(a: Box, b: Anchor, room: Room) -> bool:
    """(left_of or right_of) and near; just near when b has no meaningful front."""
    if not near(a, b, room):
        return False
    return frontless(b) or left_of(a, b) or right_of(a, b)  # type: ignore[arg-type]


def facing(a: Box, b: Anchor, room: Room) -> bool:
    bx, bz = wall_centre(b, room) if isinstance(b, str) else (b.x, b.z)
    dx, dz = bx - a.x, bz - a.z
    if math.hypot(dx, dz) <= EPS:
        return False
    return yaw_diff(a.yaw_deg, math.degrees(math.atan2(dx, dz))) <= FACING_DEG + EPS


def against_wall(a: Box, room: Room, wall: str | None = None) -> bool:
    back = corners(a)[:2]
    for w in (wall,) if wall else WALLS:
        close = bool((np.abs(into_room(back, w, room)) <= WALL_GAP_M + EPS).all())
        if close and yaw_diff(a.yaw_deg, INWARD_YAW[w]) <= WALL_ANGLE_DEG + EPS:
            return True
    return False


def away_from(
    a0: Box, b0: Anchor, a1: Box, b1: Anchor, room: Room, delta: float | None = None
) -> bool:
    """The distance grew by at least delta (default 0.10 m) since the scene before the turn."""
    need = DELTA_M if delta is None else delta
    return distance(a1, b1, room) - distance(a0, b0, room) >= need - EPS


def toward(
    a0: Box, b0: Anchor, a1: Box, b1: Anchor, room: Room, delta: float | None = None
) -> bool:
    """The distance shrank by at least delta (default 0.10 m) since the scene before the turn."""
    need = DELTA_M if delta is None else delta
    return distance(a0, b0, room) - distance(a1, b1, room) >= need - EPS


def relation_holds(
    rel: str, a: Box, b: Anchor | None, room: Room, *, a_before: Box | None = None,
    b_before: Anchor | None = None, delta: float | None = None,
) -> bool:
    """One of the ten relations, with a as subject and b as anchor (a wall name or a box)."""
    if rel == "against_wall":
        return against_wall(a, room, b) if b is None or isinstance(b, str) else False
    if b is None:
        return False
    if rel in RELATIVE:
        if a_before is None or b_before is None:
            return False
        return (away_from if rel == "away_from" else toward)(a_before, b_before, a, b, room, delta)
    if rel in DIRECTIONAL:
        return False if isinstance(b, str) else _DIRECTIONAL_FNS[rel](a, b)
    if rel == "near":
        return near(a, b, room)
    if rel == "beside":
        return beside(a, b, room)
    if rel == "facing":
        return facing(a, b, room)
    raise ValueError(f"unknown relation {rel!r}")


# ------------------------------------------------------------------ change and structure


def moved(before: Box, after: Box) -> bool:
    """Centre shifted by more than 0.05 m or yaw changed by more than 5 deg."""
    return (shift(before, after) > MOVED_M + EPS
            or yaw_diff(before.yaw_deg, after.yaw_deg) > MOVED_DEG + EPS)


def changed(obj_id: str, before: dict[str, Box], after: dict[str, Box]) -> bool:
    """Moved, removed or added between two scenes."""
    b0, b1 = before.get(obj_id), after.get(obj_id)
    if b0 is None or b1 is None:
        return (b0 is None) != (b1 is None)
    return moved(b0, b1)


def takes_place_of(a_after: Box, b_before: Box) -> bool:
    return shift(a_after, b_before) <= SAME_PLACE_M + EPS


def undo_holds(scene: Scene, earlier: Scene) -> bool:
    """Same object ids as ``earlier`` and every object within 0.05 m and 5 deg of its pose."""
    now = {o.id: o for o in scene.objects}
    then = {o.id: o for o in earlier.objects}
    if set(now) != set(then):
        return False
    return all(
        shift(now[i], then[i]) <= SAME_PLACE_M + EPS
        and yaw_diff(now[i].yaw_deg, then[i].yaw_deg) <= SAME_YAW_DEG + EPS
        for i in now
    )


# ------------------------------------------------------------------ physical validity


@dataclass(frozen=True)
class Physical:
    collisions: tuple[tuple[str, str], ...]  # pairs of colliding object ids
    out_of_bounds: tuple[str, ...]  # objects with a corner outside the room
    blocked_doors: tuple[str, ...]  # door ids

    @property
    def ok(self) -> bool:
        return not (self.collisions or self.out_of_bounds or self.blocked_doors)


def collisions(scene: Scene, tolerance: float = COLLISION_M) -> list[tuple[str, str]]:
    """Pairs interpenetrating by more than ``tolerance`` (relations.md: 0.02 m; other values
    only for the exploratory sweep in ``c5.explore``)."""
    objs = scene.objects
    return [
        (a.id, b.id)
        for i, a in enumerate(objs)
        for b in objs[i + 1:]
        if penetration(a, b) > tolerance + EPS
    ]


def outside_by(b: Box, room: Room) -> float:
    """How far the box's furthest corner lies outside the room (Euclidean, 0 if inside)."""
    c = corners(b)
    dx = np.maximum(np.maximum(-c[:, 0], c[:, 0] - room.width), 0.0)
    dz = np.maximum(np.maximum(-c[:, 1], c[:, 1] - room.depth), 0.0)
    return float(np.hypot(dx, dz).max())


def out_of_bounds(room: Room, scene: Scene) -> list[str]:
    return [o.id for o in scene.objects if outside_by(o, room) > BOUNDS_M + EPS]


def door_start(door: Door, room: Room) -> tuple[float, float]:
    """A point DOOR_START_M into the room from the door's centre, along the inward normal."""
    if door.wall == "north":
        return door.offset, DOOR_START_M
    if door.wall == "south":
        return door.offset, room.depth - DOOR_START_M
    if door.wall == "west":
        return DOOR_START_M, door.offset
    return room.width - DOOR_START_M, door.offset


def _grid(length: float) -> np.ndarray:
    return np.arange(int(math.floor(length / GRID_M + EPS)) + 1) * GRID_M


def walkable(room: Room, scene: Scene) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Walkable mask over the door-path grid, indexed [x, z], with the grid's x and z values."""
    xs, zs = _grid(room.width), _grid(room.depth)
    px, pz = np.meshgrid(xs, zs, indexing="ij")
    ok = (
        (px >= WALL_CLEARANCE_M - EPS) & (px <= room.width - WALL_CLEARANCE_M + EPS)
        & (pz >= WALL_CLEARANCE_M - EPS) & (pz <= room.depth - WALL_CLEARANCE_M + EPS)
    )
    for b in scene.objects:
        front, left = axes(b.yaw_deg)
        dx, dz = px - b.x, pz - b.z
        ex = np.maximum(np.abs(dx * left[0] + dz * left[1]) - b.width / 2, 0.0)
        ez = np.maximum(np.abs(dx * front[0] + dz * front[1]) - b.depth / 2, 0.0)
        ok &= np.hypot(ex, ez) >= PATH_CLEARANCE_M - EPS
    return ok, xs, zs


def blocked_doors(room: Room, scene: Scene) -> list[str]:
    """Doors whose start point lies in no walkable region large enough.

    A room with one door needs the largest region (ties count as largest); a room with several
    doors needs a region at least half the size of the largest.
    """
    if not room.doors:
        return []
    ok, xs, zs = walkable(room, scene)
    labels, _ = ndimage.label(ok, structure=ndimage.generate_binary_structure(2, GRID_CONNECTIVITY))
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0  # background (not walkable)
    needed = int(sizes.max()) * (SEVERAL_DOORS_SHARE if len(room.doors) > 1 else 1.0)
    out = []
    for door in room.doors:
        sx, sz = door_start(door, room)
        i = min(max(int(round(sx / GRID_M)), 0), len(xs) - 1)
        j = min(max(int(round(sz / GRID_M)), 0), len(zs) - 1)
        region = int(labels[i, j])
        if region == 0 or sizes[region] < needed:
            out.append(door.id)
    return out


def physical(room: Room, scene: Scene) -> Physical:
    return Physical(
        collisions=tuple(collisions(scene)),
        out_of_bounds=tuple(out_of_bounds(room, scene)),
        blocked_doors=tuple(blocked_doors(room, scene)),
    )


# ------------------------------------------------------------------ gold models (section 9)

NEW_REF = re.compile(r"\+([A-Za-z0-9_.-]+)@(\d+)")
OBJECT_ID = re.compile(r"[A-Za-z0-9_.-]+")


def parse_new_ref(ref: str | None) -> tuple[str, int] | None:
    """(category, turn) of a ``+<category>@<turn>`` reference, or None for anything else."""
    m = NEW_REF.fullmatch(ref) if ref else None
    return (m[1], int(m[2])) if m else None


def _object_ref(v: str) -> str:
    if v in WALLS:
        raise ValueError(f"{v!r} is a wall, not an object")
    if not (NEW_REF.fullmatch(v) or OBJECT_ID.fullmatch(v)):
        raise ValueError(f"{v!r} is neither an object id nor a +<category>@<turn> reference")
    return v


def _anchor_ref(v: str) -> str:
    return v if v in WALLS else _object_ref(v)


ObjectRef = Annotated[str, AfterValidator(_object_ref)]
AnchorRef = Annotated[str, AfterValidator(_anchor_ref)]
Predicate = Relation | Literal["exists", "absent", "takes_place_of"]


class _Gold(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Constraint(_Gold):
    id: str = Field(min_length=1)
    kind: Literal["edit", "preserve", "forbid"]
    predicate: Predicate
    subject: ObjectRef  # object id or "+<category>@<turn>"
    anchor: AnchorRef | None = None  # object ref, wall name, or None
    delta: float | None = None  # away_from / toward only


class GoldTurn(_Gold):
    turn_idx: int
    targets: list[ObjectRef]
    constraints: list[Constraint] = []
    ends: list[str] = []
    undoes: int | None = None


class GoldDialogue(_Gold):
    dialogue_id: str
    turns: list[GoldTurn]


GOLD_DIR = "gold"  # <tasks>/gold/gold_<dialogue_id>.json
ORACLE_DIR = "oracle"  # <tasks>/oracle/<dialogue_id>.oracle.json


def gold_path(tasks_dir: Path, dialogue_id: str) -> Path:
    return tasks_dir / GOLD_DIR / f"gold_{dialogue_id}.json"


def load_gold(tasks_dir: Path, dialogue_id: str) -> GoldDialogue:
    return GoldDialogue.model_validate_json(gold_path(tasks_dir, dialogue_id).read_text("utf-8"))


def load_tasks(tasks_dir: Path) -> list[Task]:
    return [Task.model_validate_json(p.read_text("utf-8"))
            for p in sorted(tasks_dir.glob("*.task.json"))]


def _errors(e: ValidationError) -> list[str]:
    return [f"{'.'.join(str(x) for x in err['loc']) or '(file)'}: {err['msg']}"
            for err in e.errors()]


# ------------------------------------------------------------------ check-gold (sections 3, 8)


def check_gold(task: Task, gold: GoldDialogue) -> list[str]:
    """Every format and authoring-rule problem of one gold file against its task."""
    problems: list[str] = []
    did = task.dialogue.id
    if gold.dialogue_id != did:
        problems.append(f"dialogue_id {gold.dialogue_id!r} does not match the task's {did!r}")
    want = [t.idx for t in task.dialogue.turns]
    got = [g.turn_idx for g in gold.turns]
    if got != want:
        problems.append(f"turn_idx {got}: needs one gold turn per dialogue turn, {want} in order")
    start = {o.id: o for o in task.scene.objects}
    catalogue = {e.category for e in task.catalogue}
    types = {t.idx: t.type for t in task.dialogue.turns}
    undo_turns = {g.turn_idx for g in gold.turns if g.undoes is not None}

    def ref_problem(ref: str, t: int) -> str | None:
        new = parse_new_ref(ref)
        if new is None:
            return None if ref in start else f"{ref!r} is not an object of the starting scene"
        cat, k = new
        if cat not in catalogue:
            return f"{ref}: category {cat!r} is not in the catalogue"
        if k not in types:
            return f"{ref}: turn {k} is not a turn of the dialogue"
        if k > t:
            return f"{ref}: refers to turn {k}, later than its use in turn {t}"
        return None

    def anchor_kind(ref: str) -> str | None:
        if ref in WALLS:
            return "wall"
        new = parse_new_ref(ref)
        cat = new[0] if new else (start[ref].category if ref in start else None)
        return cat if cat in FRONTLESS else None

    earlier: set[str] = set()  # constraint ids of earlier turns
    for g in gold.turns:
        t = g.turn_idx
        at = f"turn {t}"
        for ref in g.targets:
            if (msg := ref_problem(ref, t)) is not None:
                problems.append(f"{at}: target {msg}")
        for ref in sorted({r for r in g.targets if g.targets.count(r) > 1}):
            why = ("at most one new object per category per turn" if parse_new_ref(ref)
                   else "listed more than once")
            problems.append(f"{at}: target {ref} appears {g.targets.count(ref)} times ({why})")
        this_turn: set[str] = set()
        for c in g.constraints:
            where = f"{at}, {c.id}"
            if c.id in earlier or c.id in this_turn:
                problems.append(f"{where}: constraint id is not unique in the dialogue")
            this_turn.add(c.id)
            for role, ref in (("subject", c.subject), ("anchor", c.anchor)):
                if ref is not None and ref not in WALLS and (msg := ref_problem(ref, t)):
                    problems.append(f"{where}: {role} {msg}")
            if c.predicate == "in_place_of":
                problems.append(f"{where}: write in_place_of as takes_place_of")
            if c.predicate.startswith(NEGATION):
                problems.append(f"{where}: write {c.predicate} as kind forbid with the "
                                "positive predicate")
            if c.predicate in ("exists", "absent"):
                if c.anchor is not None:
                    problems.append(f"{where}: {c.predicate} takes no anchor")
            elif c.predicate == "against_wall":
                if c.anchor is not None and c.anchor not in WALLS:
                    problems.append(f"{where}: against_wall needs a wall or null as anchor")
            elif c.anchor is None:
                problems.append(f"{where}: {c.predicate} needs an anchor")
            elif c.predicate == "takes_place_of" and c.anchor in WALLS:
                problems.append(f"{where}: takes_place_of needs an object as anchor")
            if c.delta is not None:
                if c.predicate not in RELATIVE:
                    problems.append(f"{where}: delta is only for away_from and toward")
                elif c.delta <= 0:
                    problems.append(f"{where}: delta must be positive")
            if c.predicate in DIRECTIONAL and c.anchor is not None:
                if (kind := anchor_kind(c.anchor)) is not None:
                    problems.append(f"{where}: {c.predicate} must not use a {kind} as anchor "
                                    "(authoring rule 4)")
        for e in g.ends:
            if e not in earlier:
                problems.append(f"{at}: ends {e!r}, which is not a constraint of an earlier turn")
        if g.undoes is not None:
            if not 0 <= g.undoes < t:
                problems.append(f"{at}: undoes {g.undoes}, which is not an earlier turn")
            elif g.undoes in undo_turns:
                problems.append(f"{at}: undoes turn {g.undoes}, itself an undo turn")
        kind = types.get(t)
        if kind == "undo" and g.undoes is None:
            problems.append(f"{at}: the turn's type is undo but the gold has no undoes")
        if kind is not None and kind != "undo" and g.undoes is not None:
            problems.append(f"{at}: undoes is set but the turn's type is {kind}")
        earlier |= this_turn

    ph = physical(task.room, task.scene)
    problems += [f"starting scene: {a} and {b} collide" for a, b in ph.collisions]
    problems += [f"starting scene: {o} is outside the room" for o in ph.out_of_bounds]
    problems += [f"starting scene: door {d} is blocked" for d in ph.blocked_doors]
    return problems


def check_gold_dir(tasks_dir: Path) -> tuple[int, list[str]]:
    """Check every task's gold file. Returns the number of task files and all problems."""
    problems: list[str] = []
    paths = sorted(tasks_dir.glob("*.task.json"))
    ids: set[str] = set()
    for path in paths:
        try:
            task = Task.model_validate_json(path.read_text("utf-8"))
        except ValidationError as e:
            problems += [f"{path}: {m}" for m in _errors(e)]
            continue
        ids.add(task.dialogue.id)
        gp = gold_path(tasks_dir, task.dialogue.id)
        if not gp.exists():
            problems.append(f"{gp}: missing (needed by {path.name})")
            continue
        try:
            gold = GoldDialogue.model_validate_json(gp.read_text("utf-8"))
        except ValidationError as e:
            problems += [f"{gp}: {m}" for m in _errors(e)]
            continue
        problems += [f"{gp}: {m}" for m in check_gold(task, gold)]
    for gp in sorted((tasks_dir / GOLD_DIR).glob("gold_*.json")):
        if gp.name.removeprefix("gold_").removesuffix(".json") not in ids:
            problems.append(f"{gp}: no task file for this dialogue")
    return len(paths), problems


# ------------------------------------------------------------------ draft-oracle (section 7)


def _action(
    op: str, obj: str | None = None, category: str | None = None, relation: str | None = None,
    anchor: str | None = None, amount: float | None = None,
) -> TypedAction:
    return TypedAction.model_validate({
        "op": op, "obj": obj, "category": category, "relation": relation, "anchor": anchor,
        "amount": amount,
    })


def _draft_turn(
    g: GoldTurn, taken: set[str], named: dict[str, str], notes: list[str]
) -> list[TypedAction]:
    """One obvious typed action per edit constraint, using the mapping table of section 7."""
    t = g.turn_idx
    edits = [c for c in g.constraints if c.kind == "edit"]
    forbids = [c for c in g.constraints if c.kind == "forbid"]

    def new_here(ref: str | None) -> bool:
        new = parse_new_ref(ref)
        return new is not None and new[1] == t

    first_relation: dict[str, Constraint] = {}
    for c in edits:
        if new_here(c.subject) and c.predicate not in STRUCTURAL:
            first_relation.setdefault(c.subject, c)
    used: set[str] = set()
    actions: list[TypedAction] = []

    def name(ref: str | None) -> str | None:
        return named.get(ref) if parse_new_ref(ref) else ref  # type: ignore[arg-type]

    def add(ref: str) -> None:
        if ref in named:
            return
        cat = parse_new_ref(ref)[0]  # type: ignore[index]
        n = 1
        while f"{cat}_{n}" in taken:
            n += 1
        named[ref] = f"{cat}_{n}"
        taken.add(named[ref])
        rel = first_relation.get(ref)
        if rel is not None:
            used.add(rel.id)
            if new_here(rel.anchor):
                add(rel.anchor)  # type: ignore[arg-type]
        actions.append(_action(
            "add", obj=named[ref], category=cat, relation=rel.predicate if rel else None,
            anchor=name(rel.anchor) if rel else None,
        ))

    swapped: set[frozenset[str]] = set()
    two_way = {(c.subject, c.anchor) for c in edits if c.predicate == "takes_place_of"}
    placed: list[TypedAction] = []  # one-way takes_place_of: after the anchor is gone or moved
    for c in edits:
        if c.predicate == "absent" and new_here(c.subject):
            continue  # nothing of that category may be added: no action
        for ref in (c.subject, c.anchor):
            if c.predicate != "absent" and new_here(ref):
                add(ref)  # type: ignore[arg-type]
        if c.id in used or c.predicate == "exists":
            continue
        a, b = name(c.subject), name(c.anchor)
        if a is None or (c.anchor is not None and b is None):
            notes.append(f"turn {t}, {c.id}: no drafted add names its object; write it by hand")
            continue
        if c.predicate == "absent":
            actions.append(_action("delete", obj=a))
        elif c.predicate == "takes_place_of" and (c.anchor, c.subject) not in two_way:
            placed.append(_action("move", obj=a, relation="in_place_of", anchor=b))
        elif c.predicate == "takes_place_of":
            if frozenset((a, b)) not in swapped:  # one swap covers both directions
                swapped.add(frozenset((a, b)))  # type: ignore[arg-type]
                actions.append(_action("swap", obj=a, anchor=b))
        elif c.predicate in RELATIVE:
            amount = DELTA_M if c.delta is None else c.delta
            actions.append(_action("nudge", obj=a, relation=c.predicate, anchor=b, amount=amount))
        elif c.predicate == "facing":
            actions.append(_action("rotate", obj=a, relation="facing", anchor=b))
        else:
            actions.append(_action("move", obj=a, relation=c.predicate, anchor=b))
    actions += placed
    for c in forbids:  # after the edits, so their relations are kept while moving away
        a, b = name(c.subject), name(c.anchor)
        if c.predicate not in NEGATABLE:
            notes.append(f"turn {t}, {c.id}: forbid {c.predicate} has no negated relation")
        elif a is None or b is None:
            notes.append(f"turn {t}, {c.id}: no drafted add names its object; write it by hand")
        else:
            actions.append(_action("move", obj=a, relation=NEGATION + c.predicate, anchor=b))
    return actions


def draft_oracle(task: Task, gold: GoldDialogue) -> tuple[OracleDialogue, list[str]]:
    """A draft oracle (typed replies) from gold, plus notes on turns to write by hand."""
    taken = {o.id for o in task.scene.objects}
    named: dict[str, str] = {}  # "+<category>@<turn>" -> id given to its drafted add
    notes: list[str] = []
    turns: list[OracleTurn] = []
    for g in gold.turns:
        reply: TypedReply | PosePatch
        if g.undoes is not None:
            reply = TypedReply(actions=[_action("undo")])  # undo must be the only action
            if any(c.kind == "edit" for c in g.constraints):
                notes.append(f"turn {g.turn_idx}: undo turn with edit constraints; only the "
                             "undo was drafted, check it by hand")
        else:
            actions = _draft_turn(g, taken, named, notes)
            if not actions:
                notes.append(f"turn {g.turn_idx}: nothing to draft; left as an empty pose "
                             "patch (no-op), write it by hand")
                reply = PosePatch(updates=[], adds=[], deletes=[], intent=[])
            else:
                if len(actions) > MAX_TYPED_ACTIONS:
                    notes.append(f"turn {g.turn_idx}: {len(actions)} actions drafted, kept the "
                                 f"first {MAX_TYPED_ACTIONS}; write it by hand")
                reply = TypedReply(actions=actions[:MAX_TYPED_ACTIONS])
        turns.append(OracleTurn(turn_idx=g.turn_idx, reply=reply))
    return OracleDialogue(dialogue_id=task.dialogue.id, turns=turns), notes


def draft_oracle_dir(tasks_dir: Path, force: bool = False) -> tuple[list[str], list[str]]:
    """Write drafts for every task whose gold passes check-gold. Returns (messages, problems)."""
    messages: list[str] = []
    problems: list[str] = []
    for path in sorted(tasks_dir.glob("*.task.json")):
        try:
            task = Task.model_validate_json(path.read_text("utf-8"))
        except ValidationError as e:
            problems += [f"{path}: {m}" for m in _errors(e)]
            continue
        gp = gold_path(tasks_dir, task.dialogue.id)
        out = tasks_dir / ORACLE_DIR / f"{task.dialogue.id}.oracle.json"
        if out.exists() and not force:
            messages.append(f"{out}: exists, left unchanged (--force overwrites)")
            continue
        if not gp.exists():
            problems.append(f"{gp}: missing (needed by {path.name})")
            continue
        try:
            gold = GoldDialogue.model_validate_json(gp.read_text("utf-8"))
        except ValidationError as e:
            problems += [f"{gp}: {m}" for m in _errors(e)]
            continue
        if found := check_gold(task, gold):
            problems += [f"{gp}: {m}" for m in found]
            problems.append(f"{out}: not drafted, fix the gold first")
            continue
        oracle, notes = draft_oracle(task, gold)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(oracle.model_dump_json(indent=2) + "\n", "utf-8", newline="\n")
        messages.append(f"{out}: written")
        messages += [f"  {task.dialogue.id} {n}" for n in notes]
    return messages, problems


# ------------------------------------------------------------------ scoring (sections 5, 6)


class Refs:
    """Resolves object references against a run's scenes s_0, s_1, ... (gold-format.md, 3).

    ``scenes[t]`` is the scene before turn t and ``scenes[t + 1]`` the scene after it.
    """

    def __init__(self, scenes: Sequence[Scene]):
        self.objs = [{o.id: o for o in s.objects} for s in scenes]

    def added(self, category: str, turn: int) -> list[str] | None:
        """Ids of that category present after ``turn`` and not before it (None if not run)."""
        if not 0 <= turn < len(self.objs) - 1:
            return None
        before, after = self.objs[turn], self.objs[turn + 1]
        return [i for i, o in after.items() if i not in before and o.category == category]

    def resolve(self, ref: str, turn: int) -> str | None:
        """Object id the reference names when used in ``turn``; None when unresolved."""
        new = parse_new_ref(ref)
        if new is None:
            return ref
        cat, k = new
        ids = self.added(cat, k) if k <= turn else None
        return ids[0] if ids is not None and len(ids) == 1 else None


def predicate_value(c: Constraint, turn: int, room: Room, refs: Refs) -> bool | None:
    """Whether c's predicate holds after ``turn``; None when a reference does not resolve."""
    before, after = refs.objs[turn], refs.objs[turn + 1]
    new = parse_new_ref(c.subject)
    if c.predicate == "absent" and new is not None and new[1] <= turn:
        if refs.added(*new) == []:
            return True  # none of that category was added
    sid = refs.resolve(c.subject, turn)
    if sid is None:
        return None
    if c.predicate == "exists":
        return sid in after
    if c.predicate == "absent":
        return sid not in after
    bid = None
    if c.anchor is not None and c.anchor not in WALLS:
        bid = refs.resolve(c.anchor, turn)
        if bid is None:
            return None
    a1 = after.get(sid)
    if c.predicate == "takes_place_of":
        b0 = before.get(bid) if bid is not None else None
        return a1 is not None and b0 is not None and takes_place_of(a1, b0)
    if a1 is None:
        return False
    b1: Anchor | None = c.anchor if bid is None else after.get(bid)
    if bid is not None and b1 is None:
        return False
    if c.predicate in RELATIVE:
        a0 = before.get(sid)
        b0b: Anchor | None = c.anchor if bid is None else before.get(bid)
        if a0 is None or b0b is None:
            return False
        return relation_holds(c.predicate, a1, b1, room, a_before=a0, b_before=b0b,
                              delta=c.delta)
    return relation_holds(c.predicate, a1, b1, room)


def constraint_met(c: Constraint, value: bool | None) -> bool:
    """edit and preserve must hold, forbid must not; an unresolved reference fails."""
    if value is None:
        return False
    return not value if c.kind == "forbid" else value


def no_longer_stands(gold: GoldDialogue, c_turn: int, c: Constraint, turn: int) -> bool:
    """Whether a constraint of turn ``c_turn`` is out of force after ``turn`` (section 5)."""
    if c.predicate in ONE_TURN:
        return True
    for u in range(c_turn + 1, turn + 1):
        g = gold.turns[u]
        if c.id in g.ends or g.undoes == c_turn:
            return True
        removes = {x.subject for x in g.constraints
                   if x.predicate == "absent" and x.kind != "forbid"}
        if c.subject in removes or c.anchor in removes:
            return True
    return False


def reference_correct(
    target_refs: Iterable[str], target_ids: set[str], before: dict[str, Box],
    after: dict[str, Box],
) -> bool:
    """A target changed and no other object of the same category as a target changed."""
    cats = {o.category for i in target_ids if (o := before.get(i) or after.get(i)) is not None}
    cats |= {new[0] for r in target_refs if (new := parse_new_ref(r)) is not None}
    if not any(changed(i, before, after) for i in target_ids):
        return False
    others = (set(before) | set(after)) - target_ids
    return not any(
        changed(i, before, after) for i in others
        if (before.get(i) or after[i]).category in cats
    )


UNDO_GOAL = "undo_check"


@dataclass
class TurnScore:
    turn_idx: int
    turn_type: str
    goals: dict[str, bool]  # this turn's constraint ids (and UNDO_GOAL) -> met
    standing: dict[str, bool]  # standing constraints that held when introduced -> still met
    physical: Physical
    non_targets: int | None  # None on undo turns
    unintended: int | None  # None on undo turns
    reference_correct: bool | None  # None unless a reference turn
    # mean centre shift (m) of the non-targets still present after the turn (relations.md,
    # "Change and preservation"); None on undo turns or when there are none
    untargeted_displacement: float | None = None

    @property
    def goals_met(self) -> int:
        return sum(self.goals.values())

    @property
    def goals_total(self) -> int:
        return len(self.goals)

    @property
    def all_goal(self) -> bool:
        return all(self.goals.values())

    @property
    def standing_kept(self) -> int:
        return sum(self.standing.values())

    @property
    def standing_total(self) -> int:
        return len(self.standing)

    @property
    def physical_ok(self) -> bool:
        return self.physical.ok


def score_dialogue(
    task: Task, gold: GoldDialogue, scenes_after: Sequence[Scene]
) -> list[TurnScore]:
    """Per-turn scores of one run of a dialogue, given each turn's committed scene in order."""
    turns = task.dialogue.turns
    if [t.idx for t in turns] != list(range(len(turns))):
        raise ValueError(f"{task.dialogue.id}: turn idx must be 0, 1, 2, ... in order")
    if [g.turn_idx for g in gold.turns] != [t.idx for t in turns]:
        raise ValueError(f"{task.dialogue.id}: gold turns do not match the dialogue "
                         "(run check-gold)")
    if len(scenes_after) > len(turns):
        raise ValueError(f"{task.dialogue.id}: {len(scenes_after)} scenes for {len(turns)} turns")
    room = task.room
    states = [task.scene, *scenes_after]
    refs = Refs(states)
    held: dict[str, bool] = {}  # constraint id -> met in its own turn
    out: list[TurnScore] = []
    for t, scene in enumerate(scenes_after):
        g = gold.turns[t]
        goals = {c.id: constraint_met(c, predicate_value(c, t, room, refs)) for c in g.constraints}
        if g.undoes is not None:
            goals[UNDO_GOAL] = 0 <= g.undoes < t and undo_holds(scene, states[g.undoes])
        held.update({c.id: goals[c.id] for c in g.constraints})
        standing = {
            c.id: constraint_met(c, predicate_value(c, t, room, refs))
            for u in range(t)
            for c in gold.turns[u].constraints
            if held.get(c.id) and not no_longer_stands(gold, u, c, t)
        }
        before, after = refs.objs[t], refs.objs[t + 1]
        target_ids = {i for r in g.targets if (i := refs.resolve(r, t)) is not None}
        non_targets = unintended = displacement = None
        if g.undoes is None:  # on undo turns the undo check covers every object
            others = [i for i in before if i not in target_ids]
            non_targets = len(others)
            unintended = sum(changed(i, before, after) for i in others)
            kept = [i for i in others if i in after]  # removed ones count in unintended
            if kept:
                displacement = round(sum(
                    math.hypot(after[i].x - before[i].x, after[i].z - before[i].z) for i in kept
                ) / len(kept), 4)
        ref_ok = None
        if turns[t].type == "reference":
            ref_ok = reference_correct(g.targets, target_ids, before, after)
        out.append(TurnScore(
            turn_idx=t, turn_type=turns[t].type, goals=goals, standing=standing,
            physical=physical(room, scene), non_targets=non_targets, unintended=unintended,
            reference_correct=ref_ok, untargeted_displacement=displacement,
        ))
    return out


def turn_success(t: TurnScore) -> bool:
    """docs/prereg.md: every goal met, the scene physically valid, every standing constraint
    kept."""
    return t.all_goal and t.physical_ok and t.standing_kept == t.standing_total


def chain_success(turns: Sequence[TurnScore], n_turns: int) -> bool:
    """Dialogue success as pre-registered (docs/prereg.md, primary metric): every turn
    succeeds. A run with fewer scored turns than the dialogue has does not succeed."""
    return n_turns > 0 and len(turns) == n_turns and all(turn_success(t) for t in turns)


@dataclass
class CellScore:
    """One cell (model x condition x seed x dialogue) of a run."""

    logs: list[TurnLog]
    turns: list[TurnScore]
    n_turns: int

    @property
    def chain_success(self) -> bool:
        return chain_success(self.turns, self.n_turns)


def score_cell(task: Task, gold: GoldDialogue, logs: Sequence[TurnLog]) -> CellScore:
    """Score one cell's turn logs (in turn order, as the runner writes them)."""
    if not logs:
        raise ValueError("no turns logged")
    key = (logs[0].dialogue_id, logs[0].model, logs[0].condition, logs[0].seed)
    for n, log in enumerate(logs):
        if (log.dialogue_id, log.model, log.condition, log.seed) != key:
            raise ValueError(f"line {n + 1}: belongs to another cell than line 1")
        if log.turn_idx != n:
            raise ValueError(f"line {n + 1}: turn_idx {log.turn_idx}, expected {n}")
    if key[0] != task.dialogue.id:
        raise ValueError(f"logs are for {key[0]!r}, task is {task.dialogue.id!r}")
    turns = score_dialogue(task, gold, [log.scene_after for log in logs])
    return CellScore(logs=list(logs), turns=turns, n_turns=len(task.dialogue.turns))


CSV_COLUMNS = (
    "model", "condition", "seed", "dialogue_id", "turn_idx", "turn_type", "goals_met",
    "goals_total", "all_goal", "standing_kept", "standing_total", "physical_ok", "collisions",
    "out_of_bounds", "doors_blocked", "non_targets", "unintended", "untargeted_displacement",
    "reference_correct",
    "attempts", "committed", "cost", "latency",
)


def csv_rows(cell: CellScore) -> list[dict[str, object]]:
    rows = []
    for log, s in zip(cell.logs, cell.turns, strict=True):
        rows.append({
            "model": log.model, "condition": log.condition, "seed": log.seed,
            "dialogue_id": log.dialogue_id, "turn_idx": s.turn_idx, "turn_type": s.turn_type,
            "goals_met": s.goals_met, "goals_total": s.goals_total, "all_goal": s.all_goal,
            "standing_kept": s.standing_kept, "standing_total": s.standing_total,
            "physical_ok": s.physical_ok, "collisions": len(s.physical.collisions),
            "out_of_bounds": len(s.physical.out_of_bounds),
            "doors_blocked": len(s.physical.blocked_doors), "non_targets": s.non_targets,
            "unintended": s.unintended, "untargeted_displacement": s.untargeted_displacement,
            "reference_correct": s.reference_correct,
            "attempts": len(log.attempts), "committed": log.committed, "cost": log.cost,
            "latency": log.latency,
        })
    return rows


def _cell_text(v: object) -> object:
    if v is None:
        return ""
    if isinstance(v, bool):
        return int(v)
    return v


def write_csv(cells: Iterable[CellScore], out: TextIO) -> int:
    """One row per turn: raw counts, booleans as 1/0, empty where not applicable."""
    w = csv.DictWriter(out, fieldnames=CSV_COLUMNS, lineterminator="\n")
    w.writeheader()
    n = 0
    for cell in cells:
        for row in csv_rows(cell):
            w.writerow({k: _cell_text(v) for k, v in row.items()})
            n += 1
    return n


def load_cell(path: Path) -> list[TurnLog]:
    return [TurnLog.model_validate_json(line)
            for line in path.read_text("utf-8").splitlines() if line.strip()]


def score_run(run_dir: Path, tasks_dir: Path) -> tuple[list[CellScore], list[str]]:
    """Score every ``*.jsonl`` cell of a run directory. Returns the cells and any problems."""
    tasks = {t.dialogue.id: t for t in load_tasks(tasks_dir)}
    golds: dict[str, GoldDialogue] = {}
    cells: list[CellScore] = []
    problems: list[str] = []
    for path in sorted(run_dir.glob("*.jsonl")):
        try:
            logs = load_cell(path)
        except ValidationError as e:
            problems += [f"{path}: {m}" for m in _errors(e)]
            continue
        if not logs:
            continue
        did = logs[0].dialogue_id
        if did not in tasks:
            problems.append(f"{path}: no task file for dialogue {did!r} in {tasks_dir}")
            continue
        try:
            if did not in golds:
                golds[did] = load_gold(tasks_dir, did)
            cells.append(score_cell(tasks[did], golds[did], logs))
        except (OSError, ValidationError, ValueError) as e:
            problems.append(f"{path}: {e}")
    return cells, problems


# ------------------------------------------------------------------ CLI


# ------------------------------------------------------------------ re-annotation agreement


def sample_dialogues(tasks: Sequence[Task], split: str, n: int, seed: int) -> list[str]:
    """A seeded draw of dialogue ids from one split, for the blind re-annotation."""
    import random

    ids = sorted(t.dialogue.id for t in tasks if t.dialogue.split == split)
    return sorted(random.Random(seed).sample(ids, min(n, len(ids))))


def _key(c: Constraint) -> tuple:
    delta = c.delta
    if c.predicate in RELATIVE and delta is None:
        delta = DELTA_M  # an omitted delta is the default
    return c.kind, c.predicate, c.subject, c.anchor, None if delta is None else round(delta, 3)


@dataclass
class TurnAgreement:
    turn_idx: int
    saved: int  # constraints in the saved gold
    other: int  # constraints in the re-annotation
    matched: int
    same: bool  # constraints, targets, ends and undoes all agree
    notes: list[str]


def agree_turn(saved: GoldTurn, other: GoldTurn, id_map: dict[str, str]) -> TurnAgreement:
    """Compare one turn. ``id_map`` maps re-annotation constraint ids to saved ids; it is
    extended with this turn's matches so later ``ends`` can be compared."""
    left = list(saved.constraints)
    matched, extra = 0, []
    for c in other.constraints:
        hit = next((s for s in left if _key(s) == _key(c)), None)
        if hit is None:
            extra.append(c)
            continue
        left.remove(hit)
        id_map[c.id] = hit.id
        matched += 1
    notes = [f"only in yours: {c.kind} {c.predicate}({c.subject}, {c.anchor})" for c in extra]
    notes += [f"only in saved: {c.kind} {c.predicate}({c.subject}, {c.anchor})" for c in left]
    if set(saved.targets) != set(other.targets):
        notes.append(f"targets: saved {sorted(saved.targets)}, yours {sorted(other.targets)}")
    ends = {id_map.get(e, f"?{e}") for e in other.ends}
    if set(saved.ends) != ends:
        notes.append(f"ends: saved {sorted(saved.ends)}, yours {sorted(other.ends)}")
    if saved.undoes != other.undoes:
        notes.append(f"undoes: saved {saved.undoes}, yours {other.undoes}")
    return TurnAgreement(saved.turn_idx, len(saved.constraints), len(other.constraints), matched,
                         not notes, notes)


def agree_dialogue(saved: GoldDialogue, other: GoldDialogue) -> list[TurnAgreement]:
    if [t.turn_idx for t in saved.turns] != [t.turn_idx for t in other.turns]:
        raise ValueError(f"{other.dialogue_id}: needs the same turns as the saved gold")
    id_map: dict[str, str] = {}
    return [agree_turn(s, o, id_map) for s, o in zip(saved.turns, other.turns, strict=True)]


def _agree_cmd(other_dir: Path, tasks_dir: Path) -> int:
    paths = sorted(other_dir.glob("gold_*.json"))
    if not paths:
        print(f"no gold_*.json files in {other_dir}")
        return 1
    rows: list[TurnAgreement] = []
    for path in paths:
        other = GoldDialogue.model_validate_json(path.read_text("utf-8"))
        turns = agree_dialogue(load_gold(tasks_dir, other.dialogue_id), other)
        rows += turns
        same = sum(t.same for t in turns)
        print(f"{other.dialogue_id}: {same}/{len(turns)} turns agree")
        for t in turns:
            for note in t.notes:
                print(f"  turn {t.turn_idx}: {note}")
    saved, ours, hit = (sum(getattr(t, k) for t in rows) for k in ("saved", "other", "matched"))
    dice = 2 * hit / (saved + ours) if saved + ours else 1.0
    print(f"{len(paths)} dialogues, {len(rows)} turns: {sum(t.same for t in rows)} turns agree "
          f"fully; constraints {hit} matched of {saved} saved and {ours} yours "
          f"(agreement {dice:.1%})")
    return 0


def _check_gold_cmd(tasks_dir: Path) -> int:
    n, problems = check_gold_dir(tasks_dir)
    if n == 0:
        print(f"no *.task.json files in {tasks_dir}")
        return 1
    for p in problems:
        print(p)
    print(f"{n} task files checked, {len(problems)} problems")
    return 1 if problems else 0


def _draft_oracle_cmd(tasks_dir: Path, force: bool) -> int:
    messages, problems = draft_oracle_dir(tasks_dir, force)
    for m in messages + problems:
        print(m)
    return 1 if problems else 0


def _score_cmd(run_dir: Path, tasks_dir: Path, out: Path | None) -> int:
    if not run_dir.is_dir():
        print(f"{run_dir}: not a directory", file=sys.stderr)
        return 1
    cells, problems = score_run(run_dir, tasks_dir)
    if out is None:
        rows = write_csv(cells, sys.stdout)
    else:
        with out.open("w", encoding="utf-8", newline="") as f:
            rows = write_csv(cells, f)
    for p in problems:
        print(p, file=sys.stderr)
    print(f"{rows} turns scored in {len(cells)} cells"
          + (f", written to {out}" if out else ""), file=sys.stderr)
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="c5.evaluate", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    cg = sub.add_parser("check-gold", help="validate every gold file against its task")
    cg.add_argument("--tasks-dir", type=Path, default=Path("tasks"))
    do = sub.add_parser("draft-oracle", help="write draft oracle replies from the gold")
    do.add_argument("--tasks-dir", type=Path, default=Path("tasks"))
    do.add_argument("--force", action="store_true", help="overwrite existing oracle files")
    sc = sub.add_parser("score", help="score a run directory, one CSV row per turn")
    sc.add_argument("run_dir", type=Path)
    sc.add_argument("--tasks-dir", type=Path, default=Path("tasks"))
    sc.add_argument("--out", type=Path, default=None, help="CSV path (default: stdout)")
    sa = sub.add_parser("sample", help="seeded draw of dialogues for the re-annotation")
    sa.add_argument("--tasks-dir", type=Path, default=Path("tasks"))
    sa.add_argument("--split", default="test")
    sa.add_argument("--n", type=int, default=10)
    sa.add_argument("--seed", type=int, default=1130)
    ag = sub.add_parser("agree", help="compare re-annotated gold with the saved gold")
    ag.add_argument("other_dir", type=Path, help="folder of gold_<dialogue_id>.json files")
    ag.add_argument("--tasks-dir", type=Path, default=Path("tasks"))
    args = p.parse_args(argv)
    if args.command == "sample":
        for did in sample_dialogues(load_tasks(args.tasks_dir), args.split, args.n, args.seed):
            print(did)
        return 0
    if args.command == "agree":
        return _agree_cmd(args.other_dir, args.tasks_dir)
    if args.command == "check-gold":
        return _check_gold_cmd(args.tasks_dir)
    if args.command == "draft-oracle":
        return _draft_oracle_cmd(args.tasks_dir, args.force)
    return _score_cmd(args.run_dir, args.tasks_dir, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
