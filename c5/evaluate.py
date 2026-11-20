"""Evaluator: gold models, gold checks, oracle drafts, relations and physical validity.

    uv run python -m c5.evaluate check-gold [--tasks-dir tasks]
    uv run python -m c5.evaluate draft-oracle [--tasks-dir tasks] [--force]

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
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError
from scipy import ndimage

from c5.scene import (
    MAX_TYPED_ACTIONS,
    Box,
    Door,
    OracleDialogue,
    OracleTurn,
    PosePatch,
    Relation,
    Room,
    Scene,
    Task,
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


def collisions(scene: Scene) -> list[tuple[str, str]]:
    objs = scene.objects
    return [
        (a.id, b.id)
        for i, a in enumerate(objs)
        for b in objs[i + 1:]
        if penetration(a, b) > COLLISION_M + EPS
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
    """Doors whose start point is not in the largest walkable region (ties count as largest)."""
    if not room.doors:
        return []
    ok, xs, zs = walkable(room, scene)
    labels, _ = ndimage.label(ok, structure=ndimage.generate_binary_structure(2, GRID_CONNECTIVITY))
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0  # background (not walkable)
    largest = int(sizes.max())
    out = []
    for door in room.doors:
        sx, sz = door_start(door, room)
        i = min(max(int(round(sx / GRID_M)), 0), len(xs) - 1)
        j = min(max(int(round(sz / GRID_M)), 0), len(zs) - 1)
        region = int(labels[i, j])
        if region == 0 or sizes[region] < largest:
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


# ------------------------------------------------------------------ CLI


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


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="c5.evaluate", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    cg = sub.add_parser("check-gold", help="validate every gold file against its task")
    cg.add_argument("--tasks-dir", type=Path, default=Path("tasks"))
    do = sub.add_parser("draft-oracle", help="write draft oracle replies from the gold")
    do.add_argument("--tasks-dir", type=Path, default=Path("tasks"))
    do.add_argument("--force", action="store_true", help="overwrite existing oracle files")
    args = p.parse_args(argv)
    if args.command == "check-gold":
        return _check_gold_cmd(args.tasks_dir)
    return _draft_oracle_cmd(args.tasks_dir, args.force)


if __name__ == "__main__":
    raise SystemExit(main())
