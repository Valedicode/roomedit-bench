"""Solver for the typed arm: turn a TypedAction into a concrete scene, deterministically.

Policy (docs/conventions.md, "Solver"):
* Candidate poses lie on the GRID_M grid (plus the current pose) and are tried in a fixed order:
  displacement from the reference point, then yaw change, then x, then z.
* The first candidate where the relation holds and the result is physically valid wins.
  "Holds" is decided by ``checker.evaluate_claim`` itself, so the solver and the checker can never
  disagree about a relation.
* Physically valid: the moved objects do not collide (> COLLISION_M) with anything, stay inside
  the room (BOUNDS_M), and no door becomes blocked that was open before the edit.
* Yaw changes only when the relation needs it: ``facing`` (turn to face the anchor exactly),
  ``against_wall`` (front along the wall's inward normal), and a ``move`` that must keep an
  earlier ``facing`` and has no valid pose at its current yaw.
* No qualifying candidate: the action is infeasible and the reason is returned.

Per op:
* ``move(obj, relation, anchor)``: grid search; away_from/toward are handled as a nudge.
* ``nudge(obj, away_from|toward, anchor, amount)``: step along the anchor-to-object direction (or
  the wall normal) until the distance changed by max(amount, RELATIVE_DELTA_M). If that pose is
  not valid, take the smallest move in any direction that changes the distance as much.
* ``move`` and ``add`` with ``in_place_of``: the centre goes where the anchor's centre was before
  the reply, so the anchor must be deleted or moved by an earlier action.
* ``rotate(obj, facing, anchor)`` keeps the current yaw if facing already holds, otherwise faces
  the anchor exactly; ``rotate(obj, amount)`` adds degrees;
  ``rotate(obj, against_wall)`` is handled as a move. A rotate turns in place when the turned
  object fits there; otherwise it takes the smallest move (same candidate order) that lets it
  turn, since a turn swings the corners out and can collide with a neighbour it touched.
* ``add(obj=new id, category, relation?, anchor?)``: footprint from the catalogue, yaw 0 unless the
  relation needs another; candidates ordered by distance to the anchor (or the room centre).
* ``delete(obj)`` removes it. ``swap(obj, anchor)`` exchanges centres, each keeps its yaw.
* ``undo`` needs the scene history and is handled by the executor.

A negated relation (``not_near`` ...) is searched like any other; with ``move`` it takes the
smallest change that makes the positive relation false.

``amount`` is ignored for ``move`` (the relation decides the pose).

Multi-action replies: the executor solves a reply's actions in order. ``keep`` carries the
relations declared by the earlier actions; a candidate is accepted only if they all still hold
(judged against ``turn_before``, the scene before the whole reply, as the checker does).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from c5 import checker as ck
from c5 import geometry as geo
from c5.scene import (
    NEGATION,
    Box,
    CatalogueEntry,
    RelationClaim,
    Room,
    Scene,
    TypedAction,
)

WALL_YAW = {"north": 0.0, "south": 180.0, "west": 90.0, "east": 270.0}
NUDGE_STEP_M = 0.01


@dataclass(frozen=True)
class Solution:
    """The solved scene, or ``None`` with a reason when the action is infeasible."""

    scene: Scene | None
    reason: str | None = None


def _infeasible(reason: str) -> Solution:
    return Solution(None, reason)


def _yaw_diff(a: float, b: float) -> float:
    d = (a - b) % 360.0
    return min(d, 360.0 - d)


def _with(scene: Scene, *boxes: Box, drop: Iterable[str] = ()) -> Scene:
    """Scene with ``boxes`` replacing (or added to) objects of the same id, minus ``drop``."""
    new = {b.id: b for b in boxes}
    gone = set(drop)
    objs = [new.pop(o.id, o) for o in scene.objects if o.id not in gone]
    objs += list(new.values())
    return scene.model_copy(update={"objects": objs})


def _pose(box: Box, x: float, z: float, yaw: float) -> Box:
    return box.model_copy(update={"x": float(x), "z": float(z), "yaw_deg": float(yaw) % 360.0})


# ------------------------------------------------------------------ validity


def physically_valid(room: Room, before: Scene, after: Scene, moved: Sequence[str]) -> bool:
    objs = {o.id: o for o in after.objects}
    for mid in moved:
        m = objs[mid]
        if geo.out_of_bounds(m, room, ck.BOUNDS_M + ck.EPS) > 0:
            return False
        for o in after.objects:
            if o.id != mid and geo.penetration(m, o) > ck.COLLISION_M + ck.EPS:
                return False
    for door in room.doors:
        if ck.door_blocked(room, after.objects, door) and not ck.door_blocked(
            room, before.objects, door
        ):
            return False
    return True


# ------------------------------------------------------------------ candidates


def _grid(room: Room) -> np.ndarray:
    xs = np.arange(0.0, room.width + ck.EPS, ck.GRID_M)
    zs = np.arange(0.0, room.depth + ck.EPS, ck.GRID_M)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    return np.column_stack([gx.ravel(), gz.ravel()])


def _facing_yaw(x: float, z: float, target: np.ndarray) -> float:
    return math.degrees(math.atan2(target[0] - x, target[1] - z)) % 360.0


def _target_point(anchor: ck.Anchor, room: Room) -> np.ndarray:
    if isinstance(anchor, str):
        return ck.wall_midpoint(anchor, room)
    return np.array([anchor.x, anchor.z])


def _candidates(
    box: Box, relation: str | None, anchor: ck.Anchor | None, room: Room,
    ref: np.ndarray, ref_yaw: float, face: Sequence[np.ndarray] = (),
) -> Iterator[Box]:
    """Candidate poses for ``box``, lazily, in the fixed solver order.

    ``face``: points the box may also turn towards (for ``facing`` relations it must keep).
    """
    rows: list[tuple[float, float, float]] = []  # (x, z, yaw)
    if relation == "against_wall":
        walls = [anchor] if isinstance(anchor, str) else list(ck.WALLS)
        for w in walls:
            n = ck.inward_normal(w)
            along = room.width if w in ("north", "south") else room.depth
            for u in np.arange(0.0, along + ck.EPS, ck.GRID_M):
                base = {"north": (u, 0.0), "south": (u, room.depth),
                        "west": (0.0, u), "east": (room.width, u)}[w]
                x, z = np.array(base) + (box.depth / 2) * n
                rows.append((x, z, WALL_YAW[w]))
    else:
        pts = np.vstack([_grid(room), [[box.x, box.z]]])
        target = _target_point(anchor, room) if anchor is not None else None
        for x, z in pts:
            rows.append((x, z, ref_yaw))
            rows.extend((x, z, _facing_yaw(x, z, p)) for p in face)
            if relation == "facing":
                # Keeping the current yaw comes first where facing already holds within its
                # tolerance; turning exactly to the anchor would break e.g. a kept against_wall.
                rows.append((x, z, _facing_yaw(x, z, target)))
    keyed = sorted(
        (
            math.hypot(x - ref[0], z - ref[1]), _yaw_diff(yaw, ref_yaw), round(x, 6), round(z, 6),
            x, z, yaw,
        )
        for x, z, yaw in rows
    )
    seen: set[tuple[float, float, float]] = set()
    for *_, x, z, yaw in keyed:
        k = (round(x, 6), round(z, 6), round(yaw % 360.0, 6))
        if k not in seen:
            seen.add(k)
            yield _pose(box, x, z, yaw)


def _radius(b: Box) -> float:
    return math.hypot(b.width, b.depth) / 2


def _could_hold(relation: str | None, cand: Box, anchor: ck.Anchor | None) -> bool:
    """Cheap necessary condition, so most candidates skip the full checker call."""
    if relation is None or anchor is None or isinstance(anchor, str):
        return True
    if relation in ("near", "beside"):
        centre = math.hypot(cand.x - anchor.x, cand.z - anchor.z)
        if centre - _radius(cand) - _radius(anchor) >= ck.NEAR_M:
            return False
    if relation in ck.DIRECTIONAL:
        return ck._sector(cand, anchor, relation)[0]
    return True


Keeps = Callable[[Scene], bool]  # do the earlier actions' relations still hold in this scene?


def _always(_: Scene) -> bool:
    return True


def _search(
    room: Room, scene: Scene, box: Box, relation: str | None, anchor_id: str | None,
    ref: np.ndarray, ref_yaw: float, keeps: Keeps = _always, keep_note: str = "",
    what: str | None = None, face: Sequence[str] = (),
) -> Solution:
    """``face``: anchors of ``facing`` relations the box must keep. The box keeps its yaw where
    possible; only if no such pose exists may it turn towards them."""
    anchor = _resolve(scene, anchor_id)
    claim = (
        RelationClaim(subject=box.id, relation=relation, anchor=anchor_id) if relation else None
    )
    targets = [_target_point(t, room) for i in face if (t := _resolve(scene, i)) is not None]
    passes = [()] if not targets or relation in ("facing", "against_wall") else [(), targets]
    candidates = (c for extra in passes
                  for c in _candidates(box, relation, anchor, room, ref, ref_yaw, extra))
    for cand in candidates:
        after = _with(scene, cand)
        if geo.out_of_bounds(cand, room, ck.BOUNDS_M + ck.EPS) > 0:
            continue
        if not _could_hold(relation, cand, anchor):
            continue
        if claim is not None and ck.evaluate_claim(claim, room, scene, after).status != "satisfied":
            continue
        if not keeps(after):
            continue
        if physically_valid(room, scene, after, [cand.id]):
            return Solution(after)
    if what is None:
        what = f"{relation}({box.id}, {anchor_id})" if relation else f"a free spot for {box.id}"
    return _infeasible(f"no valid pose satisfies {what}{keep_note}")


def _resolve(scene: Scene, anchor_id: str | None) -> ck.Anchor | None:
    if anchor_id is None:
        return None
    if anchor_id in ck.WALLS:
        return anchor_id
    return next((o for o in scene.objects if o.id == anchor_id), None)


# ------------------------------------------------------------------ ops


def _check_anchor(scene: Scene, a: TypedAction) -> str | None:
    """Reason the relation/anchor pair is unusable, or None."""
    if a.relation is None:
        return None
    if a.relation == "against_wall":
        if a.anchor is not None and a.anchor not in ck.WALLS:
            return f"against_wall needs a wall anchor ({', '.join(ck.WALLS)}) or none"
        return None
    if a.anchor is None:
        return f"{a.relation} needs an anchor"
    if a.anchor == a.obj:
        return "the anchor must differ from the object"
    anchor = _resolve(scene, a.anchor)
    if anchor is None:
        return f"no object or wall with id {a.anchor!r}"
    if a.relation.removeprefix(NEGATION) in ck.DIRECTIONAL and not ck.has_front(anchor):
        return f"{a.anchor} has no front, so {a.relation} is undefined"
    return None


def _place(
    room: Room, scene: Scene, box: Box, a: TypedAction, before: Scene, keeps: Keeps,
    keep_note: str,
) -> Solution:
    """Put ``box`` where the anchor's centre was before the reply (``in_place_of``)."""
    old = next((o for o in before.objects if o.id == a.anchor), None)
    if old is None or old.id == box.id:
        return _infeasible("in_place_of needs another object of the scene before this turn")
    cand = _pose(box, old.x, old.z, box.yaw_deg)
    after = _with(scene, cand)
    if (geo.out_of_bounds(cand, room, ck.BOUNDS_M + ck.EPS) <= 0 and keeps(after)
            and physically_valid(room, scene, after, [cand.id])):
        return Solution(after)
    return _infeasible(f"{box.id} does not fit where {old.id} was without a collision, leaving "
                       f"the room or blocking a door; remove or move {old.id} first{keep_note}")


def _nudge(
    room: Room, scene: Scene, box: Box, a: TypedAction, keeps: Keeps = _always,
    keep_note: str = "",
) -> Solution:
    if a.relation not in ck.RELATIVE:
        return _infeasible("nudge needs away_from or toward")
    anchor = _resolve(scene, a.anchor)
    assert anchor is not None
    if isinstance(anchor, str):
        direction = ck.inward_normal(anchor)
    else:
        d = np.array([box.x - anchor.x, box.z - anchor.z])
        if float(np.linalg.norm(d)) < ck.EPS:
            return _infeasible(f"{box.id} and {anchor.id} share a centre; no direction to nudge")
        direction = d / np.linalg.norm(d)
    if a.relation == "toward":
        direction = -direction
    need = max(a.amount or 0.0, ck.RELATIVE_DELTA_M)
    start = ck.gap(box, anchor, room)
    sign = 1.0 if a.relation == "away_from" else -1.0

    def enough(cand: Box) -> bool:
        return sign * (ck.gap(cand, anchor, room) - start) >= need - ck.EPS

    def fits(cand: Box) -> Scene | None:
        if geo.out_of_bounds(cand, room, ck.BOUNDS_M + ck.EPS) > 0:
            return None
        after = _with(scene, cand)
        ok = keeps(after) and physically_valid(room, scene, after, [cand.id])
        return after if ok else None

    # First the straight step, to the first point where the gap has changed enough.
    limit = math.hypot(room.width, room.depth)
    for s in np.arange(NUDGE_STEP_M, limit + ck.EPS, NUDGE_STEP_M):
        cand = _pose(box, box.x + s * direction[0], box.z + s * direction[1], box.yaw_deg)
        if enough(cand):
            if (after := fits(cand)) is not None:
                return Solution(after)
            break
    # It is blocked: the smallest move in any direction, in the usual candidate order.
    here = np.array([box.x, box.z])
    for cand in _candidates(box, None, None, room, here, box.yaw_deg):
        if enough(cand) and (after := fits(cand)) is not None:
            return Solution(after)
    return _infeasible(f"{box.id} cannot move {need:.2f} m {a.relation.replace('_', ' ')} "
                       f"{a.anchor} without a collision, leaving the room or blocking a door"
                       f"{keep_note}")


def solve(
    room: Room, scene: Scene, action: TypedAction, catalogue: Mapping[str, CatalogueEntry],
    *, keep: Sequence[RelationClaim] = (), turn_before: Scene | None = None,
) -> Solution:
    """Concrete scene for a typed action (``undo`` is the executor's job).

    ``keep``: relations declared by earlier actions of the same reply, which must still hold,
    judged against ``turn_before`` (the scene before the reply; defaults to ``scene``).
    """
    objs = {o.id: o for o in scene.objects}
    op = action.op
    if op == "undo":
        return _infeasible("undo is handled by the executor")
    before = turn_before or scene
    kept = ", ".join(ck.claim_text(c) for c in keep)
    keep_note = f" while keeping {kept}" if keep else ""

    def keeps(after: Scene) -> bool:
        return all(ck.evaluate_claim(c, room, before, after).status == "satisfied" for c in keep)

    if op == "add":
        if not action.obj:
            return _infeasible("add needs a new object id in obj")
        if action.obj in objs:
            return _infeasible(f"an object with id {action.obj!r} already exists")
        entry = catalogue.get(action.category or "")
        if entry is None:
            return _infeasible(f"no catalogue size for category {action.category!r}")
        if action.relation == "in_place_of":
            new = Box(id=action.obj, category=entry.category, x=0.0, z=0.0, yaw_deg=0.0,
                      width=entry.width, depth=entry.depth)
            return _place(room, scene, new, action, before, keeps, keep_note)
        if (reason := _check_anchor(scene, action)) is not None:
            return _infeasible(reason)
        if action.relation in ck.RELATIVE:
            return _infeasible(f"{action.relation} needs an object that already exists")
        new = Box(id=action.obj, category=entry.category, x=0.0, z=0.0, yaw_deg=0.0,
                  width=entry.width, depth=entry.depth)
        anchor = _resolve(scene, action.anchor)
        ref = (_target_point(anchor, room) if anchor is not None
               else np.array([room.width / 2, room.depth / 2]))
        return _search(room, scene, new, action.relation, action.anchor, ref, 0.0, keeps,
                       keep_note)

    if not action.obj or action.obj not in objs:
        return _infeasible(f"no object with id {action.obj!r}")
    box = objs[action.obj]

    if op == "delete":
        after = _with(scene, drop=[box.id])
        if keeps(after):
            return Solution(after)
        return _infeasible(f"deleting {box.id} breaks {kept}")

    if op == "swap":
        other = objs.get(action.anchor or "")
        if other is None or other.id == box.id:
            return _infeasible("swap needs a second, different object in anchor")
        a2 = _pose(box, other.x, other.z, box.yaw_deg)
        b2 = _pose(other, box.x, box.z, other.yaw_deg)
        after = _with(scene, a2, b2)
        if not keeps(after):
            return _infeasible(f"swapping {box.id} and {other.id} breaks {kept}")
        if physically_valid(room, scene, after, [a2.id, b2.id]):
            return Solution(after)
        return _infeasible(f"swapping {box.id} and {other.id} collides, leaves the room or "
                           f"blocks a door")

    if action.relation == "in_place_of":
        if op != "move":
            return _infeasible("in_place_of is used with move or add")
        return _place(room, scene, box, action, before, keeps, keep_note)

    if (reason := _check_anchor(scene, action)) is not None:
        return _infeasible(reason)

    if op == "rotate":
        # The search tries the current position first (displacement 0), so the object turns in
        # place whenever that fits, and otherwise moves as little as possible to where it fits.
        here = np.array([box.x, box.z])
        if action.relation in ("facing", "against_wall"):
            return _search(room, scene, box, action.relation, action.anchor, here,
                           box.yaw_deg, keeps, keep_note)
        if action.relation is None and action.amount is not None:
            turned = _pose(box, box.x, box.z, box.yaw_deg + action.amount)
            return _search(room, scene, turned, None, None, here, turned.yaw_deg, keeps,
                           keep_note, what=f"a spot where {box.id} fits turned to "
                                           f"{turned.yaw_deg:.0f}°")
        return _infeasible("rotate needs facing, against_wall or an amount in degrees")

    if op == "nudge" or (op == "move" and action.relation in ck.RELATIVE):
        if action.relation is None:
            return _infeasible("nudge needs away_from or toward and an anchor")
        return _nudge(room, scene, box, action, keeps, keep_note)

    # move
    if action.relation is None:
        return _infeasible("move needs a relation")
    face = [c.anchor for c in keep
            if c.subject == box.id and c.relation == "facing" and c.anchor is not None]
    return _search(room, scene, box, action.relation, action.anchor,
                   np.array([box.x, box.z]), box.yaw_deg, keeps, keep_note, face=face)
