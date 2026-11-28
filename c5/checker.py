"""Checker: physical validity, declared intent and monotonicity, reported as FeedbackRecords.

Every threshold is copied from docs/relations.md; change it there first. The checker never sees
gold (hard rule 4): it judges the scene against physics and against the model's own declared
claims. It reports, it never repairs.

Parity: a typed reply (each of its actions) and a pose patch are both turned into
``RelationClaim``s, so the two format arms get word-for-word identical feedback for the same
claim. A reply's claims are all judged on the final scene.

Implementation choices not fixed by the docs (kept small, easy to change):
* ``EPS`` (1e-9 m or degrees): a value within EPS of a threshold counts as exactly on it, so
  inclusive comparisons (≤, ≥) pass there and strict ones (<, >) fail there
  (docs/conventions.md, numerical tolerance). Directions shorter than EPS are undefined.
* A wall counts as an anchor without a front: ``beside`` against a wall reduces to ``near``, and
  the directional relations are ``unknown`` for walls, as for frontless categories.
* "b's centre" for a wall anchor is the midpoint of that wall.
* Relative claims use the default delta; a typed ``amount`` does not change it (Direct claims
  have no amount, so this keeps the arms equal).
* Monotonicity: an earlier claim is superseded when its subject is targeted again this turn; only
  claims that held before this turn and fail after it are reported; relative claims and ``undo``
  turns are skipped.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np
from scipy import ndimage

from c5 import geometry as geo
from c5.scene import (
    NEGATION,
    Box,
    Door,
    FeedbackRecord,
    PosePatch,
    RelationClaim,
    Room,
    Scene,
    Status,
    TypedAction,
    TypedReply,
    Wall,
)

Output = TypedReply | TypedAction | PosePatch  # a model output, or one typed action of it

# ------------------------------------------------------------------ thresholds (relations.md)

NEAR_M = 0.50
SECTOR_DEG = 45.0
FACING_DEG = 15.0
AGAINST_WALL_M = 0.05
AGAINST_WALL_DEG = 5.0
RELATIVE_DELTA_M = 0.10
SAME_PLACE_M = 0.05  # in_place_of: centre within 0.05 m (relations.md, takes_place_of)
COLLISION_M = 0.02
BOUNDS_M = 0.01
DOOR_PATH_M = 0.80
MULTI_DOOR_SHARE = 0.5  # several doors: a door's region >= half the largest (relations.md)
GRID_M = 0.05
DOOR_START_M = 0.50

FRONTLESS = frozenset({"lamp", "round_table"})  # "lamp, round table" in relations.md
WALLS: tuple[Wall, ...] = ("north", "south", "east", "west")
EPS = 1e-9

DIRECTIONAL = {
    "left_of": (np.array([1.0, 0.0]), "left"),
    "right_of": (np.array([-1.0, 0.0]), "right"),
    "in_front_of": (np.array([0.0, 1.0]), "front"),
    "behind": (np.array([0.0, -1.0]), "back"),
}
RELATIVE = frozenset({"away_from", "toward"})
ONE_TURN = RELATIVE | {"in_place_of"}  # judged against the scene before the turn, never carried

Anchor = Box | str  # a Box, or a wall name

# ------------------------------------------------------------------ walls and doors


def inward_normal(wall: str) -> np.ndarray:
    return {
        "north": np.array([0.0, 1.0]),
        "south": np.array([0.0, -1.0]),
        "west": np.array([1.0, 0.0]),
        "east": np.array([-1.0, 0.0]),
    }[wall]


def wall_offset(points: np.ndarray, wall: str, room: Room) -> np.ndarray:
    """Signed distance of (x, z) points from a wall, positive inside the room."""
    x, z = points[:, 0], points[:, 1]
    return {
        "north": z,
        "south": room.depth - z,
        "west": x,
        "east": room.width - x,
    }[wall]


def wall_midpoint(wall: str, room: Room) -> np.ndarray:
    return {
        "north": np.array([room.width / 2, 0.0]),
        "south": np.array([room.width / 2, room.depth]),
        "west": np.array([0.0, room.depth / 2]),
        "east": np.array([room.width, room.depth / 2]),
    }[wall]


def box_wall_distance(box: Box, wall: str, room: Room) -> float:
    """Distance from the box to the wall plane (0 if it touches or crosses it)."""
    return max(0.0, float(wall_offset(geo.corners(box), wall, room).min()))


def door_start(door: Door, room: Room) -> tuple[float, float]:
    """The point DOOR_START_M into the room from the door's centre."""
    centre = {
        "north": np.array([door.offset, 0.0]),
        "south": np.array([door.offset, room.depth]),
        "west": np.array([0.0, door.offset]),
        "east": np.array([room.width, door.offset]),
    }[door.wall]
    p = centre + DOOR_START_M * inward_normal(door.wall)
    return float(p[0]), float(p[1])


def door_blocked(room: Room, objects: list[Box], door: Door) -> bool | None:
    """True if the door's walkable region is too small; None if undefined.

    With one door it must be (one of) the largest region; with several, at least half its size.
    """
    grid = geo.walkable(room, objects, DOOR_PATH_M, GRID_M)
    i, j = geo.cell_of(door_start(door, room), GRID_M)  # nearest grid point
    if not (0 <= i < grid.shape[0] and 0 <= j < grid.shape[1]):
        return None
    if not grid[i, j]:
        return True
    labels, _ = ndimage.label(grid)  # 4-connected, like geometry.reachable
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0  # background
    share = MULTI_DOOR_SHARE if len(room.doors) > 1 else 1.0
    return bool(sizes[labels[i, j]] < share * sizes.max())


# ------------------------------------------------------------------ helpers


def _angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    nu, nv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    if nu <= EPS or nv <= EPS:  # no direction (e.g. coincident centres): undefined
        return math.nan
    c = float(np.clip(u @ v / (nu * nv), -1.0, 1.0))
    return math.degrees(math.acos(c))


def _local(a: Box, b: Box) -> np.ndarray:
    """a's centre in b's local frame: (lx, lz), lx > 0 is b's left, lz > 0 its front."""
    left, front = geo.axes(b)
    d = np.array([a.x - b.x, a.z - b.z])
    return np.array([d @ left, d @ front])


def _name(anchor: Anchor) -> str:
    return f"the {anchor} wall" if isinstance(anchor, str) else anchor.id


def gap(a: Box, anchor: Anchor, room: Room) -> float:
    if isinstance(anchor, str):
        return box_wall_distance(a, anchor, room)
    return geo.distance(a, anchor)


def has_front(anchor: Anchor) -> bool:
    return not isinstance(anchor, str) and anchor.category not in FRONTLESS


def claim_text(c: RelationClaim) -> str:
    return f"{c.relation}({c.subject}, {c.anchor})" if c.anchor else f"{c.relation}({c.subject})"


def _record(
    status: Status,
    source: str,
    ids: Iterable[str],
    mode: str | None = None,
    hint: str | None = None,
) -> FeedbackRecord:
    return FeedbackRecord(
        status=status, source=source, matched_ids=[i for i in ids if i], failure_mode=mode,
        repair_hint=hint,
    )


# ------------------------------------------------------------------ relations


def _sector(a: Box, b: Box, relation: str) -> tuple[bool, float]:
    lx, lz = _local(a, b)
    holds = {
        "left_of": lx > EPS and lx + EPS >= abs(lz),
        "right_of": lx < -EPS and -lx + EPS >= abs(lz),
        "in_front_of": lz > EPS and lz > abs(lx) + EPS,
        "behind": lz < -EPS and -lz > abs(lx) + EPS,
    }[relation]
    off = _angle_deg(np.array([lx, lz]), DIRECTIONAL[relation][0])
    return bool(holds), off


def _directional(c: RelationClaim, a: Box, b: Anchor, text: str) -> FeedbackRecord:
    ids = [a.id, _name(b)]
    if not has_front(b):
        return _record("unknown", "intent", ids, "anchor_has_no_front",
                       f"{text}: {_name(b)} has no front, so {c.relation} is undefined")
    holds, off = _sector(a, b, c.relation)
    if holds:
        return _record("satisfied", "intent", ids)
    side = DIRECTIONAL[c.relation][1]
    if math.isnan(off):
        measured = f"{a.id}'s centre coincides with {b.id}'s"
    else:
        measured = f"{a.id} is {off:.0f}° from {b.id}'s {side} axis > {SECTOR_DEG:.0f}°"
    return _record("unsatisfied", "intent", ids, "wrong_side",
                   f"{text}: {measured}; move {a.id} to {b.id}'s {side} side")


def _near(a: Box, b: Anchor, room: Room, text: str) -> FeedbackRecord:
    dist = gap(a, b, room)
    ids = [a.id, _name(b)]
    if dist < NEAR_M - EPS:  # strict: exactly 0.50 m (within EPS) is not near
        return _record("satisfied", "intent", ids)
    return _record("unsatisfied", "intent", ids, "too_far",
                   f"{text}: edge distance {dist:.2f} m ≥ {NEAR_M:.2f} m; "
                   f"move {a.id} more than {dist - NEAR_M:.2f} m toward {_name(b)}")


def _beside(a: Box, b: Anchor, room: Room, text: str) -> FeedbackRecord:
    ids = [a.id, _name(b)]
    near = _near(a, b, room, text)
    if not has_front(b):  # beside reduces to near
        return near
    left, off_l = _sector(a, b, "left_of")
    right, off_r = _sector(a, b, "right_of")
    problems = []
    if not (left or right):
        off = min(off_l, off_r)
        problems.append(
            f"{a.id} is {off:.0f}° from {b.id}'s nearest side axis > {SECTOR_DEG:.0f}°; "
            f"move {a.id} to {b.id}'s left or right side"
        )
    if near.status != "satisfied":
        dist = gap(a, b, room)
        problems.append(
            f"edge distance {dist:.2f} m ≥ {NEAR_M:.2f} m; "
            f"move {a.id} more than {dist - NEAR_M:.2f} m toward {b.id}"
        )
    if not problems:
        return _record("satisfied", "intent", ids)
    mode = "wrong_side" if not (left or right) else "too_far"
    return _record("unsatisfied", "intent", ids, mode, f"{text}: " + "; ".join(problems))


def _facing(a: Box, b: Anchor, room: Room, text: str) -> FeedbackRecord:
    ids = [a.id, _name(b)]
    target = wall_midpoint(b, room) if isinstance(b, str) else np.array([b.x, b.z])
    off = _angle_deg(geo.front_vector(a), target - np.array([a.x, a.z]))
    if math.isnan(off):
        return _record("unsatisfied", "intent", ids, "coincident",
                       f"{text}: {a.id}'s centre coincides with {_name(b)}'s; move them apart")
    if off <= FACING_DEG + EPS:
        return _record("satisfied", "intent", ids)
    return _record("unsatisfied", "intent", ids, "not_facing",
                   f"{text}: {a.id}'s front is {off:.0f}° off the direction to {_name(b)} "
                   f"> {FACING_DEG:.0f}°; rotate {a.id} at least {off - FACING_DEG:.0f}° "
                   f"toward {_name(b)}")


def _against_wall(a: Box, wall: str | None, room: Room, text: str) -> FeedbackRecord:
    back = geo.corners(a)[:2]  # corners 0 and 1 are on the local -z side
    front = geo.front_vector(a)
    best: tuple[float, float, str] | None = None
    for w in [wall] if wall else WALLS:
        d = float(np.abs(wall_offset(back, w, room)).max())
        ang = _angle_deg(front, inward_normal(w))
        if d <= AGAINST_WALL_M + EPS and ang <= AGAINST_WALL_DEG + EPS:
            return _record("satisfied", "intent", [a.id, w])
        if best is None or d < best[0]:
            best = (d, ang, w)
    assert best is not None
    d, ang, w = best
    problems, mode = [], "off_wall"
    if d > AGAINST_WALL_M + EPS:
        problems.append(
            f"back edge {d:.2f} m from the {w} wall > {AGAINST_WALL_M:.2f} m; "
            f"move {a.id} back {d - AGAINST_WALL_M:.2f} m toward the {w} wall"
        )
    if ang > AGAINST_WALL_DEG + EPS:
        if not problems:
            mode = "not_parallel"
        problems.append(
            f"front is {ang:.0f}° off the {w} wall's inward normal > {AGAINST_WALL_DEG:.0f}°; "
            f"rotate {a.id} to face away from the {w} wall"
        )
    return _record("unsatisfied", "intent", [a.id, w], mode, f"{text}: " + "; ".join(problems))


def _relative(
    c: RelationClaim, a: Box, b: Anchor, room: Room, before: Scene, text: str
) -> FeedbackRecord:
    ids = [a.id, _name(b)]
    prev = {o.id: o for o in before.objects}
    a0 = prev.get(a.id)
    b0: Anchor | None = b if isinstance(b, str) else prev.get(b.id)
    if a0 is None or b0 is None:
        return _record("unknown", "intent", ids, "not_in_previous_scene",
                       f"{text}: needs both objects in the scene before this turn")
    change = gap(a, b, room) - gap(a0, b0, room)
    if c.relation == "away_from":
        if change >= RELATIVE_DELTA_M - EPS:
            return _record("satisfied", "intent", ids)
        return _record("unsatisfied", "intent", ids, "moved_too_little",
                       f"{text}: edge distance to {_name(b)} changed by {change:+.2f} m, needs "
                       f"≥ +{RELATIVE_DELTA_M:.2f} m; move {a.id} at least "
                       f"{RELATIVE_DELTA_M - change:.2f} m further from {_name(b)}")
    if -change >= RELATIVE_DELTA_M - EPS:
        return _record("satisfied", "intent", ids)
    return _record("unsatisfied", "intent", ids, "moved_too_little",
                   f"{text}: edge distance to {_name(b)} changed by {change:+.2f} m, needs "
                   f"≤ -{RELATIVE_DELTA_M:.2f} m; move {a.id} at least "
                   f"{RELATIVE_DELTA_M + change:.2f} m closer to {_name(b)}")


def _negated(
    c: RelationClaim, a: Box, b: Anchor, room: Room, before: Scene, after: Scene, text: str
) -> FeedbackRecord:
    ids = [a.id, _name(b)]
    base = c.relation.removeprefix(NEGATION)
    rec = evaluate_claim(c.model_copy(update={"relation": base}), room, before, after)
    if rec.status == "unknown":
        return _record("unknown", "intent", ids, rec.failure_mode,
                       f"{text}: {_name(b)} has no front, so {c.relation} is undefined")
    if rec.status == "unsatisfied":
        return _record("satisfied", "intent", ids)
    further = f"{NEAR_M - gap(a, b, room):.2f} m further from {_name(b)}"
    if base == "near" or (base == "beside" and not has_front(b)):
        fix = (f"edge distance {gap(a, b, room):.2f} m < {NEAR_M:.2f} m; "
               f"move {a.id} at least {further}")
    elif base == "beside":
        fix = (f"{a.id} is at {_name(b)}'s side and near it; move it off that side "
               f"or at least {further}")
    else:
        side = DIRECTIONAL[base][1]
        fix = f"{a.id} is on {_name(b)}'s {side} side; move it off that side"
    return _record("unsatisfied", "intent", ids, "forbidden_relation", f"{text}: {fix}")


def _in_place(c: RelationClaim, a: Box, before: Scene, text: str) -> FeedbackRecord:
    ids = [a.id, c.anchor or ""]
    b0 = next((o for o in before.objects if o.id == c.anchor), None)
    if b0 is None or c.anchor == c.subject:
        return _record("unsatisfied", "intent", ids, "unknown_id",
                       f"{text}: the anchor must be another object of the scene before this turn")
    dist = math.hypot(a.x - b0.x, a.z - b0.z)
    if dist <= SAME_PLACE_M + EPS:
        return _record("satisfied", "intent", ids)
    return _record("unsatisfied", "intent", ids, "wrong_place",
                   f"{text}: {a.id}'s centre is {dist:.2f} m from where {c.anchor} was "
                   f"> {SAME_PLACE_M:.2f} m; move {a.id} to ({b0.x:.2f}, {b0.z:.2f})")


def evaluate_claim(c: RelationClaim, room: Room, before: Scene, after: Scene) -> FeedbackRecord:
    """Judge one declared claim on ``after`` (relative claims compare with ``before``)."""
    text = claim_text(c)
    objs = {o.id: o for o in after.objects}
    a = objs.get(c.subject)
    if a is None:
        return _record("unsatisfied", "intent", [c.subject], "unknown_id",
                       f"{text}: no object with id {c.subject!r}")
    if c.relation == "against_wall":
        if c.anchor is not None and c.anchor not in WALLS:
            return _record("unsatisfied", "intent", [a.id, c.anchor], "anchor_not_wall",
                           f"{text}: the anchor must be a wall ({', '.join(WALLS)}) or empty")
        return _against_wall(a, c.anchor, room, text)
    if c.relation == "in_place_of":  # the anchor may be gone now: it is looked up in before
        return _in_place(c, a, before, text)
    if c.anchor is None:
        return _record("unsatisfied", "intent", [a.id], "missing_anchor",
                       f"{text}: {c.relation} needs an anchor")
    if c.anchor == c.subject:
        return _record("unsatisfied", "intent", [a.id], "self_reference",
                       f"{text}: the anchor must differ from the subject")
    b: Anchor | None = c.anchor if c.anchor in WALLS else objs.get(c.anchor)
    if b is None:
        return _record("unsatisfied", "intent", [a.id, c.anchor], "unknown_id",
                       f"{text}: no object or wall with id {c.anchor!r}")
    if c.relation.startswith(NEGATION):
        return _negated(c, a, b, room, before, after, text)
    if c.relation == "near":
        return _near(a, b, room, text)
    if c.relation == "beside":
        return _beside(a, b, room, text)
    if c.relation in DIRECTIONAL:
        return _directional(c, a, b, text)
    if c.relation == "facing":
        return _facing(a, b, room, text)
    return _relative(c, a, b, room, before, text)


# ------------------------------------------------------------------ physical validity


def check_physical(room: Room, scene: Scene) -> list[FeedbackRecord]:
    objs = scene.objects
    out: list[FeedbackRecord] = []

    hits = []
    for i, a in enumerate(objs):
        for b in objs[i + 1:]:
            p = geo.penetration(a, b)
            if p > COLLISION_M + EPS:
                hits.append(_record(
                    "unsatisfied", "collision", [a.id, b.id], "overlap",
                    f"{a.id} and {b.id} overlap by {p:.2f} m > {COLLISION_M:.2f} m; "
                    f"separate them by at least {p - COLLISION_M:.2f} m",
                ))
    out += hits or [_record("satisfied", "collision", [])]

    oob = []
    for o in objs:
        over = geo.out_of_bounds(o, room, BOUNDS_M + EPS)
        if over > 0:
            oob.append(_record(
                "unsatisfied", "bounds", [o.id], "out_of_room",
                f"{o.id} is {over:.2f} m outside the room > {BOUNDS_M:.2f} m; "
                f"move it at least {over - BOUNDS_M:.2f} m inward",
            ))
    out += oob or [_record("satisfied", "bounds", [])]

    for door in room.doors:
        blocked = door_blocked(room, objs, door)
        if blocked is None:
            out.append(_record("unknown", "door_path", [door.id], "door_outside_room",
                               f"{door.id}: its start point lies outside the room"))
        elif not blocked:
            out.append(_record("satisfied", "door_path", [door.id]))
        else:
            blockers = [
                o.id for o in objs
                if door_blocked(room, [x for x in objs if x.id != o.id], door) is False
            ]
            where = (
                f"move {', '.join(blockers)} out of the way" if blockers
                else f"move objects near {door.id} to open a path"
            )
            out.append(_record(
                "unsatisfied", "door_path", [door.id, *blockers], "blocked",
                f"{door.id}: no {DOOR_PATH_M:.2f} m wide path from {door.id} to the main floor "
                f"area; {where}",
            ))
    return out


# ------------------------------------------------------------------ claims, targets, check


def actions_of(output: Output) -> list[TypedAction]:
    """The typed actions in an output, in order (none for a patch)."""
    if isinstance(output, PosePatch):
        return []
    return list(output.actions) if isinstance(output, TypedReply) else [output]


def is_undo(output: Output) -> bool:
    return any(a.op == "undo" for a in actions_of(output))


def claims_of(output: Output) -> list[RelationClaim]:
    """The relations a model output declares: a patch's intent, or each typed action's relation."""
    if isinstance(output, PosePatch):
        return list(output.intent)
    return [
        RelationClaim(subject=a.obj or "", relation=a.relation, anchor=a.anchor)
        for a in actions_of(output)
        if a.relation is not None
    ]


def targets_of(output: Output) -> set[str]:
    """Object ids the output names as edited."""
    if isinstance(output, PosePatch):
        return {u.id for u in output.updates} | {b.id for b in output.adds} | set(output.deletes)
    ids: set[str] = set()
    for a in actions_of(output):
        if a.obj:
            ids.add(a.obj)
        if a.op == "swap" and a.anchor:
            ids.add(a.anchor)
    return ids


def check_monotonicity(
    room: Room, before: Scene, after: Scene, earlier: Sequence[RelationClaim], targets: set[str]
) -> list[FeedbackRecord]:
    """Warnings for earlier claims this turn broke (never a retry reason on its own)."""
    out, seen = [], set()
    for c in earlier:
        key = (c.subject, c.relation, c.anchor)
        if key in seen or c.relation in ONE_TURN or c.subject in targets:
            continue
        seen.add(key)
        if evaluate_claim(c, room, before, before).status != "satisfied":
            continue
        now = evaluate_claim(c, room, before, after)
        if now.status == "unsatisfied":
            detail = now.repair_hint.split(": ", 1)[-1] if now.repair_hint else ""
            out.append(_record(
                "unsatisfied", "monotonicity", now.matched_ids, "broke_earlier_intent",
                f"{claim_text(c)} held before this turn and no longer does: {detail}",
            ))
    return out


def check(
    room: Room,
    before: Scene,
    after: Scene,
    output: Output,
    earlier_claims: Sequence[RelationClaim] = (),
) -> list[FeedbackRecord]:
    """All feedback for one attempt: physical, then declared intent, then monotonicity."""
    records = check_physical(room, after)
    records += [evaluate_claim(c, room, before, after) for c in claims_of(output)]
    if not is_undo(output):
        records += check_monotonicity(room, before, after, earlier_claims, targets_of(output))
    return records


def needs_retry(records: Iterable[FeedbackRecord]) -> bool:
    """A checker retry is due for any failure except monotonicity warnings."""
    return any(r.status == "unsatisfied" and r.source != "monotonicity" for r in records)
