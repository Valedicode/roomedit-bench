"""Agreement between the checker and the independent evaluator.

Both implement docs/relations.md separately (the evaluator never imports the checker). Random
scenes go to both, and their verdicts on every relation and on physical validity must match.
Scenes snap to the 0.05 m grid and to 15 degree yaws half of the time, because that is where
the solver lands and where thresholds are hit exactly. A disagreement is settled by
relations.md, never by changing the evaluator to match the checker.
"""

from __future__ import annotations

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from c5 import checker as ck
from c5 import evaluate as ev
from c5.scene import NEGATABLE, Box, Door, RelationClaim, Room, Scene

ROOM_W, ROOM_D = 5.0, 4.0
GRID = 0.05


def snapped(lo: float, hi: float) -> st.SearchStrategy[float]:
    return st.integers(round(lo / GRID), round(hi / GRID)).map(lambda k: round(k * GRID, 10))


def coordinate(lo: float, hi: float) -> st.SearchStrategy[float]:
    return st.one_of(snapped(lo, hi), st.floats(lo, hi, allow_nan=False))


yaws = st.one_of(st.integers(0, 23).map(lambda k: float(k * 15)),
                 st.floats(0, 360, exclude_max=True, allow_nan=False))
categories = st.sampled_from(["chair", "desk", "shelf", "lamp", "round_table"])


@st.composite
def boxes(draw, i: int) -> Box:
    return Box(id=f"o{i}", category=draw(categories), x=draw(coordinate(-0.3, ROOM_W + 0.3)),
               z=draw(coordinate(-0.3, ROOM_D + 0.3)), yaw_deg=draw(yaws),
               width=draw(coordinate(0.2, 1.6)), depth=draw(coordinate(0.2, 1.2)))


@st.composite
def rooms(draw) -> Room:
    doors = []
    for k in range(draw(st.integers(0, 2))):
        wall = draw(st.sampled_from(["north", "south", "east", "west"]))
        length = ROOM_W if wall in ("north", "south") else ROOM_D
        doors.append(Door(id=f"door_{k}", wall=wall, offset=draw(coordinate(0.45, length - 0.45)),
                          width=0.9))
    return Room(id="r", width=ROOM_W, depth=ROOM_D, doors=doors)


@st.composite
def scenes(draw, min_objects: int = 2) -> Scene:
    n = draw(st.integers(min_objects, 6))
    return Scene(room_id="r", objects=[draw(boxes(i)) for i in range(n)], version=0)


RELATIONS = ["near", "beside", "left_of", "right_of", "in_front_of", "behind", "facing"]
WALL_RELATIONS = ["near", "beside", "facing", "against_wall"]
WALLS = ["north", "south", "east", "west"]
SETTINGS = settings(max_examples=200, deadline=None,
                    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])


def checker_says(rel: str, a: Box, anchor: str | None, room: Room, before: Scene,
                 after: Scene) -> bool | None:
    rec = ck.evaluate_claim(RelationClaim(subject=a.id, relation=rel, anchor=anchor), room,
                            before, after)
    return None if rec.status == "unknown" else rec.status == "satisfied"


@SETTINGS
@given(rooms(), scenes())
def test_relations_between_objects_agree(room, scene):
    for a in scene.objects:
        for b in scene.objects:
            if a.id == b.id:
                continue
            for rel in RELATIONS:
                expected = checker_says(rel, a, b.id, room, scene, scene)
                if expected is None:  # directional relation on a frontless anchor: undefined
                    continue
                assert ev.relation_holds(rel, a, b, room) == expected, (rel, a, b)


@SETTINGS
@given(rooms(), scenes(min_objects=1))
def test_relations_to_walls_agree(room, scene):
    for a in scene.objects:
        for wall in WALLS:
            for rel in WALL_RELATIONS:
                expected = checker_says(rel, a, wall, room, scene, scene)
                assert ev.relation_holds(rel, a, wall, room) == expected, (rel, a, wall)
        expected = checker_says("against_wall", a, None, room, scene, scene)
        assert ev.relation_holds("against_wall", a, None, room) == expected, a


@SETTINGS
@given(rooms(), scenes())
def test_negated_relations_are_the_complement(room, scene):
    for a in scene.objects:
        for anchor in [b for b in scene.objects if b.id != a.id] + WALLS:
            name = anchor if isinstance(anchor, str) else anchor.id
            for rel in NEGATABLE:
                got = checker_says("not_" + rel, a, name, room, scene, scene)
                positive = checker_says(rel, a, name, room, scene, scene)
                if positive is None:
                    assert got is None, (rel, a, anchor)
                    continue
                assert got is not ev.relation_holds(rel, a, anchor, room), (rel, a, anchor)


@SETTINGS
@given(rooms(), scenes(), coordinate(-0.1, 0.1), coordinate(-0.1, 0.1))
def test_in_place_of_agrees_with_takes_place_of(room, before, dx, dz):
    a, b = before.objects[0], before.objects[1]
    moved = a.model_copy(update={"x": b.x + dx, "z": b.z + dz})
    after = before.model_copy(update={"objects": [moved, *before.objects[2:]]})
    got = checker_says("in_place_of", moved, b.id, room, before, after)
    assert got == ev.takes_place_of(moved, b)


@SETTINGS
@given(rooms(), scenes(), coordinate(-1.0, 1.0), coordinate(-1.0, 1.0))
def test_relative_relations_agree(room, before, dx, dz):
    a0, b = before.objects[0], before.objects[1]
    a1 = a0.model_copy(update={"x": a0.x + dx, "z": a0.z + dz})
    after = before.model_copy(update={"objects": [a1, *before.objects[1:]]})
    for anchor0, anchor1, name in [(b, b, b.id)] + [(w, w, w) for w in WALLS]:
        for rel in ("away_from", "toward"):
            expected = checker_says(rel, a1, name, room, before, after)
            got = ev.relation_holds(rel, a1, anchor1, room, a_before=a0, b_before=anchor0)
            assert got == expected, (rel, a0, a1, name)


@SETTINGS
@given(rooms(), scenes(min_objects=0))
def test_physical_validity_agrees(room, scene):
    records = ck.check_physical(room, scene)
    collisions = {tuple(sorted(r.matched_ids)) for r in records
                  if r.source == "collision" and r.status == "unsatisfied"}
    outside = {r.matched_ids[0] for r in records
               if r.source == "bounds" and r.status == "unsatisfied"}
    blocked = {r.matched_ids[0] for r in records
               if r.source == "door_path" and r.status == "unsatisfied"}
    phys = ev.physical(room, scene)
    assert {tuple(sorted(p)) for p in phys.collisions} == collisions
    assert set(phys.out_of_bounds) == outside
    assert set(phys.blocked_doors) == blocked
