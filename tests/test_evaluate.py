"""Evaluator tests. Expected verdicts are worked out by hand and kept as golden files in
tests/fixtures/gold/ (relations, physical validity).
"""

import ast
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from c5 import evaluate as ev
from c5.scene import (
    Box,
    Room,
    Scene,
)

FIXTURES = Path(__file__).parent / "fixtures"
GOLD = FIXTURES / "gold"
OFFICE = GOLD / "office"


def load(path: Path) -> dict:
    return json.loads(path.read_text("utf-8"))


def obj(i, x, z, yaw=0.0, w=0.5, d=0.5, cat=None) -> Box:
    return Box(id=i, category=cat or i.rsplit("_", 1)[0], x=x, z=z, yaw_deg=yaw, width=w, depth=d)


def scene(*objects: Box, room_id="r") -> Scene:
    return Scene(room_id=room_id, version=0, objects=list(objects))


# ------------------------------------------------------------------ relations (golden)

REL = load(GOLD / "relations.json")
ROOM6 = Room.model_validate(REL["room"])


def subject(spec):
    x, z, yaw, *size = spec
    w, d = size or (0.4, 0.4)
    return Box(id="box_1", category="chair", x=x, z=z, yaw_deg=yaw, width=w, depth=d)


def anchor(spec):
    if spec is None or spec in ev.WALLS:
        return spec
    return Box.model_validate(REL["objects"][spec])


@pytest.mark.parametrize("case", REL["cases"], ids=lambda c: c["name"])
def test_relation_golden(case):
    before = case.get("a_before")
    got = ev.relation_holds(
        case["relation"], subject(case["a"]), anchor(case["b"]), ROOM6,
        a_before=subject(before) if before else None, b_before=anchor(case.get("b_before")),
        delta=case.get("delta"),
    )
    assert got is case["expected"]


def test_golden_relations_cover_every_relation():
    assert {c["relation"] for c in REL["cases"]} == {
        "near", "beside", "left_of", "right_of", "in_front_of", "behind", "facing",
        "against_wall", "away_from", "toward",
    }


def test_edge_distance_by_hand():
    crate = anchor("crate")
    diamond = Box(id="d", category="crate", x=2.0, z=2.0, yaw_deg=45, width=1.0, depth=1.0)
    # centre to the crate's corner is 0.5 * sqrt(2); the diamond's edge is 0.5 from its centre
    assert ev.edge_distance(diamond, crate) == pytest.approx(math.sqrt(0.5) - 0.5)
    assert ev.penetration(diamond, crate) == 0.0
    a, b = obj("a_1", 1.0, 1.0, w=1.0, d=1.0), obj("b_1", 1.97, 1.2, w=1.0, d=1.0)
    assert ev.penetration(a, b) == pytest.approx(0.03)
    assert ev.edge_distance(a, b) == 0.0
    assert ev.wall_distance(obj("c_1", 0.25, 3.0), "west", ROOM6) == 0.0
    assert ev.wall_distance(obj("c_1", 1.25, 3.0), "west", ROOM6) == pytest.approx(1.0)


# ------------------------------------------------------------------ geometry properties

coord = st.floats(0.0, 6.0, allow_nan=False)
yaws = st.floats(0.0, 360.0, allow_nan=False, exclude_max=True)
sizes = st.floats(0.1, 2.0, allow_nan=False)
boxes = st.builds(
    lambda x, z, y, w, d: Box(id="b", category="thing", x=x, z=z, yaw_deg=y, width=w, depth=d),
    coord, coord, yaws, sizes, sizes,
)


def rigid(b: Box, turn: float, dx: float, dz: float) -> Box:
    """Turn the whole layout by ``turn`` degrees about the origin, then shift it."""
    t = ev.yaw_rad(turn)
    c, s = math.cos(t), math.sin(t)
    return b.model_copy(update={
        "x": b.x * c + b.z * s + dx, "z": -b.x * s + b.z * c + dz, "yaw_deg": b.yaw_deg + turn,
    })


@given(boxes, boxes)
def test_edge_distance_is_symmetric_and_consistent_with_penetration(a, b):
    d = ev.edge_distance(a, b)
    assert d >= 0.0
    assert d == pytest.approx(ev.edge_distance(b, a), abs=1e-9)
    assert ev.penetration(a, b) == pytest.approx(ev.penetration(b, a), abs=1e-9)
    if ev.penetration(a, b) > 0:
        assert d == 0.0


@given(boxes, boxes, yaws, st.floats(-3, 3), st.floats(-3, 3))
def test_rigid_motion_keeps_distances_and_local_frame(a, b, turn, dx, dz):
    a2, b2 = rigid(a, turn, dx, dz), rigid(b, turn, dx, dz)
    assert ev.edge_distance(a2, b2) == pytest.approx(ev.edge_distance(a, b), abs=1e-7)
    assert ev.penetration(a2, b2) == pytest.approx(ev.penetration(a, b), abs=1e-7)
    assert ev.local_xz(a2, b2) == pytest.approx(ev.local_xz(a, b), abs=1e-7)


@given(boxes, boxes)
def test_directional_sectors_partition_the_plane(a, b):
    assume(math.hypot(a.x - b.x, a.z - b.z) > 1e-6)
    hits = [ev.left_of(a, b), ev.right_of(a, b), ev.in_front_of(a, b), ev.behind(a, b)]
    assert sum(hits) == 1


@given(boxes, boxes)
def test_beside_implies_near(a, b):
    if ev.beside(a, b, ROOM6):
        assert ev.near(a, b, ROOM6)


@given(boxes, boxes, st.floats(-14.9, 14.9))
def test_facing_within_fifteen_degrees_of_the_bearing(a, b, off):
    assume(math.hypot(a.x - b.x, a.z - b.z) > 1e-3)
    bearing = math.degrees(math.atan2(b.x - a.x, b.z - a.z))
    assert ev.facing(a.model_copy(update={"yaw_deg": bearing + off}), b, ROOM6)
    assert not ev.facing(a.model_copy(update={"yaw_deg": bearing + 15.1 + abs(off)}), b, ROOM6)


@given(yaws, yaws)
def test_yaw_diff_is_a_symmetric_angle(a, b):
    d = ev.yaw_diff(a, b)
    assert 0.0 <= d <= 180.0
    assert d == pytest.approx(ev.yaw_diff(b, a))
    assert ev.yaw_diff(a, a + 360.0) == pytest.approx(0.0, abs=1e-9)


# ------------------------------------------------------------------ change and structure


@pytest.mark.parametrize(("x", "z", "yaw", "expected"), [
    (1.05, 1.0, 0, False),  # 0.05 m is not moved (> 0.05)
    (1.051, 1.0, 0, True),
    (1.03, 1.04, 0, False),  # 0.05 m diagonally
    (1.0, 1.0, 5, False),
    (1.0, 1.0, 5.5, True),
    (1.0, 1.0, 355, False),  # wraps: 5 deg
    (1.0, 1.0, 354, True),
])
def test_moved_thresholds(x, z, yaw, expected):
    assert ev.moved(obj("chair_1", 1.0, 1.0), obj("chair_1", x, z, yaw)) is expected


@pytest.mark.parametrize(("x", "z", "expected"), [
    (2.05, 2.0, True), (2.06, 2.0, False), (2.03, 2.04, True), (2.04, 2.04, False),
])
def test_takes_place_of_threshold(x, z, expected):
    assert ev.takes_place_of(obj("sofa_1", x, z), obj("armchair_1", 2.0, 2.0)) is expected


EARLIER = scene(obj("chair_1", 1.0, 1.0), obj("desk_1", 3.0, 1.0, w=1.2, d=0.6))


@pytest.mark.parametrize(("objects", "expected"), [
    ([obj("chair_1", 1.0, 1.0), obj("desk_1", 3.0, 1.0, w=1.2, d=0.6)], True),
    ([obj("chair_1", 1.03, 1.04, 5), obj("desk_1", 3.0, 1.0, w=1.2, d=0.6)], True),
    ([obj("chair_1", 1.06, 1.0), obj("desk_1", 3.0, 1.0, w=1.2, d=0.6)], False),
    ([obj("chair_1", 1.0, 1.0, 6), obj("desk_1", 3.0, 1.0, w=1.2, d=0.6)], False),
    ([obj("chair_1", 1.0, 1.0)], False),  # an object missing
    ([obj("chair_1", 1.0, 1.0), obj("desk_1", 3.0, 1.0, w=1.2, d=0.6),
      obj("lamp_1", 5.0, 5.0)], False),  # an extra object
])
def test_undo_check(objects, expected):
    assert ev.undo_holds(scene(*objects), EARLIER) is expected


# ------------------------------------------------------------------ physical validity (golden)

PHY = load(GOLD / "physical.json")


@pytest.mark.parametrize("case", PHY["cases"], ids=lambda c: c["name"])
def test_physical_golden(case):
    room = Room.model_validate(PHY["rooms"][case["room"]])
    s = scene(*(Box(id=i, category="thing", x=x, z=z, yaw_deg=y, width=w, depth=d)
                for i, x, z, y, w, d in case["objects"]))
    ph = ev.physical(room, s)
    assert [list(p) for p in ph.collisions] == case["collisions"]
    assert list(ph.out_of_bounds) == case["out_of_bounds"]
    assert list(ph.blocked_doors) == case["blocked_doors"]
    assert ph.ok is not (case["collisions"] or case["out_of_bounds"] or case["blocked_doors"])


def test_walkable_grid_spans_the_room_on_five_centimetre_points():
    room = Room.model_validate(PHY["rooms"]["plain"])
    ok, xs, zs = ev.walkable(room, scene())
    assert ok.shape == (81, 81)
    assert xs[0] == 0.0 and xs[-1] == pytest.approx(4.0)
    # walkable from 0.40 m to 3.60 m on both axes: 65 points each way
    assert int(ok.sum()) == 65 * 65


# ------------------------------------------------------------------ independence (hard rule 3)


FORBIDDEN = {"c5.checker", "c5.solver", "c5.executor", "c5.geometry", "c5.run", "c5.agents",
             "c5.llm"}


def test_evaluate_imports_no_checker_solver_or_executor_code():
    source = Path(ev.__file__).read_text("utf-8")
    imported = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
            imported |= {f"{node.module}.{a.name}" for a in node.names}
    assert not imported & FORBIDDEN
    code = ("import sys, c5.evaluate; "
            "print(' '.join(m for m in sys.modules if m.startswith('c5')))")
    loaded = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            check=True, cwd=Path(__file__).parent.parent).stdout.split()
    assert "c5.evaluate" in loaded
    assert not set(loaded) & FORBIDDEN
