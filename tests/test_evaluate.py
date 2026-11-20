"""Evaluator tests. Expected verdicts are worked out by hand and kept as golden files in
tests/fixtures/gold/ (relations, physical validity, gold checks, oracle drafts).
"""

import ast
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from hypothesis import assume, given
from hypothesis import strategies as st
from pydantic import ValidationError

from c5 import evaluate as ev
from c5.scene import (
    Box,
    OracleDialogue,
    PosePatch,
    Room,
    Scene,
    Task,
    TypedReply,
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


# ------------------------------------------------------------------ gold models


def test_new_object_references_parse():
    assert ev.parse_new_ref("+round_table@3") == ("round_table", 3)
    assert ev.parse_new_ref("chair_1") is None
    assert ev.parse_new_ref("+lamp") is None


@pytest.mark.parametrize("change", [
    {"subject": "north"},  # a wall is not an object
    {"anchor": "+lamp"},  # malformed reference
    {"anchor": "desk 1"},
    {"predicate": "between"},  # out of the vocabulary
    {"kind": "maybe"},
    {"note": "unknown fields are refused"},
])
def test_constraint_model_refuses_bad_values(change):
    base = {"id": "c1", "kind": "edit", "predicate": "near", "subject": "chair_1",
            "anchor": "desk_1"}
    with pytest.raises(ValidationError):
        ev.Constraint.model_validate(base | change)


def test_constraint_model_accepts_walls_and_new_objects_as_anchor():
    for a in ("north", "+lamp@0", "desk_1", None):
        ev.Constraint(id="c1", kind="edit", predicate="near", subject="+chair@2", anchor=a)


# ------------------------------------------------------------------ check-gold


def test_check_gold_accepts_the_fixtures():
    assert ev.check_gold_dir(FIXTURES) == (1, [])
    assert ev.check_gold_dir(OFFICE) == (1, [])


def office() -> tuple[dict, dict]:
    return load(OFFICE / "office_07.task.json"), load(OFFICE / "gold" / "gold_office_07.json")


def c_(g, turn, i):
    return g["turns"][turn]["constraints"][i]


def undo_of_undo(t, g):
    t["dialogue"]["turns"][3]["type"] = t["dialogue"]["turns"][4]["type"] = "undo"
    g["turns"][3] = {"turn_idx": 3, "targets": [], "undoes": 2}
    g["turns"][4] = {"turn_idx": 4, "targets": [], "undoes": 3}


def round_table_anchor(t, g):
    t["scene"]["objects"].append(obj("table_1", 4.5, 2.5, w=0.8, d=0.8, cat="round_table")
                                 .model_dump())
    c_(g, 1, 1)["anchor"] = "table_1"


CHECK_CASES = [
    (lambda t, g: g.update(dialogue_id="office_08"),
     "dialogue_id 'office_08' does not match the task's 'office_07'"),
    (lambda t, g: g["turns"].pop(), "needs one gold turn per dialogue turn, [0, 1, 2, 3, 4]"),
    (lambda t, g: g["turns"].reverse(), "needs one gold turn per dialogue turn"),
    (lambda t, g: c_(g, 1, 0).update(subject="chair_9"),
     "turn 1, c3: subject 'chair_9' is not an object of the starting scene"),
    (lambda t, g: g["turns"][4]["targets"].append("plant_2"),
     "turn 4: target 'plant_2' is not an object of the starting scene"),
    (lambda t, g: c_(g, 0, 1).update(subject="+sofa@0"),
     "turn 0, c2: subject +sofa@0: category 'sofa' is not in the catalogue"),
    (lambda t, g: c_(g, 0, 1).update(subject="+lamp@1"),
     "turn 0, c2: subject +lamp@1: refers to turn 1, later than its use in turn 0"),
    (lambda t, g: g["turns"][4]["targets"].append("+lamp@9"),
     "turn 4: target +lamp@9: turn 9 is not a turn of the dialogue"),
    (lambda t, g: g["turns"][0]["targets"].append("+lamp@0"),
     "turn 0: target +lamp@0 appears 2 times (at most one new object per category per turn)"),
    (lambda t, g: c_(g, 1, 1).update(id="c1"),
     "turn 1, c1: constraint id is not unique in the dialogue"),
    (lambda t, g: c_(g, 1, 1).update(id="c3"),
     "turn 1, c3: constraint id is not unique in the dialogue"),
    (lambda t, g: g["turns"][1].update(ends=["c5"]),
     "turn 1: ends 'c5', which is not a constraint of an earlier turn"),
    (lambda t, g: g["turns"][1].update(ends=["c3"]),
     "turn 1: ends 'c3', which is not a constraint of an earlier turn"),
    (lambda t, g: g["turns"][2].update(undoes=2),
     "turn 2: undoes 2, which is not an earlier turn"),
    (lambda t, g: g["turns"][2].update(undoes=1),
     "turn 2: undoes is set but the turn's type is correction"),
    (lambda t, g: t["dialogue"]["turns"][4].update(type="undo"),
     "turn 4: the turn's type is undo but the gold has no undoes"),
    (undo_of_undo, "turn 4: undoes turn 3, itself an undo turn"),
    (lambda t, g: c_(g, 1, 0).update(delta=0.3),
     "turn 1, c3: delta is only for away_from and toward"),
    (lambda t, g: c_(g, 2, 0).update(delta=0.0), "turn 2, c5: delta must be positive"),
    (lambda t, g: c_(g, 1, 1).update(anchor="+lamp@0"),
     "turn 1, c4: in_front_of must not use a lamp as anchor (authoring rule 4)"),
    (lambda t, g: c_(g, 1, 1).update(anchor="north"),
     "turn 1, c4: in_front_of must not use a wall as anchor (authoring rule 4)"),
    (round_table_anchor,
     "turn 1, c4: in_front_of must not use a round_table as anchor (authoring rule 4)"),
    (lambda t, g: c_(g, 0, 0).update(anchor="desk_1"), "turn 0, c1: exists takes no anchor"),
    (lambda t, g: c_(g, 1, 0).update(anchor="desk_1"),
     "turn 1, c3: against_wall needs a wall or null as anchor"),
    (lambda t, g: c_(g, 0, 1).update(anchor=None), "turn 0, c2: near needs an anchor"),
    (lambda t, g: c_(g, 3, 0).update(anchor="north"),
     "turn 3, c6: takes_place_of needs an object as anchor"),
    (lambda t, g: t["scene"]["objects"][1].update(x=1.7),
     "starting scene: desk_1 and chair_1 collide"),
    (lambda t, g: t["scene"]["objects"][5].update(x=0.15),
     "starting scene: plant_1 is outside the room"),
    (lambda t, g: t["scene"]["objects"][5].update(x=3.0, z=5.5),
     "starting scene: door door_1 is blocked"),
]


@pytest.mark.parametrize(("mutate", "problem"), CHECK_CASES, ids=[p for _, p in CHECK_CASES])
def test_check_gold_finds_each_problem(mutate, problem):
    task, gold = office()
    mutate(task, gold)
    found = ev.check_gold(Task.model_validate(task), ev.GoldDialogue.model_validate(gold))
    assert any(problem in p for p in found), found


def copy_office(tmp_path: Path) -> Path:
    tdir = tmp_path / "tdir"
    shutil.copytree(OFFICE, tdir, ignore=shutil.ignore_patterns("expected_*"))
    return tdir


def test_check_gold_cli(tmp_path, capsys):
    tdir = copy_office(tmp_path)
    assert ev.main(["check-gold", "--tasks-dir", str(tdir)]) == 0
    assert "1 task files checked, 0 problems" in capsys.readouterr().out
    gold_file = tdir / "gold" / "gold_office_07.json"
    gold = load(gold_file)
    c_(gold, 1, 0)["subject"] = "north"
    c_(gold, 1, 1)["anchor"] = "north"
    gold_file.write_text(json.dumps(gold), "utf-8")
    (tdir / "gold" / "gold_other.json").write_text("{}", "utf-8")
    assert ev.main(["check-gold", "--tasks-dir", str(tdir)]) == 1
    out = capsys.readouterr().out
    assert "turns.1.constraints.0.subject: Value error, 'north' is a wall, not an object" in out
    assert "gold_other.json: no task file for this dialogue" in out
    gold_file.unlink()
    assert ev.main(["check-gold", "--tasks-dir", str(tdir)]) == 1
    assert "missing (needed by office_07.task.json)" in capsys.readouterr().out
    assert ev.main(["check-gold", "--tasks-dir", str(tmp_path / "empty")]) == 1
    assert "no *.task.json files" in capsys.readouterr().out


def test_check_gold_reports_every_problem_at_once():
    task, gold = office()
    c_(gold, 0, 1)["subject"] = "+sofa@0"
    c_(gold, 1, 1)["anchor"] = "north"
    gold["turns"][2]["undoes"] = 2
    found = ev.check_gold(Task.model_validate(task), ev.GoldDialogue.model_validate(gold))
    assert len(found) == 4  # bad category, wall anchor, undoes not earlier, undoes on correction


# ------------------------------------------------------------------ draft-oracle


def test_draft_oracle_follows_the_mapping_table(tmp_path, capsys):
    tdir = copy_office(tmp_path)
    assert ev.main(["draft-oracle", "--tasks-dir", str(tdir)]) == 0
    written = tdir / "oracle" / "office_07.oracle.json"
    assert "office_07.oracle.json: written" in capsys.readouterr().out
    assert load(written) == load(OFFICE / "expected_office_07.oracle.json")
    OracleDialogue.model_validate_json(written.read_text("utf-8"))


def test_draft_oracle_never_overwrites_without_force(tmp_path, capsys):
    tdir = copy_office(tmp_path)
    out = tdir / "oracle" / "office_07.oracle.json"
    out.parent.mkdir()
    out.write_text("hand-written", "utf-8")
    assert ev.main(["draft-oracle", "--tasks-dir", str(tdir)]) == 0
    assert out.read_text("utf-8") == "hand-written"
    assert "exists, left unchanged (--force overwrites)" in capsys.readouterr().out
    assert ev.main(["draft-oracle", "--tasks-dir", str(tdir), "--force"]) == 0
    assert load(out) == load(OFFICE / "expected_office_07.oracle.json")


def test_draft_oracle_skips_gold_that_fails_check_gold(tmp_path, capsys):
    tdir = copy_office(tmp_path)
    gold_file = tdir / "gold" / "gold_office_07.json"
    gold = load(gold_file)
    c_(gold, 1, 0)["subject"] = "chair_9"
    gold_file.write_text(json.dumps(gold), "utf-8")
    assert ev.main(["draft-oracle", "--tasks-dir", str(tdir)]) == 1
    assert "not drafted, fix the gold first" in capsys.readouterr().out
    assert not (tdir / "oracle").exists()


def test_draft_oracle_for_the_fixture_dialogue():
    task = Task.model_validate(load(FIXTURES / "sample.task.json"))
    oracle, notes = ev.draft_oracle(task, ev.load_gold(FIXTURES, "fx_dialogue_1"))
    acts = [[(a.op, a.obj, a.relation, a.anchor) for a in t.reply.actions] for t in oracle.turns]
    assert acts == [[("move", "chair_1", "beside", "desk_1")],
                    [("rotate", "chair_1", "facing", "desk_1")],
                    [("undo", None, None, None)]]
    assert notes == []


def test_draft_oracle_names_new_objects_and_handles_odd_turns():
    task = Task.model_validate(load(OFFICE / "office_07.task.json"))
    task.scene.objects.append(obj("lamp_1", 3.0, 3.0, w=0.3, d=0.3))
    gold = ev.GoldDialogue.model_validate({"dialogue_id": "office_07", "turns": [
        {"turn_idx": 0, "targets": ["+lamp@0"], "constraints": [
            {"id": "c1", "kind": "edit", "predicate": "exists", "subject": "+lamp@0"},
            {"id": "c2", "kind": "edit", "predicate": "near", "subject": "+lamp@0",
             "anchor": "desk_1"}]},
        {"turn_idx": 1, "targets": ["chair_1"], "constraints": [
            {"id": "c3", "kind": "forbid", "predicate": "in_front_of", "subject": "chair_1",
             "anchor": "desk_1"}]},
        {"turn_idx": 2, "targets": ["+lamp@0"], "constraints": [
            {"id": "c4", "kind": "edit", "predicate": "toward", "subject": "+lamp@0",
             "anchor": "desk_1"}]},
        {"turn_idx": 3, "targets": ["+chair@3", "chair_1"], "constraints": [
            {"id": "c5", "kind": "edit", "predicate": "beside", "subject": "chair_1",
             "anchor": "+chair@3"},
            {"id": "c6", "kind": "edit", "predicate": "exists", "subject": "+chair@3"}]},
        {"turn_idx": 4, "targets": ["+lamp@0"], "constraints": [
            {"id": "c7", "kind": "edit", "predicate": "absent", "subject": "+lamp@0"},
            {"id": "c8", "kind": "edit", "predicate": "absent", "subject": "+lamp@4"}]},
    ]})
    oracle, notes = ev.draft_oracle(task, gold)
    replies = [t.reply for t in oracle.turns]
    acts = [[(a.op, a.obj, a.category, a.relation, a.anchor, a.amount) for a in r.actions]
            if isinstance(r, TypedReply) else "patch" for r in replies]
    assert acts == [
        [("add", "lamp_2", "lamp", "near", "desk_1", None)],  # lamp_1 is taken
        "patch",  # a forbid alone asks for nothing
        [("nudge", "lamp_2", None, "toward", "desk_1", 0.1)],  # no delta: the 0.10 m default
        [("add", "chair_2", "chair", None, None, None),  # chair_1 is taken
         ("move", "chair_1", None, "beside", "chair_2", None)],
        [("delete", "lamp_2", None, None, None, None)],  # "+lamp@4" absent: nothing to add
    ]
    assert replies[1] == PosePatch(updates=[], adds=[], deletes=[], intent=[])
    assert notes == ["turn 1: nothing to draft; left as an empty pose patch (no-op), "
                     "write it by hand"]
