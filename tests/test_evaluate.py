"""Evaluator tests. Expected verdicts are worked out by hand and kept as golden files in
tests/fixtures/gold/ (relations, physical validity, a synthetic run and its CSV, oracle drafts).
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
    Attempt,
    Box,
    OracleDialogue,
    PosePatch,
    Room,
    Scene,
    Task,
    TokenUsage,
    TurnLog,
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
    (lambda t, g: c_(g, 0, 1).update(predicate="in_place_of"),
     "turn 0, c2: write in_place_of as takes_place_of"),
    (lambda t, g: c_(g, 0, 1).update(predicate="not_near"),
     "turn 0, c2: write not_near as kind forbid with the positive predicate"),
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
        [("move", "chair_1", None, "not_in_front_of", "desk_1", None)],  # forbid
        [("nudge", "lamp_2", None, "toward", "desk_1", 0.1)],  # no delta: the 0.10 m default
        [("add", "chair_2", "chair", None, None, None),  # chair_1 is taken
         ("move", "chair_1", None, "beside", "chair_2", None)],
        [("delete", "lamp_2", None, None, None, None)],  # "+lamp@4" absent: nothing to add
    ]
    assert notes == []


def test_draft_oracle_notes_what_it_cannot_draft():
    task = Task.model_validate(load(OFFICE / "office_07.task.json"))
    gold = ev.GoldDialogue.model_validate({"dialogue_id": "office_07", "turns": [
        {"turn_idx": 0, "targets": ["chair_1"], "constraints": [
            {"id": "c1", "kind": "forbid", "predicate": "facing", "subject": "chair_1",
             "anchor": "desk_1"}]},
    ]})
    oracle, notes = ev.draft_oracle(task, gold)
    assert oracle.turns[0].reply == PosePatch(updates=[], adds=[], deletes=[], intent=[])
    assert notes == ["turn 0, c1: forbid facing has no negated relation",
                     "turn 0: nothing to draft; left as an empty pose patch (no-op), "
                     "write it by hand"]


# ------------------------------------------------------------------ references and predicates


# Scenes s_0..s_3: turn 0 adds lamp_9, turn 1 adds lamp_4, turn 2 removes lamp_9.
S0 = scene(obj("desk_1", 1.0, 1.0, w=1.2, d=0.6), obj("chair_1", 3.0, 1.0))
S1 = scene(*S0.objects, obj("lamp_9", 1.0, 1.6, w=0.3, d=0.3))
S2 = scene(*S1.objects, obj("lamp_4", 4.0, 4.0, w=0.3, d=0.3))
S3 = scene(*(o for o in S2.objects if o.id != "lamp_9"))
REFS = ev.Refs([S0, S1, S2, S3])


@pytest.mark.parametrize(("ref", "turn", "expected"), [
    ("chair_1", 0, "chair_1"),
    ("+lamp@0", 0, "lamp_9"),
    ("+lamp@0", 2, "lamp_9"),  # follows the id, though another lamp came later
    ("+lamp@1", 1, "lamp_4"),
    ("+lamp@1", 0, None),  # used before its turn
    ("+chair@0", 0, None),  # none of that category added
    ("+lamp@5", 5, None),  # not run
])
def test_reference_resolution(ref, turn, expected):
    assert REFS.resolve(ref, turn) == expected


def con(predicate, subject, anchor=None, kind="edit", delta=None, cid="c1") -> ev.Constraint:
    return ev.Constraint(id=cid, kind=kind, predicate=predicate, subject=subject, anchor=anchor,
                         delta=delta)


@pytest.mark.parametrize(("c", "turn", "value"), [
    (con("exists", "+lamp@0"), 0, True),
    (con("near", "+lamp@0", "desk_1"), 0, True),  # gap 0.15 m
    (con("exists", "+lamp@0"), 2, False),  # removed in turn 2
    (con("absent", "+lamp@0"), 2, True),
    (con("absent", "+lamp@0"), 1, False),
    (con("absent", "+chair@1"), 1, True),  # none of that category was added
    (con("exists", "+chair@1"), 1, None),  # unresolved
    (con("near", "+chair@1", "desk_1"), 1, None),
    (con("near", "chair_1", "+lamp@0"), 2, False),  # anchor resolved but gone
    (con("absent", "chair_1"), 0, False),
])
def test_predicate_values_with_new_object_references(c, turn, value):
    assert ev.predicate_value(c, turn, ROOM6, REFS) is value


def test_two_new_objects_of_one_category_leave_the_reference_unresolved():
    two = scene(*S0.objects, obj("lamp_1", 1.0, 1.6, w=0.3, d=0.3),
                obj("lamp_2", 2.0, 1.6, w=0.3, d=0.3))
    refs = ev.Refs([S0, two])
    assert refs.resolve("+lamp@0", 0) is None
    for c in (con("exists", "+lamp@0"), con("absent", "+lamp@0"),
              con("near", "+lamp@0", "desk_1", kind="forbid")):
        assert ev.predicate_value(c, 0, ROOM6, refs) is None
        assert ev.constraint_met(c, None) is False  # every constraint using it fails


@pytest.mark.parametrize(("kind", "value", "met"), [
    ("edit", True, True), ("edit", False, False), ("preserve", True, True),
    ("preserve", False, False), ("forbid", True, False), ("forbid", False, True),
    ("forbid", None, False),
])
def test_constraint_kinds(kind, value, met):
    assert ev.constraint_met(con("near", "chair_1", "desk_1", kind=kind), value) is met


# ------------------------------------------------------------------ carry-forward


def carry_gold() -> ev.GoldDialogue:
    return ev.GoldDialogue.model_validate({"dialogue_id": "cf", "turns": [
        {"turn_idx": 0, "targets": ["chair_1"], "constraints": [
            {"id": "c1", "kind": "edit", "predicate": "near", "subject": "chair_1",
             "anchor": "desk_1"},
            {"id": "c2", "kind": "edit", "predicate": "takes_place_of", "subject": "sofa_1",
             "anchor": "armchair_1"},
            {"id": "c3", "kind": "edit", "predicate": "near", "subject": "plant_1",
             "anchor": "desk_1"},
            {"id": "c4", "kind": "edit", "predicate": "near", "subject": "chair_1",
             "anchor": "plant_1"},
            {"id": "c5", "kind": "edit", "predicate": "near", "subject": "sofa_1",
             "anchor": "desk_1"},
        ]},
        {"turn_idx": 1, "targets": ["chair_1"], "constraints": [
            {"id": "c6", "kind": "edit", "predicate": "away_from", "subject": "chair_1",
             "anchor": "desk_1"},
            {"id": "c7", "kind": "edit", "predicate": "facing", "subject": "chair_1",
             "anchor": "desk_1"},
        ]},
        {"turn_idx": 2, "targets": ["chair_1"], "ends": ["c1"]},
        {"turn_idx": 3, "targets": ["plant_1"], "constraints": [
            {"id": "c8", "kind": "edit", "predicate": "absent", "subject": "plant_1"},
            {"id": "c9", "kind": "forbid", "predicate": "absent", "subject": "desk_1"},
        ]},
        {"turn_idx": 4, "targets": ["chair_1"], "undoes": 1},
    ]})


@pytest.mark.parametrize(("cid", "c_turn", "turn", "ended"), [
    ("c1", 0, 1, False),
    ("c1", 0, 2, True),  # listed in ends
    ("c2", 0, 1, True),  # one-turn: takes_place_of
    ("c6", 1, 2, True),  # one-turn: away_from
    ("c3", 0, 2, False),
    ("c3", 0, 3, True),  # its subject removed by a later absent
    ("c4", 0, 3, True),  # its anchor removed by a later absent
    ("c5", 0, 3, False),  # a forbid-absent of the desk removes nothing
    ("c7", 1, 3, False),
    ("c7", 1, 4, True),  # its turn was undone
    ("c8", 3, 4, False),  # absent carries forward
])
def test_no_longer_stands(cid, c_turn, turn, ended):
    gold = carry_gold()
    c = next(x for x in gold.turns[c_turn].constraints if x.id == cid)
    assert ev.no_longer_stands(gold, c_turn, c, turn) is ended


SWAP_TASK = Task.model_validate({
    "room": {"id": "r", "width": 6.0, "depth": 6.0, "doors": []},
    "scene": {"room_id": "r", "version": 0, "objects": [
        obj("sofa_1", 1.0, 1.0, w=1.0, d=0.5).model_dump(),
        obj("armchair_1", 4.0, 1.0, w=0.6, d=0.6).model_dump(),
        obj("lamp_1", 3.0, 4.0, w=0.3, d=0.3).model_dump()]},
    "dialogue": {"id": "sw", "room_id": "r", "split": "dev", "turns": [
        {"idx": 0, "text": "Swap the sofa and the armchair.", "type": "swap"},
        {"idx": 1, "text": "Put the lamp by the armchair.", "type": "simple"}]},
})
SWAP_GOLD = ev.GoldDialogue.model_validate({"dialogue_id": "sw", "turns": [
    {"turn_idx": 0, "targets": ["sofa_1", "armchair_1"], "constraints": [
        {"id": "c1", "kind": "edit", "predicate": "takes_place_of", "subject": "sofa_1",
         "anchor": "armchair_1"},
        {"id": "c2", "kind": "edit", "predicate": "takes_place_of", "subject": "armchair_1",
         "anchor": "sofa_1"}]},
    {"turn_idx": 1, "targets": ["lamp_1"], "constraints": [
        {"id": "c3", "kind": "edit", "predicate": "near", "subject": "lamp_1",
         "anchor": "armchair_1"}]},
]})


def test_swap_is_checked_in_its_turn_only_and_moving_back_is_unintended():
    s1 = scene(obj("sofa_1", 4.0, 1.0, w=1.0, d=0.5), obj("armchair_1", 1.04, 1.03, w=0.6, d=0.6),
               obj("lamp_1", 3.0, 4.0, w=0.3, d=0.3))
    s2 = scene(obj("sofa_1", 1.0, 2.5, w=1.0, d=0.5), obj("armchair_1", 1.04, 1.03, w=0.6, d=0.6),
               obj("lamp_1", 1.04, 1.63, w=0.3, d=0.3))
    t0, t1 = ev.score_dialogue(SWAP_TASK, SWAP_GOLD, [s1, s2])
    assert t0.goals == {"c1": True, "c2": True}
    assert (t0.non_targets, t0.unintended) == (1, 0)
    assert t1.goals == {"c3": True} and t1.standing == {}
    assert (t1.non_targets, t1.unintended) == (2, 1)  # the sofa moved again


# ------------------------------------------------------------------ reference rule

BEFORE = {o.id: o for o in (obj("chair_1", 1.0, 1.0), obj("chair_2", 3.0, 1.0),
                            obj("lamp_1", 5.0, 1.0, w=0.3, d=0.3))}


def after(**changes) -> dict[str, Box]:
    out = dict(BEFORE)
    for i, pose in changes.items():
        if pose is None:
            del out[i]
        else:
            out[i] = BEFORE[i].model_copy(update=pose) if i in BEFORE else pose
    return out


@pytest.mark.parametrize(("targets", "changes", "expected"), [
    (["chair_1"], {"chair_1": {"x": 1.5}}, True),
    (["chair_1"], {"chair_2": {"x": 3.5}}, False),  # the wrong chair
    (["chair_1"], {"chair_1": {"x": 1.5}, "chair_2": {"x": 3.5}}, False),  # both chairs
    (["chair_1"], {"chair_1": {"x": 1.5}, "lamp_1": {"x": 5.2}}, True),  # left to UCR
    (["chair_1"], {}, False),  # nothing changed
    (["chair_1"], {"chair_1": {"x": 1.04}}, False),  # below the moved threshold
    (["chair_1"], {"chair_1": None}, True),  # removed
    (["+lamp@0"], {"lamp_2": obj("lamp_2", 1.0, 2.0, w=0.3, d=0.3)}, True),
    (["+lamp@0"], {"lamp_2": obj("lamp_2", 1.0, 2.0, w=0.3, d=0.3),
                   "lamp_1": {"x": 4.0}}, False),  # another lamp changed
])
def test_reference_rule(targets, changes, expected):
    aft = after(**changes)
    tids = {t if not t.startswith("+") else "lamp_2" for t in targets}
    assert ev.reference_correct(targets, tids, BEFORE, aft) is expected


# ------------------------------------------------------------------ scoring a run (golden)

CASE = load(GOLD / "score_case.json")


def turn_log(cell: dict, idx: int, turn: dict, room_id: str, dialogue_id: str) -> TurnLog:
    objects = [Box(id=i, category=c, x=x, z=z, yaw_deg=y, width=w, depth=d)
               for i, c, x, z, y, w, d in turn["objects"]]
    n, committed = turn["attempts"], turn["committed"]
    patch = PosePatch(updates=[], adds=[], deletes=[], intent=[])
    attempts = [
        Attempt(
            kind="initial" if k == 0 else "schema_repair", raw="{}",
            parsed=patch if k == committed else None,
            schema_valid=k == committed, feedback=[], tokens=TokenUsage(), cost=turn["cost"] / n,
            latency=turn["latency"] / n,
        )
        for k in range(n)
    ]
    return TurnLog(
        dialogue_id=dialogue_id, turn_idx=idx, condition=cell["condition"], model=cell["model"],
        seed=cell["seed"], attempts=attempts, committed=committed,
        scene_after=Scene(room_id=room_id, version=idx + 1, objects=objects),
        tokens=TokenUsage(), cost=turn["cost"], latency=turn["latency"],
    )


def write_case(tmp_path: Path, case: dict = CASE) -> tuple[Path, Path]:
    tdir, run_dir = tmp_path / "tdir", tmp_path / "run"
    (tdir / "gold").mkdir(parents=True)
    run_dir.mkdir()
    task = Task.model_validate(case["task"])
    did = task.dialogue.id
    (tdir / f"{did}.task.json").write_text(json.dumps(case["task"]), "utf-8")
    (tdir / "gold" / f"gold_{did}.json").write_text(json.dumps(case["gold"]), "utf-8")
    for cell in case["cells"]:
        lines = [turn_log(cell, i, t, task.scene.room_id, did).model_dump_json() + "\n"
                 for i, t in enumerate(cell["turns"])]
        name = f"{cell['model']}__{cell['condition']}__s{cell['seed']}__{did}.jsonl"
        (run_dir / name).write_text("".join(lines), "utf-8")
    (run_dir / "manifest.json").write_text("{}", "utf-8")
    return tdir, run_dir


def test_score_cli_writes_the_golden_csv(tmp_path):
    tdir, run_dir = write_case(tmp_path)
    out = tmp_path / "scores.csv"
    assert ev.main(["score", str(run_dir), "--tasks-dir", str(tdir), "--out", str(out)]) == 0
    assert out.read_text("utf-8") == (GOLD / "score_case.expected.csv").read_text("utf-8")


def test_score_cli_prints_to_stdout_without_out(tmp_path, capsys):
    tdir, run_dir = write_case(tmp_path)
    assert ev.main(["score", str(run_dir), "--tasks-dir", str(tdir)]) == 0
    captured = capsys.readouterr()
    assert captured.out == (GOLD / "score_case.expected.csv").read_text("utf-8")
    assert "10 turns scored in 2 cells" in captured.err


def test_scored_case_details(tmp_path):
    tdir, run_dir = write_case(tmp_path)
    (a, b), problems = ev.score_run(run_dir, tdir)
    assert problems == []
    assert a.turns[1].goals == {"c2": False}
    # retention: c2 never held when introduced, so it is left out even when it holds later
    assert a.turns[3].standing == {"c3": True, "c4": True}  # c1 ended in turn 3
    task = Task.model_validate(CASE["task"])
    c2 = ev.GoldDialogue.model_validate(CASE["gold"]).turns[1].constraints[0]
    refs = ev.Refs([task.scene, *(log.scene_after for log in a.logs)])
    assert ev.predicate_value(c2, 3, task.room, refs) is True
    assert a.turns[5].goals == {ev.UNDO_GOAL: True}
    assert a.turns[5].standing == {"c3": True, "c4": True, "c5": True}
    assert b.turns[2].goals == {"c3": False, "c4": False}  # two lamps: unresolved
    assert b.turns[2].physical.blocked_doors == ("door_1",)
    assert b.turns[0].physical.collisions == (("desk_1", "chair_1"),)
    assert not a.chain_success  # turn 1 missed its goal
    assert not b.chain_success  # only 3 of 7 turns logged


def ts(all_goal: bool, ok: bool = True, kept: bool = True) -> ev.TurnScore:
    blocked = () if ok else ("door_1",)
    return ev.TurnScore(turn_idx=0, turn_type="simple", goals={"c1": all_goal},
                        standing={"c0": kept},
                        physical=ev.Physical((), (), blocked), non_targets=0, unintended=0,
                        reference_correct=None)


@pytest.mark.parametrize(("turns", "n", "expected"), [
    ([ts(True), ts(True)], 2, True),
    ([ts(True), ts(False)], 2, False),
    ([ts(True, ok=False), ts(True)], 2, False),  # every scene must be valid, not only the last
    ([ts(True), ts(True, ok=False)], 2, False),
    ([ts(True), ts(True, kept=False)], 2, False),  # a standing constraint broken
    ([ts(True)], 2, False),  # incomplete
    ([], 0, False),
])
def test_chain_success(turns, n, expected):
    assert ev.chain_success(turns, n) is expected


def test_score_reports_cells_it_cannot_score(tmp_path, capsys):
    tdir, run_dir = write_case(tmp_path)
    other = (run_dir / "m__A__s1__sc_1.jsonl").read_text("utf-8").replace('"sc_1"', '"zz_9"')
    (run_dir / "m__A__s1__zz_9.jsonl").write_text(other, "utf-8")
    lines = (run_dir / "m__B__s2__sc_1.jsonl").read_text("utf-8").splitlines(keepends=True)
    (run_dir / "m__B__s2__sc_1.jsonl").write_text(lines[1] + lines[0], "utf-8")
    assert ev.main(["score", str(run_dir), "--tasks-dir", str(tdir)]) == 1
    err = capsys.readouterr().err
    assert "no task file for dialogue 'zz_9'" in err
    assert "line 1: turn_idx 1, expected 0" in err
    (tdir / "gold" / "gold_sc_1.json").unlink()
    _, problems = ev.score_run(run_dir, tdir)
    assert any("gold_sc_1.json" in p for p in problems)


# ------------------------------------------------------------------ end to end (oracle replay)


def test_oracle_replay_of_the_fixture_meets_every_goal(tmp_path):
    from c5.run import load_tasks, run_oracle  # tests may import the runner; evaluate.py may not

    tasks = [t for t in load_tasks(FIXTURES) if t.dialogue.id == "fx_dialogue_1"]
    run_dir, _ = run_oracle(tasks, FIXTURES, tmp_path)
    cells, problems = ev.score_run(run_dir, FIXTURES)
    assert problems == []
    [cell] = cells
    assert [t.goals for t in cell.turns] == [{"c1": True}, {"c2": True}, {ev.UNDO_GOAL: True}]
    assert all(t.all_goal for t in cell.turns)
    # a correct run also keeps what earlier turns established
    assert [t.standing for t in cell.turns] == [{}, {"c1": True}, {"c1": True}]


def test_draft_oracle_places_into_a_removed_objects_spot():
    task = Task.model_validate(load(OFFICE / "office_07.task.json"))
    gold = ev.GoldDialogue.model_validate({"dialogue_id": "office_07", "turns": [
        {"turn_idx": 0, "targets": ["chair_1", "plant_1"], "constraints": [
            {"id": "c1", "kind": "edit", "predicate": "takes_place_of", "subject": "chair_1",
             "anchor": "plant_1"},
            {"id": "c2", "kind": "edit", "predicate": "absent", "subject": "plant_1"}]},
    ]})
    oracle, notes = ev.draft_oracle(task, gold)
    assert notes == []
    assert [(a.op, a.obj, a.relation, a.anchor) for a in oracle.turns[0].reply.actions] == [
        ("delete", "plant_1", None, None), ("move", "chair_1", "in_place_of", "plant_1")]


# ------------------------------------------------------------------ re-annotation agreement


def test_sample_is_seeded_and_stays_in_the_split():
    base = load(OFFICE / "office_07.task.json")
    tasks = []
    for i in range(12):
        t = json.loads(json.dumps(base))
        t["dialogue"]["id"] = f"d_{i:02d}"
        t["dialogue"]["split"] = "test" if i < 9 else "dev"
        tasks.append(Task.model_validate(t))
    draw = ev.sample_dialogues(tasks, "test", 5, 1130)
    assert draw == ev.sample_dialogues(tasks, "test", 5, 1130) and len(draw) == 5
    assert all(int(d[2:]) < 9 for d in draw)  # dev dialogues are never drawn
    assert ev.sample_dialogues(tasks, "test", 50, 1) == [f"d_{i:02d}" for i in range(9)]


def test_identical_gold_with_other_ids_agrees_fully():
    _, g = office()
    saved = ev.GoldDialogue.model_validate(g)
    for t in g["turns"]:
        for c in t.get("constraints", []):
            c["id"] = "k" + c["id"]
        t["ends"] = ["k" + e for e in t.get("ends", [])]
    rows = ev.agree_dialogue(saved, ev.GoldDialogue.model_validate(g))
    assert all(r.same for r in rows), [r.notes for r in rows]


def test_disagreements_are_listed():
    _, g = office()
    saved = ev.GoldDialogue.model_validate(g)
    c_(g, 1, 1)["predicate"] = "behind"
    g["turns"][0]["targets"] = []
    rows = ev.agree_dialogue(saved, ev.GoldDialogue.model_validate(g))
    assert not rows[0].same and any(n.startswith("targets:") for n in rows[0].notes)
    assert rows[1].matched == rows[1].saved - 1
    assert any("only in yours: forbid behind" in n for n in rows[1].notes)


def test_omitted_delta_equals_the_default():
    a = con("away_from", "chair_1", "desk_1")
    b = con("away_from", "chair_1", "desk_1", delta=0.10)
    assert ev._key(a) == ev._key(b) != ev._key(con("away_from", "chair_1", "desk_1", delta=0.3))


def test_agree_cli(tmp_path, capsys):
    tdir = copy_office(tmp_path)
    other = tmp_path / "reannotation"
    other.mkdir()
    shutil.copy(tdir / "gold" / "gold_office_07.json", other)
    assert ev.main(["agree", str(other), "--tasks-dir", str(tdir)]) == 0
    out = capsys.readouterr().out
    assert "office_07: 5/5 turns agree" in out and "(agreement 100.0%)" in out

