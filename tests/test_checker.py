import math

import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from c5 import checker as ck
from c5.scene import (
    Box,
    Door,
    PosePatch,
    PoseUpdate,
    RelationClaim,
    Room,
    Scene,
    TypedAction,
    TypedReply,
)

ROOM = Room(id="r", width=5, depth=4, doors=[])
DOOR_ROOM = Room(id="d", width=5, depth=4, doors=[Door(id="door_1", wall="north", offset=2.5,
                                                       width=0.9)])


def box(id="a", x=2.5, z=2.0, yaw=0.0, w=1.0, d=1.0, cat="chair"):
    return Box(id=id, category=cat, x=x, z=z, yaw_deg=yaw, width=w, depth=d)


def act(op, obj=None, relation=None, anchor=None, amount=None, category=None):
    return TypedAction(op=op, obj=obj, category=category, relation=relation, anchor=anchor,
                       amount=amount)


def scene(*objs):
    return Scene(room_id="r", objects=list(objs), version=0)


def judge(relation, a, b, anchor=None, before=None, room=ROOM):
    objs = [a] + ([b] if isinstance(b, Box) else [])
    after = scene(*objs)
    claim = RelationClaim(subject=a.id, relation=relation,
                          anchor=anchor if anchor is not None else (b.id if b else None))
    return ck.evaluate_claim(claim, room, before or after, after)


def ok(rec):
    return rec.status == "satisfied"


DESK = box("desk", x=2.5, z=2.0, w=1.2, d=0.6, cat="desk")

# ---------------------------------------------------------------- directional sectors


@pytest.mark.parametrize(
    ("x", "z", "expected"),
    [(3.5, 2.0, "left_of"), (1.5, 2.0, "right_of"), (2.5, 3.0, "in_front_of"),
     (2.5, 1.0, "behind"), (3.5, 3.0, "left_of")],  # last: exact diagonal goes to the side
)
def test_sectors_yaw_zero(x, z, expected):
    a = box("a", x=x, z=z, w=0.4, d=0.4)
    for rel in ck.DIRECTIONAL:
        assert ok(judge(rel, a, DESK)) == (rel == expected), rel


def test_local_plus_x_is_left_after_rotation():
    desk = DESK.model_copy(update={"yaw_deg": 90})  # front +x, left -z
    assert ok(judge("left_of", box("a", x=2.5, z=1.0, w=0.4, d=0.4), desk))
    assert ok(judge("in_front_of", box("a", x=3.5, z=2.0, w=0.4, d=0.4), desk))


coord = st.floats(-10, 10, allow_nan=False, allow_infinity=False)
yaw = st.floats(-360, 360, allow_nan=False, allow_infinity=False)


@given(coord, coord, coord, coord, yaw)
def test_sectors_partition_the_plane(ax, az, bx, bz, byaw):
    assume(math.hypot(ax - bx, az - bz) > 1e-6)
    a, b = box("a", x=ax, z=az), box("b", x=bx, z=bz, yaw=byaw, cat="desk")
    holds = [ck._sector(a, b, rel)[0] for rel in ck.DIRECTIONAL]
    assert sum(holds) == 1


@given(coord, coord, yaw, yaw, coord, coord)
def test_sector_invariant_under_rigid_motion(ax, az, byaw, angle, dx, dz):
    def move(o):
        t = math.radians(angle)
        x = o.x * math.cos(t) + o.z * math.sin(t)
        z = -o.x * math.sin(t) + o.z * math.cos(t)
        return o.model_copy(update={"x": x + dx, "z": z + dz, "yaw_deg": o.yaw_deg + angle})

    a, b = box("a", x=ax, z=az), box("b", yaw=byaw, x=0, z=0, cat="desk")
    lx, lz = ck._local(a, b)
    assume(abs(abs(lx) - abs(lz)) > 1e-6 and math.hypot(lx, lz) > 1e-6)  # stay off the diagonals
    for rel in ck.DIRECTIONAL:
        assert ck._sector(a, b, rel)[0] == ck._sector(move(a), move(b), rel)[0]


def test_directional_needs_an_anchor_with_a_front():
    lamp = box("lamp", x=2.5, z=2.0, w=0.3, d=0.3, cat="lamp")
    rec = judge("left_of", box("a", x=3.5, z=2.0, w=0.4, d=0.4), lamp)
    assert rec.status == "unknown" and rec.failure_mode == "anchor_has_no_front"
    rec = judge("left_of", box("a", w=0.4, d=0.4), None, anchor="north")
    assert rec.status == "unknown"


def test_wrong_side_hint_gives_measured_angle_and_direction():
    rec = judge("left_of", box("a", x=2.5, z=3.0, w=0.4, d=0.4), DESK)
    assert rec.status == "unsatisfied" and rec.failure_mode == "wrong_side"
    assert "90° from desk's left axis > 45°" in rec.repair_hint
    assert "move a to desk's left side" in rec.repair_hint

# ---------------------------------------------------------------- near / beside


@pytest.mark.parametrize(("gap", "expected"), [(0.49, True), (0.50, False), (0.51, False)])
def test_near_threshold_is_strict(gap, expected):
    # desk spans x in [1.9, 3.1]; a 0.4 m box whose left edge is gap metres right of it
    a = box("a", x=3.1 + gap + 0.2, z=2.0, w=0.4, d=0.4)
    assert ok(judge("near", a, DESK)) == expected


def test_near_is_edge_to_edge_not_centre_to_centre():
    a = box("a", x=3.1 + 0.3 + 1.0, z=2.0, w=2.0, d=0.4)  # centres 1.9 m apart, edges 0.3 m
    assert ok(judge("near", a, DESK))


def test_near_a_wall():
    assert ok(judge("near", box("a", x=2.5, z=0.6), None, anchor="north"))  # back edge 0.10 m
    rec = judge("near", box("a", x=2.5, z=2.0), None, anchor="north")
    assert not ok(rec) and "the north wall" in rec.repair_hint


def test_beside():
    left_near = box("a", x=3.1 + 0.2 + 0.2, z=2.0, w=0.4, d=0.4)
    assert ok(judge("beside", left_near, DESK))
    left_far = box("a", x=4.6, z=2.0, w=0.4, d=0.4)
    assert judge("beside", left_far, DESK).failure_mode == "too_far"
    front_near = box("a", x=2.5, z=2.3 + 0.3 + 0.2, w=0.4, d=0.4)
    assert judge("beside", front_near, DESK).failure_mode == "wrong_side"


def test_beside_a_frontless_anchor_reduces_to_near():
    lamp = box("lamp", x=2.5, z=2.0, w=0.3, d=0.3, cat="lamp")
    in_front_close = box("a", x=2.5, z=2.15 + 0.2 + 0.2, w=0.4, d=0.4)
    assert ok(judge("beside", in_front_close, lamp))

# ---------------------------------------------------------------- facing


@pytest.mark.parametrize(("deg", "expected"), [(0, True), (14, True), (15, True), (16, False)])
def test_facing_threshold(deg, expected):
    a = box("a", x=2.5, z=1.0, w=0.4, d=0.4)  # yaw 0: front is +z
    t = math.radians(deg)
    target = box("t", x=2.5 + 2 * math.sin(t), z=1.0 + 2 * math.cos(t), w=0.2, d=0.2)
    assert ok(judge("facing", a, target)) == expected


def test_facing_hint_and_wall_anchor():
    a = box("a", x=2.5, z=1.0, w=0.4, d=0.4, yaw=90)  # front is +x
    rec = judge("facing", a, box("t", x=2.5, z=3.0, w=0.2, d=0.2))
    assert rec.failure_mode == "not_facing" and "90° off" in rec.repair_hint
    assert "rotate a at least 75° toward t" in rec.repair_hint
    north_facer = box("a", x=2.5, z=2.0, yaw=180)  # front -z, toward the north wall's midpoint
    assert ok(judge("facing", north_facer, None, anchor="north"))

# ---------------------------------------------------------------- against_wall


def wall_box(z=0.25, yaw=0.0):
    return box("a", x=2.5, z=z, w=1.0, d=0.5, yaw=yaw)  # back edge at z - 0.25


def test_against_wall():
    assert ok(judge("against_wall", wall_box(z=0.28), None))  # back edge 0.03 m from north
    assert ok(judge("against_wall", wall_box(z=0.28), None, anchor="north"))
    assert not ok(judge("against_wall", wall_box(z=0.28), None, anchor="south"))
    far = judge("against_wall", wall_box(z=0.40), None)
    assert far.failure_mode == "off_wall" and "0.15 m from the north wall" in far.repair_hint


def test_against_wall_angle():
    assert ok(judge("against_wall", wall_box(yaw=4), None))
    tilted = judge("against_wall", wall_box(yaw=6), None, anchor="north")
    assert not ok(tilted) and "6° off the north wall's inward normal" in tilted.repair_hint
    backwards = judge("against_wall", wall_box(z=0.25, yaw=180), None, anchor="north")
    assert not ok(backwards)


def test_against_wall_rejects_object_anchor():
    assert judge("against_wall", wall_box(), DESK).failure_mode == "anchor_not_wall"

# ---------------------------------------------------------------- relative relations


def moved(rel, start_gap, end_gap, anchor_desk=True):
    a0 = box("a", x=3.1 + start_gap + 0.2, z=2.0, w=0.4, d=0.4)
    a1 = a0.model_copy(update={"x": 3.1 + end_gap + 0.2})
    before = scene(a0, DESK)
    return judge(rel, a1, DESK, before=before)


def test_away_from_and_toward():
    assert ok(moved("away_from", 0.30, 0.45))
    assert ok(moved("away_from", 0.30, 0.40))  # exactly 0.10 m
    short = moved("away_from", 0.30, 0.35)
    assert short.failure_mode == "moved_too_little" and "at least 0.05 m further" in \
        short.repair_hint
    assert ok(moved("toward", 0.45, 0.30))
    assert not ok(moved("toward", 0.45, 0.40))
    assert not ok(moved("toward", 0.30, 0.45))


def test_relative_to_a_wall():
    a0 = box("a", x=2.5, z=1.0, w=0.4, d=0.4)
    a1 = a0.model_copy(update={"z": 1.2})
    assert ok(judge("away_from", a1, None, anchor="north", before=scene(a0)))


def test_relative_needs_the_previous_scene():
    rec = judge("away_from", box("a", x=4.5), DESK, before=scene(DESK))
    assert rec.status == "unknown"

# ---------------------------------------------------------------- malformed claims


def test_malformed_claims():
    a = box("a")
    assert judge("near", a, None, anchor="ghost").failure_mode == "unknown_id"
    assert judge("near", a, None).failure_mode == "missing_anchor"
    assert judge("near", a, None, anchor="a").failure_mode == "self_reference"
    claim = RelationClaim(subject="nobody", relation="near", anchor="a")
    rec = ck.evaluate_claim(claim, ROOM, scene(a), scene(a))
    assert rec.failure_mode == "unknown_id"

# ---------------------------------------------------------------- physical validity


def by_source(records, source):
    return [r for r in records if r.source == source]


def test_collision_tolerance():
    a = box("a", x=2.0, z=2.0)
    deep = box("b", x=2.97, z=2.0)  # 0.03 m overlap
    shallow = box("b", x=2.99, z=2.0)  # 0.01 m overlap
    rec = by_source(ck.check_physical(ROOM, scene(a, deep)), "collision")
    assert rec[0].status == "unsatisfied" and rec[0].matched_ids == ["a", "b"]
    assert "overlap by 0.03 m > 0.02 m" in rec[0].repair_hint
    assert by_source(ck.check_physical(ROOM, scene(a, shallow)), "collision")[0].status == \
        "satisfied"


def test_bounds_tolerance():
    inside = box("a", x=0.495, z=2.0)  # 0.005 m outside
    outside = box("a", x=0.48, z=2.0)  # 0.02 m outside
    assert by_source(ck.check_physical(ROOM, scene(inside)), "bounds")[0].status == "satisfied"
    rec = by_source(ck.check_physical(ROOM, scene(outside)), "bounds")[0]
    assert rec.status == "unsatisfied" and "0.02 m outside the room" in rec.repair_hint


def test_door_path_open_and_blocked():
    clear = by_source(ck.check_physical(DOOR_ROOM, scene(box("far", x=4.5, z=3.5))), "door_path")
    assert clear[0].status == "satisfied"
    wall = box("shelf", x=2.5, z=1.2, w=5.0, d=0.1, cat="shelf")
    blocked = by_source(ck.check_physical(DOOR_ROOM, scene(wall, box("far", x=4.5, z=3.5))),
                        "door_path")[0]
    assert blocked.status == "unsatisfied" and blocked.matched_ids == ["door_1", "shelf"]
    assert "move shelf out of the way" in blocked.repair_hint


def test_object_in_doorway_blocks_start_point():
    plug = box("box", x=2.5, z=0.5, w=0.6, d=0.6)
    rec = by_source(ck.check_physical(DOOR_ROOM, scene(plug)), "door_path")[0]
    assert rec.status == "unsatisfied" and "box" in rec.matched_ids


def test_door_outside_room_is_unknown():
    room = Room(id="x", width=5, depth=4, doors=[Door(id="d", wall="north", offset=9, width=0.9)])
    assert by_source(ck.check_physical(room, scene()), "door_path")[0].status == "unknown"

# ---------------------------------------------------------------- claims, parity, retry


def test_claims_and_targets():
    typed = act("move", "a", relation="near", anchor="desk")
    assert ck.claims_of(typed) == [RelationClaim(subject="a", relation="near", anchor="desk")]
    assert ck.targets_of(typed) == {"a"}
    swap = act("swap", "a", anchor="b")
    assert ck.claims_of(swap) == [] and ck.targets_of(swap) == {"a", "b"}
    patch = PosePatch(
        updates=[PoseUpdate(id="a", x=1, z=None, yaw_deg=None)], adds=[], deletes=["c"],
        intent=[RelationClaim(subject="a", relation="near", anchor="desk")],
    )
    assert ck.claims_of(patch) == patch.intent and ck.targets_of(patch) == {"a", "c"}


def test_typed_and_direct_get_identical_feedback():
    a = box("a", x=4.6, z=2.0, w=0.4, d=0.4)
    s = scene(a, DESK)
    typed = act("move", "a", relation="near", anchor="desk")
    patch = PosePatch(
        updates=[PoseUpdate(id="a", x=4.6, z=2.0, yaw_deg=0)], adds=[], deletes=[],
        intent=[RelationClaim(subject="a", relation="near", anchor="desk")],
    )
    assert ck.check(ROOM, s, s, typed) == ck.check(ROOM, s, s, patch)


def test_monotonicity_warns_but_does_not_retry():
    chair = box("chair", x=3.1 + 0.3 + 0.2, z=2.0, w=0.4, d=0.4)
    before = scene(chair, DESK)
    after = scene(chair, DESK.model_copy(update={"x": 1.0}))  # the desk moved away
    earlier = [RelationClaim(subject="chair", relation="near", anchor="desk")]
    move_desk = act("move", "desk")
    records = ck.check(ROOM, before, after, move_desk, earlier)
    warn = by_source(records, "monotonicity")
    assert len(warn) == 1 and warn[0].failure_mode == "broke_earlier_intent"
    assert "near(chair, desk) held before this turn" in warn[0].repair_hint
    assert not ck.needs_retry(records)


def test_monotonicity_skips_superseded_relative_and_undo():
    chair = box("chair", x=3.6, z=2.0, w=0.4, d=0.4)
    before = scene(chair, DESK)
    after = scene(chair.model_copy(update={"x": 4.6}), DESK)
    earlier = [RelationClaim(subject="chair", relation="near", anchor="desk"),
               RelationClaim(subject="chair", relation="toward", anchor="desk")]
    move_chair = act("move", "chair")
    assert by_source(ck.check(ROOM, before, after, move_chair, earlier), "monotonicity") == []
    undo = act("undo")
    assert by_source(ck.check(ROOM, before, after, undo, earlier), "monotonicity") == []


def test_needs_retry():
    a = box("a", x=4.6, z=2.0, w=0.4, d=0.4)
    s = scene(a, DESK)
    far = act("move", "a", relation="near", anchor="desk")
    assert ck.needs_retry(ck.check(ROOM, s, s, far))
    lamp = box("lamp", x=1.0, z=1.0, w=0.3, d=0.3, cat="lamp")
    unknown = act("move", "a", relation="left_of", anchor="lamp")
    s2 = scene(a, lamp)
    assert not ck.needs_retry(ck.check(ROOM, s2, s2, unknown))


def test_clean_scene_reports_satisfied_checks_in_order():
    a = box("a", x=3.1 + 0.2 + 0.2, z=2.0, w=0.4, d=0.4)
    s = scene(a, DESK)
    typed = act("move", "a", relation="beside", anchor="desk")
    records = ck.check(DOOR_ROOM, s, s, typed)
    assert [r.source for r in records] == ["collision", "bounds", "door_path", "intent"]
    assert all(ok(r) for r in records) and not ck.needs_retry(records)


def test_reply_claims_and_targets_cover_every_action():
    r = TypedReply(actions=[
        TypedAction(op="move", obj="chair", category=None, relation="near", anchor="desk",
                    amount=None),
        TypedAction(op="swap", obj="lamp", category=None, relation=None, anchor="plant",
                    amount=None),
        TypedAction(op="rotate", obj="chair", category=None, relation="facing", anchor="north",
                    amount=None),
    ])
    assert ck.claims_of(r) == [
        RelationClaim(subject="chair", relation="near", anchor="desk"),
        RelationClaim(subject="chair", relation="facing", anchor="north"),
    ]
    assert ck.targets_of(r) == {"chair", "lamp", "plant"}
    assert not ck.is_undo(r)
    undo = TypedAction(op="undo", obj=None, category=None, relation=None, anchor=None,
                       amount=None)
    assert ck.is_undo(TypedReply(actions=[undo]))


@pytest.mark.parametrize(("shelf_z", "two_doors", "blocked"), [
    (2.2, True, False),   # south part over half of the north part
    (2.8, True, True),    # far under half
    (2.2, False, True),   # one door: it must be in the largest part
])
def test_door_rule_depends_on_the_number_of_doors(shelf_z, two_doors, blocked):
    south = Door(id="door_1", wall="south", offset=1.0, width=0.9)
    north = Door(id="door_2", wall="north", offset=2.0, width=0.9)
    room = Room(id="r4", width=4, depth=4, doors=[south, north] if two_doors else [south])
    shelf = box("shelf", x=1.605, z=shelf_z, w=3.21, d=0.4, cat="shelf")
    assert ck.door_blocked(room, [shelf], south) is blocked


# ---------------------------------------------------------------- negated relations


@pytest.mark.parametrize("relation", ["near", "beside", "in_front_of", "behind"])
def test_negated_relation_is_the_opposite_of_the_positive_one(relation):
    desk = box("desk", x=2.5, z=2.0, w=1.2, d=0.6, cat="desk")
    for x, z in [(3.6, 2.0), (2.5, 2.8), (2.5, 1.2), (4.8, 3.8)]:
        a = box(x=x, z=z, w=0.5, d=0.5)
        assert ok(judge("not_" + relation, a, desk)) is not ok(judge(relation, a, desk))


def test_negated_relation_hint_says_what_to_change():
    desk = box("desk", x=2.5, z=2.0, w=1.2, d=0.6, cat="desk")
    rec = judge("not_near", box(x=3.5, z=2.0, w=0.5, d=0.5), desk)  # gap 0.15 m
    assert rec.status == "unsatisfied" and rec.failure_mode == "forbidden_relation"
    assert "0.35 m further from desk" in rec.repair_hint


def test_negated_directional_is_unknown_for_a_frontless_anchor():
    lamp = box("lamp", x=2.5, z=2.0, w=0.3, d=0.3, cat="lamp")
    assert judge("not_in_front_of", box(x=2.5, z=3.0), lamp).status == "unknown"
    assert judge("not_near", box(x=4.5, z=3.5), lamp).status == "satisfied"


def test_negated_relation_still_needs_a_known_anchor():
    rec = judge("not_near", box(), None, anchor="nothing")
    assert rec.status == "unsatisfied" and rec.failure_mode == "unknown_id"


# ---------------------------------------------------------------- in_place_of


def test_in_place_of_looks_the_anchor_up_before_the_turn():
    plant = box("plant", x=1.0, z=1.0, w=0.4, d=0.4, cat="plant")
    before = scene(box("a", 4.0, 3.0), plant)
    claim = RelationClaim(subject="a", relation="in_place_of", anchor="plant")
    there = scene(box("a", 1.04, 1.0))  # plant deleted
    assert ck.evaluate_claim(claim, ROOM, before, there).status == "satisfied"
    off = scene(box("a", 1.2, 1.0))
    rec = ck.evaluate_claim(claim, ROOM, before, off)
    assert rec.status == "unsatisfied" and rec.failure_mode == "wrong_place"
    assert ck.check_monotonicity(ROOM, there, off, [claim], set()) == []
