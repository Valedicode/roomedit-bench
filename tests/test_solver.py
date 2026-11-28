import math

import numpy as np
import pytest

from c5 import checker as ck
from c5 import geometry as geo
from c5 import solver as sv
from c5.scene import Box, CatalogueEntry, Door, RelationClaim, Room, Scene, TypedAction

ROOM = Room(id="r", width=5, depth=4, doors=[])
CATALOGUE = {
    "lamp": CatalogueEntry(category="lamp", width=0.3, depth=0.3),
    "chair": CatalogueEntry(category="chair", width=0.5, depth=0.5),
}


def box(id, x, z, yaw=0.0, w=0.5, d=0.5, cat="chair"):
    return Box(id=id, category=cat, x=x, z=z, yaw_deg=yaw, width=w, depth=d)


def scene(*objs):
    return Scene(room_id="r", objects=list(objs), version=0)


def act(op, obj=None, relation=None, anchor=None, amount=None, category=None):
    return TypedAction(op=op, obj=obj, category=category, relation=relation, anchor=anchor,
                       amount=amount)


DESK = box("desk", 2.5, 2.0, w=1.2, d=0.6, cat="desk")
SHELF = box("shelf", 0.5, 3.5, w=0.8, d=0.3, cat="shelf")


def solved(action, *objs, room=ROOM):
    s = scene(*objs)
    sol = sv.solve(room, s, action, CATALOGUE)
    assert sol.scene is not None, sol.reason
    return s, sol.scene


def get(s, id):
    return next(o for o in s.objects if o.id == id)


def holds(relation, subject, anchor, before, after, room=ROOM):
    claim = RelationClaim(subject=subject, relation=relation, anchor=anchor)
    return ck.evaluate_claim(claim, room, before, after).status == "satisfied"


def assert_clean(room, before, after):
    physical = ck.check_physical(room, after)
    assert all(r.status == "satisfied" for r in physical), physical

# ---------------------------------------------------------------- move


@pytest.mark.parametrize("relation", ["near", "beside", "left_of", "right_of", "in_front_of",
                                      "behind"])
def test_move_satisfies_relation_and_stays_valid(relation):
    before, after = solved(act("move", "chair", relation, "desk"), box("chair", 4.5, 3.5),
                           DESK, SHELF)
    assert holds(relation, "chair", "desk", before, after)
    assert_clean(ROOM, before, after)
    assert get(after, "chair").yaw_deg == 0.0  # yaw unchanged
    assert get(after, "desk") == DESK and get(after, "shelf") == SHELF  # others untouched


def test_move_takes_the_smallest_displacement():
    start = box("chair", 3.1 + 0.55 + 0.25, 2.0)  # 0.55 m gap, just too far for near
    before, after = solved(act("move", "chair", "near", "desk"), start, DESK)
    moved = get(after, "chair")
    assert math.hypot(moved.x - start.x, moved.z - start.z) <= 0.1 + 1e-9
    assert holds("near", "chair", "desk", before, after)


def test_move_is_a_noop_when_already_satisfied():
    start = box("chair", 3.1 + 0.2 + 0.25, 2.0)
    _, after = solved(act("move", "chair", "near", "desk"), start, DESK)
    assert get(after, "chair") == start


def test_move_is_deterministic():
    s = scene(box("chair", 4.5, 3.5), DESK)
    a = sv.solve(ROOM, s, act("move", "chair", "beside", "desk"), CATALOGUE)
    b = sv.solve(ROOM, s, act("move", "chair", "beside", "desk"), CATALOGUE)
    assert a == b


def test_move_facing_turns_in_place():
    before, after = solved(act("move", "chair", "facing", "desk"), box("chair", 2.5, 0.8), DESK)
    chair = get(after, "chair")
    assert (chair.x, chair.z) == (2.5, 0.8)
    assert holds("facing", "chair", "desk", before, after)


@pytest.mark.parametrize(("wall", "yaw"), [("north", 0), ("south", 180), ("west", 90),
                                           ("east", 270)])
def test_against_named_wall(wall, yaw):
    before, after = solved(act("move", "chair", "against_wall", wall), box("chair", 2.5, 2.0))
    assert get(after, "chair").yaw_deg == yaw
    assert holds("against_wall", "chair", wall, before, after)
    assert_clean(ROOM, before, after)


def test_against_any_wall_picks_the_closest():
    _, after = solved(act("move", "chair", "against_wall"), box("chair", 4.4, 2.0))
    assert get(after, "chair").yaw_deg == 270  # east wall is nearest

# ---------------------------------------------------------------- rotate / nudge


def test_rotate_facing_and_amount():
    before, after = solved(act("rotate", "chair", "facing", "desk"), box("chair", 4.0, 0.8),
                           DESK)
    assert holds("facing", "chair", "desk", before, after)
    _, turned = solved(act("rotate", "chair", amount=90), box("chair", 4.0, 0.8, yaw=300))
    assert get(turned, "chair").yaw_deg == pytest.approx(30)


def test_rotate_facing_keeps_the_yaw_when_facing_already_holds():
    # 11 degrees off the bed, inside the facing tolerance: no turn, so against_wall still holds
    room = Room(id="r", width=5, depth=4.5, doors=[])
    bed = box("bed", 2.4, 1.0, w=1.6, d=2.0, cat="bed")
    chair = box("chair", 3.0, 4.05, yaw=180, w=0.9, d=0.9)
    before, after = solved(act("rotate", "chair", "facing", "bed"), chair, bed, room=room)
    assert get(after, "chair") == chair
    keep = [RelationClaim(subject="chair", relation="against_wall", anchor="south")]
    sol = sv.solve(room, before, act("rotate", "chair", "facing", "bed"), CATALOGUE, keep=keep)
    assert sol.scene is not None and get(sol.scene, "chair") == chair


@pytest.mark.parametrize(("relation", "amount", "expect"), [
    ("away_from", None, 0.10), ("away_from", 0.30, 0.30), ("toward", 0.20, -0.20)])
def test_nudge_relative_to_object(relation, amount, expect):
    start = box("chair", 3.1 + 0.6 + 0.25, 2.0)  # 0.6 m from the desk
    before, after = solved(act("nudge", "chair", relation, "desk", amount=amount), start, DESK)
    change = ck.gap(get(after, "chair"), DESK, ROOM) - ck.gap(start, DESK, ROOM)
    assert change == pytest.approx(expect, abs=0.011)
    assert holds(relation, "chair", "desk", before, after)


def test_nudge_relative_to_wall_and_move_alias():
    before, after = solved(act("move", "chair", "away_from", "north"), box("chair", 2.5, 1.0))
    assert get(after, "chair").z == pytest.approx(1.1)
    assert holds("away_from", "chair", "north", before, after)

# ---------------------------------------------------------------- add / delete / swap


def test_add_from_catalogue_next_to_anchor():
    before, after = solved(act("add", "lamp_2", "near", "desk", category="lamp"), DESK)
    lamp = get(after, "lamp_2")
    assert (lamp.width, lamp.depth, lamp.category) == (0.3, 0.3, "lamp")
    assert holds("near", "lamp_2", "desk", before, after)
    assert_clean(ROOM, before, after)


def test_add_without_relation_goes_near_the_room_centre():
    _, after = solved(act("add", "lamp_2", category="lamp"), DESK)
    lamp = get(after, "lamp_2")
    assert ck.check_physical(ROOM, after)[0].status == "satisfied"
    assert math.hypot(lamp.x - 2.5, lamp.z - 2.0) < 1.0


def test_delete_and_swap():
    _, after = solved(act("delete", "shelf"), DESK, SHELF)
    assert [o.id for o in after.objects] == ["desk"]
    a, b = box("a", 1.0, 1.0, yaw=90), box("b", 4.0, 3.0, yaw=180)
    _, swapped = solved(act("swap", "a", anchor="b"), a, b)
    assert (get(swapped, "a").x, get(swapped, "a").z, get(swapped, "a").yaw_deg) == (4.0, 3.0, 90)
    assert (get(swapped, "b").x, get(swapped, "b").z, get(swapped, "b").yaw_deg) == (1.0, 1.0, 180)

# ---------------------------------------------------------------- infeasible


@pytest.mark.parametrize(("action", "objs", "reason"), [
    (act("move", "ghost", "near", "desk"), [DESK], "no object with id 'ghost'"),
    (act("move", "chair", "near", "nowhere"), [box("chair", 1, 1), DESK], "no object or wall"),
    (act("move", "chair"), [box("chair", 1, 1)], "move needs a relation"),
    (act("move", "chair", "left_of", "lamp"),
     [box("chair", 1, 1), box("lamp", 3, 3, w=0.3, d=0.3, cat="lamp")], "has no front"),
    (act("add", "desk", category="lamp"), [DESK], "already exists"),
    (act("add", "x", category="sofa"), [DESK], "no catalogue size"),
    (act("nudge", "chair", "near", "desk"), [box("chair", 1, 1), DESK], "away_from or toward"),
    (act("undo"), [DESK], "handled by the executor"),
])
def test_infeasible_reasons(action, objs, reason):
    sol = sv.solve(ROOM, scene(*objs), action, CATALOGUE)
    assert sol.scene is None and reason in sol.reason


def test_left_of_against_the_wall_is_infeasible():
    desk = box("desk", 4.4, 2.0, w=1.2, d=0.6, cat="desk")  # its left (+x) side is the east wall
    sol = sv.solve(ROOM, scene(box("chair", 1.0, 1.0), desk),
                   act("move", "chair", "left_of", "desk"), CATALOGUE)
    assert sol.scene is None and "no valid pose satisfies left_of(chair, desk)" in sol.reason


def test_swap_that_collides_is_infeasible():
    big, small = box("big", 0.8, 2.0, w=1.4, d=1.4), box("small", 2.0, 2.0, w=0.4, d=0.4)
    neighbour = box("crate", 2.85, 2.0, w=0.4, d=0.4)  # clear of small, but not of big
    sol = sv.solve(ROOM, scene(big, small, neighbour), act("swap", "big", anchor="small"),
                   CATALOGUE)
    assert sol.scene is None and "swapping big and small" in sol.reason

# ---------------------------------------------------------------- doors


DOOR_ROOM = Room(id="d", width=5, depth=4,
                 doors=[Door(id="door_1", wall="north", offset=2.5, width=0.9)])


def test_solver_never_newly_blocks_a_door():
    # the cheapest near-the-shelf spot for the crate would plug the doorway
    crate = box("crate", 2.5, 2.5, w=0.6, d=0.6)
    plug_side = box("shelf", 2.5, 1.3, w=1.0, d=0.3, cat="shelf")
    no_door = Room(id="d", width=5, depth=4, doors=[])
    _, unguarded = solved(act("move", "crate", "behind", "shelf"), crate, plug_side, room=no_door)
    assert ck.door_blocked(DOOR_ROOM, unguarded.objects, DOOR_ROOM.doors[0])  # rule matters
    before, after = solved(act("move", "crate", "behind", "shelf"), crate, plug_side,
                           room=DOOR_ROOM)
    assert holds("behind", "crate", "shelf", before, after, room=DOOR_ROOM)
    door = [r for r in ck.check_physical(DOOR_ROOM, after) if r.source == "door_path"][0]
    assert door.status == "satisfied"


def test_already_blocked_door_does_not_make_everything_infeasible():
    wall = box("wall", 2.5, 1.2, w=5.0, d=0.1, cat="shelf")  # blocks door_1 from the start
    s = scene(wall, box("chair", 4.0, 3.0))
    assert ck.door_blocked(DOOR_ROOM, s.objects, DOOR_ROOM.doors[0])
    sol = sv.solve(DOOR_ROOM, s, act("move", "chair", "against_wall", "south"), CATALOGUE)
    assert sol.scene is not None


# ---------------------------------------------------------------- keep (multi-action replies)


def test_keep_steers_the_search_to_a_pose_that_keeps_earlier_relations():
    # without keep, the chair's cheapest beside-the-desk spot is on the desk's left (+x);
    # requiring it to stay near the shelf on the west side forces the right side instead
    chair = box("chair", 2.5, 3.2)
    shelf = box("shelf", 1.0, 2.0, w=0.3, d=0.8, cat="shelf")
    s = scene(chair, DESK, shelf)
    plain = sv.solve(ROOM, s, act("move", "chair", "beside", "desk"), CATALOGUE).scene
    keep = [RelationClaim(subject="chair", relation="near", anchor="shelf")]
    kept = sv.solve(ROOM, s, act("move", "chair", "beside", "desk"), CATALOGUE, keep=keep).scene
    assert not holds("near", "chair", "shelf", s, plain)
    assert holds("near", "chair", "shelf", s, kept) and holds("beside", "chair", "desk", s, kept)


def test_keep_blocks_a_delete_that_breaks_an_earlier_relation():
    keep = [RelationClaim(subject="chair", relation="near", anchor="desk")]
    sol = sv.solve(ROOM, scene(box("chair", 3.6, 2.0), DESK), act("delete", "desk"), CATALOGUE,
                   keep=keep)
    assert sol.scene is None and sol.reason == "deleting desk breaks near(chair, desk)"

# ---------------------------------------------------------------- rotate fallback


def touching_chair(z=2.25):
    return box("chair", 3.1 + 0.25, z)  # its west edge touches the desk's east edge (x = 3.1)


def collides_in_place(chair, yaw):
    turned = chair.model_copy(update={"yaw_deg": yaw})
    return geo.penetration(turned, DESK) > ck.COLLISION_M


def test_rotate_facing_moves_as_little_as_possible_when_turning_in_place_collides():
    chair = touching_chair()
    in_place_yaw = sv._facing_yaw(chair.x, chair.z, np.array([DESK.x, DESK.z]))
    assert collides_in_place(chair, in_place_yaw)  # the end-to-end case: B0 used to get stuck
    before, after = solved(act("rotate", "chair", "facing", "desk"), chair, DESK)
    turned = get(after, "chair")
    assert holds("facing", "chair", "desk", before, after)
    assert_clean(ROOM, before, after)
    assert 0 < math.hypot(turned.x - chair.x, turned.z - chair.z) <= 0.15  # a small step away


def test_rotate_by_amount_moves_only_when_the_turn_does_not_fit():
    chair = touching_chair(z=2.0)
    assert collides_in_place(chair, 45.0)
    before, after = solved(act("rotate", "chair", amount=45), chair, DESK)
    turned = get(after, "chair")
    assert turned.yaw_deg == pytest.approx(45.0)
    assert_clean(ROOM, before, after)
    assert 0 < math.hypot(turned.x - chair.x, turned.z - chair.z) <= 0.15
    # with room to turn, the same action stays in place
    free = box("chair", 4.0, 0.8)
    _, after = solved(act("rotate", "chair", amount=45), free, DESK)
    assert (get(after, "chair").x, get(after, "chair").z) == (free.x, free.z)


def test_rotate_fallback_still_keeps_earlier_relations():
    chair = touching_chair()
    keep = [RelationClaim(subject="chair", relation="near", anchor="desk")]
    s = scene(chair, DESK)
    sol = sv.solve(ROOM, s, act("rotate", "chair", "facing", "desk"), CATALOGUE, keep=keep)
    assert sol.scene is not None
    assert holds("near", "chair", "desk", s, sol.scene)
    assert holds("facing", "chair", "desk", s, sol.scene)


# ---------------------------------------------------------------- negated relations


def test_move_not_near_takes_the_object_just_out_of_range():
    start = box("chair", 3.1 + 0.2 + 0.25, 2.0)  # 0.2 m from the desk
    before, after = solved(act("move", "chair", "not_near", "desk"), start, DESK)
    assert holds("not_near", "chair", "desk", before, after)
    assert get(after, "chair").x - start.x <= 0.35 + 1e-9
    assert_clean(ROOM, before, after)


def test_a_later_negated_action_keeps_the_earlier_relation():
    lamp = box("lamp", 3.4, 2.0, w=0.3, d=0.3, cat="lamp")  # at the desk's left side
    before = scene(box("chair", 4.5, 3.5), DESK, lamp)
    first = sv.solve(ROOM, before, act("move", "chair", "beside", "desk"), CATALOGUE)
    keep = [RelationClaim(subject="chair", relation="beside", anchor="desk")]
    second = sv.solve(ROOM, first.scene, act("move", "chair", "not_near", "lamp"), CATALOGUE,
                      keep=keep, turn_before=before)
    assert second.scene is not None, second.reason
    assert holds("beside", "chair", "desk", before, second.scene)
    assert holds("not_near", "chair", "lamp", before, second.scene)


def test_negated_directional_with_a_frontless_anchor_is_infeasible():
    lamp = box("lamp", 3.4, 2.0, w=0.3, d=0.3, cat="lamp")
    sol = sv.solve(ROOM, scene(box("chair", 4.5, 3.5), lamp),
                   act("move", "chair", "not_in_front_of", "lamp"), CATALOGUE)
    assert sol.scene is None and "no front" in sol.reason


# ---------------------------------------------------------------- blocked nudges, turning, places


def test_blocked_nudge_takes_the_smallest_move_in_another_direction():
    chair = box("chair", 3.9, 2.0)  # straight away from the desk (east) is blocked by the cabinet
    cabinet = box("cabinet", 4.6, 2.0, w=0.8, d=0.6, cat="cabinet")
    before, after = solved(act("nudge", "chair", "away_from", "desk", amount=0.3), chair, DESK,
                           cabinet)
    assert holds("away_from", "chair", "desk", before, after)
    change = ck.gap(get(after, "chair"), DESK, ROOM) - ck.gap(chair, DESK, ROOM)
    assert change >= 0.3 - 1e-9
    assert get(after, "chair").z != 2.0 and get(after, "cabinet") == cabinet
    assert_clean(ROOM, before, after)


def test_move_may_turn_to_keep_an_earlier_facing():
    desk = box("desk", 2.5, 3.6, w=1.2, d=0.6, cat="desk")
    start = box("chair", 2.5, 0.5, yaw=0)  # faces south, towards the desk
    keep = [RelationClaim(subject="chair", relation="facing", anchor="desk")]
    sol = sv.solve(ROOM, scene(start, desk), act("move", "chair", "left_of", "desk"),
                   CATALOGUE, keep=keep)
    assert sol.scene is not None, sol.reason
    chair = get(sol.scene, "chair")
    assert chair.yaw_deg != 0
    assert holds("left_of", "chair", "desk", scene(start, desk), sol.scene)
    assert holds("facing", "chair", "desk", scene(start, desk), sol.scene)


def test_in_place_of_after_deleting_the_anchor():
    plant = box("plant", 1.0, 1.0, w=0.4, d=0.4, cat="plant")
    before = scene(box("chair", 4.0, 3.0, yaw=90), plant)
    gone = sv.solve(ROOM, before, act("delete", "plant"), CATALOGUE).scene
    sol = sv.solve(ROOM, gone, act("move", "chair", "in_place_of", "plant"), CATALOGUE,
                   turn_before=before)
    assert sol.scene is not None, sol.reason
    chair = get(sol.scene, "chair")
    assert (chair.x, chair.z, chair.yaw_deg) == (1.0, 1.0, 90)  # keeps its own yaw


def test_in_place_of_needs_the_anchor_out_of_the_way():
    plant = box("plant", 1.0, 1.0, w=0.4, d=0.4, cat="plant")
    sol = sv.solve(ROOM, scene(box("chair", 4.0, 3.0), plant),
                   act("move", "chair", "in_place_of", "plant"), CATALOGUE)
    assert sol.scene is None and "remove or move plant first" in sol.reason
