import pytest

from c5 import checker as ck
from c5.executor import apply_patch, execute, undo
from c5.scene import (
    Box,
    CatalogueEntry,
    PosePatch,
    PoseUpdate,
    RelationClaim,
    Room,
    Scene,
    TypedAction,
    TypedReply,
)

ROOM = Room(id="r", width=5, depth=4, doors=[])
CATALOGUE = {"lamp": CatalogueEntry(category="lamp", width=0.3, depth=0.3)}


def apply_cat(scene, p):
    return apply_patch(scene, p, CATALOGUE)


def box(id, x, z, yaw=0.0, w=0.5, d=0.5, cat="chair"):
    return Box(id=id, category=cat, x=x, z=z, yaw_deg=yaw, width=w, depth=d)


def scene(*objs, version=0):
    return Scene(room_id="r", objects=list(objs), version=version)


def act(op, obj=None, relation=None, anchor=None, amount=None, category=None):
    return TypedAction(op=op, obj=obj, category=category, relation=relation, anchor=anchor,
                       amount=amount)


def patch(updates=(), adds=(), deletes=(), intent=()):
    return PosePatch(updates=list(updates), adds=list(adds), deletes=list(deletes),
                     intent=list(intent))


CHAIR, DESK = box("chair", 1.0, 1.0), box("desk", 2.5, 2.0, w=1.2, d=0.6, cat="desk")
S0 = scene(CHAIR, DESK)

# ---------------------------------------------------------------- Direct patches


def test_patch_updates_only_given_fields_and_bumps_version():
    ex = apply_cat(S0, patch(updates=[PoseUpdate(id="chair", x=3.0, z=None, yaw_deg=90)]))
    chair = ex.scene.objects[0]
    assert (chair.x, chair.z, chair.yaw_deg) == (3.0, 1.0, 90)
    assert ex.scene.objects[1] == DESK and ex.scene.version == 1 and ex.notes == []


def test_patch_may_move_unnamed_objects_freely():
    # Direct is not protected: whatever the patch says is applied, even into a collision
    ex = apply_cat(S0, patch(updates=[PoseUpdate(id="desk", x=1.0, z=1.0, yaw_deg=None)]))
    assert ex.scene.objects[1].x == 1.0 and ex.notes == []


def test_patch_adds_and_deletes():
    lamp = box("lamp", 4.0, 3.0, w=0.3, d=0.3, cat="lamp")
    ex = apply_cat(S0, patch(adds=[lamp], deletes=["chair"]))
    assert [o.id for o in ex.scene.objects] == ["desk", "lamp"]


def test_patch_reports_unknown_and_duplicate_ids():
    ex = apply_cat(S0, patch(
        updates=[PoseUpdate(id="ghost", x=1, z=1, yaw_deg=None)],
        adds=[box("desk", 4, 3)],
        deletes=["phantom"],
    ))
    assert ex.scene.objects == S0.objects
    assert [n.failure_mode for n in ex.notes] == ["unknown_id", "duplicate_id", "unknown_id"]
    assert all(n.source == "intent" and n.status == "unsatisfied" for n in ex.notes)


def test_a_patch_with_one_faulty_entry_changes_nothing():
    # like a typed reply: the valid move of the chair is not applied either
    ex = apply_cat(S0, patch(updates=[PoseUpdate(id="chair", x=3.0, z=None, yaw_deg=None)],
                               deletes=["phantom"]))
    assert ex.scene.objects == S0.objects and ex.scene.version == 1
    assert [n.failure_mode for n in ex.notes] == ["unknown_id"]


def test_two_adds_with_the_same_new_id_are_a_duplicate():
    lamp = box("lamp_1", 4.0, 3.0, w=0.3, d=0.3, cat="lamp")
    ex = apply_cat(S0, patch(adds=[lamp, lamp.model_copy(update={"x": 1.0})]))
    assert ex.scene.objects == S0.objects
    assert [n.failure_mode for n in ex.notes] == ["duplicate_id"]


def test_a_patch_may_delete_what_it_adds():
    lamp = box("lamp_1", 4.0, 3.0, w=0.3, d=0.3, cat="lamp")
    ex = apply_cat(S0, patch(adds=[lamp], deletes=["lamp_1"]))
    assert ex.notes == [] and ex.scene.objects == S0.objects

@pytest.mark.parametrize("bad_id", ["", "   "])
def test_patch_refuses_an_add_with_an_empty_id(bad_id):
    ex = apply_cat(S0, patch(adds=[box(bad_id, 4.0, 3.0)]))
    assert ex.scene.objects == S0.objects
    assert [(n.failure_mode, n.matched_ids) for n in ex.notes] == [("invalid_id", [])]


def test_typed_add_refuses_an_empty_id_too():
    ex = execute(ROOM, [S0], act("add", "", category="lamp"), CATALOGUE)
    assert ex.scene.objects == S0.objects and ex.notes[0].failure_mode == "infeasible"

# ---------------------------------------------------------------- undo


def test_undo_restores_before_the_last_change():
    s1 = scene(box("chair", 3.0, 1.0), DESK, version=1)
    s2 = scene(box("chair", 3.0, 1.0), DESK, version=2)  # a no-op turn
    ex = undo([S0, s1, s2])
    assert ex.scene.objects == S0.objects and ex.scene.version == 3 and ex.notes == []


def test_undo_with_nothing_to_undo():
    ex = undo([S0])
    assert ex.scene.objects == S0.objects and ex.notes[0].failure_mode == "infeasible"


def test_undo_via_execute():
    s1 = scene(box("chair", 3.0, 1.0), DESK, version=1)
    assert execute(ROOM, [S0, s1], act("undo"), CATALOGUE).scene.objects == S0.objects

# ---------------------------------------------------------------- typed ops via the solver


def test_typed_move_goes_through_the_solver():
    ex = execute(ROOM, [S0], act("move", "chair", "near", "desk"), CATALOGUE)
    claim = RelationClaim(subject="chair", relation="near", anchor="desk")
    assert ck.evaluate_claim(claim, ROOM, S0, ex.scene).status == "satisfied"
    assert ex.scene.version == 1 and ex.notes == []
    assert next(o for o in ex.scene.objects if o.id == "desk") == DESK  # anchor untouched


def test_typed_add_uses_the_catalogue():
    ex = execute(ROOM, [S0], act("add", "lamp_1", "near", "desk", category="lamp"), CATALOGUE)
    lamp = next(o for o in ex.scene.objects if o.id == "lamp_1")
    assert (lamp.width, lamp.depth) == (0.3, 0.3)


def test_infeasible_typed_action_is_a_reported_noop():
    ex = execute(ROOM, [S0], act("move", "ghost", "near", "desk"), CATALOGUE)
    assert ex.scene.objects == S0.objects and ex.scene.version == 1
    note = ex.notes[0]
    assert note.failure_mode == "infeasible" and note.matched_ids == ["ghost", "desk"]
    assert note.repair_hint == "move: no object with id 'ghost'"


# ---------------------------------------------------------------- multi-action replies


def reply(*actions):
    return TypedReply(actions=list(actions))


def holds(relation, subject, anchor, before, after):
    claim = RelationClaim(subject=subject, relation=relation, anchor=anchor)
    return ck.evaluate_claim(claim, ROOM, before, after).status == "satisfied"


def test_reply_applies_actions_in_order_on_the_running_scene():
    # the lamp is placed next to the chair where action 1 left it
    ex = execute(ROOM, [S0], reply(act("move", "chair", "near", "desk"),
                                   act("add", "lamp_1", "near", "chair", category="lamp")),
                 CATALOGUE)
    assert ex.notes == [] and ex.scene.version == 1
    assert holds("near", "chair", "desk", S0, ex.scene)
    assert holds("near", "lamp_1", "chair", S0, ex.scene)


def test_later_actions_must_keep_earlier_relations():
    # moving the desk to the north wall cannot keep the chair near it, so nothing changes
    far_chair = box("chair", 2.5, 3.6)
    s = scene(far_chair, DESK)
    ex = execute(ROOM, [s], reply(act("move", "chair", "near", "desk"),
                                  act("move", "desk", "against_wall", "north")), CATALOGUE)
    assert ex.scene.objects == s.objects and ex.scene.version == 1  # all or nothing
    note = ex.notes[0]
    assert note.failure_mode == "infeasible"
    assert note.repair_hint.startswith("action 2 (move): no valid pose satisfies against_wall")
    assert "while keeping near(chair, desk)" in note.repair_hint


def test_single_action_reply_reports_like_a_bare_action():
    ex = execute(ROOM, [S0], reply(act("move", "ghost", "near", "desk")), CATALOGUE)
    assert ex.notes[0].repair_hint == "move: no object with id 'ghost'"


def test_undo_must_stand_alone():
    s1 = scene(box("chair", 3.0, 1.0), DESK, version=1)
    assert execute(ROOM, [S0, s1], reply(act("undo")), CATALOGUE).scene.objects == S0.objects
    ex = execute(ROOM, [S0, s1], reply(act("undo"), act("delete", "chair")), CATALOGUE)
    assert ex.scene.objects == s1.objects
    assert ex.notes[0].repair_hint == "undo must be the only action in a reply"


@pytest.mark.parametrize("category", ["floor_lamp", "Lamp"])
def test_a_direct_add_must_use_a_catalogue_category(category):
    lamp = box("lamp_1", 4.0, 3.0, w=0.3, d=0.3, cat=category)
    ex = apply_cat(S0, patch(adds=[lamp]))
    assert ex.scene.objects == S0.objects
    assert [(n.failure_mode, n.matched_ids) for n in ex.notes] == [("unknown_category", ["lamp_1"])]


@pytest.mark.parametrize("category", ["floor_lamp", "Lamp"])
def test_the_typed_add_refuses_the_same_categories(category):
    ex = execute(ROOM, [S0], act("add", "lamp_1", category=category), CATALOGUE)
    assert ex.scene.objects == S0.objects and ex.notes[0].failure_mode == "infeasible"
