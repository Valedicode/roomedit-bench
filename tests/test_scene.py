import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from c5.scene import (
    Attempt,
    Box,
    Dialogue,
    Door,
    FeedbackRecord,
    PosePatch,
    PoseUpdate,
    RelationClaim,
    Room,
    Scene,
    TokenUsage,
    Turn,
    TurnLog,
    TypedAction,
    TypedReply,
)

finite = st.floats(min_value=-100, max_value=100, allow_nan=False, allow_infinity=False)
size = st.floats(min_value=0.05, max_value=10, allow_nan=False, allow_infinity=False)
ident = st.text(alphabet="abcdefgh_0123456789", min_size=1, max_size=8)

boxes = st.builds(
    Box, id=ident, category=ident, x=finite, z=finite, yaw_deg=finite, width=size, depth=size
)


def roundtrip(obj):
    cls = type(obj)
    assert cls.model_validate_json(obj.model_dump_json()) == obj
    assert cls.model_validate(obj.model_dump(mode="json")) == obj


# Generating boxes is slow when the full suite runs alongside; that is not a failure.
@settings(suppress_health_check=[HealthCheck.too_slow], deadline=None)
@given(boxes)
def test_box_roundtrip(box):
    roundtrip(box)


@given(st.lists(boxes, max_size=6, unique_by=lambda b: b.id), st.integers(0, 50))
def test_scene_roundtrip(objs, version):
    roundtrip(Scene(room_id="r1", objects=objs, version=version))


def make_scene():
    return Scene(
        room_id="r1",
        objects=[Box(id="bed_1", category="bed", x=1, z=2, yaw_deg=90, width=1.6, depth=2.0)],
        version=0,
    )


def test_room_roundtrip():
    door = Door(id="d1", wall="south", offset=1, width=0.9)
    roundtrip(Room(id="r1", width=4, depth=5, doors=[door]))


def test_typed_action_roundtrip():
    roundtrip(TypedAction(op="move", obj="bed_1", category=None, relation="near",
                          anchor="desk_1", amount=None))
    roundtrip(TypedAction(op="undo", obj=None, category=None, relation=None, anchor=None,
                          amount=None))


def test_pose_patch_roundtrip():
    roundtrip(
        PosePatch(
            updates=[PoseUpdate(id="bed_1", x=2.0, z=None, yaw_deg=45)],
            adds=[],
            deletes=["lamp_1"],
            intent=[RelationClaim(subject="bed_1", relation="against_wall", anchor=None)],
        )
    )


def test_feedback_and_turnlog_roundtrip():
    fb = FeedbackRecord(
        status="unsatisfied", source="collision", matched_ids=["a", "b"],
        failure_mode="overlap", repair_hint="move a 0.2 m left",
    )
    roundtrip(fb)
    action = TypedAction(op="rotate", obj="bed_1", category=None, relation=None, anchor=None,
                         amount=90)
    attempt = Attempt(
        kind="initial", raw="{}", parsed=TypedReply(actions=[action]), schema_valid=True,
        feedback=[fb],
        tokens=TokenUsage(prompt=10, completion=5), cost=0.001, latency=0.2,
    )
    log = TurnLog(
        dialogue_id="d1", turn_idx=0, condition="B", model="fake", seed=1, attempts=[attempt],
        committed=0, scene_after=make_scene(), tokens=TokenUsage(prompt=10, completion=5),
        cost=0.001, latency=0.2,
    )
    roundtrip(log)
    again = TurnLog.model_validate_json(log.model_dump_json())
    assert isinstance(again.attempts[0].parsed, TypedReply)
    assert again.attempts[0].parsed.actions == [action]


def test_attempt_parses_pose_patch_not_typed_action():
    patch = PosePatch(updates=[], adds=[], deletes=[], intent=[])
    att = Attempt(
        kind="initial", raw="{}", parsed=patch, schema_valid=True, feedback=[],
        tokens=TokenUsage(), cost=0, latency=0,
    )
    assert isinstance(Attempt.model_validate_json(att.model_dump_json()).parsed, PosePatch)


def test_dialogue_roundtrip():
    turns = [Turn(idx=0, text="hi", type="simple")]
    roundtrip(Dialogue(id="d1", room_id="r1", split="dev", turns=turns))


def test_duplicate_ids_rejected():
    b = make_scene().objects[0]
    with pytest.raises(ValidationError):
        Scene(room_id="r1", objects=[b, b], version=0)


def test_invalid_values_rejected():
    with pytest.raises(ValidationError):
        Box(id="a", category="c", x=0, z=0, yaw_deg=0, width=0, depth=1)
    with pytest.raises(ValidationError):
        TypedAction(op="explode", obj=None, category=None, relation=None, anchor=None, amount=None)
    with pytest.raises(ValidationError):
        Room(id="r", width=1, depth=1, doors=[], extra_field=1)


def test_relation_and_source_vocabulary_is_closed():
    with pytest.raises(ValidationError):
        TypedAction(op="move", obj="a", category=None, relation="between", anchor="b", amount=None)
    with pytest.raises(ValidationError):
        RelationClaim(subject="a", relation="centered_on", anchor="b")
    with pytest.raises(ValidationError):
        FeedbackRecord(
            status="unsatisfied", source="stub", matched_ids=[], failure_mode=None,
            repair_hint=None,
        )


def act(op="undo", **kw):
    fields = {"obj": None, "category": None, "relation": None, "anchor": None, "amount": None}
    return TypedAction(op=op, **(fields | kw))


@pytest.mark.parametrize("n", [1, 4])
def test_typed_reply_takes_one_to_four_actions(n):
    roundtrip(TypedReply(actions=[act()] * n))


@pytest.mark.parametrize("n", [0, 5])
def test_typed_reply_rejects_other_counts(n):
    with pytest.raises(ValidationError, match="give 1 to 4 actions"):
        TypedReply(actions=[act()] * n)


def test_typed_reply_count_is_not_in_the_json_schema():
    schema = TypedReply.model_json_schema()
    assert "minItems" not in schema["properties"]["actions"]
    assert "maxItems" not in schema["properties"]["actions"]


def test_attempt_parses_patches_and_replies_apart():
    patch = '{"updates":[],"adds":[],"deletes":[],"intent":[]}'
    reply = ('{"actions":[{"op":"undo","obj":null,"category":null,"relation":null,'
             '"anchor":null,"amount":null}]}')
    for raw, cls in ((patch, PosePatch), (reply, TypedReply)):
        a = Attempt.model_validate_json(
            f'{{"kind":"initial","raw":"","parsed":{raw},"schema_valid":true,"feedback":[],'
            f'"tokens":{{"prompt":0,"completion":0}},"cost":0,"latency":0}}')
        assert isinstance(a.parsed, cls)


@pytest.mark.parametrize("bad", ["corrections", "Correction", "move", ""])
def test_turn_types_are_a_closed_list(bad):
    with pytest.raises(ValidationError):
        Turn(idx=0, text="x", type=bad)


def test_a_task_file_cannot_carry_extra_fields_such_as_gold():
    import json
    from pathlib import Path

    from c5.scene import Task

    raw = json.loads((Path(__file__).parent / "fixtures" / "sample.task.json").read_text())
    Task.model_validate(raw)
    with pytest.raises(ValidationError):
        Task.model_validate(raw | {"gold": []})
