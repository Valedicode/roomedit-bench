import pytest

from c5 import agents, run
from c5 import checker as ck
from c5.llm import FakeModel, LLMClient
from c5.repair import changed_ids, repair
from c5.scene import Box, Door, Room, Scene
from c5.solver import physically_valid
from tests.test_run import FIXTURES, read_logs

ROOM = Room(id="r", width=5, depth=4, doors=[])


def box(oid, x, z, yaw=0.0, w=1.0, d=1.0, cat="table"):
    return Box(id=oid, category=cat, x=x, z=z, yaw_deg=yaw, width=w, depth=d)


def scene(*objs, version=0):
    return Scene(room_id="r", version=version, objects=list(objs))


def pose(s, oid):
    o = next(o for o in s.objects if o.id == oid)
    return (o.x, o.z, o.yaw_deg)


def test_changed_ids_are_moved_turned_and_added_objects_in_scene_order():
    before = scene(box("a", 1, 1), box("b", 3, 1), box("c", 1, 3), box("gone", 3, 3))
    after = scene(box("a", 1, 1), box("b", 3, 1, yaw=90), box("c", 1.5, 3), box("new", 4, 3))
    assert changed_ids(before, after) == ["b", "c", "new"]


def test_a_valid_proposal_is_kept_exactly():
    before = scene(box("a", 1, 1), box("b", 3, 1))
    after = scene(box("a", 1, 1), box("b", 3.5, 2.5), version=1)
    assert repair(ROOM, before, after) == after


def test_a_colliding_object_takes_the_nearest_valid_grid_pose():
    before = scene(box("a", 1, 1), box("b", 3, 1))
    after = scene(box("a", 1, 1), box("b", 1.5, 1))  # half a metre into a
    fixed = repair(ROOM, before, after)
    # 1.95 would still overlap a by 5 cm; 2.0 is the nearest grid point that does not
    assert pose(fixed, "b")[0] == pytest.approx(2.0)
    assert pose(fixed, "b")[1:] == (1.0, 0.0)
    assert pose(fixed, "a") == (1, 1, 0)
    assert physically_valid(ROOM, before, fixed, ["b"])


def test_the_repair_keeps_the_proposed_yaw():
    before = scene(box("a", 1, 1), box("b", 3, 1, yaw=30))
    after = scene(box("a", 1, 1), box("b", 1.5, 1, yaw=30))
    fixed = repair(ROOM, before, after)
    # turned 30 degrees, b is wider along x: 2.15 still overlaps a by 3.3 cm, 2.2 does not
    assert pose(fixed, "b")[0] == pytest.approx(2.2)
    assert pose(fixed, "b")[1:] == (1.0, 30.0)
    assert physically_valid(ROOM, before, fixed, ["b"])


def test_the_order_of_placement_does_not_break_an_exchange_of_places():
    before = scene(box("a", 1, 1), box("b", 3, 1))
    after = scene(box("a", 3, 1), box("b", 1, 1))
    assert repair(ROOM, before, after) == after


def test_without_any_valid_pose_the_object_stays_where_the_reply_put_it():
    tiny = Room(id="t", width=1, depth=1, doors=[])
    before = scene(box("a", 0.5, 0.5))
    after = scene(box("a", 0.5, 0.5), box("b", 0.5, 0.5))
    assert repair(tiny, before, after) == after


def test_violations_carried_over_from_earlier_turns_are_left_alone():
    before = scene(box("a", 1, 1), box("c", 1.3, 1), box("b", 4, 3))  # a and c collide already
    after = scene(box("a", 1, 1), box("c", 1.3, 1), box("b", 4, 2.5))
    assert repair(ROOM, before, after) == after


def test_two_new_objects_on_one_spot_the_first_in_scene_order_stays():
    before = scene(box("a", 1, 1))
    after = scene(box("a", 1, 1), box("b", 3, 2), box("c", 3, 2))
    fixed = repair(ROOM, before, after)
    assert pose(fixed, "b") == (3, 2, 0)
    assert pose(fixed, "c") != (3, 2, 0)
    assert [o.id for o in fixed.objects] == ["a", "b", "c"]
    assert physically_valid(ROOM, before, fixed, ["b", "c"])


def test_an_object_blocking_a_door_is_moved_off_the_path():
    room = Room(id="d", width=5, depth=4,
                doors=[Door(id="door_1", wall="north", offset=2.5, width=0.9)])
    before = scene(box("a", 1, 3))
    after = scene(box("a", 1, 3), box("b", 2.5, 0.6, w=2.0, d=1.0))
    assert ck.door_blocked(room, after.objects, room.doors[0])
    fixed = repair(room, before, after)
    assert not ck.door_blocked(room, fixed.objects, room.doors[0])


# ------------------------------------------------------------------ in the runner

ONTO_BED = ('{"updates":[{"id":"chair_1","x":3.0,"z":3.5,"yaw_deg":null}],"adds":[],'
            '"deletes":[],"intent":[]}')


@pytest.fixture
def task():
    return run.load_tasks(FIXTURES, "dev")[0]


def turn(client, task, condition):
    return run.run_turn(client, model="m", condition=condition, seed=1, temperature=None,
                        task=task, turn_idx=0, scene=task.scene, history=[],
                        apply_fn=run.repair.with_repair(run.executor.execute)
                        if condition in run.REPAIR_CONDITIONS else run.executor.execute)


def test_a_plus_s_is_asked_exactly_as_a():
    t = run.load_tasks(FIXTURES, "dev")[0]
    args = (t.room, [t.scene], t.catalogue, [], t.dialogue.turns[0].text)
    assert agents.build_messages("A+S", *args) == agents.build_messages("A", *args)
    assert run.schema_model_for("A+S") is run.schema_model_for("A")
    assert "A+S" not in run.CONDITIONS and "A+S" not in run.FEEDBACK_CONDITIONS


def test_a_plus_s_repairs_the_reply_that_a_commits_as_written(tmp_path, task):
    model = FakeModel([ONTO_BED])
    client = LLMClient(model, tmp_path / "cache.sqlite")
    a, s = turn(client, task, "A"), turn(client, task, "A+S")
    assert model.calls == 1  # the same request: A+S is served from A's cache entry
    assert [x.raw for x in a.attempts] == [x.raw for x in s.attempts] == [ONTO_BED]
    assert pose(a.scene_after, "chair_1")[:2] == (3.0, 3.5)
    assert pose(s.scene_after, "chair_1")[:2] != (3.0, 3.5)
    assert physically_valid(task.room, task.scene, s.scene_after, ["chair_1"])
    assert pose(s.scene_after, "bed_1") == pose(task.scene, "bed_1")


def test_a_plus_s_gets_no_checker_retries(tmp_path, task):
    def failing(room, before, after, output, earlier):
        return [ck.FeedbackRecord(status="unsatisfied", source="collision", matched_ids=[],
                                  failure_mode="collision", repair_hint="x")]

    client = LLMClient(FakeModel([ONTO_BED]), tmp_path / "cache.sqlite")
    run_dir, _ = run.run_experiment(client, [task], models=["m"], conditions=["A+S"], seeds=[1],
                                    runs_dir=tmp_path / "runs", run_id="s", check_fn=failing)
    (logs,) = read_logs(run_dir).values()
    assert all(len(t.attempts) == 1 and t.condition == "A+S" for t in logs)


def test_cli_accepts_the_repair_condition(tmp_path):
    assert run.main(["--split", "dev", "--conditions", "A+S", "--tasks-dir", str(FIXTURES),
                     "--runs-dir", str(tmp_path), "--run-id", "s"]) == 0
    assert all(p.name.split("__")[1] == "A+S" for p in (tmp_path / "s").glob("*.jsonl"))
