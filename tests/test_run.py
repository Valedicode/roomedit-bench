import hashlib
import json
import shutil
from pathlib import Path

import pytest

from c5 import agents, run
from c5 import checker as ck
from c5.executor import Execution, execute
from c5.llm import FakeModel, LLMClient
from c5.scene import FeedbackRecord, RelationClaim, TurnLog

FIXTURES = Path(__file__).parent / "fixtures"
VALID = {
    "A": '{"updates":[],"adds":[],"deletes":[],"intent":[]}',
    "B": '{"actions":[{"op":"rotate","obj":"chair_1","category":null,"relation":null,'
         '"anchor":null,"amount":0}]}',  # feasible and changes nothing
}
VALID["A+C"], VALID["B0"] = VALID["A"], VALID["B"]


def reply(*actions):
    """A typed reply holding the given action JSON strings."""
    return '{"actions":[' + ",".join(actions) + "]}"


@pytest.fixture
def task():
    return run.load_tasks(FIXTURES, "dev")[0]


def make_client(tmp_path, backend=None, name="cache.sqlite"):
    return LLMClient(backend or FakeModel(), tmp_path / name)


def read_logs(run_dir):
    out = {}
    for p in sorted(run_dir.glob("*.jsonl")):
        out[p.name] = [TurnLog.model_validate_json(x) for x in p.read_text().splitlines()]
    return out


def essence(logs):
    """Everything deterministic about a run (latency is wall-clock, so excluded)."""
    return {
        name: [
            (t.turn_idx, [(a.kind, a.raw) for a in t.attempts], t.scene_after.model_dump_json())
            for t in turns
        ]
        for name, turns in logs.items()
    }


def run_all(tmp_path, task, **kw):
    kw.setdefault("client", make_client(tmp_path))
    client = kw.pop("client")
    return run.run_experiment(
        client, [task], models=["fake"], conditions=list(run.CONDITIONS), seeds=[1],
        runs_dir=tmp_path / "runs", run_id="t", split="dev", **kw,
    )


def test_fixture_loads(task):
    assert task.dialogue.id == "fx_dialogue_1" and len(task.dialogue.turns) == 3
    assert run.load_tasks(FIXTURES, "test") == []


def test_full_run_writes_logs_and_manifest(tmp_path, task):
    run_dir, executed = run_all(tmp_path, task)
    assert executed == 12
    logs = read_logs(run_dir)
    assert len(logs) == 4
    for turns in logs.values():
        assert [t.turn_idx for t in turns] == [0, 1, 2]
        assert [t.scene_after.version for t in turns] == [1, 2, 3]
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["git"]["sha"] and manifest["config"]["conditions"] == list(run.CONDITIONS)
    assert manifest["config"]["backend"] == "FakeModel"


def test_prompts_identical_across_conditions(tmp_path, task):
    seen = []

    class Spy(LLMClient):
        def call(self, model, messages, schema, temperature=0.0, seed=0):
            seen.append(messages)
            return super().call(model, messages, schema, temperature, seed)

    run_all(tmp_path, task, client=Spy(FakeModel(), tmp_path / "spy.sqlite"))
    # initial requests only (retries append assistant/user messages)
    no_history = f"{agents.LABELS['history']}: []"
    first_turn = [m for m in seen if len(m) == 2 and no_history in m[1]["content"]]
    assert len(first_turn) == 4  # in condition order: A, A+C, B0, B
    assert first_turn[0] == first_turn[1] and first_turn[2] == first_turn[3]
    assert first_turn[0][1] == first_turn[2][1]  # same user message in both arms


def silent_check(room, before, after, output, earlier):
    return []  # one attempt per turn, so applies and turns line up


def quiet_execute(room, history, output, catalogue):
    """The real executor without its reports, so every turn takes exactly one attempt."""
    return Execution(execute(room, history, output, catalogue).scene, [])


def always_valid(model, messages, schema):
    """A schema-valid reply for either arm that still varies with the request."""
    n = int(hashlib.sha256(json.dumps(messages).encode()).hexdigest(), 16) % 90
    if "actions" in schema.get("properties", {}):
        return reply('{"op":"rotate","obj":"chair_1","category":null,"relation":null,'
                     f'"anchor":null,"amount":{n}}}')
    return ('{"updates":[{"id":"chair_1","x":null,"z":null,"yaw_deg":' + str(n) + '}],'
            '"adds":[],"deletes":[],"intent":[]}')


def test_resume_after_interruption_matches_clean_run(tmp_path, task):
    # every attempt is schema-valid, so each turn applies exactly once and the counts line up
    def valid_client(where, name="cache.sqlite"):
        return make_client(where, FakeModel(always_valid), name)

    clean_dir, _ = run_all(tmp_path / "clean", task, client=valid_client(tmp_path / "clean"),
                           check_fn=silent_check, apply_fn=quiet_execute)

    calls = {"n": 0}

    def crashing_apply(*args):
        calls["n"] += 1
        if calls["n"] == 5:
            raise KeyboardInterrupt
        return quiet_execute(*args)

    broken = tmp_path / "broken"
    with pytest.raises(KeyboardInterrupt):
        run_all(broken, task, client=valid_client(broken), apply_fn=crashing_apply,
                check_fn=silent_check)
    partial = sum(len(v) for v in read_logs(broken / "runs" / "t").values())
    assert partial == 4

    counted = {"n": 0}

    def counting_apply(*args):
        counted["n"] += 1
        return quiet_execute(*args)

    # fresh client + fresh cache: resume must come from the JSONL logs, not the cache
    run_dir, executed = run_all(
        broken, task, client=valid_client(broken, "other.sqlite"), apply_fn=counting_apply,
        check_fn=silent_check,
    )
    assert executed == 8 and counted["n"] == 8
    assert essence(read_logs(run_dir)) == essence(read_logs(clean_dir))
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert len(manifest["resumed"]) == 1


def test_complete_run_is_a_noop_on_rerun(tmp_path, task):
    run_all(tmp_path, task)
    _, executed = run_all(tmp_path, task)
    assert executed == 0


def test_torn_last_line_is_discarded(tmp_path, task):
    run_dir, _ = run_all(tmp_path, task)
    path = next(run_dir.glob("*B0*.jsonl"))
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:2]) + "\n" + lines[2][:40])
    _, executed = run_all(tmp_path, task)
    assert executed == 1
    assert len(path.read_text().splitlines()) == 3


def test_config_mismatch_refuses_to_resume(tmp_path, task):
    run_all(tmp_path, task)
    with pytest.raises(ValueError):
        run.run_experiment(
            make_client(tmp_path), [task], models=["other"], conditions=["A"], seeds=[1],
            runs_dir=tmp_path / "runs", run_id="t", split="dev",
        )


@pytest.mark.parametrize("condition", run.CONDITIONS)
def test_schema_repair_retry_in_every_condition(tmp_path, task, condition):
    client = make_client(tmp_path, FakeModel(["not json", VALID[condition]]))
    log = run.run_turn(
        client, model="m", condition=condition, seed=1, temperature=0.0, task=task,
        turn_idx=0, scene=task.scene, history=[],
    )
    assert [a.kind for a in log.attempts] == ["initial", "schema_repair"]
    assert [a.schema_valid for a in log.attempts] == [False, True]
    assert log.tokens.prompt == sum(a.tokens.prompt for a in log.attempts)


def test_second_schema_failure_is_a_logged_noop(tmp_path, task):
    client = make_client(tmp_path, FakeModel(["nope"]))
    log = run.run_turn(
        client, model="m", condition="B", seed=1, temperature=0.0, task=task, turn_idx=0,
        scene=task.scene, history=[],
    )
    assert len(log.attempts) == 2 and not any(a.schema_valid for a in log.attempts)
    assert log.scene_after.objects == task.scene.objects
    assert log.committed is None


def failing_check(room, before, after, output, earlier):
    return [
        FeedbackRecord(
            status="unsatisfied", source="intent", matched_ids=["chair_1"],
            failure_mode="stub", repair_hint="try again",
        )
    ]


@pytest.mark.parametrize(
    ("condition", "n_attempts"), [("A", 1), ("B0", 1), ("A+C", 3), ("B", 3)]
)
def test_checker_retries_only_with_feedback(tmp_path, task, condition, n_attempts):
    # distinct valid outputs so the cache does not collapse the retries
    outs = [VALID[condition].replace("[]", "[]", 1) + " " * i for i in range(5)]
    client = make_client(tmp_path, FakeModel(outs))
    log = run.run_turn(
        client, model="m", condition=condition, seed=1, temperature=0.0, task=task,
        turn_idx=0, scene=task.scene, history=[], check_fn=failing_check,
    )
    assert len(log.attempts) == n_attempts
    assert [a.kind for a in log.attempts][1:] == ["checker_retry"] * (n_attempts - 1)


def test_cli_runs_against_fake(tmp_path, capsys):
    rc = run.main(
        ["--split", "dev", "--models", "flash", "--seeds", "1", "--tasks-dir", str(FIXTURES),
         "--runs-dir", str(tmp_path), "--run-id", "cli"]
    )
    assert rc == 0
    assert len(list((tmp_path / "cli").glob("*.jsonl"))) == 4
    assert "12 turns run" in capsys.readouterr().out
    missing = ["--split", "nope", "--tasks-dir", str(FIXTURES), "--runs-dir", str(tmp_path)]
    assert run.main(missing) == 1


def warning_only_check(room, before, after, output, earlier):
    return [
        FeedbackRecord(
            status="unsatisfied", source="monotonicity", matched_ids=["chair_1"],
            failure_mode="broke_earlier_intent", repair_hint="held before",
        )
    ]


@pytest.mark.parametrize("condition", ["A+C", "B"])
def test_monotonicity_warning_alone_does_not_retry(tmp_path, task, condition):
    client = make_client(tmp_path, FakeModel([VALID[condition] + " " * i for i in range(3)]))
    log = run.run_turn(
        client, model="m", condition=condition, seed=1, temperature=0.0, task=task,
        turn_idx=0, scene=task.scene, history=[], check_fn=warning_only_check,
    )
    assert len(log.attempts) == 1
    assert log.attempts[0].feedback[0].source == "monotonicity"


NEAR = (
    '{"op":"move","obj":"chair_1","category":null,"relation":"near","anchor":"desk_1",'
    '"amount":null}'
)
NEAR = reply(NEAR)


def test_earlier_claims_reach_the_checker_across_turns_and_resume(tmp_path, task):
    seen = []

    def spy(room, before, after, output, earlier):
        seen.append(list(earlier))
        return []

    def run_b(client, apply_fn=quiet_execute):
        return run.run_experiment(
            client, [task], models=["m"], conditions=["B"], seeds=[1], runs_dir=tmp_path,
            run_id="claims", apply_fn=apply_fn, check_fn=spy,
        )

    calls = {"n": 0}

    def crash_on_third(*args):
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt
        return quiet_execute(*args)

    with pytest.raises(KeyboardInterrupt):
        run_b(make_client(tmp_path, FakeModel([NEAR])), crash_on_third)
    seen.clear()
    run_b(make_client(tmp_path, FakeModel([NEAR]), name="other.sqlite"))
    claim = RelationClaim(subject="chair_1", relation="near", anchor="desk_1")
    assert seen == [[claim, claim]]  # resumed at turn 2 with both earlier turns' claims


def test_default_checker_feedback_is_logged_in_every_condition(tmp_path, task):
    run_dir, _ = run_all(tmp_path, task)
    for turns in read_logs(run_dir).values():
        valid = [a for t in turns for a in t.attempts if a.schema_valid]
        assert valid and all(a.feedback for a in valid)


UNDO = reply('{"op":"undo","obj":null,"category":null,"relation":null,"anchor":null,'
             '"amount":null}')
MOVE_FAR = (
    '{"op":"move","obj":"chair_1","category":null,"relation":"away_from","anchor":"desk_1",'
    '"amount":0.5}'
)
MOVE_FAR = reply(MOVE_FAR)


def test_typed_undo_restores_the_scene_across_turns(tmp_path, task):
    client = make_client(tmp_path, FakeModel([MOVE_FAR, MOVE_FAR + " ", UNDO]))
    run_dir, _ = run.run_experiment(
        client, [task], models=["m"], conditions=["B0"], seeds=[1], runs_dir=tmp_path,
        run_id="undo",
    )
    turns = next(iter(read_logs(run_dir).values()))
    chair = [next(o for o in t.scene_after.objects if o.id == "chair_1") for t in turns]
    start = next(o for o in task.scene.objects if o.id == "chair_1")
    assert chair[0] != start and chair[1] != chair[0]  # two real moves
    assert chair[2] == chair[0]  # undo restores the scene before the last change
    assert [t.scene_after.version for t in turns] == [1, 2, 3]


GHOST = (
    '{"op":"move","obj":"ghost","category":null,"relation":"near","anchor":"desk_1",'
    '"amount":null}'
)
GHOST = reply(GHOST)


@pytest.mark.parametrize(("condition", "n_attempts"), [("B0", 1), ("B", 3)])
def test_infeasible_action_is_fed_back_only_with_feedback(tmp_path, task, condition, n_attempts):
    client = make_client(tmp_path, FakeModel([GHOST + " " * i for i in range(3)]))
    log = run.run_turn(
        client, model="m", condition=condition, seed=1, temperature=0.0, task=task,
        turn_idx=0, scene=task.scene, history=[],
    )
    assert len(log.attempts) == n_attempts
    note = log.attempts[0].feedback[0]
    assert note.failure_mode == "infeasible" and log.scene_after.objects == task.scene.objects


def test_cli_reports_only_this_invocations_calls(tmp_path, capsys):
    args = ["--split", "dev", "--models", "flash", "--seeds", "1", "--tasks-dir", str(FIXTURES),
            "--runs-dir", str(tmp_path), "--run-id", "again"]
    run.main(args)
    capsys.readouterr()
    run.main(args)  # everything is already done
    out = capsys.readouterr().out
    assert "0 turns run" in out and "(0 fresh calls" in out


def test_parallel_cells_write_the_same_logs_as_a_sequential_run(tmp_path, task):
    seq_dir, seq_n = run_all(tmp_path / "seq", task, check_fn=silent_check,
                             apply_fn=quiet_execute)
    par_dir, par_n = run_all(tmp_path / "par", task, check_fn=silent_check,
                             apply_fn=quiet_execute, workers=4)
    assert par_n == seq_n and seq_n > 0
    assert essence(read_logs(par_dir)) == essence(read_logs(seq_dir))
    assert json.loads((par_dir / "manifest.json").read_text())["config"] == json.loads(
        (seq_dir / "manifest.json").read_text())["config"]  # workers is not part of the config


def test_parallel_cells_share_first_calls_like_a_sequential_run(tmp_path, task):
    # A and A+C (and B0 and B) send identical first requests; concurrency must not double them
    seq, par = FakeModel(), FakeModel()
    run_all(tmp_path / "seq", task, client=make_client(tmp_path / "seq", seq),
            check_fn=silent_check, apply_fn=quiet_execute)
    run_all(tmp_path / "par", task, client=make_client(tmp_path / "par", par),
            check_fn=silent_check, apply_fn=quiet_execute, workers=4)
    assert par.calls == seq.calls


def test_parallel_failure_propagates_and_the_run_resumes(tmp_path, task):
    def crash_once(*args):
        if not crash_once.done:
            crash_once.done = True
            raise RuntimeError("boom")
        return quiet_execute(*args)

    crash_once.done = False
    with pytest.raises(RuntimeError, match="boom"):
        run_all(tmp_path, task, apply_fn=crash_once, check_fn=silent_check, workers=3)
    run_dir, _ = run_all(tmp_path, task, apply_fn=quiet_execute, check_fn=silent_check,
                         workers=3)
    clean_dir, _ = run_all(tmp_path / "clean", task, apply_fn=quiet_execute,
                           check_fn=silent_check)
    assert essence(read_logs(run_dir)) == essence(read_logs(clean_dir))


def test_manifest_records_the_provider_pin(tmp_path, task):
    from types import SimpleNamespace

    from c5.llm import OpenRouterBackend

    def create(**kw):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(
                content='{"updates":[],"adds":[],"deletes":[],"intent":[]}'))],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, cost=0.0),
        )

    raw = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    backend = OpenRouterBackend(client=raw, provider_pin="deepinfra/fp8")
    run_dir, _ = run.run_experiment(
        LLMClient(backend, tmp_path / "c.sqlite"), [task], models=["m"], conditions=["A"],
        seeds=[1], runs_dir=tmp_path / "runs", run_id="p", check_fn=silent_check,
        apply_fn=quiet_execute)
    assert json.loads((run_dir / "manifest.json").read_text())["config"]["provider"] == {
        "m": "deepinfra/fp8"}


MOVE_CHAIR = ('{"updates":[{"id":"chair_1","x":2.0,"z":2.0,"yaw_deg":null}],"adds":[],'
              '"deletes":[],"intent":[{"subject":"chair_1","relation":"near","anchor":"desk_1"}]}')


def chair_of(scene):
    c = next(o for o in scene.objects if o.id == "chair_1")
    return c.x, c.z


def test_invalid_json_after_a_checker_retry_keeps_the_last_valid_attempt(tmp_path, task):
    # A+C: valid edit, checker fails, the retry and its repair are invalid JSON
    client = make_client(tmp_path, FakeModel([MOVE_CHAIR, "nope", "still nope"]))
    log = run.run_turn(
        client, model="m", condition="A+C", seed=1, temperature=0.0, task=task, turn_idx=0,
        scene=task.scene, history=[], check_fn=failing_check,
    )
    assert [a.kind for a in log.attempts] == ["initial", "checker_retry", "schema_repair"]
    assert log.committed == 0
    assert chair_of(log.scene_after) == (2.0, 2.0) and log.scene_after.version == 1
    assert run.committed_claims(log) == [
        RelationClaim(subject="chair_1", relation="near", anchor="desk_1")]


def test_same_first_reply_gives_the_same_scene_with_and_without_feedback(tmp_path, task):
    # the case the commit rule exists for: A+C must not end up worse than A for the same reply
    logs = {}
    for cond in ("A", "A+C"):
        client = make_client(tmp_path, FakeModel([MOVE_CHAIR, "nope", "still nope"]),
                             name=f"{cond}.sqlite")
        logs[cond] = run.run_turn(
            client, model="m", condition=cond, seed=1, temperature=0.0, task=task,
            turn_idx=0, scene=task.scene, history=[], check_fn=failing_check,
        )
    assert len(logs["A"].attempts) == 1 and logs["A"].committed == 0
    assert logs["A"].scene_after == logs["A+C"].scene_after


def test_after_the_retries_run_out_the_last_attempt_is_committed(tmp_path, task):
    moves = [MOVE_CHAIR.replace("2.0,", f"{x},", 1) for x in ("2.0", "2.5", "3.0")]
    client = make_client(tmp_path, FakeModel(moves))
    log = run.run_turn(
        client, model="m", condition="A+C", seed=1, temperature=0.0, task=task, turn_idx=0,
        scene=task.scene, history=[], check_fn=failing_check,
    )
    assert [a.kind for a in log.attempts] == ["initial", "checker_retry", "checker_retry"]
    assert log.committed == 2 and chair_of(log.scene_after) == (3.0, 2.0)


# ---------------------------------------------------------------- oracle replays


def test_oracle_replays_every_turn_through_the_executor(tmp_path, task):
    run_dir, problems = run.run_oracle([task], FIXTURES, tmp_path)
    assert problems == []
    turns = next(iter(read_logs(run_dir).values()))
    assert [t.condition for t in turns] == ["oracle"] * 3
    assert all(t.committed == 0 and t.model == "oracle" for t in turns)
    assert [type(t.attempts[0].parsed).__name__ for t in turns] == [
        "TypedReply", "PosePatch", "TypedReply"]
    s0, s1, s2, s3 = task.scene, *(t.scene_after for t in turns)

    def holds(relation, before, after):
        claim = RelationClaim(subject="chair_1", relation=relation, anchor="desk_1")
        return ck.evaluate_claim(claim, task.room, before, after).status == "satisfied"

    assert holds("beside", s0, s1) and holds("facing", s1, s2)
    assert s3.objects == s1.objects  # the undo restores the scene from before turn 1


def test_oracle_replay_rewrites_its_log(tmp_path, task):
    run.run_oracle([task], FIXTURES, tmp_path, run_id="o")
    run_dir, _ = run.run_oracle([task], FIXTURES, tmp_path, run_id="o")
    assert sum(len(v) for v in read_logs(run_dir).values()) == 3


def write_oracle(tasks_dir, turns, dialogue_id="fx_dialogue_1"):
    (tasks_dir / "oracle").mkdir(parents=True, exist_ok=True)
    (tasks_dir / "oracle" / f"{dialogue_id}.oracle.json").write_text(
        json.dumps({"dialogue_id": dialogue_id, "turns": turns}))


def test_oracle_problems_are_reported_and_fail_the_cli(tmp_path, task, capsys):
    tasks_dir = tmp_path / "tasks"
    tasks_dir.mkdir()
    shutil.copy(FIXTURES / "sample.task.json", tasks_dir)
    ghost = json.loads(GHOST)
    write_oracle(tasks_dir, [{"turn_idx": i, "reply": ghost} for i in range(3)])
    assert run.main(["--backend", "oracle", "--tasks-dir", str(tasks_dir),
                     "--runs-dir", str(tmp_path / "runs")]) == 1
    out = capsys.readouterr().out
    assert "3 oracle turns replayed, 3 with problems" in out
    assert "no object with id 'ghost'" in out


def test_oracle_must_cover_every_turn(tmp_path, task):
    write_oracle(tmp_path, [{"turn_idx": 0, "reply": json.loads(VALID["B"])}])
    with pytest.raises(ValueError, match="one reply for each turn"):
        run.run_oracle([task], tmp_path, tmp_path / "runs")
    with pytest.raises(FileNotFoundError, match="no oracle for fx_dialogue_1"):
        run.run_oracle([task], tmp_path / "nowhere", tmp_path / "runs")


@pytest.mark.parametrize("split", ["test", "all"])
def test_cli_refuses_model_calls_outside_dev_before_the_freeze(monkeypatch, capsys, split):
    monkeypatch.setattr(run, "is_frozen", lambda: False)
    monkeypatch.setattr(run, "OpenRouterBackend", lambda **_: pytest.fail("backend built"))
    assert run.main(["--backend", "openrouter", "--split", split]) == 1
    assert "refusing to call a model" in capsys.readouterr().err

