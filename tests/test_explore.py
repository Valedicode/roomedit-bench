from types import SimpleNamespace

import pytest

from c5 import evaluate as ev
from c5 import explore as ex
from c5 import stats as st
from c5.scene import Box, Scene

PAIR = ("a", "b")


def scene(overlap: float = 0.0) -> Scene:
    """Two 1 m boxes side by side, interpenetrating by ``overlap`` metres."""
    return Scene(room_id="r", version=1, objects=[
        Box(id="a", category="chair", x=1.0, z=1.0, yaw_deg=0, width=1, depth=1),
        Box(id="b", category="chair", x=2.0 - overlap, z=1.0, yaw_deg=0, width=1, depth=1),
    ])


def ts(goal=True, standing=None, collisions=(), doors=()):
    return ev.TurnScore(turn_idx=0, turn_type="simple", goals={"g": goal},
                        standing=standing or {},
                        physical=ev.Physical(tuple(collisions), (), tuple(doors)),
                        non_targets=0, unintended=0, reference_correct=None)


def cell(turns, condition="A", dialogue="d0", seed=1, scenes=None):
    logs = [SimpleNamespace(model="m", condition=condition, dialogue_id=dialogue, seed=seed,
                            scene_after=(scenes or {}).get(t, scene()))
            for t in range(len(turns))]
    return ev.CellScore(logs=logs, turns=list(turns), n_turns=len(turns))


def test_sign_flip_p_is_exact():
    assert ex.sign_flip_p([1.0] * 5) == pytest.approx(2 / 32)
    assert ex.sign_flip_p([1.0, -1.0]) == 1.0
    assert ex.sign_flip_p([0.3, 0.1, 0.2]) == pytest.approx(2 / 8)


def test_collision_tolerance_rescores_the_scene():
    c = cell([ts(collisions=[PAIR])], scenes={0: scene(0.03)})
    assert not ex.with_tolerance(0.02)(c, 0)  # the evaluator's own verdict
    assert not ex.with_tolerance(0.01)(c, 0)
    assert ex.with_tolerance(0.05)(c, 0)
    assert not ex.with_tolerance(0.05)(cell([ts(goal=False)]), 0)


def test_new_failures_only_ignores_what_the_turn_before_already_broke():
    c = cell([
        ts(collisions=[PAIR], standing={"c0": True}),
        ts(collisions=[PAIR], standing={"c0": True}),  # same collision: carried over
        ts(collisions=[PAIR], doors=["door_1"]),  # a new blocked door
        ts(standing={"c1": False}),  # c1 not in force before: counts as new
    ])
    assert [ex.default_success(c, t) for t in range(4)] == [False, False, False, False]
    assert [ex.new_failures_only(c, t) for t in range(4)] == [False, True, False, False]

    kept_then_broken = cell([ts(standing={"c0": True}), ts(standing={"c0": False}),
                             ts(standing={"c0": False})])
    assert [ex.new_failures_only(kept_then_broken, t) for t in range(3)] == [True, False, True]
    assert ex.failure_reasons(kept_then_broken, 1) == "standing"
    assert ex.failure_reasons(cell([ts(goal=False, doors=["d"])]), 0) == "goal+physical"


def test_explore_at_the_relations_threshold_reproduces_the_confirmatory_contrasts():
    info = {f"d{i}": st.DialogueInfo(f"r{i % 4}", 2) for i in range(8)}
    cells = []
    for cond in st.CONDITIONS:
        for d in info:
            fail = cond == "A" and d in ("d0", "d1", "d2") or cond == "A+C" and d == "d3"
            cells.append(cell([ts(), ts(goal=not fail)], condition=cond, dialogue=d))
    rows = {r.quantity: r for r in ex.explore(cells, info, resamples=200)}
    run = ex.model_run(ex.cells_by_key(cells), info, ex.default_success)
    confirmatory = {r.quantity: r for r in st.analyse(run, info, resamples=200)
                    if r.analysis == "confirmatory"}
    for name in st.CONTRASTS:
        assert rows[f"collision > 2 cm: {name}"].estimate == confirmatory[name].estimate
        assert rows[f"room level: {name}"].estimate == pytest.approx(confirmatory[name].estimate)
    assert rows["collision > 2 cm: H1: B0 - A"].estimate == pytest.approx(3 / 8)
    assert rows["first failure A: goal"].n == 3
    assert rows["new failures only: turn success A"].estimate == pytest.approx(13 / 16)
    assert {r.analysis for r in rows.values()} == {"exploratory"}
