import matplotlib.pyplot as plt

from c5 import evaluate as ev
from c5 import render as rd
from c5.agents import CONDITIONS
from c5.scene import Box, Door, Room, Scene
from tests.test_explore import cell, ts

ROOM = Room(id="r", width=4, depth=3, doors=[Door(id="door_1", wall="south", offset=2, width=0.9)])


def box(oid, x, z, yaw=0.0, cat="table"):
    return Box(id=oid, category=cat, x=x, z=z, yaw_deg=yaw, width=1, depth=1)


def test_draw_scene_reports_what_the_evaluator_scores():
    before = Scene(room_id="r", version=0, objects=[box("a", 1, 1), box("b", 3, 1)])
    after = Scene(room_id="r", version=1, objects=[box("a", 1, 1), box("b", 1.5, 1),
                                                   box("lamp", 3, 2, cat="lamp")])
    fig, ax = plt.subplots()
    phys = rd.draw_scene(ax, ROOM, after, before, labels=True)
    assert phys == ev.physical(ROOM, after)
    assert phys.collisions == (("a", "b"),)
    assert rd._moved(before, after) == {"b", "lamp"}
    # labels only on the moved objects and those with a problem
    assert {t.get_text() for t in ax.texts} == {"a", "b", "lamp"}
    plt.close(fig)
    fig, ax = plt.subplots()
    rd.draw_scene(ax, ROOM, after, before, labels=True, label_problems=False)
    assert {t.get_text() for t in ax.texts} == {"b", "lamp"}  # "a" collides but did not move
    plt.close(fig)


def contrast_cells():
    """d1: every condition fails the same turn; d2: A fails turn 0, the others pass."""
    cells = {}
    for c in CONDITIONS:
        cells[c, "d1"] = cell([ts(), ts(goal=False)], condition=c, dialogue="d1")
        cells[c, "d2"] = cell([ts(goal=c != "A"), ts()], condition=c, dialogue="d2")
    return cells


def test_the_storyboard_dialogue_is_the_one_whose_conditions_disagree_most():
    assert rd.most_contrasting(contrast_cells()) == "d2"


def test_gallery_takes_one_first_failure_per_reason_and_condition():
    cells = contrast_cells()
    cells["A", "d3"] = cell([ts(doors=["door_1"])], condition="A", dialogue="d3")
    picks = rd.gallery_picks(cells, per_condition=3)
    assert ("A", "d1", 1, "goal") in picks and ("A", "d3", 0, "physical") in picks
    assert ("A", "d2", 0, "goal") not in picks  # a second goal failure in A adds nothing
    assert [p for p in picks if p[0] == "B"] == [("B", "d1", 1, "goal")]
