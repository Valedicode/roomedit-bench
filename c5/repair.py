"""Physical repair for the exploratory A+S condition (Direct pose patch + snapping).

A+S asks the model exactly as A does; only the way its patch is applied differs. After the
executor has applied a valid patch, every object the reply changed (moved, turned or added) is
put back into the scene one at a time, in scene order:

* if its proposed pose is physically valid, it stays there;
* otherwise it takes the nearest physically valid pose on the solver's grid, keeping the
  proposed yaw (the solver's candidate order: distance from the proposed centre, then x, z);
* if there is none, it stays where the reply put it.

Physically valid is the solver's own test (``solver.physically_valid``): the object does not
collide with anything, stays inside the room and blocks no door that was open before it was
placed. Changed objects not yet placed are left out of the scene meanwhile, so the order cannot
break an exchange of places. The repair ignores the model's declared intent and every relation;
it only removes physical violations the reply introduced. Deleted objects and objects the reply
did not change are never touched, so violations carried over from earlier turns remain.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from c5.executor import Execution
from c5.scene import Box, CatalogueEntry, Room, Scene
from c5.solver import _candidates, physically_valid


def _pose(b: Box) -> tuple[float, float, float]:
    return (b.x, b.z, b.yaw_deg)


def changed_ids(before: Scene, after: Scene) -> list[str]:
    """Objects of ``after`` that are new or whose pose differs from ``before``, in scene order."""
    old = {o.id: o for o in before.objects}
    return [o.id for o in after.objects if o.id not in old or _pose(old[o.id]) != _pose(o)]


def _place(room: Room, scene: Scene, box: Box) -> Box:
    """Pose for ``box`` added to ``scene``: as proposed if valid, else the nearest valid one."""
    def valid(cand: Box) -> bool:
        return physically_valid(room, scene, scene.model_copy(
            update={"objects": [*scene.objects, cand]}), [cand.id])

    if valid(box):
        return box
    here = np.array([box.x, box.z])
    return next((c for c in _candidates(box, None, None, room, here, box.yaw_deg) if valid(c)),
                box)


def repair(room: Room, before: Scene, after: Scene) -> Scene:
    """``after`` with every object changed since ``before`` placed validly where possible."""
    todo = changed_ids(before, after)
    if not todo:
        return after
    proposed = {o.id: o for o in after.objects}
    placed: dict[str, Box] = {}
    scene = after.model_copy(
        update={"objects": [o for o in after.objects if o.id not in set(todo)]})
    for oid in todo:
        placed[oid] = _place(room, scene, proposed[oid])
        scene = scene.model_copy(update={"objects": [*scene.objects, placed[oid]]})
    return after.model_copy(
        update={"objects": [placed.get(o.id, o) for o in after.objects]})


def with_repair(apply_fn):
    """An executor (``run.ApplyFn``) that repairs what ``apply_fn`` produced."""
    def apply(room: Room, history: Sequence[Scene], output,
              catalogue: Mapping[str, CatalogueEntry]) -> Execution:
        ex = apply_fn(room, history, output, catalogue)
        return Execution(repair(room, history[-1], ex.scene), ex.notes)
    return apply
