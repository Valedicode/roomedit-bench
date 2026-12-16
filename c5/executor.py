"""Executor: apply one model output to the committed scene history.

* ``PosePatch`` (Direct): applied as written. Direct is not blocked from moving objects it did not
  name (docs/conventions.md); objects are only removed through ``deletes``. The patch is all or
  nothing: if any entry refers to an unknown id, has an empty id, reuses an id or adds a
  category that is not in the size catalogue, the scene is unchanged and every such entry is
  reported.
* ``TypedReply`` (typed): its actions are solved in order with ``solver.solve``, each on the
  scene the previous ones left, keeping the relations the earlier actions declared. The reply
  is all or nothing: if any action is infeasible the scene is unchanged and that action's
  reason is reported.
* ``undo`` (typed, and only as the sole action of a reply): restores the scene as it was before
  the last turn that changed it.

Reports are ``intent`` feedback records, logged in every condition; as with all feedback, only
A+C and B see them and retry. The resulting scene's version is always the current version + 1.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from c5 import checker as ck
from c5.scene import (
    CatalogueEntry,
    FeedbackRecord,
    PosePatch,
    RelationClaim,
    Room,
    Scene,
    TypedAction,
    TypedReply,
)
from c5.solver import solve


@dataclass(frozen=True)
class Execution:
    scene: Scene
    notes: list[FeedbackRecord] = field(default_factory=list)


def _note(ids: list[str | None], mode: str, hint: str) -> FeedbackRecord:
    return FeedbackRecord(
        status="unsatisfied", source="intent", matched_ids=[i for i in ids if i],
        failure_mode=mode, repair_hint=hint,
    )


def _bump(current: Scene, objects=None) -> Scene:
    update = {"version": current.version + 1}
    if objects is not None:
        update["objects"] = list(objects)
    return current.model_copy(update=update)


def _patch_problems(
    current: Scene, patch: PosePatch, catalogue: Mapping[str, CatalogueEntry]
) -> list[FeedbackRecord]:
    """Every entry that refers to an unknown object, has an empty id, reuses an id or adds a
    category that is not in the size catalogue (the typed add has the same limits)."""
    existing = {o.id for o in current.objects}
    added: set[str] = set()
    notes = []
    for u in patch.updates:
        if u.id not in existing:
            notes.append(_note([u.id], "unknown_id", f"update: no object with id {u.id!r}"))
    for b in patch.adds:
        if not b.id.strip():  # the typed add refuses this too
            notes.append(_note([], "invalid_id", "add: a new object needs a non-empty id"))
        elif b.id in existing or b.id in added:
            notes.append(_note([b.id], "duplicate_id",
                               f"add: an object with id {b.id!r} already exists"))
        elif b.category not in catalogue:
            notes.append(_note([b.id], "unknown_category",
                               f"add: category {b.category!r} is not in the size catalogue"))
        else:
            added.add(b.id)
    for d in patch.deletes:
        if d not in existing and d not in added:
            notes.append(_note([d], "unknown_id", f"delete: no object with id {d!r}"))
    return notes


def apply_patch(
    current: Scene, patch: PosePatch, catalogue: Mapping[str, CatalogueEntry]
) -> Execution:
    """Apply the whole patch, or nothing if any entry is faulty (like a typed reply)."""
    if notes := _patch_problems(current, patch, catalogue):
        return Execution(_bump(current), notes)
    objs = {o.id: o for o in current.objects}
    order = [o.id for o in current.objects]
    for u in patch.updates:
        changes = {k: v for k, v in (("x", u.x), ("z", u.z), ("yaw_deg", u.yaw_deg))
                   if v is not None}
        objs[u.id] = objs[u.id].model_copy(update=changes)
    for b in patch.adds:
        objs[b.id] = b
        order.append(b.id)
    for d in patch.deletes:
        del objs[d]
    return Execution(_bump(current, [objs[i] for i in order if i in objs]))


def undo(history: Sequence[Scene]) -> Execution:
    """Restore the scene before the last turn that changed the objects."""
    current = history[-1]
    for k in range(len(history) - 1, 0, -1):
        if history[k].objects != history[k - 1].objects:
            return Execution(_bump(current, history[k - 1].objects))
    return Execution(_bump(current), [_note([], "infeasible", "undo: nothing to undo")])


def execute(
    room: Room,
    history: Sequence[Scene],
    output: TypedReply | TypedAction | PosePatch,
    catalogue: Mapping[str, CatalogueEntry],
) -> Execution:
    """Next scene for ``output``, given the committed scenes ``history`` (s_0 .. s_t).

    A bare ``TypedAction`` is treated as a one-action reply.
    """
    current = history[-1]
    if isinstance(output, PosePatch):
        return apply_patch(current, output, catalogue)
    actions = ck.actions_of(output)
    if any(a.op == "undo" for a in actions):
        if len(actions) == 1:
            return undo(history)
        return Execution(_bump(current), [_note([], "infeasible",
                                                "undo must be the only action in a reply")])
    scene = current
    kept: list[RelationClaim] = []  # relations the earlier actions declared
    for i, a in enumerate(actions, 1):
        sol = solve(room, scene, a, catalogue, keep=kept, turn_before=current)
        if sol.scene is None:
            where = a.op if len(actions) == 1 else f"action {i} ({a.op})"
            return Execution(_bump(current), [_note([a.obj, a.anchor], "infeasible",
                                                    f"{where}: {sol.reason}")])
        scene = sol.scene
        kept += ck.claims_of(a)
    return Execution(_bump(current, scene.objects))
