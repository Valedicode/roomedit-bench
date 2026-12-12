"""Condition prompts: the only place prompt wording lives.

The wording below is final (2026-11-17). ``DRAFT_BLOCKS`` lists any block that holds
placeholder text again; it is empty now.

Parity (hard rule 1). A prompt is built from:

* ``PREAMBLE``: shared by all four conditions.
* ``FORMAT[arm]``: one block per format arm ("direct" for A and A+C, "typed" for B0 and B),
  describing that arm's reply. It is the only difference between the arms' prompts; A and A+C
  (and B0 and B) get identical prompts, and the checker is mentioned only in retry messages.
* ``context(...)``: room, scene, catalogue, the history and the current instruction, serialised
  identically for every condition.
* History (``edit_log``): one entry per earlier turn with its instruction and the changes it
  made, derived from consecutive committed scenes. It never contains the model's own replies (whose
  format differs by arm) or checker feedback (which A and B0 must not see), so it is identical
  whichever arm produced the edits. Poses are copied unrounded, and added and deleted objects
  carry their full box, so a Direct model can restore any earlier state exactly (the
  counterpart of the typed ``undo``).
* Retry messages (``schema_repair_message``, ``checker_retry_message``): identical wording in
  every condition; which conditions get checker retries is decided by the runner.

``python -m c5.agents parity [task.json] [--turn N]`` renders one turn in all four conditions and
lists every difference against condition A.
"""

from __future__ import annotations

import argparse
import difflib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from c5.llm import Messages
from c5.scene import Box, CatalogueEntry, FeedbackRecord, Room, Scene

CONDITIONS = ("A", "A+C", "B0", "B")
# A+S (exploratory, c5/repair.py) is asked exactly as A; only the executor differs.
ARM = {"A": "direct", "A+C": "direct", "B0": "typed", "B": "typed", "A+S": "direct"}

# ------------------------------------------------------------------ wording

PREAMBLE = """\
You edit the furniture layout of a single room, one instruction at a time. Each reply is one edit \
to the current scene.

Coordinates
- All lengths are in metres. The floor is the (x, z) plane, seen from above.
- The origin (0, 0) is the north-west corner. x grows towards the east, z grows towards the south.
- North wall: z = 0. South wall: z = depth. West wall: x = 0. East wall: x = width.
- A door sits on one wall. Its offset is the position of its centre along that wall; its width \
is the opening.

Objects
- Every object is a rectangle with an id, a category, a centre (x, z), a yaw in degrees, a width \
(side to side) and a depth (front to back).
- Yaw is the direction the object's front faces: 0 = south, 90 = east, 180 = north, 270 = west. \
A larger yaw turns the object from south towards east, which is counter-clockwise seen from above.
- Left and right are the object's own: a chair facing south has its left side towards the east.

Relations (closed set; a is the object being placed, b is the anchor)
- Directions are always taken in b's own frame: b's front, back, left and right, never the \
viewer's.
- near: the gap between the edges of a and b is less than 0.50 m.
- left_of, right_of, in_front_of, behind: a's centre lies within 45° of b's left, right, front \
or back direction. Exactly 45° counts as left_of or right_of.
- beside: left_of or right_of, and near. "Next to" in an instruction means beside.
- facing: a's front points within 15° of b's centre. For a wall, aim at the middle of that wall.
- against_wall: a's back edge is within 0.05 m of a wall and a faces straight into the room \
(within 5°). The anchor is a wall name, or null for whichever wall is closest.
- away_from, toward: the gap between a and b (an object or a wall) grows, or shrinks, by at \
least 0.10 m compared with the scene before this turn.
- Lamps and round tables have no front. Do not use left_of, right_of, in_front_of or behind with \
them as the anchor; beside them means near them. The same holds for not_in_front_of and not_behind.
- not_near, not_beside, not_in_front_of, not_behind: the relation without "not_" does not hold. \
Use them for what an instruction rules out.
- in_place_of: a's centre is within 0.05 m of where b's centre was before this turn. b is an \
object, and the same edit may remove or move it.
- The anchor b is an object id or one of the wall names north, south, east, west.

Rules for every edit
- No two objects may overlap by more than 0.02 m.
- Every object stays inside the room, with at most 0.01 m outside.
- Every door keeps a walking path at least 0.80 m wide into the main floor area. \
In a room with several doors, an area at least half as large as the largest one also \
counts.
- Change only what the instruction asks for and leave every other object where it is. Never \
remove an object unless the instruction asks for it.
- Words like "it", "that one" or "the chair you just moved" refer to earlier turns; use the \
earlier turns listed below to resolve them.

Reply with JSON only, in the required format."""

FORMAT = {
    "direct": """\
Your reply is a pose patch. You compute the exact coordinates yourself.
- updates: one entry per existing object you change, with its id and the new x, z and yaw_deg. \
Use null for a field that stays the same. List only objects you change.
- adds: one full object per new object: id, category, x, z, yaw_deg, width, depth. Give a new \
object an id of the form <category>_<number> that is not used yet, for example lamp_2. Use a \
category from the size catalogue, with its width and depth.
- deletes: the ids of objects to remove.
- intent: every relation your edit is meant to make true, as {subject, relation, anchor}, using \
the relation names above. The subject is the object you moved or added. Intent is not executed; \
it is checked against your coordinates. Leave intent empty only when the instruction asks for no \
spatial relation, for example a pure delete.
- To undo the previous change, use the earlier turns below: set the objects it moved back to \
their "before" poses, delete the objects it added, and add back the objects it deleted.
If any entry refers to an object that does not exist, has an empty id, reuses an existing id or \
uses a category that is not in the size catalogue, nothing is changed.""",
    "typed": """\
Your reply is a list of 1 to 4 typed actions, applied in order. The system computes the exact \
coordinates: for each action it moves the object as little as possible to a position where the \
relation holds, no rule is broken, and the relations from your earlier actions in this reply \
still hold. If any action cannot be carried out, nothing is changed.
- op: one of move, rotate, nudge, add, delete, swap, undo.
- obj: the id of the object the action is about. For add, a new id of the form \
<category>_<number> that is not used yet, for example lamp_2.
- category: for add only, a category from the size catalogue. Otherwise null.
- relation and anchor: the relation the action should make true, and its anchor (an object id \
or a wall name).
- amount: metres for nudge, degrees for rotate without a relation. Otherwise null.
Fields an action does not use must be null. undo must be the only action in its reply.

How each operation is used
- move: place obj so that the relation to anchor holds. For against_wall, the anchor may be a \
wall name or null. For in_place_of, remove or move the anchor in an earlier action.
- rotate: turn obj, either to face anchor (relation facing) or by amount degrees (relation \
null; positive turns from south towards east). It turns in place when it fits there; otherwise \
it moves as little as possible to where it can turn.
- nudge: move obj a short way away_from or toward anchor; amount is the distance in metres (at \
least 0.10 is applied).
- add: place a new object of the given category; give a relation and anchor to say where, or \
null to place it near the middle of the room.
- delete: remove obj.
- swap: exchange the positions of obj and anchor (two objects); each keeps its own yaw.
- undo: revert the last turn that changed the scene. All other fields are null.""",
}

SCHEMA_REPAIR = """\
Your previous reply did not match the required JSON format:
{error}
Reply again with only JSON that matches the format exactly."""

CHECKER_RETRY = """\
Your edit was applied and checked, and these checks failed:
{records}
Each record names the objects involved and gives a repair hint with the measured value and the \
limit. Records with source "monotonicity" mean a relation from an earlier turn no longer holds; \
fix it if the current instruction allows.
Reply again with a corrected edit for the same instruction. Your new reply replaces the previous \
one and is applied to the scene as it was before it, so give the complete edit, not only the fix."""

# Labels of the user message (``context``).
LABELS = {
    "room": "Room",
    "scene": "Current scene (after all earlier turns)",
    "catalogue": "Size catalogue (width and depth for new objects, by category)",
    "history": "Earlier turns (each instruction and what it changed)",
    "instruction": "Instruction",
}

DRAFT_BLOCKS: frozenset[str] = frozenset()

# ------------------------------------------------------------------ builders


def arm(condition: str) -> str:
    return ARM[condition]


def system_prompt(condition: str) -> str:
    return "\n\n".join(b for b in (PREAMBLE, FORMAT[arm(condition)]) if b)


def _pose(b: Box) -> dict[str, float]:
    return {"x": b.x, "z": b.z, "yaw_deg": b.yaw_deg}


def scene_changes(before: Scene, after: Scene) -> list[dict[str, Any]]:
    """Objects moved, added or deleted between two scenes, in a fixed order."""
    old = {o.id: o for o in before.objects}
    new = {o.id: o for o in after.objects}
    out: list[dict[str, Any]] = []
    for o in before.objects:
        if o.id not in new:
            # the full box, so a Direct model can add it back exactly (typed undo can too)
            out.append({"id": o.id, "change": "deleted", **o.model_dump(exclude={"id"})})
        elif _pose(new[o.id]) != _pose(o):
            out.append({"id": o.id, "change": "moved", "before": _pose(o),
                        "after": _pose(new[o.id])})
    for o in after.objects:
        if o.id not in old:
            out.append({"id": o.id, "change": "added", **o.model_dump(exclude={"id"})})
    return out


def edit_log(instructions: Sequence[str], scenes: Sequence[Scene]) -> list[dict[str, Any]]:
    """One entry per earlier turn. ``scenes`` are the committed s_0..s_t (one more than turns)."""
    if len(scenes) != len(instructions) + 1:
        raise ValueError(f"{len(instructions)} earlier turns need {len(instructions) + 1} "
                         f"scenes, got {len(scenes)}")
    return [
        {"turn": i + 1, "instruction": text, "changes": scene_changes(scenes[i], scenes[i + 1])}
        for i, text in enumerate(instructions)
    ]


def context(
    room: Room,
    scenes: Sequence[Scene],
    catalogue: Sequence[CatalogueEntry],
    instructions: Sequence[str],
    text: str,
) -> str:
    """The user message: identical for all four conditions. ``scenes[-1]`` is the current one."""
    return "\n".join(
        [
            f"{LABELS['room']}: {room.model_dump_json()}",
            f"{LABELS['scene']}: {scenes[-1].model_dump_json()}",
            f"{LABELS['catalogue']}: "
            + json.dumps([e.model_dump(mode="json") for e in catalogue]),
            f"{LABELS['history']}: " + json.dumps(edit_log(instructions, scenes)),
            f"{LABELS['instruction']}: {text}",
        ]
    )


def build_messages(
    condition: str,
    room: Room,
    scenes: Sequence[Scene],
    catalogue: Sequence[CatalogueEntry],
    instructions: Sequence[str],
    text: str,
) -> Messages:
    """Prompt for one turn. ``scenes``: committed s_0..s_t; ``instructions``: turns 1..t."""
    return [
        {"role": "system", "content": system_prompt(condition)},
        {"role": "user", "content": context(room, scenes, catalogue, instructions, text)},
    ]


def schema_repair_message(error: str) -> dict[str, str]:
    return {"role": "user", "content": SCHEMA_REPAIR.format(error=error)}


def checker_retry_message(failed: Sequence[FeedbackRecord]) -> dict[str, str]:
    records = json.dumps([f.model_dump(mode="json") for f in failed])
    return {"role": "user", "content": CHECKER_RETRY.format(records=records)}


# ------------------------------------------------------------------ parity report


def render_turn(
    room: Room,
    scenes: Sequence[Scene],
    catalogue: Sequence[CatalogueEntry],
    instructions: Sequence[str],
    text: str,
) -> dict[str, Messages]:
    return {c: build_messages(c, room, scenes, catalogue, instructions, text) for c in CONDITIONS}


def parity_report(rendered: dict[str, Messages], schemas: dict[str, str]) -> str:
    """Every difference between condition A and each other condition, message by message."""
    base = rendered["A"]
    out = []
    for c in CONDITIONS[1:]:
        diffs = []
        msgs = rendered[c]
        if len(msgs) != len(base):
            diffs.append(f"  message count: {len(base)} -> {len(msgs)}")
        for i, (a, b) in enumerate(zip(base, msgs, strict=False)):
            if a == b:
                continue
            lines = difflib.unified_diff(
                a["content"].splitlines(), b["content"].splitlines(),
                fromfile=f"A[{i}].{a['role']}", tofile=f"{c}[{i}].{b['role']}", lineterm="",
            )
            diffs.append("\n".join("  " + ln for ln in lines))
        out.append(f"{c} vs A: " + ("identical prompt" if not diffs else "prompt differs"))
        if schemas[c] != schemas["A"]:
            out.append(f"  output schema: {schemas['A']} -> {schemas[c]}")
        out += diffs
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    from c5.run import schema_model_for  # here, to avoid a circular import
    from c5.scene import Task

    p = argparse.ArgumentParser(prog="c5.agents", description="Render and compare prompts.")
    sub = p.add_subparsers(dest="cmd", required=True)
    par = sub.add_parser("parity", help="diff one turn's prompts across the four conditions")
    par.add_argument("task", type=Path, nargs="?",
                     default=Path("tests/fixtures/sample.task.json"))
    par.add_argument("--turn", type=int, default=0,
                     help="turn index; earlier turns' instructions become the history, with the "
                          "task's starting scene unchanged (so the history lists no changes)")
    par.add_argument("--show", action="store_true", help="also print condition A's prompt")
    args = p.parse_args(argv)

    task = Task.model_validate_json(args.task.read_text("utf-8"))
    turns = task.dialogue.turns
    history = [t.text for t in turns[: args.turn]]
    rendered = render_turn(task.room, [task.scene] * (args.turn + 1), task.catalogue, history,
                           turns[args.turn].text)
    schemas = {c: schema_model_for(c).__name__ for c in CONDITIONS}
    if args.show:
        for m in rendered["A"]:
            print(f"--- A {m['role']} ---\n{m['content']}\n")
    print(parity_report(rendered, schemas))
    if DRAFT_BLOCKS:
        print(f"\nnote: placeholder wording still in {', '.join(sorted(DRAFT_BLOCKS))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
