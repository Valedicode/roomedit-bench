"""Condition prompts: the only place prompt wording lives.

WORDING IS PLACEHOLDER. The final text of every block below is Kevin's to write (CLAUDE.md,
individual-contribution boundary). ``DRAFT_BLOCKS`` lists the blocks still holding placeholder
text; remove a name once its block is final.

Parity (hard rule 1). A prompt is built from:

* ``PREAMBLE``: shared by all four conditions.
* ``FORMAT[arm]``: one block per format arm ("direct" for A and A+C, "typed" for B0 and B).
  Empty by default, so all four initial prompts are identical and the format reaches the model
  only through the strict JSON Schema. Filling it is the one allowed difference between arms.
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
ARM = {"A": "direct", "A+C": "direct", "B0": "typed", "B": "typed"}

# ------------------------------------------------------------------ wording (PLACEHOLDER, Kevin)

PREAMBLE = (
    "You edit a 3D room layout from the user's instructions. Metres, floor plane (x, z), "
    "yaw in degrees about +y, an object's front is its local +z. Reply with JSON only."
)

FORMAT = {
    "direct": "",
    "typed": "",
}

SCHEMA_REPAIR = "That reply did not match the schema: {error}\nReply again."

CHECKER_RETRY = "The checker found problems:\n{records}\nReply again with a corrected edit."

DRAFT_BLOCKS = frozenset({"PREAMBLE", "FORMAT", "SCHEMA_REPAIR", "CHECKER_RETRY", "context"})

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
            f"Room: {room.model_dump_json()}",
            f"Scene: {scenes[-1].model_dump_json()}",
            "Catalogue: " + json.dumps([e.model_dump(mode="json") for e in catalogue]),
            "History: " + json.dumps(edit_log(instructions, scenes)),
            f"Instruction: {text}",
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
    from c5.run import Task, schema_model_for  # here, to avoid a circular import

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
