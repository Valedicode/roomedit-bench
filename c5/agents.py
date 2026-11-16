"""Condition prompts: the only place prompt wording lives.

WORDING IS PLACEHOLDER. The final text of every block below is Kevin's to write (CLAUDE.md,
individual-contribution boundary). ``DRAFT_BLOCKS`` lists the blocks still holding placeholder
text; remove a name once its block is final.

Parity (hard rule 1). A prompt is built from:

* ``PREAMBLE``: shared by all four conditions.
* ``FORMAT[arm]``: one block per format arm ("direct" for A and A+C, "typed" for B0 and B).
  Empty by default, so all four initial prompts are identical and the format reaches the model
  only through the strict JSON Schema. Filling it is the one allowed difference between arms.
* ``context(...)``: room, scene, catalogue, earlier instructions and the current instruction,
  serialised identically for every condition.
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

from c5.llm import Messages
from c5.scene import CatalogueEntry, FeedbackRecord, Room, Scene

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


def context(
    room: Room,
    scene: Scene,
    catalogue: Sequence[CatalogueEntry],
    history: Sequence[str],
    text: str,
) -> str:
    """The user message: identical for all four conditions."""
    return "\n".join(
        [
            f"Room: {room.model_dump_json()}",
            f"Scene: {scene.model_dump_json()}",
            "Catalogue: " + json.dumps([e.model_dump(mode="json") for e in catalogue]),
            "Earlier instructions: " + json.dumps(list(history)),
            f"Instruction: {text}",
        ]
    )


def build_messages(
    condition: str,
    room: Room,
    scene: Scene,
    catalogue: Sequence[CatalogueEntry],
    history: Sequence[str],
    text: str,
) -> Messages:
    return [
        {"role": "system", "content": system_prompt(condition)},
        {"role": "user", "content": context(room, scene, catalogue, history, text)},
    ]


def schema_repair_message(error: str) -> dict[str, str]:
    return {"role": "user", "content": SCHEMA_REPAIR.format(error=error)}


def checker_retry_message(failed: Sequence[FeedbackRecord]) -> dict[str, str]:
    records = json.dumps([f.model_dump(mode="json") for f in failed])
    return {"role": "user", "content": CHECKER_RETRY.format(records=records)}


# ------------------------------------------------------------------ parity report


def render_turn(
    room: Room,
    scene: Scene,
    catalogue: Sequence[CatalogueEntry],
    history: Sequence[str],
    text: str,
) -> dict[str, Messages]:
    return {c: build_messages(c, room, scene, catalogue, history, text) for c in CONDITIONS}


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
                     help="turn index; earlier turns' instructions become the history and the "
                          "task's starting scene is used")
    par.add_argument("--show", action="store_true", help="also print condition A's prompt")
    args = p.parse_args(argv)

    task = Task.model_validate_json(args.task.read_text("utf-8"))
    turns = task.dialogue.turns
    history = [t.text for t in turns[: args.turn]]
    rendered = render_turn(task.room, task.scene, task.catalogue, history,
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
