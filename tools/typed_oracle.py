"""Find a typed reply for every turn of every dialogue.

    python tools/typed_oracle.py <tasks_dir> <out_dir> [--workers N] [--only ID ...]

Shows the typed arm can carry out each dialogue (docs/gold-format.md, section 7). It starts from
the typed replies ``c5.evaluate draft-oracle`` writes and, where a turn fails, tries replies a
model could also write:

* the other relation for the same request (left_of or right_of for beside, beside for near, ...);
* the same actions in another order (swap before delete, for "put X where Y was");
* earlier relations declared again first, so the solver keeps them while it moves the object;
* other nudge amounts.

Each candidate is replayed through the real executor and scored by ``c5.evaluate``; this script
only sees whether each turn passed (all goals, physically valid, standing constraints kept).
Writes ``<out_dir>/<dialogue_id>.oracle.json`` for every dialogue and prints the turns no candidate
solved.
"""

from __future__ import annotations

import argparse
import itertools
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from c5 import checker, executor, run
from c5 import evaluate as ev
from c5.scene import (
    MAX_TYPED_ACTIONS,
    OracleDialogue,
    OracleTurn,
    PosePatch,
    RelationClaim,
    Scene,
    Task,
    TypedAction,
    TypedReply,
)

OTHER_RELATION = {
    "beside": ["left_of", "right_of", "near"],
    "near": ["beside", "left_of", "right_of", "in_front_of", "behind"],
    "left_of": ["right_of", "beside"],
    "right_of": ["left_of", "beside"],
    "in_front_of": ["near"],
    "behind": ["near"],
    "not_near": ["not_beside"],
    "not_beside": ["not_near"],
}
NUDGE_EXTRA = (0.05, 0.1, 0.2, 0.3)
MAX_CANDIDATES = 400


def actions(reply) -> list[TypedAction]:
    return list(reply.actions) if isinstance(reply, TypedReply) else []


def reply_of(acts: list[TypedAction]) -> TypedReply | None:
    return TypedReply(actions=acts) if 1 <= len(acts) <= MAX_TYPED_ACTIONS else None


def redeclare(claim: RelationClaim) -> TypedAction:
    op = "rotate" if claim.relation == "facing" else "move"
    return TypedAction(op=op, obj=claim.subject, category=None, relation=claim.relation,
                       anchor=claim.anchor, amount=None)


def holding_claims(task: Task, scene: Scene, earlier: list, touched: set[str]) -> list:
    """Earlier relations about the touched objects that hold now (re-declaring them is a no-op)."""
    room = task.room
    pool: list[RelationClaim] = []
    for r in earlier:
        pool += checker.claims_of(r) if not isinstance(r, PosePatch) else []
    ids = {o.id for o in scene.objects}
    for oid in touched & ids:
        pool += [RelationClaim(subject=oid, relation="against_wall", anchor=w)
                 for w in checker.WALLS]
    out, seen = [], set()
    for c in pool:
        key = (c.subject, c.relation, c.anchor)
        if key in seen or c.relation in checker.RELATIVE:
            continue
        seen.add(key)
        if c.subject not in touched and c.anchor not in touched:
            continue
        if c.subject not in ids or (c.anchor not in checker.WALLS and c.anchor is not None
                                    and c.anchor not in ids):
            continue
        if checker.evaluate_claim(c, room, scene, scene).status == "satisfied":
            out.append(c)
    return out


def candidates(task: Task, scene: Scene, earlier: list, reply) -> list[TypedReply]:
    acts = actions(reply)
    if not acts or any(a.op == "undo" for a in acts):
        return []
    out: list[TypedReply] = []

    def push(new: list[TypedAction]) -> None:
        r = reply_of(new)
        if r is not None and r not in out and r != reply:
            out.append(r)

    # 1. another relation for one action
    swaps: list[list[TypedAction]] = []
    for i, a in enumerate(acts):
        for rel in OTHER_RELATION.get(a.relation or "", []):
            swaps.append([*acts[:i], a.model_copy(update={"relation": rel}), *acts[i + 1:]])
    for s in swaps:
        push(s)
    # 2. another order
    if len(acts) <= 4:
        for perm in itertools.permutations(acts):
            push(list(perm))
    # 3. earlier relations first, alone and together, also with the other relations
    touched = {x for a in acts for x in (a.obj, a.anchor if a.op == "swap" else None) if x}
    keep = [redeclare(c) for c in holding_claims(task, scene, earlier, touched)]
    room_left = MAX_TYPED_ACTIONS - len(acts)
    subsets = [list(c) for k in range(1, room_left + 1) for c in itertools.combinations(keep, k)]
    for base in [acts, *swaps]:
        for sub in subsets:
            push([*sub, *base])
            push([*base, *sub])  # a later move searches for both at once
    # 4. other nudge amounts, alone and with the earlier relations
    for i, a in enumerate(acts):
        if a.op == "nudge":
            for extra in NUDGE_EXTRA:
                new = [*acts[:i], a.model_copy(update={"amount": (a.amount or 0.1) + extra}),
                       *acts[i + 1:]]
                push(new)
                for sub in subsets:
                    push([*sub, *new])
                    push([*new, *sub])
    return out[:MAX_CANDIDATES]


class Scorer:
    """Replays a dialogue prefix through the executor and scores it with c5.evaluate."""

    def __init__(self, tasks_dir: Path, task: Task, work: Path):
        self.tasks_dir, self.task, self.work = tasks_dir, task, work
        (work / run.ORACLE_DIR).mkdir(parents=True, exist_ok=True)

    def passes(self, replies: list) -> list[bool]:
        return [s.all_goal and s.physical_ok and s.standing_kept == s.standing_total
                for s in self.score(replies)]

    def score(self, replies: list) -> list:
        n = len(replies)
        did = self.task.dialogue.id
        trunc = self.task.model_copy(deep=True)
        trunc.dialogue.turns = trunc.dialogue.turns[:n]
        oracle = OracleDialogue(dialogue_id=did, turns=[
            OracleTurn(turn_idx=i, reply=r) for i, r in enumerate(replies)])
        (self.work / run.ORACLE_DIR / f"{did}.oracle.json").write_text(
            oracle.model_dump_json(), "utf-8")
        run_dir, _ = run.run_oracle([trunc], self.work, self.work / "runs", run_id=did,
                                    check_fn=lambda *a: [])
        cells, problems = ev.score_run(run_dir, self.tasks_dir)
        if problems or len(cells) != 1:
            raise RuntimeError(f"{did}: {problems}")
        return cells[0].turns


def scenes_before(task: Task, replies: list) -> list[Scene]:
    catalogue = {e.category: e for e in task.catalogue}
    scenes = [task.scene]
    for r in replies:
        scenes.append(executor.execute(task.room, scenes, r, catalogue).scene)
    return scenes


def solve_dialogue(args: tuple[Path, Path, str]) -> tuple[str, list, list[int], int, list]:
    tasks_dir, drafts_dir, did = args
    task = next(t for t in ev.load_tasks(tasks_dir) if t.dialogue.id == did)
    draft = run.load_oracle(drafts_dir, task)
    replies = [t.reply for t in draft.turns]
    with tempfile.TemporaryDirectory() as tmp:
        scorer = Scorer(tasks_dir, task, Path(tmp))
        ok = scorer.passes(replies)
        unsolved: list[int] = []
        why: list[str] = []
        tried = 0
        for t in range(len(replies)):
            if ok[t]:
                continue
            prefix = replies[:t]
            scene = scenes_before(task, prefix)[-1]
            found = False
            for cand in candidates(task, scene, prefix, replies[t]):
                tried += 1
                p = scorer.passes([*prefix, cand])
                if p[t]:
                    replies[t] = cand
                    found = True
                    break
            if not found:
                unsolved.append(t)
                s = scorer.score([*prefix, replies[t]])[t]
                why.append(f"turn {t}: goals {s.goals_met}/{s.goals_total}, physical "
                           f"{'ok' if s.physical_ok else 'invalid'}, standing "
                           f"{s.standing_kept}/{s.standing_total}")
            ok = scorer.passes(replies)
    return did, replies, unsolved, tried, why


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("tasks_dir", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--only", nargs="*", default=None, help="dialogue ids (default: all)")
    args = p.parse_args(argv)
    with tempfile.TemporaryDirectory() as tmp:
        drafts = Path(tmp) / "drafts"
        drafts.mkdir()
        for f in args.tasks_dir.glob("*.task.json"):
            shutil.copy(f, drafts)
        shutil.copytree(args.tasks_dir / ev.GOLD_DIR, drafts / ev.GOLD_DIR)
        subprocess.run([sys.executable, "-m", "c5.evaluate", "draft-oracle", "--tasks-dir",
                        str(drafts)], check=True, capture_output=True)
        ids = args.only or sorted(t.dialogue.id for t in ev.load_tasks(args.tasks_dir))
        args.out_dir.mkdir(parents=True, exist_ok=True)
        jobs = [(args.tasks_dir, drafts, did) for did in ids]
        unsolved_total = 0
        with ProcessPoolExecutor(args.workers) as pool:
            for did, replies, unsolved, tried, why in pool.map(solve_dialogue, jobs):
                oracle = OracleDialogue(dialogue_id=did, turns=[
                    OracleTurn(turn_idx=i, reply=r) for i, r in enumerate(replies)])
                (args.out_dir / f"{did}.oracle.json").write_text(
                    oracle.model_dump_json(indent=2) + "\n", "utf-8")
                unsolved_total += len(unsolved)
                note = f"unsolved turns {unsolved}" if unsolved else "all turns solved"
                print(f"{did}: {note} ({tried} candidates tried)", flush=True)
                for line in why:
                    print(f"  {line}", flush=True)
    print(f"{len(ids)} dialogues, {unsolved_total} unsolved turns")
    return 1 if unsolved_total else 0


if __name__ == "__main__":
    raise SystemExit(main())
