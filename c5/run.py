"""Resumable experiment runner: model x condition x seed x dialogue.

    uv run python -m c5.run --split dev --models flash --seeds 1

Layout of a run (``runs/<run_id>/``): ``manifest.json`` plus one JSONL file per cell holding one
``TurnLog`` per line. Re-running the same command resumes: finished turns are read back from the
JSONL and skipped, a half-written last line is discarded.

Prompts and retry messages come from ``c5.agents`` (wording still placeholder there).

Each valid attempt is applied by ``c5.executor.execute`` (patches as written; typed actions via
the solver; undo from the committed scene history).

The executor's reports and the checker's records (``c5.checker.check``) are logged for every
valid attempt in all four conditions; only A+C and B see them and retry. Monotonicity
warnings never cause a retry.

Retry policy (hard rule 5): one schema-repair retry in all four conditions; up to two checker
retries only in A+C and B.

A+S (``--conditions A+S``, exploratory, outside the default set) is A with ``c5.repair``
applied after the executor: the same prompt, schema and retry budget, so its requests share
A's cache entries for as long as the committed scenes agree.

Oracle replays (``--backend oracle``): each dialogue's reference replies from
``<tasks-dir>/oracle/`` go through the same executor and checker, without a model, so the
evaluator can confirm the gold is satisfiable (docs/gold-format.md, section 7).

Commit rule: the turn's scene is the edit of the last schema-valid attempt, even if the checker
still reports problems once the retries are used up. A later attempt with invalid JSON does not
discard it, since that case only arises after a checker retry and would otherwise leave A+C and
B worse off than A and B0 for the same first reply. With no valid attempt the turn is a no-op.
``TurnLog.committed`` records which attempt was committed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from itertools import product
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from c5 import agents, checker, executor, repair
from c5.llm import FakeModel, LLMClient, OpenRouterBackend, strict_schema
from c5.models import resolve as resolve_model
from c5.scene import (
    Attempt,
    AttemptKind,
    CatalogueEntry,
    FeedbackRecord,
    OracleDialogue,
    PosePatch,
    RelationClaim,
    Room,
    Scene,
    Task,
    TokenUsage,
    TurnLog,
    TypedReply,
)

CONDITIONS = ("A", "A+C", "B0", "B")
# Exploratory, never in the default set: A's prompt and retry budget, with every changed object
# moved to the nearest physically valid pose after the patch is applied (c5/repair.py).
REPAIR_CONDITIONS = ("A+S",)
FEEDBACK_CONDITIONS = frozenset({"A+C", "B"})
MAX_CHECKER_RETRIES = 2

# (room, committed scenes s_0..s_t, model output, catalogue) -> next scene + reports
ApplyFn = Callable[
    [Room, Sequence[Scene], Any, Mapping[str, CatalogueEntry]], executor.Execution
]
# (room, before, after, model output, earlier committed claims) -> feedback
CheckFn = Callable[[Room, Scene, Scene, Any, Sequence[RelationClaim]], list[FeedbackRecord]]


def load_tasks(tasks_dir: Path, split: str | None = None) -> list[Task]:
    paths = sorted(tasks_dir.glob("*.task.json"))
    tasks = [Task.model_validate_json(p.read_text("utf-8")) for p in paths]
    return [t for t in tasks if split is None or t.dialogue.split == split]


# ------------------------------------------------------------------------- one turn


def schema_model_for(condition: str) -> type[BaseModel]:
    return PosePatch if agents.arm(condition) == "direct" else TypedReply


def run_turn(
    client: LLMClient,
    *,
    model: str,
    condition: str,
    seed: int,
    temperature: float | None,
    task: Task,
    turn_idx: int,
    scene: Scene,
    history: list[str],
    past_scenes: Sequence[Scene] = (),
    earlier_claims: Sequence[RelationClaim] = (),
    apply_fn: ApplyFn = executor.execute,
    check_fn: CheckFn = checker.check,
) -> TurnLog:
    schema_model = schema_model_for(condition)
    schema = strict_schema(schema_model)
    messages = agents.build_messages(
        condition, task.room, [*past_scenes, scene], task.catalogue, history,
        task.dialogue.turns[turn_idx].text,
    )
    attempts: list[Attempt] = []
    schema_repairs = checker_retries = 0
    catalogue = {e.category: e for e in task.catalogue}
    kind: AttemptKind = "initial"
    scene_after, parsed = scene, None
    committed: int | None = None  # index of the last schema-valid attempt

    while True:
        res = client.call(model, messages, schema, temperature, seed)
        error: str | None = None
        parsed = None
        try:
            parsed = schema_model.model_validate_json(res.text)
        except ValidationError as e:
            error = str(e)
        feedback: list[FeedbackRecord] = []
        if parsed is not None:
            ex = apply_fn(task.room, [*past_scenes, scene], parsed, catalogue)
            scene_after = ex.scene
            feedback = ex.notes + check_fn(task.room, scene, scene_after, parsed, earlier_claims)
        attempts.append(
            Attempt(
                kind=kind, raw=res.text, parsed=parsed, schema_valid=parsed is not None,
                feedback=feedback,
                tokens=TokenUsage(prompt=res.prompt_tokens, completion=res.completion_tokens),
                cost=res.cost, latency=res.latency,
            )
        )
        if parsed is not None:
            committed = len(attempts) - 1  # scene_after already holds its edit
        if parsed is None:
            if schema_repairs >= 1:
                if committed is None:  # no valid attempt at all: the turn is a no-op
                    scene_after = scene.model_copy(update={"version": scene.version + 1})
                break
            schema_repairs += 1
            kind = "schema_repair"
            messages = messages + [
                {"role": "assistant", "content": res.text},
                agents.schema_repair_message(error or ""),
            ]
            continue
        retry = checker.needs_retry(feedback)
        if condition in FEEDBACK_CONDITIONS and retry and checker_retries < MAX_CHECKER_RETRIES:
            failed = [f for f in feedback if f.status == "unsatisfied"]
            checker_retries += 1
            kind = "checker_retry"
            messages = messages + [
                {"role": "assistant", "content": res.text},
                agents.checker_retry_message(failed),
            ]
            continue
        break

    return TurnLog(
        dialogue_id=task.dialogue.id, turn_idx=turn_idx, condition=condition, model=model,
        seed=seed, attempts=attempts, committed=committed, scene_after=scene_after,
        tokens=TokenUsage(
            prompt=sum(a.tokens.prompt for a in attempts),
            completion=sum(a.tokens.completion for a in attempts),
        ),
        cost=sum(a.cost for a in attempts), latency=sum(a.latency for a in attempts),
    )


# ------------------------------------------------------------------------- cells + resume


def cell_id(model: str, condition: str, seed: int, dialogue_id: str) -> str:
    raw = f"{model}__{condition}__s{seed}__{dialogue_id}"
    return re.sub(r"[^A-Za-z0-9_.+-]", "-", raw)


def read_completed(path: Path) -> list[TurnLog]:
    """Valid TurnLog lines from the start of ``path``; a torn tail is dropped from the file."""
    if not path.exists():
        return []
    good: list[TurnLog] = []
    lines = path.read_text("utf-8").split("\n")
    for line in lines:
        if not line.strip():
            continue
        try:
            good.append(TurnLog.model_validate_json(line))
        except ValidationError:
            break
    if len(good) != len([ln for ln in lines if ln.strip()]):
        path.write_text("".join(t.model_dump_json() + "\n" for t in good), "utf-8", newline="\n")
    return good


def append_log(path: Path, log: TurnLog) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(log.model_dump_json() + "\n")
        f.flush()
        os.fsync(f.fileno())


def committed_claims(log: TurnLog) -> list[RelationClaim]:
    """Claims declared by the attempt that was committed for a turn (none for a no-op)."""
    if log.committed is None:
        return []
    parsed = log.attempts[log.committed].parsed
    return checker.claims_of(parsed) if parsed is not None else []


def run_cell(
    client: LLMClient, run_dir: Path, *, model: str, condition: str, seed: int, task: Task,
    temperature: float | None = 0.0, apply_fn: ApplyFn = executor.execute,
    check_fn: CheckFn = checker.check,
) -> int:
    """Run (or resume) one cell. Returns the number of turns executed in this call."""
    if condition in REPAIR_CONDITIONS:
        apply_fn = repair.with_repair(apply_fn)
    path = run_dir / f"{cell_id(model, condition, seed, task.dialogue.id)}.jsonl"
    done = read_completed(path)
    scenes = [task.scene] + [log.scene_after for log in done]
    history = [t.text for t in task.dialogue.turns[: len(done)]]
    claims = [c for log in done for c in committed_claims(log)]
    executed = 0
    for idx in range(len(done), len(task.dialogue.turns)):
        log = run_turn(
            client, model=model, condition=condition, seed=seed, temperature=temperature,
            task=task, turn_idx=idx, scene=scenes[-1], history=history, past_scenes=scenes[:-1],
            earlier_claims=claims, apply_fn=apply_fn, check_fn=check_fn,
        )
        append_log(path, log)
        scenes.append(log.scene_after)
        claims += committed_claims(log)
        history.append(task.dialogue.turns[idx].text)
        executed += 1
    return executed


# ------------------------------------------------------------------------- manifest + run


def git_info() -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        return {"sha": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"sha": "unknown", "dirty": None}


def default_run_id(config: dict[str, Any]) -> str:
    blob = json.dumps(config, sort_keys=True).encode()
    return f"{config['split'] or 'all'}-{hashlib.sha256(blob).hexdigest()[:8]}"


def write_manifest(run_dir: Path, config: dict[str, Any], run_id: str) -> None:
    path = run_dir / "manifest.json"
    if path.exists():
        old = json.loads(path.read_text("utf-8"))
        if old["config"] != config:
            raise ValueError(f"{path} was created with a different config; use another --run-id")
        old["resumed"].append(datetime.now(UTC).isoformat())
        manifest = old
    else:
        manifest = {
            "run_id": run_id,
            "config": config,
            "git": git_info(),
            "python": platform.python_version(),
            "created": datetime.now(UTC).isoformat(),
            "resumed": [],
        }
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", "utf-8", newline="\n")


def run_experiment(
    client: LLMClient, tasks: list[Task], *, models: list[str], conditions: list[str],
    seeds: list[int], runs_dir: Path, run_id: str | None = None, split: str | None = None,
    temperature: float | None = None, apply_fn: ApplyFn = executor.execute,
    check_fn: CheckFn = checker.check, workers: int = 1,
) -> tuple[Path, int]:
    """Run every cell. ``workers`` > 1 runs that many cells at once (threads).

    A cell's turns always run in order, and each cell writes only its own JSONL file, so the
    logs do not depend on ``workers``; it is deliberately not part of the manifest config.
    """
    pin_for = getattr(client.backend, "pin_for", None)
    config = {
        "split": split, "models": models, "conditions": conditions, "seeds": seeds,
        "dialogues": [t.dialogue.id for t in tasks], "temperature": temperature,
        "backend": type(client.backend).__name__,
        "provider": {m: pin_for(m) for m in models} if pin_for else None,
    }
    run_id = run_id or default_run_id(config)
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    write_manifest(run_dir, config, run_id)

    def cell(model: str, condition: str, seed: int, task: Task) -> int:
        return run_cell(
            client, run_dir, model=model, condition=condition, seed=seed, task=task,
            temperature=temperature, apply_fn=apply_fn, check_fn=check_fn,
        )

    cells = list(product(models, conditions, seeds, tasks))
    if workers <= 1:
        return run_dir, sum(cell(*c) for c in cells)
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        futures = [pool.submit(cell, *c) for c in cells]
        executed = sum(f.result() for f in futures)  # re-raises the first failure
    except BaseException:
        pool.shutdown(wait=True, cancel_futures=True)  # cells in flight finish their turn
        raise
    pool.shutdown()
    return run_dir, executed


# ------------------------------------------------------------------------- oracle replays

ORACLE_DIR = "oracle"  # under the tasks directory: <tasks>/oracle/<dialogue_id>.oracle.json


def load_oracle(tasks_dir: Path, task: Task) -> OracleDialogue:
    path = tasks_dir / ORACLE_DIR / f"{task.dialogue.id}.oracle.json"
    if not path.exists():
        raise FileNotFoundError(f"no oracle for {task.dialogue.id}: expected {path}")
    oracle = OracleDialogue.model_validate_json(path.read_text("utf-8"))
    turns = [t.idx for t in task.dialogue.turns]
    if oracle.dialogue_id != task.dialogue.id or [t.turn_idx for t in oracle.turns] != turns:
        raise ValueError(f"{path}: needs one reply for each turn of {task.dialogue.id}, "
                         f"turn_idx {turns} in order")
    return oracle


def run_oracle(
    tasks: list[Task], tasks_dir: Path, runs_dir: Path, run_id: str | None = None,
    apply_fn: ApplyFn = executor.execute, check_fn: CheckFn = checker.check,
) -> tuple[Path, list[str]]:
    """Replay every dialogue's oracle replies through the real executor; no model is called.

    Writes ordinary turn logs (condition "oracle") for evaluate.py, which must find every goal
    met (docs/gold-format.md, section 7). Returns the run directory and the problems the
    executor and checker already report, as an early hint; the verdict is the evaluator's.
    Replays are deterministic and cheap, so each one rewrites its log from scratch.
    """
    config = {"oracle": True, "dialogues": [t.dialogue.id for t in tasks]}
    run_id = run_id or "oracle-" + hashlib.sha256(
        json.dumps(config, sort_keys=True).encode()).hexdigest()[:8]
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    write_manifest(run_dir, config, run_id)
    problems: list[str] = []
    for task in tasks:
        oracle = load_oracle(tasks_dir, task)
        path = run_dir / f"{cell_id('oracle', 'oracle', 0, task.dialogue.id)}.jsonl"
        path.unlink(missing_ok=True)
        scenes = [task.scene]
        claims: list[RelationClaim] = []
        catalogue = {e.category: e for e in task.catalogue}
        for ot in oracle.turns:
            ex = apply_fn(task.room, scenes, ot.reply, catalogue)
            feedback = ex.notes + check_fn(task.room, scenes[-1], ex.scene, ot.reply, claims)
            append_log(path, TurnLog(
                dialogue_id=task.dialogue.id, turn_idx=ot.turn_idx, condition="oracle",
                model="oracle", seed=0, committed=0, scene_after=ex.scene,
                attempts=[Attempt(
                    kind="initial", raw=ot.reply.model_dump_json(), parsed=ot.reply,
                    schema_valid=True, feedback=feedback, tokens=TokenUsage(), cost=0.0,
                    latency=0.0,
                )],
                tokens=TokenUsage(), cost=0.0, latency=0.0,
            ))
            scenes.append(ex.scene)
            claims += checker.claims_of(ot.reply)
            failed = [f for f in feedback if f.status == "unsatisfied"]
            if failed:
                problems.append(f"{task.dialogue.id} turn {ot.turn_idx}: " + "; ".join(
                    f"[{f.source}] {f.repair_hint or f.failure_mode}" for f in failed))
    return run_dir, problems


# ------------------------------------------------------------------------- CLI


FREEZE_TAG = "v-freeze"


def is_frozen() -> bool:
    """Whether the freeze tag exists in the repository the code runs from."""
    try:
        out = subprocess.run(["git", "tag", "--list", FREEZE_TAG], capture_output=True, text=True,
                             check=True, cwd=Path(__file__).parent)
    except (OSError, subprocess.CalledProcessError):
        return False
    return out.stdout.strip() == FREEZE_TAG


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="c5.run", description=__doc__.split("\n")[0])
    p.add_argument("--split", default="dev")
    p.add_argument("--models", nargs="+", default=["flash"])
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS),
                   choices=CONDITIONS + REPAIR_CONDITIONS,
                   help="default: the four of the design; A+S is the exploratory repair control")
    p.add_argument("--seeds", type=int, default=1, help="number of seeds (1..N)")
    p.add_argument("--tasks-dir", type=Path, default=Path("tests/fixtures"))
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--run-id", default=None)
    p.add_argument("--backend", choices=["fake", "openrouter", "oracle"], default="fake",
                   help="oracle: replay <tasks-dir>/oracle/*.oracle.json, no model is called")
    p.add_argument("--cache", type=Path, default=None)
    p.add_argument("--temperature", type=float, default=None,
                   help="default: not sent, each model uses its own default")
    p.add_argument("--provider", default=None,
                   help="override every model's provider pin (openrouter backend only); "
                        "'any' leaves routing to OpenRouter (default: c5/models.py)")
    p.add_argument("--workers", type=int, default=1,
                   help="cells to run at once; does not change the logs")
    p.add_argument("--cache-only", action="store_true",
                   help="serve every call from the cache and stop at the first one that is not "
                        "cached; never calls a model, needs no key, leaves the cache unchanged")
    args = p.parse_args(argv)

    # No model may see the test split before the pre-registration is frozen.
    if args.backend == "openrouter" and args.split != "dev" and not is_frozen():
        print(f"refusing to call a model on split {args.split!r}: tag {FREEZE_TAG} does not "
              "exist yet (only --split dev may run before the freeze)", file=sys.stderr)
        return 1

    if args.backend == "oracle":
        tasks = load_tasks(args.tasks_dir, args.split)
        if not tasks:
            print(f"no tasks for split {args.split!r} in {args.tasks_dir}", file=sys.stderr)
            return 1
        run_dir, problems = run_oracle(tasks, args.tasks_dir, args.runs_dir, args.run_id)
        turns = sum(len(t.dialogue.turns) for t in tasks)
        print(f"{run_dir}: {turns} oracle turns replayed, {len(problems)} with problems")
        for line in problems:
            print("  " + line)
        return 1 if problems else 0

    if args.backend == "openrouter":
        if not args.cache_only:
            from dotenv import load_dotenv

            load_dotenv()
        pin = args.provider
        if pin is not None and pin.lower() in ("", "any", "none"):
            pin = "any"
        backend: Any = OpenRouterBackend(provider_pin=pin)
    else:
        backend = FakeModel()
    cache = args.cache or args.runs_dir / "llm_cache.sqlite"
    client = LLMClient(backend, cache, cache_only=args.cache_only)
    tasks = load_tasks(args.tasks_dir, args.split)
    if not tasks:
        print(f"no tasks for split {args.split!r} in {args.tasks_dir}", file=sys.stderr)
        return 1
    models = [resolve_model(m) for m in args.models]
    start = client.totals()
    t0 = time.perf_counter()
    run_dir, executed = run_experiment(
        client, tasks, models=models, conditions=args.conditions,
        seeds=list(range(1, args.seeds + 1)), runs_dir=args.runs_dir, run_id=args.run_id,
        split=args.split, temperature=args.temperature, workers=args.workers,
    )
    end = client.totals()  # the ledger is cumulative, so report this invocation's share
    print(
        f"{run_dir}: {executed} turns run in {time.perf_counter() - t0:.1f}s "
        f"({end['calls'] - start['calls']} fresh calls, ${end['cost'] - start['cost']:.4f}, "
        f"cache {client.hits} hit / {client.misses} miss)"
    )
    client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
