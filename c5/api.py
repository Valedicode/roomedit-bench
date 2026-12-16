"""HTTP API for the web demo: the task set, recorded runs for replay, and live sessions.

A live session starts from a task's room and starting scene, or from a sandbox: an empty room
of the user's own size and doors, where any category of the task set can be added. Each
instruction the user types
becomes the next turn and runs through ``c5.run.run_turn``: the same prompts, schemas,
executor, checker and retry budget as the experiment, for the chosen condition. Live calls use
their own cache (``.demo/llm_cache.sqlite`` by default), so a demo can never add to or read
from the experiment's cache. Nothing here reads gold.

``uv run uvicorn c5.api:app --reload``

Environment: ``C5_TASKS_DIR`` (default ``tasks``), ``C5_RUNS_DIR`` (``runs``),
``C5_DEMO_CACHE`` (``.demo/llm_cache.sqlite``) and ``C5_DEMO_BACKEND`` (``openrouter`` or
``fake``; default ``openrouter`` when ``OPENROUTER_API_KEY`` is set, else ``fake``).
"""

from __future__ import annotations

import csv
import os
import re
import threading
import uuid
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ValidationError, model_validator

from c5.llm import FakeModel, LLMClient, OpenRouterBackend
from c5.models import MODELS
from c5.models import resolve as resolve_model
from c5.run import CONDITIONS, committed_claims, load_tasks, run_turn
from c5.scene import (
    CatalogueEntry,
    Dialogue,
    RelationClaim,
    Room,
    Scene,
    Task,
    Turn,
    TurnLog,
)

DEFAULT_DEMO_CACHE = Path(".demo") / "llm_cache.sqlite"
MAX_SESSIONS = 64  # the oldest live session is dropped beyond this
MAX_TEXT = 500  # characters per typed instruction
SANDBOX_ID = "sandbox"
SANDBOX_SIZE = (1.5, 12.0)  # metres, smallest and largest sandbox wall
_CELL = re.compile(  # c5.run.cell_id: <model>__<condition>__s<seed>__<dialogue>
    r"^(?P<model>.+?)__(?P<condition>[A-Za-z0-9+]+)__s(?P<seed>\d+)__(?P<dialogue>.+)$")
_SAFE = re.compile(r"^[A-Za-z0-9_.+-]+$")


# ------------------------------------------------------------------------------ responses


class TaskSummary(BaseModel):
    dialogue_id: str
    room_id: str
    split: str
    n_turns: int


class RunSummary(BaseModel):
    run_id: str
    cells: int


class CellSummary(BaseModel):
    cell: str = Field(description="Log file stem; pass it to the cell endpoint.")
    model: str
    condition: str
    seed: int
    dialogue_id: str
    turns: int


class LiveStart(BaseModel):
    dialogue_id: str | None = Field(
        default=None, description="Task whose room and starting scene the session uses.")
    room: Room | None = Field(
        default=None, description="Sandbox: a room of your own, starting empty. Give this or "
                                  "dialogue_id, not both.")
    full_catalogue: bool = Field(
        default=False, description="Allow adding every category of the task set (always on in "
                                   "the sandbox); otherwise the task's own catalogue.")
    condition: str = "B"
    model: str = "flash"
    seed: int = Field(default=1, ge=0)

    @model_validator(mode="after")
    def _one_start(self) -> LiveStart:
        if (self.dialogue_id is None) == (self.room is None):
            raise ValueError("give either dialogue_id or room")
        if self.room is not None:
            lo, hi = SANDBOX_SIZE
            if not (lo <= self.room.width <= hi and lo <= self.room.depth <= hi):
                raise ValueError(f"room width and depth must be {lo} to {hi} m")
            ids = [d.id for d in self.room.doors]
            if len(set(ids)) != len(ids):
                raise ValueError("door ids must be unique")
            for d in self.room.doors:
                wall = self.room.width if d.wall in ("north", "south") else self.room.depth
                if d.offset - d.width / 2 < 0 or d.offset + d.width / 2 > wall:
                    raise ValueError(f"{d.id} does not fit on the {d.wall} wall")
        return self


class LiveTurn(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT)


class LiveState(BaseModel):
    session_id: str
    condition: str
    model: str
    seed: int
    backend: str
    room: Room
    catalogue: list[CatalogueEntry]
    scenes: list[Scene] = Field(description="s_0 .. s_t: the starting scene, then one per turn.")
    turns: list[TurnLog]


class Health(BaseModel):
    backend: str
    tasks: int


# ------------------------------------------------------------------------------ helpers


def read_logs(path: Path) -> list[TurnLog]:
    """Turn logs of one cell, read only. A line that does not parse (for example one that a
    running experiment is writing right now) ends the list; the file is never changed."""
    logs: list[TurnLog] = []
    for line in path.read_text("utf-8").splitlines():
        if not line.strip():
            continue
        try:
            logs.append(TurnLog.model_validate_json(line))
        except ValidationError:
            break
    return logs


def full_catalogue(tasks: Iterable[Task]) -> list[CatalogueEntry]:
    """Every category the task set uses, for live sessions not tied to a task's catalogue: the
    catalogue size where a task gives one, else the most common footprint of that category in
    the starting scenes."""
    sizes: dict[str, tuple[float, float]] = {}
    seen: dict[str, Counter[tuple[float, float]]] = {}
    for t in tasks:
        for e in t.catalogue:
            sizes.setdefault(e.category, (e.width, e.depth))
        for b in t.scene.objects:
            seen.setdefault(b.category, Counter())[(b.width, b.depth)] += 1
    for cat, counts in seen.items():
        sizes.setdefault(cat, counts.most_common(1)[0][0])
    return [CatalogueEntry(category=c, width=w, depth=d) for c, (w, d) in sorted(sizes.items())]


def _count_lines(path: Path) -> int:
    with path.open("rb") as f:
        return sum(1 for line in f if line.strip())


@dataclass
class Session:
    id: str
    task: Task
    condition: str
    model: str
    seed: int
    scenes: list[Scene]
    texts: list[str] = field(default_factory=list)
    turns: list[TurnLog] = field(default_factory=list)
    claims: list[RelationClaim] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)


def default_client() -> tuple[LLMClient, str]:
    """The live backend from the environment, with the demo's own cache."""
    from dotenv import load_dotenv

    load_dotenv()
    choice = os.environ.get("C5_DEMO_BACKEND") or (
        "openrouter" if os.environ.get("OPENROUTER_API_KEY") else "fake")
    backend = OpenRouterBackend() if choice == "openrouter" else FakeModel()
    cache = Path(os.environ.get("C5_DEMO_CACHE") or DEFAULT_DEMO_CACHE)
    return LLMClient(backend, cache), "openrouter" if choice == "openrouter" else "fake"


# ------------------------------------------------------------------------------ app


def create_app(
    tasks_dir: Path | None = None,
    runs_dir: Path | None = None,
    client_factory: Callable[[], tuple[LLMClient, str]] = default_client,
) -> FastAPI:
    tasks_dir = Path(tasks_dir or os.environ.get("C5_TASKS_DIR") or "tasks")
    runs_dir = Path(runs_dir or os.environ.get("C5_RUNS_DIR") or "runs")
    tasks = {t.dialogue.id: t for t in load_tasks(tasks_dir)}
    catalogue_all = full_catalogue(tasks.values())
    sessions: OrderedDict[str, Session] = OrderedDict()
    sessions_lock = threading.Lock()
    client_box: dict[str, tuple[LLMClient, str]] = {}
    client_lock = threading.Lock()

    def client() -> tuple[LLMClient, str]:
        with client_lock:  # built on first use, so the app starts without an API key
            if "c" not in client_box:
                client_box["c"] = client_factory()
            return client_box["c"]

    def backend_name() -> str:
        if "c" in client_box:
            return client_box["c"][1]
        return os.environ.get("C5_DEMO_BACKEND") or (
            "openrouter" if os.environ.get("OPENROUTER_API_KEY") else "fake")

    def task_or_404(dialogue_id: str) -> Task:
        if dialogue_id not in tasks:
            raise HTTPException(404, f"no task {dialogue_id!r}")
        return tasks[dialogue_id]

    def run_dir_or_404(run_id: str) -> Path:
        path = runs_dir / run_id
        if not _SAFE.match(run_id) or not path.is_dir():
            raise HTTPException(404, f"no run {run_id!r}")
        return path

    def session_or_404(session_id: str) -> Session:
        with sessions_lock:
            if session_id not in sessions:
                raise HTTPException(404, f"no live session {session_id!r}")
            return sessions[session_id]

    def state(s: Session) -> LiveState:
        return LiveState(
            session_id=s.id, condition=s.condition, model=s.model, seed=s.seed,
            backend=backend_name(), room=s.task.room, catalogue=s.task.catalogue,
            scenes=s.scenes, turns=s.turns,
        )

    app = FastAPI(title="roomedit-bench demo API")

    @app.get("/api/health")
    def health() -> Health:
        return Health(backend=backend_name(), tasks=len(tasks))

    @app.get("/api/tasks")
    def list_tasks() -> list[TaskSummary]:
        return [
            TaskSummary(dialogue_id=t.dialogue.id, room_id=t.room.id, split=t.dialogue.split,
                        n_turns=len(t.dialogue.turns))
            for t in sorted(tasks.values(), key=lambda t: (t.dialogue.split, t.dialogue.id))
        ]

    @app.get("/api/tasks/{dialogue_id}")
    def get_task(dialogue_id: str) -> Task:
        return task_or_404(dialogue_id)

    @app.get("/api/catalogue")
    def get_catalogue() -> list[CatalogueEntry]:
        """What a sandbox (or a session with full_catalogue) can add."""
        return catalogue_all

    @app.get("/api/runs")
    def list_runs() -> list[RunSummary]:
        if not runs_dir.is_dir():
            return []
        out = []
        for d in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
            n = sum(1 for _ in d.glob("*.jsonl"))
            if n:
                out.append(RunSummary(run_id=d.name, cells=n))
        return out

    @app.get("/api/runs/{run_id}/cells")
    def list_cells(run_id: str) -> list[CellSummary]:
        out = []
        for f in sorted(run_dir_or_404(run_id).glob("*.jsonl")):
            m = _CELL.match(f.stem)
            if m:
                out.append(CellSummary(
                    cell=f.stem, model=m["model"], condition=m["condition"], seed=int(m["seed"]),
                    dialogue_id=m["dialogue"], turns=_count_lines(f)))
        return out

    @app.get("/api/runs/{run_id}/cells/{cell}")
    def get_cell(run_id: str, cell: str) -> list[TurnLog]:
        path = run_dir_or_404(run_id) / f"{cell}.jsonl"
        if not _SAFE.match(cell) or not path.is_file():
            raise HTTPException(404, f"no cell {cell!r} in run {run_id!r}")
        return read_logs(path)

    @app.get("/api/runs/{run_id}/scores")
    def get_scores(run_id: str, dialogue_id: str | None = None) -> list[dict[str, str]]:
        """Rows of the run's ``scores.csv`` (the evaluator's output), if it has been scored."""
        path = run_dir_or_404(run_id) / "scores.csv"
        if not path.is_file():
            return []
        with path.open(encoding="utf-8", newline="") as f:
            return [r for r in csv.DictReader(f)
                    if dialogue_id is None or r["dialogue_id"] == dialogue_id]

    @app.post("/api/live")
    def start_live(req: LiveStart) -> LiveState:
        if req.room is not None:
            room = req.room.model_copy(update={"id": SANDBOX_ID})
            task = Task(
                room=room, scene=Scene(room_id=room.id, objects=[], version=0),
                dialogue=Dialogue(id=SANDBOX_ID, room_id=room.id, split="live", turns=[]),
                catalogue=catalogue_all,
            )
        else:
            task = task_or_404(req.dialogue_id or "")
            if req.full_catalogue:
                task = task.model_copy(update={"catalogue": catalogue_all})
        if req.condition not in CONDITIONS:
            raise HTTPException(422, f"condition must be one of {', '.join(CONDITIONS)}")
        if req.model not in MODELS and req.model not in {m.slug for m in MODELS.values()}:
            raise HTTPException(422, f"unknown model {req.model!r}")
        s = Session(id=uuid.uuid4().hex[:12], task=task, condition=req.condition,
                    model=resolve_model(req.model), seed=req.seed, scenes=[task.scene])
        with sessions_lock:
            sessions[s.id] = s
            while len(sessions) > MAX_SESSIONS:
                sessions.popitem(last=False)
        return state(s)

    @app.get("/api/live/{session_id}")
    def get_live(session_id: str) -> LiveState:
        return state(session_or_404(session_id))

    @app.post("/api/live/{session_id}/turns")
    def live_turn(session_id: str, req: LiveTurn) -> TurnLog:
        s = session_or_404(session_id)
        if not s.lock.acquire(blocking=False):
            raise HTTPException(409, "a turn is already running in this session")
        try:
            text, history, idx = req.text.strip(), list(s.texts), len(s.turns)
            # the turn type is never shown to the model; the evaluator alone uses it
            turns = [Turn(idx=i, text=t, type="simple") for i, t in enumerate([*history, text])]
            task = s.task.model_copy(update={"scene": s.scenes[0], "dialogue": Dialogue(
                id=f"live-{s.id}", room_id=s.task.room.id, split="live", turns=turns)})
            llm, _ = client()
            try:
                log = run_turn(
                    llm, model=s.model, condition=s.condition, seed=s.seed, temperature=None,
                    task=task, turn_idx=idx, scene=s.scenes[-1], history=history,
                    past_scenes=s.scenes[:-1], earlier_claims=s.claims,
                )
            except Exception as e:  # the model provider failed; the session is unchanged
                raise HTTPException(502, f"model call failed: {e}") from e
            s.turns.append(log)
            s.texts.append(text)
            s.scenes.append(log.scene_after)
            s.claims += committed_claims(log)
            return log
        finally:
            s.lock.release()

    return app


app = create_app()
