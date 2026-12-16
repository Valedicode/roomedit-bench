// Client for the demo API (c5/api.py). The response shapes below mirror its models; the
// scene types come from the generated schema.
//
// A static build (NEXT_PUBLIC_C5_STATIC=1) reads the same responses from JSON files that
// c5/export_static.py wrote under public/data, and has no live mode.
import type { CatalogueEntry, Room, Scene, Task, TurnLog } from "@/types/generated";

export type Condition = "A" | "A+C" | "B0" | "B";
export const CONDITIONS: Condition[] = ["A", "A+C", "B0", "B"];
export const CONDITION_NAME: Record<Condition, string> = {
  A: "Direct", "A+C": "Direct + checker", B0: "Typed", B: "Typed + checker",
};

export interface Health { backend: string; tasks: number }
export interface TaskSummary { dialogue_id: string; room_id: string; split: string; n_turns: number }
export interface RunSummary { run_id: string; cells: number }
export interface CellSummary { cell: string; model: string; condition: string; seed: number; dialogue_id: string; turns: number }
export interface LiveState {
  session_id: string; condition: Condition; model: string; seed: number; backend: string;
  room: Room; catalogue: CatalogueEntry[]; scenes: Scene[]; turns: TurnLog[];
}
export interface LiveStart { dialogue_id?: string; room?: Room; full_catalogue?: boolean; condition: Condition; seed?: number }
/** One row of a run's scores.csv (all values are strings, as the evaluator writes them). */
export type ScoreRow = Record<string, string>;

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let r: Response;
  try {
    r = await fetch(path, init);
  } catch {
    throw new Error("The API is not reachable. Start it with: uv run uvicorn c5.api:app --reload");
  }
  if (!r.ok) {
    let msg = r.statusText;
    try {
      const body = await r.json();
      msg = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch { /* not JSON */ }
    if (r.status >= 500 && r.status !== 502) msg = "The API is not reachable. Start it with: uv run uvicorn c5.api:app --reload";
    throw new Error(msg);
  }
  return r.json() as Promise<T>;
}

export const STATIC = process.env.NEXT_PUBLIC_C5_STATIC === "1";
const BASE = process.env.NEXT_PUBLIC_BASE_PATH ?? "";
// c5/export_static.py: file_name
const fileName = (name: string) => name.replace(/\+/g, "_plus_");

async function data<T>(path: string): Promise<T> {
  const r = await fetch(`${BASE}/data/${path}.json`);
  if (!r.ok) throw new Error(`Not in this static demo (${path}).`);
  return r.json() as Promise<T>;
}

function noLive(): never {
  throw new Error("Live mode needs the Python API; this static demo only replays recorded runs.");
}

const post = (body: unknown): RequestInit => ({ method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
const q = encodeURIComponent;

const serverApi = {
  health: () => call<Health>("/api/health"),
  tasks: () => call<TaskSummary[]>("/api/tasks"),
  task: (id: string) => call<Task>(`/api/tasks/${q(id)}`),
  runs: () => call<RunSummary[]>("/api/runs"),
  cells: (run: string) => call<CellSummary[]>(`/api/runs/${q(run)}/cells`),
  cell: (run: string, cell: string) => call<TurnLog[]>(`/api/runs/${q(run)}/cells/${q(cell)}`),
  scores: (run: string, dialogue: string) => call<ScoreRow[]>(`/api/runs/${q(run)}/scores?dialogue_id=${q(dialogue)}`),
  catalogue: () => call<CatalogueEntry[]>("/api/catalogue"),
  /** start from a task (`dialogue_id`) or from a sandbox `room` of your own */
  startLive: (start: LiveStart) => call<LiveState>("/api/live", post(start)),
  liveTurn: (sid: string, text: string) => call<TurnLog>(`/api/live/${q(sid)}/turns`, post({ text })),
};

const staticApi: typeof serverApi = {
  health: () => data<Health>("health"),
  tasks: () => data<TaskSummary[]>("tasks"),
  task: (id: string) => data<Task>(`tasks/${q(id)}`),
  runs: () => data<RunSummary[]>("runs"),
  cells: (run: string) => data<CellSummary[]>(`runs/${q(run)}/cells`),
  cell: (run: string, cell: string) => data<TurnLog[]>(`runs/${q(run)}/cells/${q(fileName(cell))}`),
  scores: (run: string, dialogue: string) => data<ScoreRow[]>(`runs/${q(run)}/scores/${q(dialogue)}`),
  catalogue: () => data<CatalogueEntry[]>("catalogue"),
  startLive: () => noLive(),
  liveTurn: () => noLive(),
};

export const api = STATIC ? staticApi : serverApi;
