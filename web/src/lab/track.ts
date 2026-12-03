// Pure derivations from recorded or live turn logs. Nothing here calls the API.
import type { Attempt, Box, FeedbackRecord, PosePatch, Room, Scene, TurnLog, TypedReply } from "@/types/generated";
import type { Condition, ScoreRow } from "./api";
import type { ObjectStatus, RoomObject } from "./RoomView";

/** One condition's dialogue: the instructions, the committed scenes s_0..s_t and the turn logs. */
export interface Track {
  condition: Condition;
  room: Room;
  /** s_0 (starting scene) then one scene per logged turn */
  scenes: Scene[];
  /** instruction per turn; may run ahead of the logs (a turn not yet recorded or still running) */
  texts: string[];
  /** turn type per instruction, known in replay only */
  types: (string | null)[];
  logs: TurnLog[];
  /** evaluator scores per logged turn, when the run has been scored */
  scores: (ScoreRow | undefined)[];
}

export type Verdict = "pass" | "fail" | "flag" | "noop";

/** Turn success as the pre-registration defines it: every goal met, the scene physically
 * valid and every standing constraint kept. */
export const scoredPass = (r: ScoreRow) => r.all_goal === "1" && r.physical_ok === "1" && r.standing_kept === r.standing_total;

const PHYSICAL = new Set(["collision", "bounds", "door_path"]);
export const unsatisfied = (f: FeedbackRecord[]) => f.filter((x) => x.status === "unsatisfied");
export const committedAttempt = (log: TurnLog): Attempt | null => (log.committed == null ? null : log.attempts[log.committed]);

/** The verdict for logged turn i (0-based): from the evaluator's scores when the run is scored,
 * else what the checker saw (no gold is involved in that case). */
export function verdict(track: Track, i: number): { v: Verdict; scored: boolean } {
  const row = track.scores[i];
  if (row) return { v: scoredPass(row) ? "pass" : "fail", scored: true };
  const log = track.logs[i], a = log && committedAttempt(log);
  if (!log) return { v: "noop", scored: false };
  if (!a) return { v: "noop", scored: false };
  const bad = unsatisfied(a.feedback);
  return { v: bad.some((f) => PHYSICAL.has(f.source)) ? "fail" : bad.length ? "flag" : "pass", scored: false };
}

export const VERDICT_LABEL: Record<Verdict, string> = { pass: "Pass", fail: "Fail", flag: "Flagged", noop: "No edit" };

/** Objects of scene t with what changed since t-1 and what the checker flagged. */
export interface ViewObject extends RoomObject { delta: number; turned: number; added: boolean }

export function objectsAt(track: Track, t: number): ViewObject[] {
  const scene = track.scenes[Math.min(t, track.scenes.length - 1)];
  const before = t > 0 ? new Map(track.scenes[t - 1].objects.map((b) => [b.id, b])) : null;
  const log = t > 0 ? track.logs[t - 1] : undefined, a = log && committedAttempt(log);
  const red = new Set<string>(), amber = new Set<string>();
  for (const f of a ? unsatisfied(a.feedback) : []) for (const id of f.matched_ids) (PHYSICAL.has(f.source) ? red : amber).add(id);
  return scene.objects.map((b) => {
    const p = before?.get(b.id), delta = p ? Math.hypot(b.x - p.x, b.z - p.z) : 0, turned = p ? angleDiff(b.yaw_deg, p.yaw_deg) : 0;
    const added = !!before && !p, changed = added || delta > 0.005 || turned > 0.5;
    const status: ObjectStatus | null = red.has(b.id) ? "violation" : amber.has(b.id) ? "unintended" : changed ? "target" : null;
    return { id: b.id, category: b.category, x: b.x, z: b.z, r: b.yaw_deg, w: b.width, d: b.depth, status,
      prev: p && (delta > 0.005 || turned > 0.5) ? [p.x, p.z, p.yaw_deg] : null, delta, turned, added };
  });
}

/** Objects present before turn t but not after it. */
export function deletedAt(track: Track, t: number): Box[] {
  if (t <= 0 || t >= track.scenes.length) return [];
  const now = new Set(track.scenes[t].objects.map((b) => b.id));
  return track.scenes[t - 1].objects.filter((b) => !now.has(b.id));
}

/** Doors the checker reports as blocked after turn t. */
export function blockedDoors(track: Track, t: number): string[] {
  const log = t > 0 ? track.logs[t - 1] : undefined, a = log && committedAttempt(log);
  const doors = new Set(track.room.doors.map((d) => d.id));
  return a ? unsatisfied(a.feedback).filter((f) => f.source === "door_path").flatMap((f) => f.matched_ids.filter((id) => doors.has(id))) : [];
}

function angleDiff(a: number, b: number) { const d = Math.abs(a - b) % 360; return d > 180 ? 360 - d : d; }

const num = (v: number) => (Math.round(v * 100) / 100).toString();

/** A model reply as short code lines, e.g. `move(chair_2, beside, desk_1)`. */
export function replyLines(parsed: TypedReply | PosePatch | null, raw: string): string[] {
  if (!parsed) return [raw.length > 140 ? raw.slice(0, 140) + "…" : raw || "(empty reply)"];
  if ("actions" in parsed) {
    return parsed.actions.map((a) => {
      const args = [a.op === "add" ? a.category : a.obj, a.relation, a.anchor, a.amount == null ? null : num(a.amount)].filter((x) => x != null);
      return `${a.op}(${args.join(", ")})`;
    });
  }
  const out: string[] = [];
  for (const u of parsed.updates) out.push(`set(${[u.id, u.x == null ? null : `x=${num(u.x)}`, u.z == null ? null : `z=${num(u.z)}`, u.yaw_deg == null ? null : `yaw=${num(u.yaw_deg)}`].filter(Boolean).join(", ")})`);
  for (const b of parsed.adds) out.push(`add(${b.id}: ${b.category}, x=${num(b.x)}, z=${num(b.z)}, yaw=${num(b.yaw_deg)})`);
  for (const id of parsed.deletes) out.push(`delete(${id})`);
  for (const c of parsed.intent) out.push(`intent ${c.relation}(${[c.subject, c.anchor].filter(Boolean).join(", ")})`);
  return out.length ? out : ["(no changes)"];
}

export const ATTEMPT_LABEL: Record<Attempt["kind"], string> = { initial: "Attempt", schema_repair: "Schema repair", checker_retry: "Checker retry" };

/** Whole-track totals for the metrics tab. */
export function totals(track: Track) {
  const logs = track.logs;
  return {
    turns: logs.length,
    attempts: logs.reduce((n, l) => n + l.attempts.length, 0),
    tokens: logs.reduce((n, l) => n + (l.tokens.prompt ?? 0) + (l.tokens.completion ?? 0), 0),
    cost: logs.reduce((n, l) => n + l.cost, 0),
    latency: logs.reduce((n, l) => n + l.latency, 0),
    passed: logs.filter((_, i) => verdict(track, i).v === "pass").length,
    scored: logs.length > 0 && logs.every((_, i) => !!track.scores[i]),
  };
}
