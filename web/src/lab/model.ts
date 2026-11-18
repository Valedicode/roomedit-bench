// Mock data and pure derivations for the Lab prototype. Nothing here calls the API.
import type { ObjectType, ObjectStatus, RoomObject } from "./RoomView";

export type CondId = "A" | "AC" | "B0" | "B";
export type Failure = "blocked" | "blocked2" | "wrong" | "overundo";
type Pose = [number, number, number];
type PoseKey = "H1" | "R" | "H2" | "K" | "K2" | "F" | "L" | "LF" | "KF";

export interface Frame {
  c1: PoseKey;
  c2: PoseKey;
  st?: Partial<Record<"chair_1" | "chair_2", ObjectStatus>>;
  f?: Failure;
}
export interface Output {
  lines: string[];
  note?: string;
}

export const CONDS: { id: CondId; code: string; name: string }[] = [
  { id: "A", code: "A", name: "Direct" },
  { id: "AC", code: "A+C", name: "Direct + checker" },
  { id: "B0", code: "B0", name: "Typed" },
  { id: "B", code: "B", name: "Typed + checker" },
];

export const TURNS: [string, string][] = [
  ["", ""],
  ["Move the chair beside the desk without blocking the door", "+Constraint"],
  ["No, the other one", "Correction"],
  ["A bit further from the wall", "Reference"],
  ["Undo that", "Undo"],
];

const POS: Record<PoseKey, Pose> = {
  // yaw per docs/conventions.md: 180 faces north (towards the desk), 270 faces west
  H1: [2, 1.2, 180], R: [3.1, 0.6, 180], H2: [3.9, 3.1, 270], K: [3.95, 0.6, 180], K2: [3.75, 0.6, 180],
  F: [3.1, 0.95, 180], L: [0.85, 0.6, 180], LF: [0.85, 0.95, 180], KF: [3.95, 0.95, 180],
};

const bl: Frame = { c1: "H1", c2: "K", st: { chair_1: "target", chair_2: "violation" }, f: "blocked" };
const start: Frame = { c1: "H1", c2: "H2" };
const t1: Frame = { c1: "R", c2: "H2", st: { chair_1: "target" } };

export const RUN: Record<CondId, Frame[]> = {
  A: [start, t1, bl, { c1: "H1", c2: "KF", st: { chair_2: "violation" }, f: "blocked" }, { c1: "H1", c2: "K", st: { chair_2: "violation" }, f: "blocked" }],
  AC: [start, t1, { c1: "H1", c2: "R", st: { chair_1: "target", chair_2: "target" } }, { c1: "H1", c2: "F", st: { chair_2: "target" } }, { c1: "H1", c2: "H2", st: { chair_2: "unintended" }, f: "overundo" }],
  B0: [start, t1, { c1: "L", c2: "H2", st: { chair_1: "unintended" }, f: "wrong" }, { c1: "LF", c2: "H2", st: { chair_1: "unintended" }, f: "wrong" }, { c1: "L", c2: "H2", st: { chair_1: "unintended" }, f: "wrong" }],
  B: [start, t1, { c1: "H1", c2: "R", st: { chair_1: "target", chair_2: "target" } }, { c1: "H1", c2: "F", st: { chair_2: "target" } }, { c1: "H1", c2: "R", st: { chair_2: "target" } }],
};

// Earlier (failed) attempts per condition and turn; the last attempt is RUN[c][t].
const ATT: Partial<Record<CondId, Record<number, Frame[]>>> = {
  B: { 2: [bl] },
  AC: { 2: [bl, { c1: "H1", c2: "K2", st: { chair_1: "target", chair_2: "violation" }, f: "blocked2" }] },
};

export const OUT: Record<CondId, (Output[] | null)[]> = {
  A: [null, [{ lines: ["set(chair_1, x=3.10, z=0.60, rot=0)"] }], [{ lines: ["set(chair_1, x=2.00, z=1.20, rot=0)", "set(chair_2, x=3.95, z=0.60, rot=0)"] }], [{ lines: ["set(chair_2, x=3.95, z=0.95, rot=0)"] }], [{ lines: ["set(chair_2, x=3.95, z=0.60, rot=0)"] }]],
  AC: [null, [{ lines: ["set(chair_1, x=3.10, z=0.60, rot=0)"] }], [
    { lines: ["set(chair_1, x=2.00, z=1.20, rot=0)", "set(chair_2, x=3.95, z=0.60, rot=0)"], note: "clear_path(door_1, desk_1): 0.28 m < 0.80 m" },
    { lines: ["set(chair_2, x=3.75, z=0.60, rot=0)"], note: "clear_path(door_1, desk_1): 0.62 m < 0.80 m" },
    { lines: ["set(chair_2, x=3.10, z=0.60, rot=0)"] }], [{ lines: ["set(chair_2, x=3.10, z=0.95, rot=0)"] }], [{ lines: ["set(chair_2, x=3.90, z=3.10, rot=270)"] }]],
  B0: [null, [{ lines: ["move(chair_1, beside, desk_1)"] }], [{ lines: ["move(chair_1, left_of, desk_1)"] }], [{ lines: ["shift(chair_1, away_from, wall_n, 0.35)"] }], [{ lines: ["undo(turn_3)"] }]],
  B: [null, [{ lines: ["move(chair_1, beside, desk_1)"] }], [
    { lines: ["undo(turn_1)", "move(chair_2, beside, desk_1)"], note: "clear_path(door_1, desk_1): 0.28 m < 0.80 m" },
    { lines: ["undo(turn_1)", "move(chair_2, right_of, desk_1, gap=0.15)"] }], [{ lines: ["shift(chair_2, away_from, wall_n, 0.35)"] }], [{ lines: ["undo(turn_3)"] }]],
};

export const METRICS: Record<CondId, [string, string, string, string, string, string]> = {
  A: ["1 / 4", "0.00", "0.50", "1,840", "6.2 s", "$0.011"], AC: ["3 / 4", "0.08", "0.92", "4,960", "17.9 s", "$0.031"],
  B0: ["1 / 4", "0.25", "0.75", "1,420", "5.1 s", "$0.008"], B: ["4 / 4", "0.00", "1.00", "2,310", "8.4 s", "$0.014"],
};

export const turnPass = (c: CondId, n: number) => !RUN[c][n].f;
export const attemptCount = (c: CondId, t: number) => (t > 0 ? OUT[c][t]!.length : 1);

export function frame(c: CondId, t: number, ai: number | null): Frame {
  const n = attemptCount(c, t);
  const earlier = ATT[c]?.[t];
  return ai != null && ai < n - 1 && earlier ? earlier[ai] : RUN[c][t];
}

export interface SceneObject extends RoomObject {
  w: number;
  d: number;
  delta: number;
}

export function sceneObjects(c: CondId, t: number, ai: number | null): SceneObject[] {
  const fr = frame(c, t, ai), pv = RUN[c][Math.max(0, t - 1)], st = fr.st ?? {};
  const chair = (id: "chair_1" | "chair_2", k: "c1" | "c2"): SceneObject => {
    const p = POS[fr[k]], q = POS[pv[k]], d = Math.hypot(p[0] - q[0], p[1] - q[1]);
    return { id, type: "chair", x: p[0], z: p[1], r: p[2], w: 0.48, d: 0.48, status: st[id] ?? null, prev: t > 0 && d > 0.01 ? q : null, delta: t > 0 ? d : 0 };
  };
  const fixed = (id: string, type: ObjectType, x: number, z: number, r: number, w: number, d: number): SceneObject => ({ id, type, x, z, r, w, d, status: null, prev: null, delta: 0 });
  return [fixed("desk_1", "desk", 2, 0.45, 0, 1.4, 0.7), chair("chair_1", "c1"), chair("chair_2", "c2"), fixed("shelf_1", "shelf", 0.18, 2.5, 90, 1.0, 0.32), fixed("lamp_1", "lamp", 0.42, 0.42, 0, 0.32, 0.32)];
}

export interface Rule { ok: boolean; rule: string; val: string; hint?: string }

export function rules(t: number, f?: Failure): Rule[] {
  const R = (ok: boolean, rule: string, val: string, hint?: string): Rule => ({ ok, rule, val, hint });
  const blocked = f === "blocked" || f === "blocked2", wrong = f === "wrong", over = f === "overundo", b2 = f === "blocked2", out: Rule[] = [];
  if (t === 1) out.push(R(true, "beside(chair_1, desk_1)", "0.15 m ≤ 0.50 m"));
  if (t === 2) out.push(wrong ? R(false, "beside(chair_2, desk_1)", "1.92 m > 0.50 m", "Move chair_2 at least 1.42 m toward desk_1")
    : blocked ? R(false, "beside(chair_2, desk_1)", b2 ? "0.80 m > 0.50 m" : "1.00 m > 0.50 m", `Move chair_2 at least ${b2 ? "0.30" : "0.50"} m toward desk_1`)
    : R(true, "beside(chair_2, desk_1)", "0.15 m ≤ 0.50 m"));
  if (t === 3) out.push(wrong ? R(false, "farther(chair_2, wall_n)", "0.00 m moved", "chair_2 did not move. Shift it at least 0.20 m away from wall_n") : R(true, "farther(chair_2, wall_n)", "0.71 m > 0.36 m"));
  if (t === 4) out.push(over ? R(false, "restored(chair_2, turn_2)", "2.62 m > 0.05 m", "Undo one step only. Return chair_2 to (3.10, 0.60)")
    : wrong ? R(false, "restored(chair_2, turn_2)", "no turn-2 pose", "chair_2 was never placed beside desk_1") : R(true, "restored(chair_2, turn_2)", "0.00 m ≤ 0.05 m"));
  out.push(blocked ? R(false, "clear_path(door_1, desk_1)", b2 ? "0.62 m < 0.80 m" : "0.28 m < 0.80 m", `Move chair_2 at least ${b2 ? "0.18" : "0.52"} m out of the door swing`) : R(true, "clear_path(door_1, desk_1)", "0.92 m ≥ 0.80 m"));
  out.push(R(true, "no_overlap(all)", "min gap 0.15 m"));
  out.push(wrong && t > 1 ? R(false, "unchanged(chair_1)", "1.30 m > 0.05 m", "chair_1 is not the target. Restore it to (2.00, 1.20)") : R(true, "unchanged(desk_1, shelf_1, lamp_1)", "max drift 0.00 m"));
  out.push(R(true, "in_bounds(all)", "room 5.00 × 4.00 m"));
  return out;
}

export interface GoldRow { tag: "edit" | "preserve" | "forbid"; rule: string; ok: boolean }

export function goldRows(t: number, f?: Failure): GoldRow[] {
  const blocked = f === "blocked" || f === "blocked2", wrong = f === "wrong", over = f === "overundo";
  const G = (tag: GoldRow["tag"], rule: string, ok: boolean): GoldRow => ({ tag, rule, ok });
  const fb = G("forbid", "blocks(door_1)", !blocked), pr = G("preserve", "unchanged(desk_1, shelf_1, lamp_1)", true);
  if (t === 1) return [G("edit", "beside(chair_*, desk_1)", true), pr, fb];
  if (t === 2) return [G("edit", "beside(chair_2, desk_1)", !wrong && !blocked), G("edit", "restored(chair_1, turn_0)", !wrong), pr, fb];
  if (t === 3) return [G("edit", "farther(chair_2, wall_n)", !wrong), G("preserve", "beside(chair_2, desk_1)", !wrong && !blocked), G("preserve", "unchanged(chair_1)", !wrong), pr, fb];
  return [G("edit", "restored(chair_2, turn_2)", !over && !wrong), G("preserve", "unchanged(chair_1)", !wrong), pr, fb];
}

const ID_RE = /(chair_[12]|desk_1|shelf_1|lamp_1|door_1)/;
/** Split a rule string into spans, flagging the one that matches the selected object id. */
export function splitIds(str: string, sel: string | null) {
  return str.split(ID_RE).filter(Boolean).map((t) => ({ t, hl: t === sel }));
}
