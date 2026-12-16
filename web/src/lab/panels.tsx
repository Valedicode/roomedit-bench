"use client";

import type { CSSProperties } from "react";
import type { CatalogueEntry, Door, Room, Task } from "@/types/generated";
import { CONDITIONS, CONDITION_NAME, type Condition } from "./api";
import { AMBER, GREEN, Icon, Ids, RED, Spinner } from "./bits";
import { ATTEMPT_LABEL, committedAttempt, deletedAt, objectsAt, replyLines, scoredPass, totals, unsatisfied, verdict, VERDICT_LABEL, type Track, type Verdict } from "./track";

export interface UI {
  mode: "replay" | "live";
  layout: "single" | "compare";
  cond: Condition;
  /** displayed turn, 0 = starting layout */
  turn: number;
  /** selected attempt of the displayed turn (null = the committed one) */
  att: number | null;
  sel: string | null;
  tab: "Checker" | "Scene" | "Metrics";
  plan: boolean;
  input: string;
  playing: boolean;
  /** live: run each instruction on all four conditions */
  liveAll: boolean;
}
/** How live sessions start: a task's room or a sandbox room of the user's own. */
export interface Setup {
  sandbox: boolean;
  room: Room;
  fullCat: boolean;
  catalogue: CatalogueEntry[];
  /** a live turn has run or is running: changing the setup would discard it */
  locked: boolean;
  setSandbox: (v: boolean) => void;
  setRoom: (r: Room) => void;
  setFullCat: (v: boolean) => void;
}
/** Everything the panels read. */
export interface Ctx {
  ui: UI;
  set: (p: Partial<UI>) => void;
  /** displayed turn of the selected condition, clamped to what is logged */
  t: number;
  track: Track;
  tracks: Record<Condition, Track>;
  task: Task;
  pending: Partial<Record<Condition, string>>;
  mode: UI["mode"];
  backend: string | null;
  setup: Setup;
}

const mono: CSSProperties = { fontFamily: "var(--mono)" };
const FEEDBACK_SHOWN = new Set<Condition>(["A+C", "B"]);
const TYPE_LABEL: Record<string, string> = { simple: "Simple", constraint: "+Constraint", reference: "Reference", correction: "Correction", undo: "Undo", add: "Add", delete: "Delete", swap: "Swap" };
const VERDICT_STYLE: Record<Verdict, { bg: string; fg: string; icon: string; dot: string }> = {
  pass: { bg: "#E6F4EC", fg: GREEN, icon: "check", dot: "#3BB273" },
  fail: { bg: "#FBE9E9", fg: RED, icon: "close", dot: "#D64545" },
  flag: { bg: "#FFF3DC", fg: AMBER, icon: "priority_high", dot: "#E8A33D" },
  noop: { bg: "#F1F1EE", fg: "#4A4A46", icon: "remove", dot: "#B9B9B2" },
};

const CARD_ICON: Record<Verdict, string> = { pass: "check_circle", fail: "cancel", flag: "error", noop: "do_not_disturb_on" };

/** The attempt shown for turn t (1-based): the selected one, else the committed one. */
function shownAttempt({ ui, track }: Ctx, t: number) {
  const log = track.logs[t - 1];
  if (!log) return { log: undefined, ai: -1 };
  const n = log.attempts.length, fallback = log.committed ?? n - 1;
  return { log, ai: ui.att != null && ui.att < n ? ui.att : fallback };
}

/* ---------------------------------------------------------------- dialogue */

export function DialoguePanel({ ctx, onSend }: { ctx: Ctx; onSend: () => void }) {
  const { ui, set, track, t, pending, mode } = ctx, c = ui.cond, busy = !!pending[c];
  const allConds = ui.layout === "compare" || ui.liveAll;
  const anyBusy = Object.keys(pending).length > 0;
  return (
    <section className="panel" aria-label="Dialogue">
      <div className="panel-head">
        <b>Dialogue</b>
        <span className="mono muted" style={{ fontSize: 11 }}>{c} · {CONDITION_NAME[c]}</span>
      </div>
      {track.texts.length === 0 && mode === "live" ? (
        <LiveSetup ctx={ctx} />
      ) : track.texts.length === 0 ? (
        <div className="empty">
          <div style={{ width: 40, height: 40, border: "1px dashed #B9B9B2", borderRadius: 8, display: "flex", alignItems: "center", justifyContent: "center" }}><Icon name="forum" size={20} /></div>
          {mode === "live" ? (
            <>
              <b>Talk to the agent</b>
              <div>Type an instruction below. It runs through condition {c} exactly as in the experiment: same prompt, executor, checker and retries.</div>
            </>
          ) : (
            <>
              <b>No recorded turns</b>
              <div>This run has no logs for this dialogue. Pick another dialogue or run, or switch to Live.</div>
            </>
          )}
        </div>
      ) : (
        <div className="turns">
          {track.texts.map((text, i) => {
            const n = i + 1, log = track.logs[i], running = !log && busy && i === track.texts.length - 1, sel = n === t;
            const type = track.types[i];
            const v = log ? verdict(track, i) : null;
            const shown = sel ? shownAttempt(ctx, n).ai : log ? (log.committed ?? log.attempts.length - 1) : -1;
            const a = log && shown >= 0 ? log.attempts[shown] : null;
            return (
              <div key={n} style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                <div className="bubble" onClick={() => log && set({ turn: n, att: null })} style={{ boxShadow: sel ? "0 0 0 1.5px #1C1C1A" : "none", opacity: log || running ? 1 : 0.55 }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 6, marginBottom: 3 }}>
                    <span className="mono muted" style={{ fontSize: 11 }}>T{n}</span>
                    {type && <span className="tag">{TYPE_LABEL[type] ?? type}</span>}
                  </div>
                  {text}
                </div>
                {(log || running) && (
                  <div className="card" style={{ borderColor: sel ? "#1C1C1A" : undefined }}>
                    <button className="card-head" aria-expanded={sel} onClick={() => log && set({ turn: n, att: null })}>
                      {running ? <Spinner /> : <Icon name={CARD_ICON[v!.v]} color={VERDICT_STYLE[v!.v].fg} />}
                      <span className="pv">{running ? `Running on ${c}…` : a ? replyLines(a.parsed, a.raw)[0] : "no valid reply"}</span>
                      {log && <span className="muted" style={{ fontSize: 11, flex: "none" }}>{log.attempts.length > 1 ? `${log.attempts.length} attempts` : "1 attempt"}</span>}
                      {log && <Icon name={sel ? "expand_less" : "expand_more"} color="var(--ink-3)" />}
                    </button>
                    {sel && log && (
                      <div className="attempts">
                        {log.attempts.map((at, k) => {
                          const on = k === shown, committed = k === log.committed, bad = unsatisfied(at.feedback);
                          const ok = at.schema_valid && (committed ? v!.v === "pass" : bad.length === 0);
                          return (
                            <div key={k} className={on ? "attempt on" : "attempt"} onClick={(e) => { e.stopPropagation(); set({ turn: n, att: k }); }}>
                              <div style={{ display: "flex", alignItems: "center", gap: 5, marginBottom: 5 }}>
                                <span style={{ fontSize: 11, fontWeight: 600 }}>{log.attempts.length > 1 ? `${k + 1}. ${ATTEMPT_LABEL[at.kind]}` : "Output"}</span>
                                <Icon name={ok ? "check_circle" : "cancel"} size={15} color={ok ? GREEN : RED} />
                                <span style={{ flex: 1 }} />
                                <span className="muted" style={{ fontSize: 10.5 }}>{committed ? "committed · shown in room" : at.schema_valid ? "not committed" : "invalid reply"}</span>
                              </div>
                              {replyLines(at.parsed, at.raw).map((l, j) => <div key={j} className="code"><Ids text={l} sel={ui.sel} /></div>)}
                              {bad.slice(0, 2).map((f, j) => (
                                <div key={j} className="note"><span style={{ flex: "none" }}>{f.source}:</span><span>{f.failure_mode ?? f.repair_hint}</span></div>
                              ))}
                              {bad.length > 2 && <div className="note" style={{ borderTop: 0, paddingTop: 0, marginTop: 2 }}>+{bad.length - 2} more in the Checker tab</div>}
                            </div>
                          );
                        })}
                      </div>
                    )}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}
      <form className="composer" onSubmit={(e) => { e.preventDefault(); onSend(); }}>
        <input
          value={ui.input}
          onChange={(e) => set({ input: e.target.value })}
          disabled={mode !== "live"}
          maxLength={500}
          aria-label="Instruction"
          placeholder={mode !== "live" ? "Replay mode. Switch to Live to type an instruction" : ctx.setup.sandbox && track.logs.length === 0 ? 'e.g. "Add a sofa against the north wall"' : 'e.g. "Move the lamp next to the sofa"'}
        />
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
          {mode === "live" ? (
            <label className="muted" style={{ fontSize: 11.5, display: "flex", alignItems: "center", gap: 6 }}>
              <input type="checkbox" checked={allConds} disabled={ui.layout === "compare"} onChange={(e) => set({ liveAll: e.target.checked })} />
              Run on all four conditions
            </label>
          ) : (
            <span className="muted" style={{ fontSize: 11.5 }}>Click a turn, or press play below</span>
          )}
          <button type="submit" className="btn-dark" disabled={mode !== "live" || !ui.input.trim() || (allConds ? anyBusy : busy)}>
            {busy ? <Spinner /> : <Icon name="play_arrow" />}Run turn
          </button>
        </div>
      </form>
    </section>
  );
}

/* ------------------------------------------------------------- live setup */

const WALLS: Door["wall"][] = ["north", "east", "south", "west"];
const SIZE_LIMITS = [1.5, 12] as const;

/** A number field that commits on blur or Enter, so typing is not interrupted by clamping. */
function NumField({ label, value, onCommit, min, max, disabled }: { label: string; value: number; onCommit: (v: number) => void; min: number; max: number; disabled?: boolean }) {
  return (
    <label className="num">
      {label}
      <input key={value} type="number" step={0.1} min={min} max={max} defaultValue={value} disabled={disabled}
        onBlur={(e) => { const v = Math.round(Math.min(max, Math.max(min, Number(e.target.value) || min)) * 100) / 100; if (v !== value) onCommit(v); else e.target.value = String(value); }}
        onKeyDown={(e) => { if (e.key === "Enter") (e.target as HTMLInputElement).blur(); }} />
    </label>
  );
}

function LiveSetup({ ctx }: { ctx: Ctx }) {
  const { setup: su, ui } = ctx, r = su.room, lock = su.locked;
  const wallLen = (w: Door["wall"]) => (w === "north" || w === "south" ? r.width : r.depth);
  const fits = (d: Door) => d.offset - d.width / 2 >= 0 && d.offset + d.width / 2 <= wallLen(d.wall);
  const setDoor = (i: number, d: Partial<Door>) => su.setRoom({ ...r, doors: r.doors.map((x, k) => (k === i ? { ...x, ...d } : x)) });
  const addDoor = () => {
    const n = Math.max(0, ...r.doors.map((d) => Number(d.id.replace(/\D/g, "")) || 0)) + 1, wall = WALLS[r.doors.length % 4];
    su.setRoom({ ...r, doors: [...r.doors, { id: `door_${n}`, wall, offset: Math.round((wallLen(wall) / 2) * 100) / 100, width: 0.9 }] });
  };
  const intro = <div style={{ fontSize: 12.5, color: "var(--ink-2)", textWrap: "pretty" }}>Type an instruction below. It runs through condition {ui.cond} exactly as in the experiment: same prompt, executor, checker and retries.</div>;
  if (!su.sandbox) {
    return (
      <div className="setup">
        <b>Talk to the agent</b>
        {intro}
        <label className="check">
          <input type="checkbox" checked={su.fullCat} disabled={lock} onChange={(e) => su.setFullCat(e.target.checked)} />
          <span>Allow adding all {su.catalogue.length} furniture types, not only this task&apos;s {su.fullCat ? "" : `(${(ctx.task.catalogue ?? []).map((e) => e.category).join(", ") || "none"})`}</span>
        </label>
        <div className="muted" style={{ fontSize: 11.5, textWrap: "pretty" }}>Or switch Room to Sandbox in the header to start from an empty room of your own.</div>
      </div>
    );
  }
  return (
    <div className="setup">
      <b>Sandbox room</b>
      {intro}
      <div className="grid2">
        <NumField label="Width (x), m" value={r.width} min={SIZE_LIMITS[0]} max={SIZE_LIMITS[1]} disabled={lock} onCommit={(v) => su.setRoom({ ...r, width: v })} />
        <NumField label="Depth (z), m" value={r.depth} min={SIZE_LIMITS[0]} max={SIZE_LIMITS[1]} disabled={lock} onCommit={(v) => su.setRoom({ ...r, depth: v })} />
      </div>
      <div style={{ fontSize: 12, fontWeight: 600, marginTop: 2 }}>Doors</div>
      {r.doors.map((d, i) => (
        <div key={d.id}>
          <div className="door">
            <label className="num">{d.id}
              <select value={d.wall} disabled={lock} onChange={(e) => { const wall = e.target.value as Door["wall"]; setDoor(i, { wall, offset: Math.round((wallLen(wall) / 2) * 100) / 100 }); }}>
                {WALLS.map((w) => <option key={w} value={w}>{w}</option>)}
              </select>
            </label>
            <NumField label="centre at, m" value={d.offset} min={0} max={wallLen(d.wall)} disabled={lock} onCommit={(v) => setDoor(i, { offset: v })} />
            <NumField label="width, m" value={d.width} min={0.6} max={2} disabled={lock} onCommit={(v) => setDoor(i, { width: v })} />
            <button className="tool" title="Remove door" aria-label={`Remove ${d.id}`} disabled={lock} onClick={() => su.setRoom({ ...r, doors: r.doors.filter((_, k) => k !== i) })}><Icon name="delete" size={16} /></button>
          </div>
          {!fits(d) && <div style={{ fontSize: 11.5, color: RED, marginTop: 3 }}>Does not fit on the {d.wall} wall ({wallLen(d.wall)} m long).</div>}
        </div>
      ))}
      <button className="btn-light" disabled={lock} onClick={addDoor}><Icon name="add" size={16} />Add door</button>
      <div className="muted" style={{ fontSize: 11.5, textWrap: "pretty" }}>
        The room starts empty. Ask the agent to furnish it, e.g. &quot;Add a sofa against the north wall&quot;. Positions run from the north-west corner: x to the east, z to the south. It can add:
      </div>
      <div className="chips">{su.catalogue.map((e) => <span key={e.category} title={`${e.width} × ${e.depth} m`}>{e.category}</span>)}</div>
      {lock && <div className="muted" style={{ fontSize: 11.5 }}>A turn has run, so the room is fixed. Use the restart button in the header to change it.</div>}
    </div>
  );
}

/* --------------------------------------------------------------- inspector */

export function InspectorPanel({ ctx }: { ctx: Ctx }) {
  const { ui, set, t, track } = ctx, c = ui.cond, names: UI["tab"][] = ["Checker", "Scene", "Metrics"];
  return (
    <section className="panel" aria-label="Inspector">
      <div className="tabs" role="tablist">
        {names.map((n) => <button key={n} role="tab" aria-selected={n === ui.tab} onClick={() => set({ tab: n })}>{n}</button>)}
      </div>
      <div style={{ flex: 1, minHeight: 0, overflow: "auto", display: "flex", flexDirection: "column" }}>
        {ui.tab === "Checker" && (t === 0 ? <Note>Checker results appear once a turn has run. Select a turn on the left or below.</Note> : <CheckerTab ctx={ctx} />)}
        {ui.tab === "Scene" && <SceneTable ctx={ctx} />}
        {ui.tab === "Metrics" && <MetricsTab ctx={ctx} />}
      </div>
      <div className="muted" style={{ padding: "8px 14px", borderTop: "1px solid var(--line)", fontSize: 11, textWrap: "pretty" }}>
        {FEEDBACK_SHOWN.has(c) ? `${c}: checker feedback is sent back to the model, up to 2 retries.` : `${c}: the checker runs, but its feedback is not shown to the model.`}
        {track.scores.some(Boolean) ? " Pass/fail comes from the evaluator's scores." : " No gold here: pass/fail is the checker's view only."}
      </div>
    </section>
  );
}

const Note = ({ children }: { children: React.ReactNode }) => <div className="muted" style={{ padding: "12px 14px", fontSize: 12, textWrap: "pretty" }}>{children}</div>;

function CheckerTab({ ctx }: { ctx: Ctx }) {
  const { ui, t } = ctx, { log, ai } = shownAttempt(ctx, t);
  if (!log) return <Note>Turn {t} has not been recorded.</Note>;
  const a = log.attempts[ai], bad = unsatisfied(a.feedback), sel = (ids: string[]) => !!ui.sel && ids.includes(ui.sel);
  return (
    <>
      <div className="muted" style={{ padding: "10px 14px 8px", fontSize: 11.5 }}>
        Turn {t} · {log.attempts.length > 1 ? `attempt ${ai + 1} of ${log.attempts.length} (${ATTEMPT_LABEL[a.kind].toLowerCase()})` : "single attempt"} · {bad.length} of {a.feedback.length} unsatisfied
      </div>
      {!a.schema_valid && <div className="row"><Icon name="cancel" size={17} color={RED} /><div style={{ fontSize: 12 }}>The reply did not match the schema, so nothing was applied.</div></div>}
      {a.schema_valid && a.feedback.length === 0 && <Note>The checker found nothing to report.</Note>}
      {[...a.feedback].sort((p, q) => Number(q.status === "unsatisfied") - Number(p.status === "unsatisfied")).map((f, i) => {
        const ok = f.status === "satisfied", icon = ok ? "check_circle" : f.status === "unknown" ? "help" : "cancel", col = ok ? GREEN : f.status === "unknown" ? "var(--ink-3)" : RED;
        return (
          <div key={i} className={sel(f.matched_ids) ? "row sel" : "row"}>
            <Icon name={icon} size={17} color={col} style={{ marginTop: 1 }} />
            <div style={{ minWidth: 0, flex: 1 }}>
              <div className="code" style={{ fontSize: 12, fontWeight: 500, lineHeight: "inherit" }}><Ids text={`${f.source}(${f.matched_ids.join(", ")})`} sel={ui.sel} /></div>
              {f.failure_mode && <div style={{ ...mono, fontSize: 11.5, marginTop: 2, color: ok ? "var(--ink-2)" : "#B23232" }}><Ids text={f.failure_mode} sel={ui.sel} /></div>}
              {f.repair_hint && <div style={{ fontSize: 12, color: "var(--ink-2)", marginTop: 3, textWrap: "pretty" }}><Ids text={f.repair_hint} sel={ui.sel} /></div>}
            </div>
          </div>
        );
      })}
    </>
  );
}

function SceneTable({ ctx }: { ctx: Ctx }) {
  const { ui, set, t, track } = ctx, f2 = (v: number) => v.toFixed(2);
  const rows = objectsAt(track, t), gone = deletedAt(track, t);
  return (
    <div style={{ padding: "8px 8px" }}>
      <div className="scene">
        {["id", "x", "z", "yaw", "w", "d", "Δ m"].map((h) => <div key={h} className="h">{h}</div>)}
        {rows.map((o) => {
          const sel = o.id === ui.sel, moved = o.delta > 0.05 || o.turned > 0.5 || o.added, cls = sel ? "sel" : moved ? "moved" : undefined;
          const cell = (k: string, v: string, st?: CSSProperties) => <div key={k} className={cls} onClick={() => set({ sel: o.id })} style={{ cursor: "pointer", ...st }}>{v}</div>;
          return [
            cell("id", o.id, { fontWeight: sel ? 600 : 400, color: sel ? "#1B4FC4" : undefined, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }), cell("x", f2(o.x)), cell("z", f2(o.z)), cell("r", `${Math.round(o.r)}°`),
            cell("w", f2(o.w), { color: "var(--ink-3)" }), cell("d", f2(o.d), { color: "var(--ink-3)" }),
            cell("dl", o.added ? "new" : o.delta > 0.005 ? `+${f2(o.delta)}` : o.turned > 0.5 ? `${Math.round(o.turned)}°` : "0.00", { fontWeight: moved ? 600 : 400, color: moved ? AMBER : "var(--ink-3)" }),
          ];
        })}
        {gone.map((b) => [
          <div key={b.id} style={{ textDecoration: "line-through", color: "var(--ink-3)" }}>{b.id}</div>,
          ...["x", "z", "r", "w", "d"].map((k) => <div key={b.id + k} style={{ color: "var(--ink-3)" }}>–</div>),
          <div key={b.id + "dl"} style={{ color: RED, fontWeight: 600 }}>deleted</div>,
        ])}
      </div>
      <div className="muted" style={{ display: "flex", alignItems: "center", gap: 6, padding: "10px 6px 0", fontSize: 11.5 }}>
        <span style={{ width: 10, height: 10, background: "#FFF3DC", border: "1px solid #E8A33D", borderRadius: 2 }} />
        {t === 0 ? "Starting layout" : `Changed in turn ${t} (moved more than 0.05 m, turned, or added)`}
      </div>
    </div>
  );
}

function MetricsTab({ ctx }: { ctx: Ctx }) {
  const { t, track } = ctx, log = track.logs[t - 1], row = track.scores[t - 1], all = totals(track);
  const tile = (label: string, val: string, sub: string, fg?: string) => (
    <div key={label} className="metric">
      <div className="muted" style={{ fontSize: 11.5 }}>{label}</div>
      <div style={{ ...mono, fontSize: 20, fontWeight: 500, marginTop: 2, color: fg }}>{val}</div>
      <div className="mono muted" style={{ fontSize: 11, marginTop: 2 }}>{sub}</div>
    </div>
  );
  const sec = (s: number) => (s < 60 ? `${s.toFixed(1)} s` : `${(s / 60).toFixed(1)} min`);
  return (
    <>
      {log && (
        <>
          <div className="muted" style={{ padding: "10px 14px 8px", fontSize: 11.5 }}>Turn {t}</div>
          <div className="metrics">
            {row && tile("Turn success", scoredPass(row) ? "pass" : "fail", "goals, physics, standing", scoredPass(row) ? GREEN : RED)}
            {row && tile("Goals met", `${row.goals_met} / ${row.goals_total}`, "this turn's gold goals")}
            {row && tile("Standing kept", `${row.standing_kept} / ${row.standing_total}`, "earlier constraints")}
            {row && tile("Unintended", row.non_targets ? `${row.unintended} / ${row.non_targets}` : "–", "non-targets changed", row.unintended && row.unintended !== "0" ? AMBER : undefined)}
            {tile("Attempts", String(log.attempts.length), log.committed == null ? "none committed" : `#${log.committed + 1} committed`)}
            {tile("Tokens", ((log.tokens.prompt ?? 0) + (log.tokens.completion ?? 0)).toLocaleString(), "prompt + output")}
            {tile("Seconds", sec(log.latency), "model time")}
            {tile("Cost", `$${log.cost.toFixed(4)}`, "this turn")}
          </div>
        </>
      )}
      <div className="muted" style={{ padding: "10px 14px 8px", fontSize: 11.5 }}>Whole dialogue so far · {track.condition}</div>
      <div className="metrics">
        {tile(all.scored ? "Turns passing" : "Turns clean", `${all.passed} / ${all.turns}`, all.scored ? "scored by the evaluator" : "checker view, no gold")}
        {tile("Attempts", String(all.attempts), "incl. retries")}
        {tile("Tokens", all.tokens.toLocaleString(), "prompt + output")}
        {tile("Cost", `$${all.cost.toFixed(4)}`, sec(all.latency))}
      </div>
    </>
  );
}

/* ----------------------------------------------------------------- compare */

export function CompareMatrix({ ctx }: { ctx: Ctx }) {
  const { ui, set, t, tracks, task } = ctx;
  const n = Math.max(...CONDITIONS.map((c) => tracks[c].logs.length), 0), cols = Array.from({ length: n }, (_, i) => i + 1);
  const scored = CONDITIONS.some((c) => tracks[c].scores.some(Boolean));
  return (
    <div className="matrix-wrap">
      <div style={{ display: "flex", alignItems: "baseline", justifyContent: "space-between", marginBottom: 6 }}>
        <b>Turn results by condition</b>
        <span className="muted" style={{ fontSize: 11 }}>{task.dialogue.id} · {scored ? "scored against gold by the evaluator" : "checker view (no gold)"}</span>
      </div>
      {n === 0 ? <div className="muted" style={{ fontSize: 12, padding: "6px 0" }}>No turns yet.</div> : (
        <div className="matrix" style={{ gridTemplateColumns: `180px repeat(${n}, minmax(0, 1fr)) 64px` }}>
          <div className="h" style={{ height: 38 }} />
          {cols.map((k) => (
            <button key={k} className="h" onClick={() => set({ turn: k, att: null })} style={{ height: 38, flexDirection: "column", justifyContent: "center", gap: 0, background: k === t ? "var(--bg)" : "transparent", border: 0, borderBottom: "1px solid var(--ink)", cursor: "pointer", overflow: "hidden" }}>
              <span className="mono" style={{ fontWeight: 600, fontSize: 12 }}>T{k}</span>
              {task.dialogue.turns[k - 1] && ui.mode === "replay" && <span style={{ fontSize: 10.5, color: "var(--ink-2)", whiteSpace: "nowrap" }}>{TYPE_LABEL[task.dialogue.turns[k - 1].type]}</span>}
            </button>
          ))}
          <div className="h" style={{ height: 38, justifyContent: "flex-end", fontSize: 11, color: "var(--ink-2)" }}>{scored ? "Pass" : "Clean"}</div>
          {CONDITIONS.map((c) => [
            <div key={c} style={{ gap: 8 }}>
              <span className="mono" style={{ fontWeight: 600, fontSize: 12, width: 34 }}>{c}</span>
              <span style={{ fontSize: 12, fontWeight: c === ui.cond ? 600 : 400 }}>{CONDITION_NAME[c]}</span>
            </div>,
            ...cols.map((k) => {
              const tr = tracks[c], has = k <= tr.logs.length, v = has ? verdict(tr, k - 1).v : null, st = v ? VERDICT_STYLE[v] : null;
              return (
                <div key={c + k} style={{ justifyContent: "center", background: k === t ? "var(--bg)" : undefined }}>
                  {st ? <span className="dot" title={VERDICT_LABEL[v!]} style={{ background: st.bg, color: st.fg }}><Icon name={st.icon} size={15} /></span>
                    : ctx.pending[c] && k === tr.logs.length + 1 ? <Spinner /> : <span className="muted">·</span>}
                </div>
              );
            }),
            <div key={c + "s"} className="mono" style={{ justifyContent: "flex-end", fontSize: 12 }}>{tracks[c].logs.filter((_, i) => verdict(tracks[c], i).v === "pass").length} / {tracks[c].logs.length}</div>,
          ])}
        </div>
      )}
    </div>
  );
}

export function CellHeader({ ctx, c }: { ctx: Ctx; c: Condition }) {
  const tr = ctx.tracks[c], tc = Math.min(ctx.ui.turn, tr.logs.length), log = tr.logs[tc - 1];
  const v = log ? verdict(tr, tc - 1).v : null, st = v ? VERDICT_STYLE[v] : null, a = log && committedAttempt(log);
  const retries = log ? log.attempts.length - 1 : 0, flags = a ? unsatisfied(a.feedback).length : 0;
  const badge = (title: string, bg: string, fg: string, icon: string, label: string | number, m?: boolean) => (
    <span title={title} className="badge" style={{ background: bg, color: fg, fontWeight: m ? 400 : 600, fontFamily: m ? "var(--mono)" : undefined }}><Icon name={icon} size={14} />{label}</span>
  );
  return (
    <div className="cell-head">
      <span className="mono" style={{ fontWeight: 600, fontSize: 12 }}>{c}</span>
      <span style={{ fontSize: 12, color: "var(--ink-2)", flex: 1, whiteSpace: "nowrap", textAlign: "left" }}>{CONDITION_NAME[c]}{tc < ctx.ui.turn ? ` · at T${tc}` : ""}</span>
      {ctx.pending[c] && <Spinner />}
      {badge("Turn result", st?.bg ?? "#F1F1EE", st?.fg ?? "#4A4A46", st?.icon ?? "remove", v ? VERDICT_LABEL[v] : "Start")}
      {badge("Checker findings", flags ? "#FFF3DC" : "#F1F1EE", flags ? AMBER : "#4A4A46", "warning", flags, true)}
      {badge("Retries", "#F1F1EE", "#4A4A46", "replay", retries, true)}
    </div>
  );
}

/* ---------------------------------------------------------------- timeline */

export function Timeline({ ctx, onPlay }: { ctx: Ctx; onPlay: () => void }) {
  const { ui, set, t, track, pending } = ctx, running = !!pending[ui.cond];
  const nodes = Array.from({ length: track.texts.length + 1 }, (_, i) => i);
  return (
    <footer className="timeline">
      <button className="play" title="Play dialogue" aria-label={ui.playing ? "Pause dialogue" : "Play dialogue"} onClick={onPlay} disabled={track.logs.length === 0}><Icon name={ui.playing ? "pause" : "play_arrow"} size={22} /></button>
      <div className="track">
        {nodes.map((n) => {
          const log = n > 0 ? track.logs[n - 1] : undefined, done = n === 0 || !!log, isRunning = running && n === track.texts.length && !log;
          const v = log ? verdict(track, n - 1).v : null, st = v ? VERDICT_STYLE[v] : null, selN = n === t;
          return (
            <button key={n} className="node" onClick={() => done && set({ turn: n, att: null })} aria-current={selN} style={{ color: selN ? "var(--ink)" : "var(--ink-3)", fontWeight: selN ? 600 : 400 }}>
              <div className="node-mark">
                {log && log.attempts.slice(1).map((_, i) => <span key={i} title="Retry" style={{ width: 3, height: 12, borderRadius: 1, background: "#D64545" }} />)}
                {track.types[n - 1] === "undo" && <Icon name="undo" size={18} color="var(--ink-2)" />}
                <span className="node-dot" style={{ background: n === 0 ? "#1C1C1A" : st ? st.dot : "#fff", border: done ? 0 : isRunning ? "1px solid #1C1C1A" : "1px dashed #B9B9B2", boxShadow: selN ? "0 0 0 2px #fff, 0 0 0 4px #1C1C1A" : "none" }}>
                  {isRunning ? <Spinner /> : n === 0 ? <Icon name="home" size={15} /> : st && <Icon name={st.icon} size={17} />}
                </span>
              </div>
              <div style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 11.5 }}>
                <span className="mono">{n === 0 ? "Start" : `T${n}`}</span>
                {n > 0 && track.types[n - 1] && <span>{TYPE_LABEL[track.types[n - 1]!]}</span>}
              </div>
            </button>
          );
        })}
      </div>
      <div className="legend">
        <div><Icon name="adjust" size={15} color="#2F6FED" />Changed this turn</div>
        <div><Icon name="warning" size={15} color="#B97A16" />Intent not met</div>
        <div><Icon name="block" size={15} color="#D64545" />Collision, bounds, door</div>
        <div><Icon name="change_history" size={15} color="#6B6B66" />Front of object</div>
      </div>
    </footer>
  );
}
