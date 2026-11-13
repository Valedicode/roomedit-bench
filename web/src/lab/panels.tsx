"use client";

import type { CSSProperties } from "react";
import { CONDS, METRICS, OUT, RUN, TURNS, attemptCount, frame, goldRows, rules, sceneObjects, turnPass, type CondId } from "./model";
import { GREEN, Icon, Ids, RED, Spinner } from "./bits";

export interface LabState {
  mode: "ready" | "empty" | "loading";
  screen: "single" | "compare";
  turn: number;
  att: number | null;
  sel: string | null;
  tab: string;
  plan: boolean;
  evalOn: boolean;
  cond: CondId;
  playing: boolean;
  live: boolean;
  input: string;
  loadTurn: number;
}
/** Derived view of the state shared by every panel. */
export interface Ctx {
  s: LabState;
  set: (p: Partial<LabState>) => void;
  /** displayed turn (0 = starting layout) */
  t: number;
  /** displayed attempt index */
  ai: number;
  empty: boolean;
  loading: boolean;
}
const cond = (c: CondId) => CONDS.find((x) => x.id === c)!;
const mono: CSSProperties = { fontFamily: "var(--mono)" };

/* ---------------------------------------------------------------- dialogue */

export function DialoguePanel({ ctx, onRun, onLoad }: { ctx: Ctx; onRun: () => void; onLoad: () => void }) {
  const { s, set, empty, loading, t, ai } = ctx, ci = cond(s.cond);
  const lastTurn = empty ? 0 : loading ? s.loadTurn : 4;
  const turns = Array.from({ length: lastTurn }, (_, i) => i + 1);
  return (
    <section className="panel" aria-label="Dialogue">
      <div className="panel-head">
        <b>Dialogue</b>
        <span className="mono muted" style={{ fontSize: 11 }}>{ci.code} · {ci.name}</span>
      </div>
      {empty ? (
        <div className="empty">
          <div style={{ width: 40, height: 40, border: "1px dashed #B9B9B2", borderRadius: 8, display: "flex", alignItems: "center", justifyContent: "center" }}><Icon name="forum" size={20} /></div>
          <b>No dialogue loaded</b>
          <div>The room shows its starting layout. Load a recorded dialogue to step through it, or switch to Live and type an instruction.</div>
          <button className="btn-dark" style={{ height: 34, marginTop: 6, fontSize: 13 }} onClick={onLoad}>Load chair-correction-04</button>
        </div>
      ) : (
        <div className="turns">
          {turns.map((n) => {
            const pending = loading && n === s.loadTurn, out = OUT[s.cond][n]!, pass = !RUN[s.cond][n].f, selT = n === s.turn;
            const cur = n === t ? ai : out.length - 1, last = out[out.length - 1], open = selT && !pending;
            return (
              <div key={n} style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                <div className="bubble" onClick={() => !loading && set({ turn: n, att: null })} style={{ boxShadow: selT ? "0 0 0 1.5px #1C1C1A" : "none" }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 6, marginBottom: 3 }}>
                    <span className="mono muted" style={{ fontSize: 11 }}>T{n}</span>
                    <span className="tag">{TURNS[n][1]}</span>
                  </div>
                  {TURNS[n][0]}
                </div>
                <div className="card" style={{ borderColor: selT ? "#1C1C1A" : undefined }}>
                  <button className="card-head" aria-expanded={open} onClick={() => !loading && set({ turn: n, att: null })}>
                    {pending ? <Spinner /> : <Icon name={pass ? "check_circle" : "cancel"} color={pass ? GREEN : RED} />}
                    <span className="pv">{pending ? "Running attempt 1…" : last.lines[last.lines.length - 1]}</span>
                    <span className="muted" style={{ fontSize: 11, flex: "none" }}>{pending ? cond(s.cond).code : out.length > 1 ? `${out.length} attempts` : "1 attempt"}</span>
                    <Icon name={open ? "expand_less" : "expand_more"} color="var(--ink-3)" />
                  </button>
                  {open && (
                    <div className="attempts">
                      {out.map((o, i) => {
                        const ok = i === out.length - 1 ? pass : false, on = i === cur;
                        return (
                          <div key={i} className={on ? "attempt on" : "attempt"} onClick={(e) => { e.stopPropagation(); set({ turn: n, att: i }); }}>
                            <div style={{ display: "flex", alignItems: "center", gap: 5, marginBottom: 5 }}>
                              <span style={{ fontSize: 11, fontWeight: 600 }}>{out.length > 1 ? `Attempt ${i + 1}` : "Output"}</span>
                              <Icon name={ok ? "check_circle" : "cancel"} size={15} color={ok ? GREEN : RED} />
                              <span style={{ flex: 1 }} />
                              <span className="muted" style={{ fontSize: 10.5 }}>{on ? "shown in room" : "click to view"}</span>
                            </div>
                            {o.lines.map((l, k) => <div key={k} className="code"><Ids text={l} sel={s.sel} /></div>)}
                            {o.note && <div className="note"><span style={{ flex: "none" }}>checker:</span><span>{o.note}</span></div>}
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}
      <div className="composer">
        <input
          value={s.input}
          onChange={(e) => set({ input: e.target.value })}
          disabled={!s.live}
          aria-label="Instruction"
          placeholder={s.live ? 'Type an instruction, e.g. "Put the lamp next to the shelf"' : "Replay mode. Switch to Live to type an instruction"}
        />
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
          <span className="muted" style={{ fontSize: 11.5 }}>
            {loading ? `Running turn ${s.loadTurn}…` : s.live ? `Runs on ${ci.code}` : empty ? "Replay: runs turn 1" : "Replay: runs the next recorded turn"}
          </span>
          <button className="btn-dark" onClick={onRun} disabled={loading}><Icon name="play_arrow" />Run turn</button>
        </div>
      </div>
    </section>
  );
}

/* --------------------------------------------------------------- inspector */

export function InspectorPanel({ ctx }: { ctx: Ctx }) {
  const { s, set, empty, loading, t, ai } = ctx, c = s.cond, ci = cond(c), fr = frameOf(ctx);
  const names = ["Checker", "Scene", ...(s.evalOn ? ["Gold"] : []), "Metrics"];
  const tab = names.includes(s.tab) ? s.tab : "Checker";
  const rs = t > 0 ? rules(t, fr.f) : [], nPass = rs.filter((r) => r.ok).length, nAtt = attemptCount(c, t);
  const selIn = (str: string) => !!s.sel && str.includes(s.sel);
  const note = loading ? `Turn ${s.loadTurn} is running. Showing turn ${t} until it finishes.`
    : tab === "Checker" ? `${nPass} of ${rs.length} rules pass · turn ${t}${nAtt > 1 ? ` · attempt ${ai + 1}` : ""}`
    : tab === "Metrics" ? `${ci.code} ${ci.name} · whole dialogue · seed 3` : `${ci.code} ${ci.name} · turn ${t}`;
  return (
    <section className="panel" aria-label="Inspector">
      <div className="tabs" role="tablist">
        {names.map((n) => <button key={n} role="tab" aria-selected={n === tab} onClick={() => set({ tab: n })}>{n}</button>)}
      </div>
      {empty ? (
        <div className="empty">Checker results, scene changes and metrics appear after the first turn runs.</div>
      ) : (
        <div style={{ flex: 1, minHeight: 0, overflow: "auto", display: "flex", flexDirection: "column" }}>
          <div className="muted" style={{ display: "flex", alignItems: "center", gap: 6, padding: "10px 14px 8px", fontSize: 11.5 }}>
            {loading && <Spinner />}<span>{note}</span>
          </div>
          {tab === "Checker" && rs.map((r, i) => (
            <div key={i} className={selIn(r.rule) ? "row sel" : "row"}>
              <Icon name={r.ok ? "check_circle" : "cancel"} size={17} color={r.ok ? GREEN : RED} style={{ marginTop: 1 }} />
              <div style={{ minWidth: 0, flex: 1 }}>
                <div className="code" style={{ fontSize: 12, fontWeight: 500, lineHeight: "inherit" }}><Ids text={r.rule} sel={s.sel} /></div>
                <div style={{ ...mono, fontSize: 11.5, marginTop: 2, color: r.ok ? "var(--ink-2)" : "#B23232" }}>{r.val}</div>
                {r.hint && <div style={{ fontSize: 12, color: "var(--ink-2)", marginTop: 3, textWrap: "pretty" }}>{r.hint}</div>}
              </div>
            </div>
          ))}
          {tab === "Scene" && <SceneTable ctx={ctx} />}
          {tab === "Gold" && t > 0 && (
            <div>
              {goldRows(t, fr.f).map((g, i) => {
                const col = { edit: ["#2F6FED", "#1B4FC4"], preserve: ["#B9B9B2", "#4A4A46"], forbid: ["#D64545", "#B23232"] }[g.tag];
                return (
                  <div key={i} className={selIn(g.rule) ? "row sel" : "row"} style={{ alignItems: "center" }}>
                    <Icon name={g.ok ? "check_circle" : "cancel"} size={17} color={g.ok ? GREEN : RED} />
                    <span className="gold-tag" style={{ borderColor: col[0], color: col[1] }}>{g.tag}</span>
                    <div className="code" style={{ fontSize: 12, lineHeight: "inherit", minWidth: 0 }}><Ids text={g.rule} sel={s.sel} /></div>
                  </div>
                );
              })}
              <div className="muted" style={{ padding: "10px 14px", borderTop: "1px solid var(--line-soft)", fontSize: 11.5, textWrap: "pretty" }}>
                Gold constraints are hidden from the model and the checker. They are only used for scoring.
              </div>
            </div>
          )}
          {tab === "Metrics" && <MetricsGrid c={c} />}
        </div>
      )}
    </section>
  );
}

const frameOf = ({ s, t, ai }: Ctx) => frame(s.cond, t, ai);

function SceneTable({ ctx }: { ctx: Ctx }) {
  const { s, set, t, ai } = ctx, f2 = (v: number) => v.toFixed(2);
  const rows = [...sceneObjects(s.cond, t, ai), { id: "door_1", x: 4.15, z: 0, r: 0, w: 0.9, d: 0.04, delta: 0 }];
  return (
    <div style={{ padding: "0 8px 8px" }}>
      <div className="scene">
        {["id", "x", "z", "rot", "w", "d", "Δ m"].map((h) => <div key={h} className="h">{h}</div>)}
        {rows.map((o) => {
          const sel = o.id === s.sel, moved = o.delta > 0.05, cls = sel ? "sel" : moved ? "moved" : undefined;
          const click = () => set({ sel: o.id });
          const cell = (k: string, v: string, st?: CSSProperties) => <div key={k} className={cls} onClick={click} style={{ cursor: "pointer", ...st }}>{v}</div>;
          return [
            cell("id", o.id, { fontWeight: sel ? 600 : 400, color: sel ? "#1B4FC4" : undefined }), cell("x", f2(o.x)), cell("z", f2(o.z)), cell("r", `${o.r}°`),
            cell("w", f2(o.w), { color: "var(--ink-3)" }), cell("d", f2(o.d), { color: "var(--ink-3)" }),
            cell("dl", moved ? `+${f2(o.delta)}` : "0.00", { fontWeight: moved ? 600 : 400, color: moved ? "#8A5A0B" : "var(--ink-3)" }),
          ];
        })}
      </div>
      <div className="muted" style={{ display: "flex", alignItems: "center", gap: 6, padding: "10px 6px 0", fontSize: 11.5 }}>
        <span style={{ width: 10, height: 10, background: "#FFF3DC", border: "1px solid #E8A33D", borderRadius: 2 }} />
        Moved more than the 0.05 m threshold this turn
      </div>
    </div>
  );
}

function MetricsGrid({ c }: { c: CondId }) {
  const M = METRICS[c];
  const items = [
    ["Success", M[0], "turns passing gold", M[0] === "4 / 4" ? GREEN : undefined], ["Unintended-change rate", M[1], "lower is better", M[1] === "0.00" ? undefined : "#8A5A0B"],
    ["Preservation rate", M[2], "higher is better"], ["Tokens", M[3], "prompt + output"], ["Seconds", M[4], "model + checker"], ["Cost", M[5], "per dialogue"],
  ] as [string, string, string, string | undefined][];
  return (
    <div className="metrics">
      {items.map(([label, val, sub, fg]) => (
        <div key={label} className="metric">
          <div className="muted" style={{ fontSize: 11.5 }}>{label}</div>
          <div style={{ ...mono, fontSize: 22, fontWeight: 500, marginTop: 2, color: fg }}>{val}</div>
          <div className="mono muted" style={{ fontSize: 11, marginTop: 2 }}>{sub}</div>
        </div>
      ))}
    </div>
  );
}

/* ----------------------------------------------------------------- compare */

export function CompareMatrix({ ctx }: { ctx: Ctx }) {
  const { s, t, empty } = ctx, sel = (n: number) => !empty && n === t;
  return (
    <div className="matrix-wrap">
      <div style={{ display: "flex", alignItems: "baseline", justifyContent: "space-between", marginBottom: 6 }}>
        <b>Turn success by condition</b>
        <span className="muted" style={{ fontSize: 11 }}>office_01 · chair-correction-04 · seed 3 · scored against gold constraints</span>
      </div>
      <div className="matrix">
        <div className="h" />
        {[1, 2, 3, 4].map((n) => (
          <div key={n} className="h" style={{ justifyContent: "center", gap: 6, background: sel(n) ? "var(--bg)" : undefined }}>
            <span className="mono" style={{ fontWeight: 600, fontSize: 12 }}>T{n}</span><span style={{ fontSize: 11, color: "var(--ink-2)" }}>{TURNS[n][1]}</span>
          </div>
        ))}
        <div className="h" style={{ justifyContent: "flex-end", fontSize: 11, color: "var(--ink-2)" }}>Success</div>
        {CONDS.map((x) => [
          <div key={x.id} style={{ gap: 8 }}>
            <span className="mono" style={{ fontWeight: 600, fontSize: 12, width: 28 }}>{x.code}</span>
            <span style={{ fontSize: 12, fontWeight: x.id === s.cond ? 600 : 400 }}>{x.name}</span>
          </div>,
          ...[1, 2, 3, 4].map((n) => {
            const p = turnPass(x.id, n);
            return (
              <div key={x.id + n} style={{ justifyContent: "center", background: sel(n) ? "var(--bg)" : undefined }}>
                <span className="dot" style={{ background: p ? "#E6F4EC" : "#FBE9E9", color: p ? GREEN : RED }}><Icon name={p ? "check" : "close"} size={15} style={{ fontWeight: 600 }} /></span>
              </div>
            );
          }),
          <div key={x.id + "s"} className="mono" style={{ justifyContent: "flex-end", fontSize: 12 }}>{[1, 2, 3, 4].filter((n) => turnPass(x.id, n)).length} / 4</div>,
        ])}
      </div>
    </div>
  );
}

export function CellHeader({ c, t }: { c: CondId; t: number }) {
  const x = cond(c), fx = RUN[c][t], pass = !fx.f;
  const un = Object.values(fx.st ?? {}).filter((v) => v === "unintended").length, retries = t > 0 ? OUT[c][t]!.length - 1 : 0;
  const badge = (title: string, bg: string, fg: string, icon: string, label: string | number, m?: boolean) => (
    <span title={title} className="badge" style={{ background: bg, color: fg, fontWeight: m ? 400 : 600, fontFamily: m ? "var(--mono)" : undefined }}><Icon name={icon} size={14} />{label}</span>
  );
  return (
    <div className="cell-head">
      <span className="mono" style={{ fontWeight: 600, fontSize: 12 }}>{x.code}</span>
      <span style={{ fontSize: 12, color: "var(--ink-2)", flex: 1, whiteSpace: "nowrap", textAlign: "left" }}>{x.name}</span>
      {badge("Turn result", t === 0 ? "#F1F1EE" : pass ? "#E6F4EC" : "#FBE9E9", t === 0 ? "#4A4A46" : pass ? GREEN : RED, t === 0 ? "remove" : pass ? "check" : "close", t === 0 ? "Start" : pass ? "Pass" : "Fail")}
      {badge("Unintended changes", un ? "#FFF3DC" : "#F1F1EE", un ? "#8A5A0B" : "#4A4A46", "warning", un, true)}
      {badge("Retries", "#F1F1EE", "#4A4A46", "replay", retries, true)}
    </div>
  );
}

/* ---------------------------------------------------------------- timeline */

export function Timeline({ ctx, onPlay }: { ctx: Ctx; onPlay: () => void }) {
  const { s, set, empty, loading } = ctx, c = s.cond;
  return (
    <footer className="timeline">
      <button className="play" title="Play dialogue" aria-label={s.playing ? "Pause dialogue" : "Play dialogue"} onClick={onPlay}><Icon name={s.playing ? "pause" : "play_arrow"} size={22} /></button>
      <div className="track">
        {empty && <div className="muted" style={{ position: "relative", margin: "13px auto 0", padding: "0 12px", background: "#fff", fontSize: 12, alignSelf: "flex-start" }}>No turns yet</div>}
        {!empty && [1, 2, 3, 4].map((n) => {
          const running = loading && n === s.loadTurn, future = loading && n > s.loadTurn, done = !running && !future, pass = turnPass(c, n), selN = n === s.turn;
          return (
            <button key={n} className="node" onClick={() => done && !loading && set({ turn: n, att: null })} aria-current={selN} style={{ color: selN ? "var(--ink)" : "var(--ink-3)", fontWeight: selN ? 600 : 400 }}>
              <div className="node-mark">
                {done && OUT[c][n]!.slice(1).map((_, i) => <span key={i} title="Failed attempt" style={{ width: 3, height: 12, borderRadius: 1, background: "#D64545" }} />)}
                {n === 4 && <Icon name="undo" size={18} color="var(--ink-2)" />}
                <span className="node-dot" style={{ background: done ? (pass ? "#3BB273" : "#D64545") : "#fff", border: done ? 0 : future ? "1px dashed #B9B9B2" : "1px solid #1C1C1A", boxShadow: selN ? "0 0 0 2px #fff, 0 0 0 4px #1C1C1A" : "none" }}>
                  {running ? <Spinner /> : done && <Icon name={pass ? "check" : "close"} size={17} />}
                </span>
              </div>
              <div style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 11.5 }}><span className="mono">T{n}</span><span>{TURNS[n][1]}</span></div>
            </button>
          );
        })}
      </div>
      <div className="legend">
        <div><Icon name="adjust" size={15} color="#2F6FED" />Edited target</div>
        <div><Icon name="warning" size={15} color="#B97A16" />Unintended change</div>
        <div><Icon name="block" size={15} color="#D64545" />Violation (hatched)</div>
        <div><Icon name="directions_walk" size={15} color="#23804F" />Path from door</div>
      </div>
    </footer>
  );
}
