"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { CONDS, attemptCount, frame, sceneObjects, type CondId } from "./model";
import { Room, type Registry } from "./Room";
import { Icon, Seg, Spinner } from "./bits";
import { CellHeader, CompareMatrix, DialoguePanel, InspectorPanel, Timeline, type Ctx, type LabState } from "./panels";
import type { RoomState } from "./RoomView";

const INITIAL: LabState = {
  mode: "ready", screen: "single", turn: 2, att: null, sel: "chair_2", tab: "Checker",
  plan: false, evalOn: false, cond: "B", playing: false, live: false, input: "", loadTurn: 3,
};

export default function Lab() {
  const [s, setS] = useState<LabState>(INITIAL);
  const set = useCallback((p: Partial<LabState>) => setS((prev) => ({ ...prev, ...p })), []);
  const [registry] = useState<Registry>(() => new Map());
  const runTimer = useRef<ReturnType<typeof setTimeout>>(undefined);
  const playTimer = useRef<ReturnType<typeof setInterval>>(undefined);

  useEffect(() => () => { clearTimeout(runTimer.current); clearInterval(playTimer.current); }, []);

  const empty = s.mode === "empty", loading = s.mode === "loading";
  // Displayed turn: 0 = starting layout; while a turn runs the previous one stays on screen.
  const t = empty ? 0 : loading ? s.loadTurn - 1 : s.turn;
  const nAtt = attemptCount(s.cond, t);
  const ai = s.mode === "ready" && s.att != null && s.att < nAtt ? s.att : nAtt - 1;
  const ctx: Ctx = { s, set, t, ai, empty, loading };

  const roomState = (c: CondId, a: number | null, plan: boolean): RoomState => {
    const f = frame(c, t, a).f;
    return {
      objects: sceneObjects(c, t, a).map(({ id, type, x, z, r, status, prev }) => ({ id, type, x, z, r, status, prev })),
      blocked: f === "blocked" ? 1.1 : f === "blocked2" ? 0.95 : 0, near: t > 0 ? [2, 0.45] : null, selected: s.sel, plan,
    };
  };

  const run = () => {
    if (loading) return;
    const next = empty ? 1 : Math.min(4, s.turn + 1);
    set({ mode: "loading", loadTurn: next, turn: next, att: null, input: "" });
    clearTimeout(runTimer.current);
    runTimer.current = setTimeout(() => set({ mode: "ready", turn: next }), 2200);
  };
  const play = () => {
    clearInterval(playTimer.current);
    if (s.playing) return set({ playing: false });
    set({ playing: true, mode: "ready", turn: 1, att: null });
    playTimer.current = setInterval(() => {
      setS((p) => {
        if (p.turn >= 4) { clearInterval(playTimer.current); return { ...p, playing: false }; }
        return { ...p, turn: p.turn + 1, att: null };
      });
    }, 1400);
  };
  const screenshot = () => {
    const url = registry.get("single")?.screenshot();
    if (!url) return;
    const a = document.createElement("a");
    a.href = url; a.download = `office_01-${s.cond}-turn${t}.png`; a.click();
  };

  const ci = CONDS.find((x) => x.id === s.cond)!;
  const caption = useMemo(
    () => (empty ? "office_01 · starting layout" : loading ? `running turn ${s.loadTurn} · ${ci.code}` : `${ci.code} · turn ${t}${nAtt > 1 ? ` · attempt ${ai + 1}/${nAtt}` : ""}`),
    [empty, loading, s.loadTurn, ci.code, t, nAtt, ai],
  );

  return (
    <div className="lab">
      <header className="header">
        <div className="logo"><i />RoomEdit Lab</div>
        <Static label="Room" value="office_01" />
        <Static label="Dialogue" value={empty ? "none" : "chair-correction-04"} />
        <label className="field" style={{ paddingRight: 4 }}>
          <span className="muted">Model</span>
          <select value={s.cond} onChange={(e) => set({ cond: e.target.value as CondId, att: null })}>
            <option value="A">A · Direct</option><option value="AC">A+C · Direct + checker</option>
            <option value="B0">B0 · Typed</option><option value="B">B · Typed + checker</option>
          </select>
        </label>
        <Static label="Seed" value="3" />
        <div style={{ flex: 1 }} />
        <Seg label="Mode" value={s.live ? "live" : "replay"} options={[["replay", "Replay"], ["live", "Live"]]} onChange={(v) => set({ live: v === "live" })} />
        <Seg label="Layout" value={s.screen} options={[["single", "Single"], ["compare", "Compare"]]} onChange={(v) => set({ screen: v })} />
        <button className="switch" role="switch" aria-checked={s.evalOn} onClick={() => set({ evalOn: !s.evalOn })}>
          <span>Evaluator view</span><i />
        </button>
      </header>

      <div className="body">
        <DialoguePanel ctx={ctx} onRun={run} onLoad={() => set({ mode: "ready", turn: 2, att: null })} />

        {s.screen === "single" ? (
          <section className="viewport" aria-label="Single view">
            <Room id="single" registry={registry} state={roomState(s.cond, ai, s.plan)} onPick={(sel) => set({ sel })} />
            <div className="float" style={{ left: 12, top: 12, border: 0, background: "none" }}>
              <Seg small label="Projection" value={s.plan ? "plan" : "3d"} options={[["3d", "3D"], ["plan", "Plan"]]} onChange={(v) => set({ plan: v === "plan" })} />
            </div>
            <div className="float tools">
              <button className="tool on" title="Select" aria-label="Select"><Icon name="arrow_selector_tool" size={18} /></button>
              {([["Move", "open_with"], ["Rotate", "rotate_right"], ["Snap to grid", "grid_4x4"]] as const).map(([title, icon]) => (
                <button key={title} className="tool" title={`${title} (viewer is display only)`} aria-label={title} disabled style={{ opacity: 0.4, cursor: "not-allowed" }}><Icon name={icon} size={18} /></button>
              ))}
              <div style={{ height: 1, background: "var(--line)", margin: "2px 4px" }} />
              <button className="tool" title="Reset camera" aria-label="Reset camera" onClick={() => registry.get("single")?.resetCamera()}><Icon name="center_focus_weak" size={18} /></button>
              <button className="tool" title="Screenshot" aria-label="Screenshot" onClick={screenshot}><Icon name="photo_camera" size={18} /></button>
            </div>
            <div className="float mono" style={{ right: 12, top: 12, height: 30, display: "flex", alignItems: "center", gap: 8, padding: "0 10px", fontSize: 11.5 }}>
              {loading && <Spinner />}<span>{caption}</span>
            </div>
            <div className="muted" style={{ position: "absolute", right: 12, bottom: 12, fontSize: 11 }}>Drag to orbit · click an object to select</div>
          </section>
        ) : (
          <section className="compare" aria-label="Compare view">
            <div className="grid4">
              {CONDS.map((x) => (
                <div key={x.id} className={x.id === s.cond ? "cell on" : "cell"} role="button" tabIndex={0} aria-pressed={x.id === s.cond}
                  onClick={() => set({ cond: x.id, att: null })} onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); set({ cond: x.id, att: null }); } }}>
                  <CellHeader c={x.id} t={t} />
                  <div style={{ flex: 1, minHeight: 0, position: "relative", background: "#FBFBF9" }}>
                    <Room id={x.id} small registry={registry} state={roomState(x.id, null, false)} onPick={(sel) => set({ sel })} />
                  </div>
                </div>
              ))}
            </div>
            <CompareMatrix ctx={ctx} />
          </section>
        )}

        <InspectorPanel ctx={ctx} />
      </div>

      <Timeline ctx={ctx} onPlay={play} />
    </div>
  );
}

function Static({ label, value }: { label: string; value: string }) {
  return (
    <div className="field"><span className="muted">{label}</span><span className="mono">{value}</span><Icon name="expand_more" color="var(--ink-3)" /></div>
  );
}
