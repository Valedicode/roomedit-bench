"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { CatalogueEntry, Room as RoomSpec, Task, TurnLog } from "@/types/generated";
import { api, CONDITIONS, CONDITION_NAME, STATIC, type CellSummary, type Condition, type Health, type RunSummary, type ScoreRow, type TaskSummary } from "./api";
import { Room, type Registry } from "./Room";
import { Icon, Seg, Spinner } from "./bits";
import { CellHeader, CompareMatrix, DialoguePanel, InspectorPanel, Timeline, type Ctx, type UI } from "./panels";
import type { RoomState } from "./RoomView";
import { blockedDoors, objectsAt, type Track } from "./track";

const INITIAL: UI = {
  mode: "replay", layout: "single", cond: "B", turn: 0, att: null, sel: null, tab: "Checker",
  plan: false, input: "", playing: false, liveAll: false,
};

/** A live session per condition, created on its first turn. */
interface Live { sid: string | null; texts: string[]; logs: TurnLog[] }
type LiveMap = Record<Condition, Live>;
const SANDBOX_ROOM: RoomSpec = { id: "sandbox", width: 5, depth: 4, doors: [{ id: "door_1", wall: "south", offset: 2.5, width: 0.9 }] };
/** The sandbox as a task: an empty room of the user's own, any category can be added. */
const sandboxTask = (room: RoomSpec, catalogue: CatalogueEntry[]): Task => ({
  room, scene: { room_id: room.id, objects: [], version: 0 }, catalogue,
  dialogue: { id: "sandbox", room_id: room.id, split: "live", turns: [] },
});
const emptyLive = (): LiveMap => ({ A: { sid: null, texts: [], logs: [] }, "A+C": { sid: null, texts: [], logs: [] }, B0: { sid: null, texts: [], logs: [] }, B: { sid: null, texts: [], logs: [] } });

export default function Lab() {
  const [ui, setUI] = useState<UI>(INITIAL);
  const set = useCallback((p: Partial<UI>) => setUI((prev) => ({ ...prev, ...p })), []);
  const [registry] = useState<Registry>(() => new Map());
  const playTimer = useRef<ReturnType<typeof setInterval>>(undefined);
  // bumped when the live sessions are discarded; replies that arrive later are dropped
  const [gen, setGen] = useState(0);
  const genRef = useRef(0);
  useEffect(() => { genRef.current = gen; }, [gen]);

  const [health, setHealth] = useState<Health | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tasks, setTasks] = useState<TaskSummary[]>([]);
  const [dialogueId, setDialogueId] = useState<string | null>(null);
  const [task, setTask] = useState<Task | null>(null);
  // replay
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [runId, setRunId] = useState<string | null>(null);
  const [cells, setCells] = useState<CellSummary[]>([]);
  const [seed, setSeed] = useState(1);
  const [model, setModel] = useState<string | null>(null);
  const [recorded, setRecorded] = useState<{ key: string; logs: Partial<Record<Condition, TurnLog[]>>; scores: ScoreRow[] } | null>(null);
  // live
  const [live, setLive] = useState<LiveMap>(emptyLive);
  const [pending, setPending] = useState<Partial<Record<Condition, string>>>({});
  const [sandbox, setSandbox] = useState(false);
  const [sbRoom, setSbRoom] = useState<RoomSpec>(SANDBOX_ROOM);
  const [fullCat, setFullCat] = useState(false);
  const [catalogue, setCatalogue] = useState<CatalogueEntry[]>([]);

  useEffect(() => () => clearInterval(playTimer.current), []);

  // ---------------------------------------------------------------- loading
  useEffect(() => {
    // a view can be linked: ?dialogue=&run=&seed=&cond=&turn=&layout=compare&mode=live&sandbox=1
    const q = new URLSearchParams(window.location.search), cond = q.get("cond") as Condition | null;
    Promise.all([api.health(), api.tasks(), api.runs(), api.catalogue()]).then(([h, ts, rs, cat]) => {
      setCatalogue(cat);
      if (q.get("sandbox") === "1") setSandbox(true);
      setUI((p) => ({
        ...p, mode: q.get("mode") === "live" && !STATIC ? "live" : p.mode, layout: q.get("layout") === "compare" ? "compare" : p.layout,
        cond: cond && CONDITIONS.includes(cond) ? cond : p.cond, turn: Number(q.get("turn")) || 0,
      }));
      if (q.get("seed")) setSeed(Number(q.get("seed")));
      setHealth(h); setTasks(ts); setRuns(rs);
      const run = rs.find((r) => r.run_id === q.get("run")) ?? rs.find((r) => r.run_id === "test-flash")
        ?? rs.find((r) => r.run_id === "pilot-3") ?? rs[rs.length - 1];
      setRunId(run?.run_id ?? null);
      const want = ts.find((x) => x.dialogue_id === q.get("dialogue"));
      if (want) setDialogueId(want.dialogue_id);
      else if (!run) setDialogueId(ts[0]?.dialogue_id ?? null);
    }).catch((e: Error) => setError(e.message));
  }, []);

  useEffect(() => {
    if (!runId) return;
    api.cells(runId).then((cs) => {
      setCells(cs);
      setDialogueId((cur) => cur ?? cs[0]?.dialogue_id ?? null);
    }).catch((e: Error) => setError(e.message));
  }, [runId]);

  useEffect(() => {
    if (!dialogueId) return;
    api.task(dialogueId).then((t) => { setGen((g) => g + 1); setTask(t); setLive(emptyLive()); setPending({}); set({ att: null, sel: null }); })
      .catch((e: Error) => setError(e.message));
  }, [dialogueId, set]);

  // cells of this run for the chosen dialogue: which models and seeds exist
  const here = useMemo(() => cells.filter((c) => c.dialogue_id === dialogueId), [cells, dialogueId]);
  const models = useMemo(() => [...new Set(here.map((c) => c.model))], [here]);
  const seeds = useMemo(() => [...new Set(here.filter((c) => c.model === (model ?? models[0])).map((c) => c.seed))].sort((a, b) => a - b), [here, model, models]);
  const activeModel = model && models.includes(model) ? model : models[0] ?? null;
  const activeSeed = seeds.includes(seed) ? seed : seeds[0] ?? 1;
  const replayKey = `${runId}|${dialogueId}|${activeModel}|${activeSeed}`;

  useEffect(() => {
    if (ui.mode !== "replay" || !runId || !dialogueId || !activeModel) return;
    const want = here.filter((c) => c.model === activeModel && c.seed === activeSeed);
    let stale = false;
    Promise.all([
      Promise.all(want.map((c) => api.cell(runId, c.cell).then((logs) => [c.condition, logs] as const))),
      api.scores(runId, dialogueId),
    ]).then(([pairs, scores]) => {
      if (stale) return;
      setRecorded({ key: replayKey, logs: Object.fromEntries(pairs), scores });
      setUI((p) => ({ ...p, turn: Math.min(p.turn, Math.max(0, ...pairs.map(([, l]) => l.length))), att: null }));
    }).catch((e: Error) => setError(e.message));
    return () => { stale = true; };
  }, [ui.mode, runId, dialogueId, activeModel, activeSeed, here, replayKey]);

  // ---------------------------------------------------------------- tracks
  const liveTask = useMemo(() => (sandbox ? sandboxTask(sbRoom, catalogue) : task && fullCat ? { ...task, catalogue } : task), [sandbox, sbRoom, catalogue, task, fullCat]);
  const shownTask = ui.mode === "live" ? liveTask : task;

  const tracks = useMemo(() => {
    const out = {} as Record<Condition, Track>;
    const task = shownTask;
    if (!task) return null;
    for (const c of CONDITIONS) {
      if (ui.mode === "replay") {
        const logs = recorded?.key === replayKey ? recorded.logs[c] ?? [] : [];
        const scores = recorded?.key === replayKey ? recorded.scores : [];
        const row = (i: number) => scores.find((r) => r.condition === c && r.seed === String(activeSeed) && r.turn_idx === String(i) && sameModel(r.model, activeModel));
        out[c] = {
          condition: c, room: task.room, scenes: [task.scene, ...logs.map((l) => l.scene_after)],
          texts: task.dialogue.turns.map((t) => t.text), types: task.dialogue.turns.map((t) => t.type), logs, scores: logs.map((_, i) => row(i)),
        };
      } else {
        const L = live[c], p = pending[c];
        out[c] = {
          condition: c, room: task.room, scenes: [task.scene, ...L.logs.map((l) => l.scene_after)],
          texts: p ? [...L.texts, p] : L.texts, types: [], logs: L.logs, scores: [],
        };
      }
    }
    return out;
  }, [shownTask, ui.mode, recorded, replayKey, activeModel, activeSeed, live, pending]);

  const track = tracks?.[ui.cond] ?? null;
  const last = track ? track.logs.length : 0;
  const t = Math.min(ui.turn, last);

  // ---------------------------------------------------------------- actions
  const send = async () => {
    const text = ui.input.trim();
    if (!text || !liveTask || ui.mode !== "live") return;
    const conds = (ui.layout === "compare" || ui.liveAll ? CONDITIONS : [ui.cond]).filter((c) => !pending[c]);
    if (!conds.length) return;
    set({ input: "" }); setError(null);
    setPending((p) => ({ ...p, ...Object.fromEntries(conds.map((c) => [c, text])) }));
    const mine = genRef.current;
    await Promise.all(conds.map(async (c) => {
      try {
        let sid = live[c].sid;
        if (!sid) sid = (await api.startLive(sandbox ? { room: sbRoom, condition: c } : { dialogue_id: liveTask.dialogue.id, full_catalogue: fullCat, condition: c })).session_id;
        const log = await api.liveTurn(sid, text);
        if (mine !== genRef.current) return;
        setLive((m) => ({ ...m, [c]: { sid, texts: [...m[c].texts, text], logs: [...m[c].logs, log] } }));
        setUI((p) => (p.cond === c ? { ...p, turn: log.turn_idx + 1, att: null } : p));
      } catch (e) {
        if (mine === genRef.current) setError(`${c}: ${(e as Error).message}`);
      } finally {
        if (mine === genRef.current) setPending((p) => { const q = { ...p }; delete q[c]; return q; });
      }
    }));
  };

  const resetLive = useCallback(() => { setGen((g) => g + 1); setLive(emptyLive()); setPending({}); set({ turn: 0, att: null }); setError(null); }, [set]);
  const liveStarted = CONDITIONS.some((c) => live[c].logs.length > 0 || !!pending[c]);
  // change how live sessions start; the current sessions are discarded
  const changeSandbox = useCallback((v: boolean) => { resetLive(); setSandbox(v); }, [resetLive]);
  const changeRoom = useCallback((r: RoomSpec) => { resetLive(); setSbRoom(r); }, [resetLive]);
  const changeFullCat = useCallback((v: boolean) => { resetLive(); setFullCat(v); }, [resetLive]);
  const setup = useMemo(() => ({
    sandbox, room: sbRoom, fullCat, catalogue, locked: liveStarted,
    setSandbox: changeSandbox, setRoom: changeRoom, setFullCat: changeFullCat,
  }), [sandbox, sbRoom, fullCat, catalogue, liveStarted, changeSandbox, changeRoom, changeFullCat]);

  const play = () => {
    clearInterval(playTimer.current);
    if (ui.playing) return set({ playing: false });
    set({ playing: true, turn: 0, att: null });
    playTimer.current = setInterval(() => {
      setUI((p) => {
        if (p.turn >= last) { clearInterval(playTimer.current); return { ...p, playing: false }; }
        return { ...p, turn: p.turn + 1, att: null };
      });
    }, 1400);
  };

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement)?.tagName === "INPUT" || (e.target as HTMLElement)?.tagName === "SELECT") return;
      if (e.key === "ArrowRight") setUI((p) => ({ ...p, turn: Math.min(last, p.turn + 1), att: null }));
      if (e.key === "ArrowLeft") setUI((p) => ({ ...p, turn: Math.max(0, Math.min(last, p.turn) - 1), att: null }));
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [last]);

  const screenshot = () => {
    const url = registry.get("single")?.screenshot();
    if (!url || !task) return;
    const a = document.createElement("a");
    a.href = url; a.download = `${shownTask?.dialogue.id ?? task.dialogue.id}-${ui.cond}-turn${t}.png`; a.click();
  };

  const roomState = (tr: Track): RoomState => {
    const tc = Math.min(ui.turn, tr.logs.length);
    return { room: tr.room, objects: objectsAt(tr, tc), selected: ui.sel, plan: ui.layout === "single" && ui.plan, blockedDoors: blockedDoors(tr, tc) };
  };

  const ctx: Ctx | null = track && shownTask ? { ui, set, t, track, tracks: tracks!, task: shownTask, pending, mode: ui.mode, backend: health?.backend ?? null, setup } : null;
  const busy = !!pending[ui.cond];
  const caption = !track ? "" : busy ? `running turn ${track.logs.length + 1} · ${ui.cond}` : t === 0 ? `${shownTask?.room.id} · ${shownTask?.room.width} × ${shownTask?.room.depth} m · start` : `${ui.cond} · turn ${t}`;
  const dev = tasks.filter((x) => x.split === "dev"), test = tasks.filter((x) => x.split !== "dev");
  const recordedHere = new Set(cells.map((c) => c.dialogue_id));

  return (
    <div className="lab">
      <header className="header">
        <div className="logo"><i />RoomEdit Lab</div>
        {ui.mode === "live" && sandbox ? (
          <div className="field"><span className="muted">Room</span><span className="mono">sandbox · {sbRoom.width} × {sbRoom.depth} m</span></div>
        ) : (
        <label className="field">
          <span className="muted">Dialogue</span>
          <select value={dialogueId ?? ""} onChange={(e) => { setDialogueId(e.target.value); set({ turn: 0, att: null, sel: null }); }}>
            {[["dev", dev], ["test", test]].map(([name, list]) => (list as TaskSummary[]).length > 0 && (
              <optgroup key={name as string} label={name as string}>
                {(list as TaskSummary[]).map((x) => (
                  <option key={x.dialogue_id} value={x.dialogue_id}>
                    {x.dialogue_id} · {x.n_turns} turns{ui.mode === "replay" && !recordedHere.has(x.dialogue_id) ? " · not in run" : ""}
                  </option>
                ))}
              </optgroup>
            ))}
          </select>
        </label>
        )}
        {!STATIC && <Seg label="Mode" value={ui.mode} options={[["replay", "Replay"], ["live", "Live"]]} onChange={(v) => set({ mode: v, turn: 0, att: null, playing: false })} />}
        {ui.mode === "replay" ? (
          <>
            <label className="field">
              <span className="muted">Run</span>
              <select value={runId ?? ""} onChange={(e) => setRunId(e.target.value)}>
                {runs.map((r) => <option key={r.run_id} value={r.run_id}>{r.run_id}</option>)}
              </select>
            </label>
            {models.length > 1 && (
              <label className="field">
                <span className="muted">Model</span>
                <select value={activeModel ?? ""} onChange={(e) => setModel(e.target.value)}>
                  {models.map((m) => <option key={m} value={m}>{m}</option>)}
                </select>
              </label>
            )}
            <label className="field">
              <span className="muted">Seed</span>
              <select value={activeSeed} onChange={(e) => setSeed(Number(e.target.value))} disabled={!seeds.length}>
                {seeds.map((s) => <option key={s} value={s}>{s}</option>)}
              </select>
            </label>
          </>
        ) : (
          <>
          <Seg label="Room" value={sandbox ? "sandbox" : "task"} options={[["task", "Task room"], ["sandbox", "Sandbox"]]} onChange={(v) => setup.setSandbox(v === "sandbox")} />
          <div className="field" title="The live backend is chosen when the API starts (C5_DEMO_BACKEND)">
            <span className="muted">Model</span>
            <span className="mono">{health?.backend === "openrouter" ? "deepseek-v4-flash" : "offline fake"}</span>
            <button className="tool" style={{ width: 24, height: 24 }} title="Start over from the starting layout" aria-label="New session" onClick={resetLive}><Icon name="restart_alt" size={16} /></button>
          </div>
          </>
        )}
        <div style={{ flex: 1 }} />
        {ui.layout === "single" && (
          <label className="field">
            <span className="muted">Condition</span>
            <select value={ui.cond} onChange={(e) => set({ cond: e.target.value as Condition, att: null })}>
              {CONDITIONS.map((c) => <option key={c} value={c}>{c} · {CONDITION_NAME[c]}</option>)}
            </select>
          </label>
        )}
        <Seg label="Layout" value={ui.layout} options={[["single", "Single"], ["compare", "Compare"]]} onChange={(v) => set({ layout: v })} />
      </header>

      {error && (
        <div className="banner" role="alert">
          <Icon name="error" size={16} /><span style={{ flex: 1 }}>{error}</span>
          <button className="tool" style={{ width: 24, height: 24 }} aria-label="Dismiss" onClick={() => setError(null)}><Icon name="close" size={16} /></button>
        </div>
      )}

      {!ctx ? (
        <div className="body"><div className="empty">{error ? "Nothing to show yet." : <><Spinner />Loading…</>}</div></div>
      ) : (
        <div className="body">
          <DialoguePanel ctx={ctx} onSend={send} />

          {ui.layout === "single" ? (
            <section className="viewport" aria-label="Single view">
              <Room id="single" registry={registry} state={roomState(ctx.track)} onPick={(sel) => set({ sel })} />
              <div className="float" style={{ left: 12, top: 12, border: 0, background: "none" }}>
                <Seg small label="Projection" value={ui.plan ? "plan" : "3d"} options={[["3d", "3D"], ["plan", "Plan"]]} onChange={(v) => set({ plan: v === "plan" })} />
              </div>
              <div className="float tools">
                <button className="tool" title="Reset camera" aria-label="Reset camera" onClick={() => registry.get("single")?.resetCamera()}><Icon name="center_focus_weak" size={18} /></button>
                <button className="tool" title="Screenshot" aria-label="Screenshot" onClick={screenshot}><Icon name="photo_camera" size={18} /></button>
              </div>
              <div className="float mono" style={{ right: 12, top: 12, height: 30, display: "flex", alignItems: "center", gap: 8, padding: "0 10px", fontSize: 11.5 }}>
                {busy && <Spinner />}<span>{caption}</span>
              </div>
              <div className="muted" style={{ position: "absolute", right: 12, bottom: 12, fontSize: 11 }}>Drag to orbit · click an object to select · ←/→ step turns</div>
            </section>
          ) : (
            <section className="compare" aria-label="Compare view">
              <div className="grid4">
                {CONDITIONS.map((c) => (
                  <div key={c} className={c === ui.cond ? "cell on" : "cell"} role="button" tabIndex={0} aria-pressed={c === ui.cond}
                    onClick={() => set({ cond: c, att: null })} onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); set({ cond: c, att: null }); } }}>
                    <CellHeader ctx={ctx} c={c} />
                    <div style={{ flex: 1, minHeight: 0, position: "relative", background: "#FBFBF9" }}>
                      <Room id={c} small registry={registry} state={roomState(ctx.tracks[c])} onPick={(sel) => set({ sel })} />
                    </div>
                  </div>
                ))}
              </div>
              <CompareMatrix ctx={ctx} />
            </section>
          )}

          <InspectorPanel ctx={ctx} />
        </div>
      )}

      {ctx && <Timeline ctx={ctx} onPlay={play} />}
    </div>
  );
}

/** scores.csv holds the model slug; cell names hold it with "/" replaced by "-". */
function sameModel(slug: string, cellModel: string | null) {
  return !!cellModel && slug.replace(/[^A-Za-z0-9_.+-]/g, "-") === cellModel;
}
