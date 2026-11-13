"use client";

import { useEffect, useRef } from "react";
import { RoomView, type RoomState } from "./RoomView";

export type Registry = Map<string, RoomView>;

interface Props {
  id: string;
  registry: Registry;
  state: RoomState;
  small?: boolean;
  onPick: (id: string | null) => void;
}

/** One three.js viewport. Views in the same registry share their orbit camera. */
export function Room({ id, registry, state, small, onPick }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const view = useRef<RoomView | null>(null);
  const pick = useRef(onPick);
  const latest = useRef(state);

  useEffect(() => { pick.current = onPick; });
  useEffect(() => { latest.current = state; view.current?.set(state); }, [state]);

  useEffect(() => {
    const el = host.current;
    if (!el) return;
    const v = new RoomView(el, {
      small,
      onPick: (pid) => pick.current(pid),
      onCam: (a, e) => registry.forEach((other, k) => { if (k !== id) other.setCam(a, e); }),
    });
    view.current = v;
    registry.set(id, v);
    v.set(latest.current);
    return () => { registry.delete(id); v.dispose(); view.current = null; };
  }, [id, registry, small]);

  return <div ref={host} style={{ position: "absolute", inset: 0 }} />;
}
