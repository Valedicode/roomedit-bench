import type { CSSProperties } from "react";
import { splitIds } from "./model";

export const GREEN = "#23804F";
export const RED = "#C23A3A";

export function Icon({ name, size = 16, color, style }: { name: string; size?: number; color?: string; style?: CSSProperties }) {
  return (
    <span className="icon" aria-hidden="true" style={{ fontSize: size, width: size, height: size, color, ...style }}>
      {name}
    </span>
  );
}

export const Spinner = () => <span className="spinner" role="status" aria-label="Running" />;

/** Text with the selected object's id highlighted. */
export function Ids({ text, sel }: { text: string; sel: string | null }) {
  return (
    <>
      {splitIds(text, sel).map((p, i) => (
        <span key={i} className={p.hl ? "hl" : undefined}>{p.t}</span>
      ))}
    </>
  );
}

export function Seg<T extends string>({ value, options, onChange, small, label }: { value: T; options: [T, string][]; onChange: (v: T) => void; small?: boolean; label: string }) {
  return (
    <div className={small ? "seg sm" : "seg"} role="group" aria-label={label}>
      {options.map(([v, text]) => (
        <button key={v} aria-pressed={v === value} onClick={() => onChange(v)}>{text}</button>
      ))}
    </div>
  );
}
