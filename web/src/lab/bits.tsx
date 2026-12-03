import type { CSSProperties } from "react";

export const GREEN = "#23804F";
export const RED = "#C23A3A";
export const AMBER = "#8A5A0B";

export function Icon({ name, size = 16, color, style }: { name: string; size?: number; color?: string; style?: CSSProperties }) {
  return (
    <span className="icon" aria-hidden="true" style={{ fontSize: size, width: size, height: size, color, ...style }}>
      {name}
    </span>
  );
}

export const Spinner = () => <span className="spinner" role="status" aria-label="Running" />;

// object and door ids look like chair_2, round_table_1, door_1
const ID_RE = /([a-z]+(?:_[a-z]+)*_\d+)/;

/** Text with the selected object's id highlighted. */
export function Ids({ text, sel }: { text: string; sel: string | null }) {
  return (
    <>
      {text.split(ID_RE).filter(Boolean).map((t, i) => (
        <span key={i} className={sel && t === sel ? "hl" : undefined}>{t}</span>
      ))}
    </>
  );
}

export function Seg<T extends string>({ value, options, onChange, small, label, disabled }: { value: T; options: [T, string][]; onChange: (v: T) => void; small?: boolean; label: string; disabled?: boolean }) {
  return (
    <div className={small ? "seg sm" : "seg"} role="group" aria-label={label}>
      {options.map(([v, text]) => (
        <button key={v} aria-pressed={v === value} disabled={disabled} onClick={() => onChange(v)}>{text}</button>
      ))}
    </div>
  );
}
