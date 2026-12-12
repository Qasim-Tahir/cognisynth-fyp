// Entity type markers. The colour and label come from graph-model.ts, so the legend, the
// entity panel and the SPO table always agree.

import { typeColor, typeLabel, withAlpha } from "./graph-model";

export function TypeDot({ type }: { type?: string }) {
  const color = typeColor(type);
  return (
    <span
      aria-hidden
      className="inline-block h-2.5 w-2.5 shrink-0 rounded-full"
      style={{ backgroundColor: color, boxShadow: `0 0 6px ${color}` }}
    />
  );
}

export function TypeBadge({ type }: { type?: string }) {
  const color = typeColor(type);
  return (
    <span
      className="inline-block rounded border px-1.5 py-0.5 text-xs font-bold"
      style={{ color, borderColor: withAlpha(color, 0.4), backgroundColor: withAlpha(color, 0.12) }}
    >
      {typeLabel(type)}
    </span>
  );
}
