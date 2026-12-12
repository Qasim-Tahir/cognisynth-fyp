"use client";

// A checkbox drawn with tokens (the native one ignores the theme): a bordered box that fills
// with the accent colour and shows a tick when checked. The real input stays in place, so
// keyboard, focus ring and screen readers work unchanged.

import { Check } from "lucide-react";

export function BestOnlyToggle({ checked, onChange }: { checked: boolean; onChange: (checked: boolean) => void }) {
  return (
    <label className="inline-flex cursor-pointer items-center gap-2 text-sm text-muted hover:text-foreground">
      <span className="relative inline-flex h-4 w-4 shrink-0">
        <input
          type="checkbox"
          checked={checked}
          onChange={(e) => onChange(e.target.checked)}
          className="peer h-4 w-4 cursor-pointer appearance-none rounded border border-subtle bg-surface checked:border-accent checked:bg-accent"
        />
        <Check
          aria-hidden
          strokeWidth={3}
          className="pointer-events-none absolute inset-0 hidden h-4 w-4 p-0.5 text-accent-foreground peer-checked:block"
        />
      </span>
      Best values only
    </label>
  );
}
