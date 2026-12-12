"use client";

// Light / dark / system: three toggle buttons, one pressed. The choice is stored per browser
// (lib/theme.ts) and applied to <html> at once; app/layout.tsx re-applies it before paint.

import { useSyncExternalStore } from "react";
import { Monitor, Moon, Sun } from "lucide-react";

import { THEME_CHOICES, applyTheme, readTheme, writeTheme, type ThemeChoice } from "@/lib/theme";
import { cn } from "@/lib/utils";

const LABELS: Record<ThemeChoice, { label: string; icon: typeof Sun }> = {
  system: { label: "System", icon: Monitor },
  light: { label: "Light", icon: Sun },
  dark: { label: "Dark", icon: Moon },
};

const listeners = new Set<() => void>();

function storage(): Storage | null {
  try {
    return window.localStorage;
  } catch {
    return null;
  }
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

function choose(choice: ThemeChoice) {
  writeTheme(storage(), choice);
  applyTheme(choice, document.documentElement);
  listeners.forEach((listener) => listener());
}

export function ThemeSwitch({ className }: { className?: string }) {
  // The server can't know the stored choice, so it renders "system" and the client corrects it.
  const current = useSyncExternalStore(
    subscribe,
    () => readTheme(storage()),
    () => "system" as ThemeChoice,
  );

  return (
    <div role="group" aria-label="Colour scheme" className={cn("inline-flex rounded-sm border border-border p-0.5", className)}>
      {THEME_CHOICES.map((choice) => {
        const { label, icon: Icon } = LABELS[choice];
        const selected = current === choice;
        return (
          <button
            key={choice}
            type="button"
            aria-pressed={selected}
            title={choice === "system" ? "Follow the system setting" : `${label} scheme`}
            onClick={() => choose(choice)}
            className={cn(
              "inline-flex items-center gap-1.5 rounded-sm px-2 py-1 text-[13px]",
              selected ? "bg-surface-2 font-semibold text-foreground" : "text-muted hover:text-foreground",
            )}
          >
            <Icon aria-hidden className="h-3.5 w-3.5" />
            {label}
          </button>
        );
      })}
    </div>
  );
}
