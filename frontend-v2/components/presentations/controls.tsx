"use client";

// The controls above the deck: profile, saved versions, Generate / Regenerate and Reload.
// Everything is disabled while a request runs, and Generate also while a paper is processing
// (the server answers 409 then).

import { Loader2, RefreshCw, Sparkles } from "lucide-react";

import { cn } from "@/lib/utils";

import { PROFILES, versionLabel, versionsForProfile, type PresentationResult, type Profile, type VersionInfo } from "./model";
import type { Busy } from "./state";

interface ControlsProps {
  profile: Profile;
  versions: VersionInfo[];
  result: PresentationResult | null;
  busy: Busy;
  pipelineRunning: boolean;
  onProfile: (profile: Profile) => void;
  onVersion: (version: string) => void;
  onGenerate: (regenerate: boolean) => void;
  onReload: () => void;
}

const secondary =
  "inline-flex items-center gap-1.5 rounded-md border border-border bg-surface px-3 py-1.5 text-sm font-medium text-foreground hover:bg-surface-2 disabled:cursor-not-allowed disabled:opacity-50";

export function Controls({ profile, versions, result, busy, pipelineRunning, onProfile, onVersion, onGenerate, onReload }: ControlsProps) {
  // The API lists every length's versions; this select is for the chosen one.
  const profileVersions = versionsForProfile(versions, profile);
  const working = busy !== null;
  const building = busy === "building";
  const blocked = working || pipelineRunning;

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-end gap-x-6 gap-y-3">
        <fieldset disabled={working} className="min-w-0">
          <legend className="mb-1 text-xs font-medium text-subtle">Length</legend>
          <div className="inline-flex max-w-full rounded-sm border border-border bg-surface p-0.5">
            {PROFILES.map((option) => (
              <label
                key={option.value}
                className={cn(
                  "relative cursor-pointer rounded-md px-3 py-1.5 text-sm font-medium transition-colors has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-accent has-[:disabled]:cursor-not-allowed has-[:disabled]:opacity-60",
                  profile === option.value ? "bg-surface-2 text-foreground" : "text-muted hover:text-foreground",
                )}
              >
                <input
                  type="radio"
                  name="presentation-profile"
                  value={option.value}
                  checked={profile === option.value}
                  onChange={() => onProfile(option.value)}
                  className="sr-only"
                />
                {option.label} <span className="text-xs text-subtle">{option.detail}</span>
              </label>
            ))}
          </div>
        </fieldset>

        {profileVersions.length > 0 && (
          <label className="flex min-w-0 flex-col gap-1 text-xs font-medium text-subtle">
            Saved versions
            <select
              value={result?.version ?? ""}
              disabled={working}
              onChange={(e) => onVersion(e.target.value)}
              className="max-w-full rounded-md border border-border bg-surface px-2 py-1.5 text-sm font-normal text-foreground disabled:opacity-50"
            >
              {!result && (
                <option value="" disabled>
                  Select a saved version
                </option>
              )}
              {profileVersions.map((version) => (
                <option key={version.version} value={version.version}>
                  {versionLabel(version)}
                </option>
              ))}
            </select>
          </label>
        )}

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => onGenerate(result !== null)}
            disabled={blocked}
            className={cn(
              "inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-sm font-semibold disabled:cursor-not-allowed disabled:opacity-50",
              result ? "border border-accent/40 text-accent hover:bg-accent/10" : "bg-accent text-accent-foreground hover:opacity-90",
            )}
          >
            {building ? <Loader2 aria-hidden className="h-4 w-4 animate-spin" /> : <Sparkles aria-hidden className="h-4 w-4" />}
            {building ? "Building deck…" : result ? "Regenerate" : "Generate deck"}
          </button>
          <button type="button" onClick={onReload} disabled={working} className={secondary}>
            <RefreshCw aria-hidden className={cn("h-3.5 w-3.5", busy === "listing" && "animate-spin")} />
            Reload saved
          </button>
        </div>
      </div>

      <p className="text-xs text-subtle">
        {pipelineRunning
          ? "A paper is being processed, so generating is paused until it has finished. Saved decks still load."
          : "Saved decks load without any model call. Generate and Regenerate use the model once and save the result as a new version."}
      </p>
    </div>
  );
}
