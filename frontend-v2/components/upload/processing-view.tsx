"use client";

// Live processing: the stage cards, the current step with its bar, rate-limit pauses,
// warnings and the failure box. Ported from the old processing screen, with tokens
// instead of hex colours and a stage grid that follows `run.stages.length`.

import { useEffect, useState } from "react";
import { AlertTriangle, ArrowLeft, Brain, Check, Clock, Hourglass, Loader2, X } from "lucide-react";

import { formatDuration, useElapsed, type PipelineRun, type PipelineStage } from "@/hooks/use-pipeline-progress";
import type { UploadFailure } from "@/lib/upload-controller";
import { mergeFailure } from "@/lib/upload-progress";
import { cn } from "@/lib/utils";

import { secondaryButton } from "./styles";

export interface ProcessingViewProps {
  /** Live state from GET /api/progress; null until the first message of this run arrives. */
  run: PipelineRun | null;
  /** The error the upload request ended with (it can arrive before the stream's own "failed"). */
  failure: UploadFailure | null;
  /** What to say while there is no live state yet. */
  waitingLabel: string;
  /** Shown once the run has ended (failed or done). */
  onBack?: () => void;
  /** Overrides the headline (for example when the run ended without a final message). */
  headline?: string;
  /** The server stopped running this job but the stream never said how it ended: freeze the view. */
  stopped?: boolean;
  /** The progress stream could not be opened or kept open. */
  progressUnavailable?: boolean;
  /** Extra actions under a finished run (open the paper). */
  children?: React.ReactNode;
}

export function ProcessingView({
  run: liveRun,
  failure,
  waitingLabel,
  onBack,
  headline: headlineOverride,
  stopped = false,
  progressUnavailable = false,
  children,
}: ProcessingViewProps) {
  const run = mergeFailure(liveRun, failure);
  const failed = run?.status === "failed" || (failure !== null && run?.status !== "done");
  const running = run?.status === "running" && !failed && !stopped;
  const elapsed = useElapsed(run?.startedAt ?? null, run?.finishedAt ?? null, running, run?.clockOffset ?? 0);
  const current = running ? run?.stages.find((stage) => stage.status === "running") : undefined;
  const step = run?.step ?? null;
  const percent = step?.total ? Math.min(100, Math.round(((step.done ?? 0) / step.total) * 100)) : null;
  const error = run?.error ?? (failure ? { stage: failure.stage, message: failure.message, detail: failure.detail } : null);
  const failedStage = error?.stage ? (run?.stages.find((stage) => stage.id === error.stage)?.label ?? error.stage) : null;

  const headline =
    headlineOverride ??
    (failed
      ? "Processing failed"
      : run?.status === "done"
        ? "Processing finished"
        : (current?.label ?? waitingLabel));

  return (
    <section aria-label="Processing" className="relative overflow-hidden rounded-sm border border-border bg-surface p-5 sm:p-8">
      <NetworkBackdrop />
      <div className="relative space-y-6">
        <div aria-live="polite" className="flex items-center gap-3">
          <span className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-accent/10 text-accent">
            {failed ? (
              <AlertTriangle aria-hidden className="h-5 w-5 text-danger" />
            ) : run?.status === "done" ? (
              <Check aria-hidden className="h-5 w-5 text-ok" />
            ) : (
              <Brain aria-hidden className="h-5 w-5 motion-safe:animate-pulse" />
            )}
          </span>
          <div className="min-w-0">
            <h2 className="text-lg font-semibold text-foreground">{headline}</h2>
            {!run && !failure && !headlineOverride && !progressUnavailable && (
              <p className="flex items-center gap-1.5 text-sm text-muted">
                <Loader2 aria-hidden className="h-3.5 w-3.5 motion-safe:animate-spin" /> Waiting for the first progress update…
              </p>
            )}
          </div>
        </div>

        {progressUnavailable && (
          <p role="status" className="rounded-sm border border-warn/30 bg-warn/5 px-4 py-3 text-sm text-warn">
            Live progress unavailable. The run is not affected; this page just cannot show its stages right now.
          </p>
        )}

        {run && (
          <>
            <StageGrid stages={run.stages} />

            {step && running && (
              <div className="rounded-sm border border-accent/20 bg-accent/5 px-4 py-3">
                <div aria-live="polite" className="flex items-center justify-between gap-3 text-sm text-foreground">
                  <span>{step.label}</span>
                  {step.total ? (
                    <span className="shrink-0 tabular-nums text-xs text-accent">
                      {step.done ?? 0} / {step.total}
                    </span>
                  ) : null}
                </div>
                {percent !== null && (
                  <div
                    role="progressbar"
                    aria-label={step.label}
                    aria-valuemin={0}
                    aria-valuemax={100}
                    aria-valuenow={percent}
                    className="mt-2 h-1.5 overflow-hidden rounded-full bg-surface-2"
                  >
                    <div className="h-full rounded-full bg-accent transition-all duration-500" style={{ width: `${percent}%` }} />
                  </div>
                )}
              </div>
            )}

            <Meta run={run} elapsed={elapsed} />

            {run.warnings.length > 0 && (
              <div className="rounded-sm border border-warn/30 bg-warn/5 px-4 py-3 text-xs text-warn">
                <div className="mb-1 flex items-center gap-1.5 font-semibold">
                  <AlertTriangle aria-hidden className="h-3.5 w-3.5" /> {run.warnings.length} warning
                  {run.warnings.length > 1 ? "s" : ""} (the run continues)
                </div>
                <ul className="list-disc space-y-0.5 pl-5 text-muted">
                  {run.warnings.slice(-3).map((warning, index) => (
                    <li key={`${index}-${warning}`}>{warning}</li>
                  ))}
                </ul>
              </div>
            )}
          </>
        )}

        {failed && error && (
          <div role="alert" className="rounded-sm border border-danger/30 bg-danger/10 px-4 py-3 text-sm text-foreground">
            <div className="font-semibold text-danger">{error.message}</div>
            {failedStage && <p className="mt-1 text-xs text-muted">Failed during: {failedStage}</p>}
            {error.detail && (
              <pre className="mt-2 max-h-40 overflow-auto whitespace-pre-wrap break-words font-mono text-xs text-muted custom-scrollbar">
                {error.detail}
              </pre>
            )}
          </div>
        )}

        {(onBack || children) && (
          <div className="flex flex-wrap items-center gap-2">
            {children}
            {onBack && (
              <button type="button" onClick={onBack} className={secondaryButton}>
                <ArrowLeft aria-hidden className="h-4 w-4" /> Back to upload
              </button>
            )}
          </div>
        )}
      </div>
    </section>
  );
}

function StageGrid({ stages }: { stages: PipelineStage[] }) {
  if (stages.length === 0) return null;
  const columns = Math.min(stages.length, 4);
  return (
    <ol
      aria-label="Pipeline stages"
      className="grid grid-cols-1 gap-3 sm:grid-cols-[repeat(var(--stage-cols),minmax(0,1fr))]"
      style={{ "--stage-cols": columns } as React.CSSProperties}
    >
      {stages.map((stage, index) => (
        <StageCard key={stage.id} stage={stage} index={index + 1} />
      ))}
    </ol>
  );
}

const STATUS_WORDS: Record<PipelineStage["status"], string> = {
  pending: "waiting",
  running: "running",
  done: "done",
  failed: "failed",
};

function StageCard({ stage, index }: { stage: PipelineStage; index: number }) {
  const seconds = stage.startedAt && stage.finishedAt ? Math.round((stage.finishedAt - stage.startedAt) / 1000) : null;
  const tone = {
    pending: "border-border text-subtle",
    running: "border-accent/60 text-accent ring-1 ring-accent/30",
    done: "border-ok/40 text-ok",
    failed: "border-danger/50 text-danger",
  }[stage.status];
  const Icon = stage.status === "done" ? Check : stage.status === "failed" ? X : null;
  return (
    <li className={cn("rounded-sm border bg-surface-2 px-3 py-2.5", tone)}>
      <div className="flex items-center gap-2 text-xs font-bold">
        {Icon ? (
          <Icon aria-hidden className="h-3.5 w-3.5" />
        ) : (
          <span
            aria-hidden
            className={cn("h-2 w-2 rounded-full", stage.status === "running" ? "bg-accent motion-safe:animate-pulse" : "bg-subtle")}
          />
        )}
        Stage {index}
        <span className="sr-only">, {STATUS_WORDS[stage.status]}</span>
        {seconds !== null && <span className="ml-auto tabular-nums font-normal text-subtle">{formatDuration(seconds)}</span>}
      </div>
      <div className="mt-1 text-xs leading-snug text-muted">{stage.label}</div>
    </li>
  );
}

function Meta({ run, elapsed }: { run: PipelineRun; elapsed: number }) {
  const lastWait = run.waits.last;
  // "Waiting" holds until the pause the server last reported would have ended.
  const [now, setNow] = useState(() => Date.now());
  const running = run.status === "running";
  useEffect(() => {
    if (!running) return;
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, [running]);
  const waiting = running && lastWait !== null && now + (run.clockOffset ?? 0) - lastWait.at < lastWait.seconds * 1000;
  return (
    <div className="flex flex-wrap items-center gap-x-6 gap-y-1 text-xs text-muted">
      <span className="flex items-center gap-1.5">
        <Clock aria-hidden className="h-3.5 w-3.5" /> Elapsed {formatDuration(elapsed)}
      </span>
      <span className="flex items-center gap-1.5" title="Free-tier API rate limits pause the pipeline">
        <Hourglass aria-hidden className="h-3.5 w-3.5" />
        {run.waits.count
          ? `${run.waits.count} rate-limit pause${run.waits.count > 1 ? "s" : ""} (${formatDuration(run.waits.seconds)})`
          : "No rate-limit pauses"}
      </span>
      {waiting && lastWait && (
        <span className="text-warn">
          Waiting {Math.round(lastWait.seconds)} s: {lastWait.reason}
          {lastWait.model ? ` (${lastWait.model})` : ""}
        </span>
      )}
    </div>
  );
}

/** A small seeded generator, so the backdrop is the same on every render of one view. */
function mulberry32(seed: number): () => number {
  let a = seed;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Decorative node network. Positions are drawn once; the pulse stops under reduced motion. */
function NetworkBackdrop() {
  const [nodes] = useState(() => {
    const random = mulberry32(Date.now() & 0xffff);
    return Array.from({ length: 18 }, (_, id) => ({
      id,
      x: Math.round(random() * 1000) / 10,
      y: Math.round(random() * 1000) / 10,
      size: Math.round((random() * 3 + 2) * 10) / 10,
      delay: Math.round(random() * 20) / 10,
    }));
  });
  return (
    <svg aria-hidden className="pointer-events-none absolute inset-0 h-full w-full opacity-15">
      {nodes.slice(0, 9).map((node, index) => {
        const target = nodes[(index + 5) % nodes.length];
        return (
          <line
            key={`line-${node.id}`}
            x1={`${node.x}%`}
            y1={`${node.y}%`}
            x2={`${target.x}%`}
            y2={`${target.y}%`}
            className="stroke-accent"
            strokeWidth="1"
            strokeOpacity="0.5"
          />
        );
      })}
      {nodes.map((node) => (
        <circle
          key={node.id}
          cx={`${node.x}%`}
          cy={`${node.y}%`}
          r={node.size}
          className="fill-accent motion-safe:animate-pulse"
          style={{ animationDelay: `${node.delay}s` }}
        />
      ))}
    </svg>
  );
}
