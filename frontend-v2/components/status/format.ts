// Pure helpers for the status page: how the server's numbers and run state read.

/** The part of GET /api/pipeline-status `progress` the page shows (server.js `progress.run`). */
export interface PipelineProgress {
  file?: string;
  status?: "running" | "done" | "failed" | string;
  stages?: { id: string; label: string; status: string }[];
  step?: { label: string; done: number | null; total: number | null } | null;
}

/** 59 -> "59s", 3725 -> "1h 2m", 200000 -> "2d 7h". Bad input reads as "unknown". */
export function formatUptime(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return "unknown";
  const total = Math.floor(seconds);
  const days = Math.floor(total / 86400);
  const hours = Math.floor((total % 86400) / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  if (days > 0) return `${days}d ${hours}h`;
  if (hours > 0) return `${hours}h ${minutes}m`;
  if (minutes > 0) return `${minutes}m ${total % 60}s`;
  return `${total}s`;
}

/** The stage a running pipeline is in, with its step counter: "Building graph (12/40)". */
export function currentStage(progress: PipelineProgress | null | undefined): string | null {
  const stage = progress?.stages?.find((s) => s.status === "running");
  if (!stage) return null;
  const step = progress?.step;
  if (step && step.total) return `${stage.label} (${step.done ?? 0}/${step.total})`;
  return stage.label;
}
