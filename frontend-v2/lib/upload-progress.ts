// Joins the two things the upload page learns about a failed run: the live stream
// (GET /api/progress) and the answer to the upload request ({error, stage, detail}).
// The HTTP error can arrive before the stream's own "failed" message.

import type { PipelineRun } from "@/hooks/use-pipeline-progress";

import type { UploadFailure } from "./upload-controller";

/**
 * The stream's run with the upload's error laid over it, once the request has failed.
 * A dropped connection (status 0) says nothing about the run, so it is never laid over:
 * the stream alone decides how that run ended.
 */
export function mergeFailure(run: PipelineRun | null, failure: UploadFailure | null): PipelineRun | null {
  if (!run || !failure || failure.status === 0 || run.status !== "running") return run;
  return {
    ...run,
    status: "failed",
    stages: run.stages.map((stage) =>
      stage.id === failure.stage && stage.status === "running" ? { ...stage, status: "failed" as const } : stage,
    ),
    error: { stage: failure.stage, message: failure.message, detail: failure.detail },
  };
}
