"use client";

// What the upload page shows, in this order of precedence:
//   1. this tab's upload is running, or failed (state lives in lib/upload-controller.ts);
//   2. a run is being followed that this tab is not uploading: one started elsewhere, one
//      the server refused ours for (429), or one whose upload request dropped. The live
//      stream is the only thing that can say it finished, so "Open the new paper" is
//      offered only when the stream said done (lib/upload-attach.ts);
//   3. an upload finished while the user was elsewhere (or could not be opened): the done card;
//   4. the form.
// The upload itself is owned by the module-level controller, so leaving the page never
// cancels it. This component only starts it, shows it, and navigates when it ends here.

import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import { useRouter } from "next/navigation";
import { ArrowRight, Info } from "lucide-react";

import { usePaper } from "@/context/paper-context";
import { usePipelineStream } from "@/hooks/use-pipeline-progress";
import { sameRun } from "@/lib/run-selection";
import {
  applyPoll,
  attachOutcome,
  INITIAL_POLL,
  pollUnreachable,
  shouldPoll,
  type AttachOutcome,
  type PollState,
} from "@/lib/upload-attach";
import { IDLE_UPLOAD_STATE, isOpened, uploadController, type UploadPhase } from "@/lib/upload-controller";
import { fetchLiveIdentity, fetchPipelineRunning } from "@/lib/upload-status";

import { ProcessingView } from "./processing-view";
import { primaryButton, secondaryButton } from "./styles";
import { UploadForm } from "./upload-form";

const STATUS_POLL_MS = 4000;

function attachNote(phase: UploadPhase, outcome: AttachOutcome): string {
  if (outcome === "unknown") {
    return phase === "idle"
      ? "This run was started by another tab or window and has ended."
      : "The server stopped reporting this run, so how it ended is not known.";
  }
  if (phase === "busy") {
    return "A paper is already being processed. Your upload was not started; this page follows the run that is in progress.";
  }
  if (phase === "lost" || phase === "failed") {
    return "The connection to the server dropped while uploading. The run may still be going on the server; this page follows it live.";
  }
  return "A paper is being processed that this page did not start (another tab or window). You are following it live.";
}

export function UploadWorkspace() {
  const router = useRouter();
  const paper = usePaper();
  const { select, setPipelineRunning, runUrl, pipelineRunning, identity, refresh } = paper;
  const upload = useSyncExternalStore(uploadController.subscribe, uploadController.getState, () => IDLE_UPLOAD_STATE);

  // Following a run this tab did not start (found on mount, or by the store's own poll).
  const [watching, setWatching] = useState(false);
  const [poll, setPoll] = useState<PollState>(INITIAL_POLL);
  // The user left an ended run: the store's flag may stay on for a few seconds, and must
  // not pull the page straight back into following it. Cleared once the flag drops.
  const [dismissed, setDismissed] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [opening, setOpening] = useState(false);

  if (dismissed && !pipelineRunning) setDismissed(false);
  if (upload.phase === "idle" && pipelineRunning && !watching && !dismissed) {
    setWatching(true);
    setPoll(INITIAL_POLL);
  }

  // On mount, ask the server directly: the store's first answer arrives later.
  useEffect(() => {
    let cancelled = false;
    void fetchPipelineRunning().then((running) => {
      if (cancelled || running !== true || uploadController.getState().phase !== "idle") return;
      setWatching(true);
      setPoll(INITIAL_POLL);
    });
    return () => {
      cancelled = true;
    };
  }, []);

  const rejected = upload.phase === "failed" && upload.error?.status === 429;
  const connectionDropped = upload.phase === "failed" && upload.error?.status === 0;
  const attached = watching || upload.phase === "busy" || upload.phase === "lost";
  const showProcessing = upload.phase === "uploading" || (upload.phase === "failed" && !rejected) || attached;
  const { run, unavailable } = usePipelineStream(showProcessing);

  // While attached, keep asking whether the server is still running it (stops at the end).
  const polling = shouldPoll(attached, run?.status, poll.running);
  useEffect(() => {
    if (!polling) return;
    let cancelled = false;
    const timer = setInterval(
      () =>
        void fetchPipelineRunning().then((answer) => {
          if (!cancelled) setPoll((prev) => applyPoll(prev, answer));
        }),
      STATUS_POLL_MS,
    );
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, [polling]);

  // Leaving the page keeps the upload; finishing while still here opens the summary.
  const wasUploading = useRef(false);
  useEffect(() => {
    if (upload.phase === "done" && wasUploading.current && upload.result && !upload.selectFailed) {
      router.push("/summary");
    }
    wasUploading.current = upload.phase === "uploading";
  }, [upload.phase, upload.result, upload.selectFailed, router]);

  const start = (file: File) => {
    setPoll(INITIAL_POLL);
    setMessage(null);
    void uploadController.start(file, { select, setPipelineRunning, runUrl });
  };

  const backToForm = () => {
    uploadController.reset();
    setWatching(false);
    setPoll(INITIAL_POLL);
    setMessage(null);
    setDismissed(true);
  };

  // The stream's word decides how an attached run ended; a dropped upload whose run the
  // stream reports as done is the same as a followed run that is done.
  const streamDone = run?.status === "done";
  const followDroppedUpload = connectionDropped && streamDone;
  const outcome = attachOutcome(run?.status, poll.running);

  /** Selects the run the live pipeline wrote last. With `requireNew`, only one that is not the current paper. */
  const openFromServer = async (requireNew: boolean) => {
    setMessage(null);
    setOpening(true);
    try {
      if (requireNew) await refresh();
      const found = await fetchLiveIdentity();
      if (!found) {
        setMessage("No finished paper was found on the server yet.");
        return;
      }
      if (requireNew && sameRun(found, identity)) {
        setMessage("The library has no new paper. The run may have failed before it saved anything.");
        return;
      }
      await select(found);
      if (!isOpened(found, runUrl)) {
        setMessage("The paper was found but could not be opened. Try again.");
        return;
      }
      uploadController.reset();
      router.push("/summary");
    } finally {
      setOpening(false);
    }
  };

  const retryOpen = async () => {
    if (!upload.result) return;
    setMessage(null);
    setOpening(true);
    try {
      await select(upload.result);
      if (isOpened(upload.result, runUrl)) {
        uploadController.reset();
        router.push("/summary");
      } else {
        setMessage("It still could not be opened. The paper is saved; pick it from the switcher in the header.");
      }
    } finally {
      setOpening(false);
    }
  };

  if (upload.phase === "uploading" || (upload.phase === "failed" && !rejected && !followDroppedUpload)) {
    return (
      <ProcessingView
        run={run}
        failure={upload.error}
        progressUnavailable={unavailable}
        waitingLabel={upload.phase === "uploading" ? `Uploading ${upload.fileName ?? "the paper"}…` : "Processing failed"}
        onBack={upload.phase === "failed" ? backToForm : undefined}
      />
    );
  }

  if (attached || followDroppedUpload) {
    const phase: UploadPhase =
      followDroppedUpload || upload.phase === "lost" ? "lost" : upload.phase === "busy" ? "busy" : "idle";
    const ended = outcome !== "following";
    return (
      <div className="space-y-4">
        <p role="status" className="flex items-start gap-2 rounded-sm border border-border bg-surface-2 px-4 py-3 text-sm text-muted">
          <Info aria-hidden className="mt-0.5 h-4 w-4 shrink-0 text-accent" />
          <span>{attachNote(phase, outcome)}</span>
        </p>
        {outcome === "following" && pollUnreachable(poll) && (
          <p role="status" className="text-sm text-warn">
            Cannot reach the server to check on the run. Still trying; the run itself is not affected.
          </p>
        )}
        <ProcessingView
          run={run}
          failure={null}
          progressUnavailable={unavailable}
          stopped={outcome === "unknown"}
          headline={outcome === "unknown" ? "The run ended; its outcome is unknown" : undefined}
          waitingLabel={ended ? "No run is in progress" : "Following the run in progress…"}
          onBack={ended ? backToForm : undefined}
        >
          {outcome === "done" && (
            <button type="button" disabled={opening} onClick={() => void openFromServer(false)} className={primaryButton}>
              Open the new paper <ArrowRight aria-hidden className="h-4 w-4" />
            </button>
          )}
          {outcome === "unknown" && (
            <button type="button" disabled={opening} onClick={() => void openFromServer(true)} className={primaryButton}>
              Check the library
            </button>
          )}
        </ProcessingView>
        {message && (
          <p role="alert" className="text-sm text-danger">
            {message}
          </p>
        )}
      </div>
    );
  }

  if (upload.phase === "done") {
    return (
      <section aria-label="Upload finished" className="space-y-4 rounded-sm border border-ok/30 bg-ok/5 p-5">
        {upload.selectFailed ? (
          <p role="alert" className="text-sm text-foreground">
            Processed, but it couldn&apos;t be opened.
            {upload.fileName ? ` "${upload.fileName}" is saved in the library.` : ""}
          </p>
        ) : !upload.result ? (
          <p role="status" className="text-sm text-foreground">
            {upload.fileName ? `"${upload.fileName}" finished processing.` : "Your upload finished."} Pick the paper from the
            switcher in the header to open it.
          </p>
        ) : (
          <p role="status" className="text-sm text-foreground">
            {upload.fileName ? `"${upload.fileName}" finished processing while you were on another page.` : "Your upload finished."}
          </p>
        )}
        {message && (
          <p role="alert" className="text-sm text-danger">
            {message}
          </p>
        )}
        <div className="flex flex-wrap items-center gap-2">
          {upload.selectFailed ? (
            <button type="button" disabled={opening} onClick={() => void retryOpen()} className={primaryButton}>
              Retry
            </button>
          ) : upload.result ? (
            <button type="button" onClick={() => router.push("/summary")} className={primaryButton}>
              Open the summary <ArrowRight aria-hidden className="h-4 w-4" />
            </button>
          ) : null}
          <button type="button" onClick={backToForm} className={secondaryButton}>
            Upload another paper
          </button>
        </div>
      </section>
    );
  }

  return <UploadForm onStart={start} notice={rejected ? upload.error?.message : null} onChoose={() => uploadController.reset()} />;
}
