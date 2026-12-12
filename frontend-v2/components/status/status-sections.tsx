"use client";

// The cards of the status page. Each takes the data it shows, so a failed route renders as
// a line of text in its own card and never as an exception page.

import { CheckCircle2, MinusCircle } from "lucide-react";

import { API_BASE_URL, ApiError, describeError, type RunIdentity, type SavedPaper } from "@/lib/api";
import { formatDate } from "@/components/shell/paper-list";
import { sameRun } from "@/lib/run-selection";
import { cn } from "@/lib/utils";

import { currentStage, formatUptime } from "./format";
import type { Answer, ChatStatus, Health, PipelineStatus } from "./use-server-status";

export function Card({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section aria-label={title} className="rounded-sm border border-border bg-surface p-5">
      <h2 className="mb-3 border-b border-border pb-3 text-base font-semibold text-foreground">{title}</h2>
      {children}
    </section>
  );
}

function Rows({ children }: { children: React.ReactNode }) {
  return <dl className="grid grid-cols-[max-content_1fr] gap-x-6 gap-y-2 text-sm">{children}</dl>;
}

function Row({ label, children, mono }: { label: string; children: React.ReactNode; mono?: boolean }) {
  return (
    <>
      <dt className="text-muted">{label}</dt>
      <dd className={cn("min-w-0 break-words text-foreground", mono && "font-mono text-xs leading-5")}>{children}</dd>
    </>
  );
}

function Unavailable({ error }: { error: unknown }) {
  return <p className="text-sm text-danger">Could not read this: {describeError(error)}</p>;
}

export function isUnreachable(error: unknown): boolean {
  return error instanceof ApiError && error.unreachable;
}

export function ServerCard({ health }: { health: Answer<Health> }) {
  return (
    <Card title="Server">
      {health.error ? (
        <Unavailable error={health.error} />
      ) : health.data ? (
        <Rows>
          <Row label="Address">{API_BASE_URL}</Row>
          <Row label="Health">
            <span className={cn("inline-flex items-center gap-1.5", health.data.status === "ok" ? "text-ok" : "text-warn")}>
              <CheckCircle2 aria-hidden className="h-4 w-4" />
              {health.data.status === "ok" ? "OK" : health.data.status}
            </span>
          </Row>
          <Row label="Pipeline version">{health.data.pipeline}</Row>
          <Row label="Uptime">{formatUptime(health.data.uptime_s)}</Row>
        </Rows>
      ) : null}
    </Card>
  );
}

export function PipelineCard({ pipeline }: { pipeline: Answer<PipelineStatus> }) {
  const data = pipeline.data;
  const progress = data?.progress;
  const stage = data?.running ? currentStage(progress) : null;
  return (
    <Card title="Pipeline">
      {pipeline.error ? (
        <Unavailable error={pipeline.error} />
      ) : data ? (
        <Rows>
          <Row label="State">
            <span className={data.running ? "text-warn" : "text-foreground"}>{data.running ? "Running" : "Idle"}</span>
          </Row>
          {data.running && progress?.file && <Row label="Processing">{progress.file}</Row>}
          {stage && <Row label="Current stage">{stage}</Row>}
          {!data.running && progress && (
            <Row label="Last run">
              {progress.file ?? "unknown file"}: {progress.status ?? "unknown"}
            </Row>
          )}
        </Rows>
      ) : null}
    </Card>
  );
}

export function ChatCard({ chat, selected }: { chat: Answer<ChatStatus>; selected: RunIdentity | null }) {
  const data = chat.data;
  return (
    <Card title="Chat">
      {chat.error ? (
        <Unavailable error={chat.error} />
      ) : data ? (
        <Rows>
          <Row label="Active paper">
            {data.paper ? (
              <span className="font-mono text-xs" title={data.paper.run_id}>
                run {data.paper.run_id.slice(0, 8)}
              </span>
            ) : (
              "None. Open Chat and choose Activate chat to load a paper."
            )}
          </Row>
          {data.paper && (
            <Row label="Selected paper">
              {!selected
                ? "No paper is selected in this tab."
                : sameRun(data.paper, selected)
                  ? "Chat is active for the paper selected in this tab."
                  : "Chat is active for a different paper than the one selected in this tab."}
            </Row>
          )}
          {data.busy && <Row label="State">Activating a paper…</Row>}
        </Rows>
      ) : null}
    </Card>
  );
}

const CAPABILITIES: { key: keyof NonNullable<SavedPaper["capabilities"]>; label: string }[] = [
  { key: "manuscript", label: "Manuscript" },
  { key: "pdf", label: "Original PDF" },
  { key: "summary", label: "Summary" },
  { key: "graph", label: "Knowledge graph" },
  { key: "figures", label: "Figures" },
  { key: "tables", label: "Results tables" },
  { key: "retrieval", label: "Chat (saved vectors)" },
];

export function PaperStatusCard({
  status,
  paper,
  error,
  libraryCount,
  unavailableCount,
}: {
  status: "loading" | "empty" | "ready" | "error";
  paper: SavedPaper | null;
  error: ApiError | null;
  libraryCount: number;
  unavailableCount: number;
}) {
  const completed = paper ? formatDate(paper.completed_at) : "";
  return (
    <Card title="Selected paper">
      {status === "loading" && <p className="text-sm text-muted">Loading the paper library…</p>}
      {status === "empty" && <p className="text-sm text-muted">No paper is selected: the library is empty. Upload a PDF to start.</p>}
      {status === "error" && error && <Unavailable error={error} />}
      {status === "ready" && paper && (
        <div className="space-y-4">
          <Rows>
            <Row label="Title">{paper.title}</Row>
            <Row label="Run" mono>
              {paper.run_id}
            </Row>
            {completed && <Row label="Completed">{completed}</Row>}
            <Row label="Summary">
              {paper.research_complete === false ? `Partial: ${paper.summary_fields ?? 0} of 11 fields have text` :
                paper.summary_completion?.state === "complete" ? "Complete (11 of 11 fields)" : "11 fields; token-limit checks unavailable"}
            </Row>
          </Rows>
          <div>
            <h3 className="mb-2 text-sm font-medium text-muted">What this run can serve</h3>
            <ul className="grid gap-1.5 text-sm sm:grid-cols-2">
              {CAPABILITIES.map(({ key, label }) => {
                const available = paper.capabilities?.[key] === true;
                const Icon = available ? CheckCircle2 : MinusCircle;
                return (
                  <li key={key} className="flex items-center gap-2">
                    <Icon aria-hidden className={cn("h-4 w-4 shrink-0", available ? "text-ok" : "text-subtle")} />
                    <span className={available ? "text-foreground" : "text-muted"}>{label}</span>
                    <span className="text-xs text-subtle">{available ? "available" : "unavailable"}</span>
                  </li>
                );
              })}
            </ul>
          </div>
        </div>
      )}
      {(status === "ready" || status === "empty") && (
        <p className="mt-4 border-t border-border pt-3 text-sm text-muted">
          Library: {libraryCount} saved {libraryCount === 1 ? "paper" : "papers"}
          {unavailableCount > 0 && `, ${unavailableCount} unavailable ${unavailableCount === 1 ? "attempt" : "attempts"}`}.
        </p>
      )}
    </Card>
  );
}

export function AboutCard() {
  return (
    <Card title="About this app">
      <div className="space-y-3 text-sm leading-relaxed text-muted">
        <p>
          <strong className="font-medium text-foreground">Academic project.</strong> CogniSynth turns research papers into knowledge
          graphs and grounded summaries as part of a final-year project.
        </p>
        <p>
          <strong className="font-medium text-foreground">AI-generated content.</strong> Summaries, graph relationships and chat answers
          are produced by large language models and may contain inaccuracies or hallucinations. Check extracted data against the
          original paper.
        </p>
        <p>
          <strong className="font-medium text-foreground">Where data goes.</strong> The server processes uploaded PDFs and stores the
          graph in its Neo4j database. Text from the paper is sent to the language-model providers (Gemini, Groq) to extract entities,
          write the summary and answer questions.
        </p>
        <p>
          <strong className="font-medium text-foreground">Telemetry.</strong> This UI sends no telemetry. It loads no analytics or
          tracking scripts and talks only to the CogniSynth server at {API_BASE_URL}.
        </p>
      </div>
    </Card>
  );
}
