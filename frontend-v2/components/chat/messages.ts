import { parseResultEvidence, parseResultRoute, type ResultEvidence, type ResultRoute } from "@/components/results/evidence";
// Chat messages, the reducer over them and the mapping from the server's answer. Pure (no
// React, no storage), so the rules are unit-tested. The shape is the old app's `Message`
// (frontend/context/chat-context.tsx) plus a delivery status for user messages.

import { ApiError } from "@/lib/api";

export interface VerificationFlag {
  claim: string;
  chunk_id?: string;
  reason?: string;
}

export interface UncheckedClaim {
  claim: string;
  reason: string;
}

export interface VerificationChecks {
  claims: number;
  supported: number;
  flagged: number;
  unchecked: number;
}

export interface AnswerCompletion {
  complete: boolean | null;
  truncated: boolean;
  retried: boolean;
  producer: string;
  model: string;
  finish_reason: string | null;
  prior_completion?: AnswerCompletion;
}

/** Why a question failed, so the message can say something true about it. */
export type SendErrorKind = "unreachable" | "not-active" | "rate-limit" | "server";

export interface SendError {
  kind: SendErrorKind;
  /** The server's own text (`{error}`), or the unreachable wording. */
  message: string;
  status: number;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  /** ISO time. */
  timestamp: string;
  /** User messages only: absent = delivered. */
  status?: "pending" | "failed";
  error?: SendError;
  // Assistant answers from qa_engine_v2: the faithfulness verdict and what is behind it.
  verified?: boolean | null;
  flags?: VerificationFlag[];
  unchecked?: UncheckedClaim[];
  checks?: VerificationChecks;
  model?: string;
  route?: ResultRoute;
  results?: ResultEvidence[];
  completion?: AnswerCompletion;
}

export type ChatAction =
  | { type: "add"; message: ChatMessage }
  | { type: "pending"; id: string }
  | { type: "fail"; id: string; error: SendError }
  /** The question was answered: mark it delivered and put the reply right after it. */
  | { type: "answer"; id: string; reply: ChatMessage }
  | { type: "clear" };

function delivered(message: ChatMessage): ChatMessage {
  const rest = { ...message };
  delete rest.status;
  delete rest.error;
  return rest;
}

/**
 * Applies one action. Unchanged messages keep their object identity (memoised rows don't
 * re-render). An answer or failure for a message that is gone (the chat was cleared while
 * it was in flight) is dropped instead of leaving an answer without its question.
 */
export function chatReducer(messages: ChatMessage[], action: ChatAction): ChatMessage[] {
  switch (action.type) {
    case "add":
      return [...messages, action.message];
    case "clear":
      return [];
    case "pending":
      return messages.map((m) => {
        if (m.id !== action.id) return m;
        const rest = { ...m };
        delete rest.error;
        return { ...rest, status: "pending" };
      });
    case "fail":
      return messages.map((m) => (m.id === action.id ? { ...m, status: "failed", error: action.error } : m));
    case "answer": {
      const at = messages.findIndex((m) => m.id === action.id);
      if (at < 0) return messages;
      return [...messages.slice(0, at), delivered(messages[at]), action.reply, ...messages.slice(at + 1)];
    }
  }
}

export function isWaiting(messages: ChatMessage[]): boolean {
  return messages.some((m) => m.status === "pending");
}

// ── The server's answer ──────────────────────────────────────────────────────

const isRecord = (value: unknown): value is Record<string, unknown> =>
  !!value && typeof value === "object" && !Array.isArray(value);

const isCount = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value) && value >= 0;

export function parseCompletion(value: unknown, depth = 0): AnswerCompletion | undefined {
  if (!isRecord(value) || !(typeof value.complete === "boolean" || value.complete === null) ||
      typeof value.truncated !== "boolean" || typeof value.retried !== "boolean" ||
      typeof value.producer !== "string" || typeof value.model !== "string" ||
      !(typeof value.finish_reason === "string" || value.finish_reason === null)) return undefined;
  const prior = depth < 2 ? parseCompletion(value.prior_completion, depth + 1) : undefined;
  return { complete: value.truncated ? false : value.complete, truncated: value.truncated,
    retried: value.retried, producer: value.producer, model: value.model, finish_reason: value.finish_reason,
    ...(prior ? { prior_completion: prior } : {}) };
}

export function parseFlags(value: unknown): VerificationFlag[] | undefined {
  if (!Array.isArray(value)) return undefined;
  return value.filter(isRecord).flatMap((f) =>
    typeof f.claim === "string"
      ? [
          {
            claim: f.claim,
            ...(typeof f.chunk_id === "string" ? { chunk_id: f.chunk_id } : {}),
            ...(typeof f.reason === "string" && f.reason ? { reason: f.reason } : {}),
          },
        ]
      : [],
  );
}

export function parseUnchecked(value: unknown): UncheckedClaim[] | undefined {
  if (!Array.isArray(value)) return undefined;
  return value
    .filter(isRecord)
    .flatMap((u) => (typeof u.claim === "string" ? [{ claim: u.claim, reason: typeof u.reason === "string" ? u.reason : "" }] : []));
}

export function parseChecks(value: unknown): VerificationChecks | undefined {
  if (!isRecord(value)) return undefined;
  const { claims, supported, flagged, unchecked } = value;
  if (![claims, supported, flagged, unchecked].every(isCount)) return undefined;
  return { claims: claims as number, supported: supported as number, flagged: flagged as number, unchecked: unchecked as number };
}

/**
 * POST /api/chat's body as an assistant message, or null when it has no answer text (the
 * caller then reports a server error rather than showing an empty bubble). A body without
 * `verified` (pipeline v1) carries no verdict, so none is shown.
 */
export function answerToMessage(body: unknown, meta: { id: string; now: Date }): ChatMessage | null {
  if (!isRecord(body) || typeof body.answer !== "string" || !body.answer.trim()) return null;
  const verified = typeof body.verified === "boolean" || body.verified === null ? body.verified : undefined;
  const flags = parseFlags(body.flags);
  const unchecked = parseUnchecked(body.unchecked);
  const checks = parseChecks(body.checks);
  const completion = parseCompletion(body.completion);
  return {
    id: meta.id,
    role: "assistant",
    content: body.answer.trim(),
    timestamp: meta.now.toISOString(),
    route: parseResultRoute(body.route),
    results: parseResultEvidence(body.results),
    ...(verified !== undefined ? { verified } : {}),
    ...(flags ? { flags } : {}),
    ...(unchecked ? { unchecked } : {}),
    ...(checks ? { checks } : {}),
    ...(completion ? { completion } : {}),
    ...(typeof body.model === "string" && body.model ? { model: body.model } : {}),
  };
}

// ── Errors ───────────────────────────────────────────────────────────────────

/** A caught error as a SendError that keeps the server's own text. */
export function classifySendError(error: unknown): SendError {
  if (error instanceof ApiError) {
    const kind: SendErrorKind = error.unreachable
      ? "unreachable"
      : error.status === 409
        ? "not-active"
        : error.status === 429 || /rate.?limit|quota/i.test(error.message)
          ? "rate-limit"
          : "server";
    return { kind, message: error.message, status: error.status };
  }
  return { kind: "server", message: error instanceof Error && error.message ? error.message : "Something went wrong.", status: 0 };
}

export const SEND_ERROR_TITLES: Record<SendErrorKind, string> = {
  unreachable: "The server could not be reached",
  "not-active": "Chat isn't active for this paper",
  "rate-limit": "The model is rate limited",
  server: "The server could not answer",
};

// ── Starter questions ────────────────────────────────────────────────────────

const TITLE_MAX = 90;

/** Questions to fill the composer with, built from the paper's title. */
export function starterQuestions(title: string | null | undefined): string[] {
  const clean = (title ?? "").replace(/\s+/g, " ").trim();
  const short = clean.length > TITLE_MAX ? `${clean.slice(0, TITLE_MAX).replace(/\s+\S*$/, "")}…` : clean;
  const subject = short ? `"${short}"` : "this paper";
  return [
    `What problem does ${subject} address, and what is its main idea?`,
    `How does the method in ${subject} work?`,
    "Which datasets and metrics are used to evaluate it, and what are the headline results?",
    "What limitations or future work do the authors mention?",
  ];
}
