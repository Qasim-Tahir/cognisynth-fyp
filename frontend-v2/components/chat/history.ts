import { parseResultEvidence, parseResultRoute } from "@/components/results/evidence";
// Chat history in browser storage, one conversation per saved run
// (`cognisynth:v2:<runId>:chat`, lib/run-storage.ts). Another paper never sees it. What is
// read back is validated message by message: a corrupted or hand-edited value yields an
// empty or shorter history, never an exception.

import { readRunValue, removeRunValue, writeRunValue } from "@/lib/run-storage";

import {
  parseChecks,
  parseCompletion,
  parseFlags,
  parseUnchecked,
  type ChatMessage,
  type SendError,
  type SendErrorKind,
} from "./messages";

export const HISTORY_NAME = "chat";
/** The newest messages kept; older ones are dropped on save so storage can't grow without bound. */
export const MAX_MESSAGES = 200;

export const INTERRUPTED: SendError = {
  kind: "server",
  message: "The page was closed or reloaded before an answer arrived. Nothing was lost; ask again.",
  status: 0,
};

const KINDS: SendErrorKind[] = ["unreachable", "not-active", "rate-limit", "server"];
const isRecord = (value: unknown): value is Record<string, unknown> =>
  !!value && typeof value === "object" && !Array.isArray(value);

function parseError(value: unknown): SendError | undefined {
  if (!isRecord(value) || typeof value.message !== "string") return undefined;
  const kind = KINDS.find((k) => k === value.kind) ?? "server";
  return { kind, message: value.message, status: typeof value.status === "number" ? value.status : 0 };
}

/**
 * Ids of questions this page still has a request in flight for ("all" keeps every stored
 * pending question pending, to show what another tab wrote). Any other pending question has
 * no answer coming and is shown as failed.
 */
export type LiveIds = ReadonlySet<string> | "all";

const isLive = (live: LiveIds | undefined, id: string) => live === "all" || !!live?.has(id);

/** One stored value as a message, or null when it isn't one. */
export function parseMessage(value: unknown, live?: LiveIds): ChatMessage | null {
  if (!isRecord(value)) return null;
  const { id, role, content, timestamp } = value;
  if (typeof id !== "string" || !id || (role !== "user" && role !== "assistant") || typeof content !== "string") return null;
  if (typeof timestamp !== "string") return null;
  const message: ChatMessage = { id, role, content, timestamp };
  if (role === "user") {
    // A pending question with no request of ours behind it has no answer coming: offer Retry.
    if (value.status === "pending" && isLive(live, id)) return { ...message, status: "pending" };
    if (value.status === "pending") return { ...message, status: "failed", error: INTERRUPTED };
    if (value.status === "failed") return { ...message, status: "failed", error: parseError(value.error) ?? INTERRUPTED };
    return message;
  }
  if (typeof value.verified === "boolean" || value.verified === null) message.verified = value.verified;
  const flags = parseFlags(value.flags);
  const unchecked = parseUnchecked(value.unchecked);
  const checks = parseChecks(value.checks);
  if (flags) message.flags = flags;
  if (unchecked) message.unchecked = unchecked;
  if (checks) message.checks = checks;
  const completion = parseCompletion(value.completion);
  if (completion) message.completion = completion;
  message.route = parseResultRoute(value.route);
  message.results = parseResultEvidence(value.results);
  if (typeof value.model === "string" && value.model) message.model = value.model;
  return message;
}

/** A stored value as a history: only valid messages, no repeated ids, at most MAX_MESSAGES. */
export function parseHistory(value: unknown, live?: LiveIds): ChatMessage[] {
  if (!Array.isArray(value)) return [];
  const seen = new Set<string>();
  const messages: ChatMessage[] = [];
  for (const item of value) {
    const message = parseMessage(item, live);
    if (!message || seen.has(message.id)) continue;
    seen.add(message.id);
    messages.push(message);
  }
  return messages.slice(-MAX_MESSAGES);
}

/** The stored conversation, or null when nothing is stored (or storage is blocked). */
export function readHistory(runId: string, live?: LiveIds): ChatMessage[] | null {
  const stored = readRunValue<unknown>(runId, HISTORY_NAME);
  return stored === null ? null : parseHistory(stored, live);
}

export function loadHistory(runId: string, live?: LiveIds): ChatMessage[] {
  return readHistory(runId, live) ?? [];
}

export function saveHistory(runId: string, messages: ChatMessage[]): void {
  if (messages.length === 0) removeRunValue(runId, HISTORY_NAME);
  else writeRunValue(runId, HISTORY_NAME, messages.slice(-MAX_MESSAGES));
}

export function clearHistory(runId: string): void {
  removeRunValue(runId, HISTORY_NAME);
}
