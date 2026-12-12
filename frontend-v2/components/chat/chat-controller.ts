// The chat page's state machine, with no React in it so the flows are unit-tested against a
// stubbed `fetch`: ask -> answer, ask -> "not active" -> activate -> retry, ask -> unreachable
// -> retry, and switching papers. One instance lives for the whole tab (chat-store.ts), so
// leaving the page or switching papers never drops a question that is still being answered.
//
// Rules:
// - history belongs to one saved run (history.ts); switching the run swaps it. A question in
//   flight stays `pending` in its run, keeps the composer blocked when that run is shown again,
//   and its late answer lands in the shown list (or in storage if another run is shown);
// - every write re-reads the run's latest stored history and applies the action to that, so a
//   late answer never overwrites messages another writer (another tab) added meanwhile;
// - activation (POST /api/runs/activate) happens only from `activate()`, which only the
//   button calls. Nothing here activates on load, on a failed question or on a retry;
// - a status read or activation result for a run the tab has left is dropped, but the status
//   is still re-read afterwards, because the server's active paper changed;
// - a failed question keeps its text and the server's own error, and `retry` re-sends it.

import { ApiError, fetchJson, postJson, type FetchOptions, type RunIdentity } from "@/lib/api";
import { runKey } from "@/lib/run-storage";

import { availability, composerBlock, type Availability, type ChatStatus, type StatusRead } from "./availability";
import { HISTORY_NAME, clearHistory, readHistory, saveHistory, type LiveIds } from "./history";
import { conversationBefore } from "./conversation";
import {
  answerToMessage,
  chatReducer,
  classifySendError,
  isWaiting,
  type ChatAction,
  type ChatMessage,
  type SendError,
} from "./messages";

export const STATUS_TIMEOUT_MS = 8000;

export type ActivationState = { phase: "idle" } | { phase: "activating" } | { phase: "failed"; error: SendError };

export interface ChatContextInput {
  identity: RunIdentity | null;
  /** `paper.capabilities.retrieval` of the selected run. */
  retrieval: boolean | undefined;
  pipelineRunning: boolean;
}

export interface ChatState {
  /** The run `messages` belong to; null before the first context. */
  runId: string | null;
  messages: ChatMessage[];
  read: StatusRead;
  activation: ActivationState;
  context: ChatContextInput;
}

export interface ChatDeps {
  fetchJson: <T>(path: string, options?: FetchOptions) => Promise<T>;
  postJson: <T>(path: string, data: unknown, options?: FetchOptions) => Promise<T>;
  /** The stored conversation, or null when nothing is stored (or storage is blocked). */
  readHistory: (runId: string, live?: LiveIds) => ChatMessage[] | null;
  saveHistory: (runId: string, messages: ChatMessage[]) => void;
  clearHistory: (runId: string) => void;
  now: () => Date;
  newId: () => string;
}

const randomId = () =>
  typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
    ? crypto.randomUUID()
    : `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;

export const DEFAULT_DEPS: ChatDeps = {
  fetchJson,
  postJson,
  readHistory,
  saveHistory,
  clearHistory,
  now: () => new Date(),
  newId: randomId,
};

const NO_CONTEXT: ChatContextInput = { identity: null, retrieval: undefined, pipelineRunning: false };

export const INITIAL_CHAT_STATE: ChatState = {
  runId: null,
  messages: [],
  read: { phase: "loading" },
  activation: { phase: "idle" },
  context: NO_CONTEXT,
};

/** A 200 whose body isn't the chat-status shape (say, HTML from something else on the port) is an error. */
export function parseChatStatus(body: unknown): ChatStatus {
  const record = body && typeof body === "object" && !Array.isArray(body) ? (body as Record<string, unknown>) : null;
  const paper = record?.paper as Record<string, unknown> | null | undefined;
  const valid =
    !!record &&
    typeof record.busy === "boolean" &&
    (paper === null || (!!paper && typeof paper.run_id === "string" && typeof paper.paper_sha256 === "string"));
  if (!valid) throw new Error("The server sent a chat status this page can't read.");
  return {
    busy: record.busy as boolean,
    paper: paper ? { run_id: paper.run_id as string, paper_sha256: paper.paper_sha256 as string } : null,
  };
}

const sameIdentity = (a: RunIdentity | null, b: RunIdentity | null) =>
  !!a && !!b && a.run_id === b.run_id && a.paper_sha256 === b.paper_sha256;

export class ChatController {
  private state: ChatState = INITIAL_CHAT_STATE;
  private readonly listeners = new Set<() => void>();
  private statusToken = 0;
  /** Questions with a request in flight, per run. */
  private readonly inflight = new Map<string, Set<string>>();
  /** The run an activation request is running for. */
  private activatingRun: string | null = null;
  /** The last history written or read per run: all there is to go on when browser storage is blocked. */
  private readonly memory = new Map<string, ChatMessage[]>();

  constructor(private readonly deps: ChatDeps = DEFAULT_DEPS) {}

  getState = (): ChatState => this.state;

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };

  private set(patch: Partial<ChatState>): void {
    this.state = { ...this.state, ...patch };
    for (const listener of this.listeners) listener();
  }

  /** What the page can do right now. */
  availability = (): Availability => {
    const { context, read } = this.state;
    return availability({ ...context, read });
  };

  /** Why the composer is disabled, or null. */
  composerBlock = (): string | null => composerBlock(this.availability(), isWaiting(this.state.messages));

  private live(runId: string): LiveIds {
    return this.inflight.get(runId) ?? new Set();
  }

  /** A run's conversation as stored right now (this page's own in-flight questions stay pending). */
  private latest(runId: string, live: LiveIds = this.live(runId)): ChatMessage[] {
    const stored = this.deps.readHistory(runId, live);
    const messages = stored ?? this.memory.get(runId) ?? [];
    this.memory.set(runId, messages);
    return messages;
  }

  /**
   * Tells the controller which run the tab is on. A new run swaps in its own history and
   * re-reads the chat status; the same run only updates the flags. A pipeline run that just
   * finished may have changed the active paper, so the status is re-read then too.
   */
  setContext = (context: ChatContextInput): void => {
    const previous = this.state.context;
    const switched = context.identity ? !sameIdentity(context.identity, previous.identity) : previous.identity !== null;
    if (switched) {
      const runId = context.identity?.run_id ?? null;
      this.statusToken++;
      this.set({
        context,
        runId,
        messages: runId ? this.latest(runId) : [],
        read: { phase: "loading" },
        activation: runId && this.activatingRun === runId ? { phase: "activating" } : { phase: "idle" },
      });
      if (context.identity) void this.refreshStatus();
      return;
    }
    this.set({ context });
    if (previous.pipelineRunning && !context.pipelineRunning) void this.refreshStatus();
  };

  /**
   * Another tab wrote to browser storage: if it was this run's conversation, show it. Its
   * pending questions stay pending (they are in flight there, not lost).
   */
  handleStorage = (key: string | null): void => {
    const runId = this.state.runId;
    if (!runId || (key !== null && key !== runKey(runId, HISTORY_NAME))) return;
    const messages = this.deps.readHistory(runId, "all") ?? [];
    this.memory.set(runId, messages);
    this.set({ messages });
  };

  /** Re-reads GET /api/chat-status (read only). Safe to call at any time. */
  refreshStatus = async (): Promise<void> => {
    const identity = this.state.context.identity;
    if (!identity) return;
    const token = ++this.statusToken;
    // An answer already on screen stays until the new one arrives, so a re-check doesn't flash "Checking…".
    if (this.state.read.phase === "loading") this.set({ read: { phase: "loading" } });
    let read: StatusRead;
    try {
      const body = await this.deps.fetchJson<unknown>("/api/chat-status", { signal: AbortSignal.timeout(STATUS_TIMEOUT_MS) });
      read = { phase: "ready", status: parseChatStatus(body) };
    } catch (error) {
      read = { phase: "error", error };
    }
    // A newer read, or another paper, superseded this one.
    if (token !== this.statusToken || !sameIdentity(identity, this.state.context.identity)) return;
    this.set({ read });
  };

  /** Applies an action to a run's latest stored history, and shows it if that run is shown. */
  private commit(runId: string, action: ChatAction): void {
    const base = this.latest(runId);
    const next = chatReducer(base, action);
    if (next === base) return;
    this.memory.set(runId, next);
    this.deps.saveHistory(runId, next);
    if (runId === this.state.runId) this.set({ messages: next });
  }

  private track(runId: string, id: string, on: boolean): void {
    const ids = this.inflight.get(runId) ?? new Set<string>();
    if (on) ids.add(id);
    else ids.delete(id);
    if (ids.size) this.inflight.set(runId, ids);
    else this.inflight.delete(runId);
  }

  /**
   * Asks a question. Returns false (and does nothing) when chat can't take it right now,
   * so the composer keeps the draft. One question at a time per tab.
   */
  send = (text: string): boolean => {
    const question = text.trim();
    const identity = this.state.context.identity;
    if (!question || !identity || this.composerBlock() !== null) return false;
    const id = this.deps.newId();
    this.track(identity.run_id, id, true);
    this.commit(identity.run_id, {
      type: "add",
      message: { id, role: "user", content: question, timestamp: this.deps.now().toISOString(), status: "pending" },
    });
    void this.deliver(identity, id, question);
    return true;
  };

  /** Re-sends a failed question (the same message; its answer lands right after it). */
  retry = (id: string): boolean => {
    const identity = this.state.context.identity;
    const message = this.state.messages.find((m) => m.id === id);
    if (!identity || !message || message.role !== "user" || message.status !== "failed") return false;
    if (this.composerBlock() !== null) return false;
    this.track(identity.run_id, id, true);
    this.commit(identity.run_id, { type: "pending", id });
    void this.deliver(identity, id, message.content);
    return true;
  };

  private async deliver(identity: RunIdentity, id: string, question: string): Promise<void> {
    try {
      const conversation = conversationBefore(this.latest(identity.run_id), id, identity.run_id);
      const body = await this.deps.postJson<unknown>("/api/chat", { message: question, ...(conversation ? { conversation } : {}) }, { identity });
      const reply = answerToMessage(body, { id: this.deps.newId(), now: this.deps.now() });
      if (!reply) throw new ApiError("The server answered without any text.", 200);
      this.track(identity.run_id, id, false);
      this.commit(identity.run_id, { type: "answer", id, reply });
    } catch (error) {
      this.track(identity.run_id, id, false);
      this.commit(identity.run_id, { type: "fail", id, error: classifySendError(error) });
      // A refusal means the server's active paper isn't this one (or it is switching): re-read it.
      if (error instanceof ApiError && !error.unreachable && sameIdentity(identity, this.state.context.identity)) {
        void this.refreshStatus();
      }
    }
  }

  /**
   * Activates chat for the selected paper: POST /api/runs/activate restores its graph and
   * vectors and restarts the answer worker. No model call, but it changes the server's
   * active paper for every tab. Only the Activate button calls this.
   */
  activate = async (): Promise<void> => {
    const identity = this.state.context.identity;
    const state = this.availability();
    if (!identity || state.kind !== "inactive" || !state.canActivate || this.activatingRun !== null) return;
    this.activatingRun = identity.run_id;
    this.set({ activation: { phase: "activating" } });
    let failure: SendError | null = null;
    try {
      await this.deps.postJson<unknown>("/api/runs/activate", {}, { identity });
    } catch (error) {
      failure = classifySendError(error);
    }
    this.activatingRun = null;
    // If the tab moved to another paper meanwhile, its panel is not ours to change...
    if (sameIdentity(identity, this.state.context.identity)) {
      this.set({ activation: failure ? { phase: "failed", error: failure } : { phase: "idle" } });
    }
    // ...but the server's active paper changed, so whichever paper is shown re-reads it.
    await this.refreshStatus();
  };

  /** Deletes this paper's conversation. */
  clear = (): void => {
    const runId = this.state.runId;
    if (!runId) return;
    this.deps.clearHistory(runId);
    this.memory.set(runId, []);
    this.set({ messages: [] });
  };
}
