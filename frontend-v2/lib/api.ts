// The one place v2 talks to server.js. Every artifact read carries the selected run's
// identity (runId + paperSha256), so the server answers from that saved run or fails;
// it never falls back to whatever paper was processed last (docs/design/saved_runs.md).

export const API_BASE_URL = (process.env.NEXT_PUBLIC_API_URL || "http://localhost:5000").replace(/\/+$/, "");

/** The pair that names one saved run. Both come from GET /api/runs. */
export interface RunIdentity {
  run_id: string;
  paper_sha256: string;
}

/** A completed saved run as GET /api/runs and /api/runs/:id/demo describe it. */
export interface SavedPaper extends RunIdentity {
  status: string;
  title: string;
  stem?: string;
  original_filename?: string | null;
  started_at?: string;
  completed_at?: string;
  provenance?: string;
  research_complete?: boolean;
  summary_fields?: number;
  summary_completion?: { state: "complete" | "incomplete" | "unknown"; truncation_checked: boolean; reasons: string[] };
  presentation_profiles?: string[];
  capabilities?: Partial<Record<"manuscript" | "pdf" | "summary" | "graph" | "figures" | "tables" | "retrieval", boolean>>;
}

/**
 * A failed request. `status` is the HTTP status, or 0 when the server could not be reached.
 * `stage` and `detail` are set by the pipeline routes (`{error, stage, detail}`).
 */
export class ApiError extends Error {
  readonly status: number;
  readonly stage?: string;
  readonly detail?: string;

  constructor(message: string, status: number, stage?: string, detail?: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.stage = stage;
    this.detail = detail;
  }

  /** True when nothing answered: the backend on :5000 is down or blocked. */
  get unreachable(): boolean {
    return this.status === 0;
  }
}

/** Thrown instead of a result when the selected run changed while the request was in flight. */
export class StaleRunError extends Error {
  constructor() {
    super("The selected paper changed while this request was running.");
    this.name = "StaleRunError";
  }
}

export const UNREACHABLE_MESSAGE = `Cannot reach the CogniSynth server at ${API_BASE_URL}. Start it with \`node server.js\`.`;

/** Absolute URL for an API path; with `identity`, pinned to that saved run. */
export function apiUrl(path: string, identity?: RunIdentity | null): string {
  const url = new URL(path.startsWith("http") ? path : `${API_BASE_URL}${path.startsWith("/") ? "" : "/"}${path}`);
  if (identity) {
    url.searchParams.set("runId", identity.run_id);
    url.searchParams.set("paperSha256", identity.paper_sha256);
  }
  return url.toString();
}

/** Builds the ApiError for a non-2xx response from its (possibly non-JSON) body. */
export function errorFromBody(status: number, body: unknown, fallback?: string): ApiError {
  const record = body && typeof body === "object" ? (body as Record<string, unknown>) : {};
  const text = (key: string) => (typeof record[key] === "string" && record[key] ? (record[key] as string) : undefined);
  const message = text("error") || text("message") || fallback || `The server answered HTTP ${status}.`;
  return new ApiError(message, status, text("stage"), text("detail"));
}

async function readBody(res: Response): Promise<unknown> {
  const raw = await res.text();
  if (!raw) return null;
  try {
    return JSON.parse(raw);
  } catch {
    return raw;
  }
}

export interface FetchOptions extends RequestInit {
  /** Pin the request to this saved run (query string for GET, also merged into JSON bodies). */
  identity?: RunIdentity | null;
}

/** Merges the identity into a JSON object body; any other body is sent unchanged. */
export function withIdentityBody(body: BodyInit | null | undefined, identity: RunIdentity): BodyInit | null | undefined {
  if (typeof body !== "string") return body;
  let parsed: unknown;
  try {
    parsed = JSON.parse(body);
  } catch {
    return body;
  }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return body;
  return JSON.stringify({ ...parsed, runId: identity.run_id, paperSha256: identity.paper_sha256 });
}

/** `fetch` with identity pinning; network failures become `ApiError` with status 0. */
export async function apiFetch(path: string, { identity, ...init }: FetchOptions = {}): Promise<Response> {
  const body = identity ? withIdentityBody(init.body, identity) : init.body;
  try {
    return await fetch(apiUrl(path, identity), { ...init, body });
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    throw new ApiError(UNREACHABLE_MESSAGE, 0);
  }
}

/** GET/POST returning parsed JSON; throws `ApiError` carrying the server's message. */
export async function fetchJson<T>(path: string, options: FetchOptions = {}): Promise<T> {
  const res = await apiFetch(path, options);
  const body = await readBody(res);
  if (!res.ok) throw errorFromBody(res.status, body);
  return body as T;
}

/** JSON body helper: `postJson("/api/chat", {message}, {identity})`. */
export function postJson<T>(path: string, data: unknown, options: FetchOptions = {}): Promise<T> {
  const headers = new Headers(options.headers);
  headers.set("Content-Type", "application/json");
  return fetchJson<T>(path, { ...options, method: "POST", headers, body: JSON.stringify(data) });
}

/** A one-line, user-facing description of any error a page caught. */
export function describeError(error: unknown): string {
  if (error instanceof ApiError) return error.message;
  if (error instanceof Error && error.message) return error.message;
  return "Something went wrong.";
}
