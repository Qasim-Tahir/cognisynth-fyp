// Browser downloads. One copy of the anchor-click dance the old UI repeated five times.

import { apiFetch, errorFromBody, type RunIdentity } from "./api";

const REVOKE_AFTER_MS = 10_000;

/** Saves a Blob under `filename`. The object URL is revoked once the browser has it. */
export function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.rel = "noopener";
  anchor.style.display = "none";
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), REVOKE_AFTER_MS);
}

export function downloadText(text: string, filename: string, type = "text/plain;charset=utf-8"): void {
  downloadBlob(new Blob([text], { type }), filename);
}

/**
 * Fetches a run's API file (always pinned to `identity`) and saves it. Errors are thrown as ApiError
 * with the server's message, so a failed export never saves an HTML or JSON error page.
 */
export async function downloadUrl(path: string, filename: string, identity: RunIdentity): Promise<void> {
  const res = await apiFetch(path, { identity });
  if (!res.ok) {
    let body: unknown = null;
    try {
      body = await res.json();
    } catch {
      // not JSON: errorFromBody falls back to the status
    }
    throw errorFromBody(res.status, body, "The download failed.");
  }
  downloadBlob(await res.blob(), filename);
}
