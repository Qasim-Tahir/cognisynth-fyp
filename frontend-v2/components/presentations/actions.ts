// The Presentations page's requests, as plain async functions that take `fetchRun` as a
// parameter, so tests pass a stub and the page passes `usePaper().fetchRun` (which pins every
// request to the selected run and merges the identity into JSON bodies).
//
// Loading saved decks is GET only. `generateDeck` POSTs, which runs model calls on the server:
// the page calls it only from an explicit Generate / Regenerate click.

import type { FetchOptions, RunIdentity } from "@/lib/api";

import {
  WRONG_PAPER_MESSAGE,
  matchesRun,
  parseListing,
  parseResult,
  parseVersions,
  type Listing,
  type PresentationResult,
  type Profile,
  type VersionInfo,
} from "./model";

export type FetchRun = <T>(path: string, init?: FetchOptions) => Promise<T>;

/** Raised when the server answers with something other than the selected paper's deck. */
export class PresentationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "PresentationError";
  }
}

function accept(data: unknown, identity: RunIdentity | null): PresentationResult {
  const result = parseResult(data);
  if (!result) throw new PresentationError("The server answered with something that is not a presentation.");
  if (!matchesRun(result, identity)) throw new PresentationError(WRONG_PAPER_MESSAGE);
  return result;
}

/** Saved versions and the newest saved deck of `profile`. No generation happens here. */
export async function loadProfile(fetchRun: FetchRun, identity: RunIdentity | null, profile: Profile): Promise<Listing> {
  const listing = parseListing(await fetchRun<unknown>(`/api/presentations?profile=${profile}`));
  if (!listing) throw new PresentationError("The server answered with something that is not a list of presentations.");
  if (listing.result) accept(listing.result, identity);
  return listing;
}

/** One saved version by id. */
export async function loadVersion(fetchRun: FetchRun, identity: RunIdentity | null, version: string): Promise<PresentationResult> {
  return accept(await fetchRun<unknown>(`/api/presentations/${encodeURIComponent(version)}`), identity);
}

export interface Generated {
  result: PresentationResult;
  /** The saved versions after generating, or null when re-reading them failed (keep the old list). */
  versions: VersionInfo[] | null;
}

/**
 * POSTs `/api/presentations` (identity is merged into the JSON body by lib/api.ts). Without
 * `regenerate` the server returns an existing saved deck of the profile instead of building one.
 */
export async function generateDeck(
  fetchRun: FetchRun,
  identity: RunIdentity | null,
  profile: Profile,
  regenerate: boolean,
): Promise<Generated> {
  const body = await fetchRun<unknown>("/api/presentations", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ profile, regenerate }),
  });
  const result = accept(body, identity);
  let versions: VersionInfo[] | null = null;
  try {
    const saved = await fetchRun<{ versions?: unknown }>("/api/presentations");
    versions = parseVersions(saved?.versions);
  } catch {
    // The deck was built; only the version list is stale.
  }
  return { result, versions };
}

/** The route and file name for downloading a saved deck (`downloadUrl` adds the identity). */
export function downloadPath(version: string): string {
  return `/api/presentations/${encodeURIComponent(version)}/download`;
}
