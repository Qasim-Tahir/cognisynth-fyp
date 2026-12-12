// The passage a citation points at (GET /api/chunk/:id). One request per chunk per run:
// chips for the same chunk share the promise, and the cache empties when the run changes,
// so an old answer's chip can't open a chunk of the next paper.

import { fetchJson, type RunIdentity } from "./api";
import { RunScopedCache } from "./run-storage";

/** GET /api/chunk/:id for a saved run (saved_runs.js): the graph chunk plus `section` and `identity`. */
export interface ChunkInfo {
  id: string;
  text: string;
  /** First page, derived here from `pages` (the server sends only `pages`). */
  page: number | null;
  pages: number[];
  section: string;
  section_path?: string[];
  type: string; // text | table | picture
  table_ref?: string;
  figure_type?: string;
  paper: string;
  pdf_available: boolean;
}

export const CHUNK_ID = /^chunk_\d{1,6}$/;

const cache = new RunScopedCache<Promise<ChunkInfo>>();

export function fetchChunk(identity: RunIdentity, id: string): Promise<ChunkInfo> {
  const chunks = cache.forRun(identity.run_id);
  let pending = chunks.get(id);
  if (!pending) {
    pending = fetchJson<Omit<ChunkInfo, "page"> & { page?: number | null }>(`/api/chunk/${encodeURIComponent(id)}`, {
      identity,
    }).then((c) => {
      const pages = Array.isArray(c.pages) ? c.pages.filter((p): p is number => typeof p === "number") : [];
      return { ...c, pages, page: typeof c.page === "number" ? c.page : (pages[0] ?? null) };
    });
    pending.catch(() => {
      if (chunks.get(id) === pending) chunks.delete(id); // let a later click retry
    });
    chunks.set(id, pending);
  }
  return pending;
}
