// Presentations: the shapes of presentation_api.js answers, read defensively, and the pure
// helpers the page uses (identity check, outline text, version lists, what to remember).
// Routes: GET /api/presentations?profile=, GET /api/presentations/:version, POST /api/presentations,
// GET /api/presentations/:version/download.

import type { RunIdentity } from "@/lib/api";

export type Profile = "short" | "standard";

export const PROFILES: Array<{ value: Profile; label: string; detail: string }> = [
  { value: "short", label: "Short", detail: "6–8 slides" },
  { value: "standard", label: "Standard", detail: "10–12 slides" },
];

export const DEFAULT_PROFILE: Profile = "standard";

export interface VersionInfo {
  version: string;
  profile: string;
  created_at?: string;
  renderer_version?: string;
}

export interface Statement {
  text: string;
  display_text?: string | null;
}

export interface Slide {
  id: string;
  title: string;
  section: string;
  purpose: string;
  takeaway: string;
  statements: Statement[];
  source_ids: string[];
}

export interface SourceLocation {
  chunk_id?: string;
  pages: number[];
  section?: string;
}

export interface Source {
  id: string;
  text: string;
  resolved: boolean;
  locations: SourceLocation[];
}

export interface ReviewNote {
  code: string;
  title: string;
  message: string;
  slides: number[];
}

export interface PresentationResult {
  version: string;
  plan: { profile: string; run_id: string; paper_sha256: string; paper_title: string; slides: Slide[] };
  sources: Source[];
  review: ReviewNote[];
  recovered: boolean;
  report: { core_slides: number; appendix_slides: number; notes_style?: string };
}

export interface Listing {
  versions: VersionInfo[];
  result: PresentationResult | null;
}

const str = (v: unknown): string => (typeof v === "string" ? v : "");
const obj = (v: unknown): Record<string, unknown> => (v && typeof v === "object" ? (v as Record<string, unknown>) : {});
const list = (v: unknown): unknown[] => (Array.isArray(v) ? v : []);
const numbers = (v: unknown): number[] => list(v).filter((n): n is number => typeof n === "number");
const strings = (v: unknown): string[] => list(v).filter((s): s is string => typeof s === "string");
const count = (v: unknown): number => (typeof v === "number" && Number.isFinite(v) ? v : 0);

function parseSlide(raw: unknown): Slide | null {
  const s = obj(raw);
  if (typeof s.id !== "string") return null;
  return {
    id: s.id,
    title: str(s.title),
    section: str(s.section),
    purpose: str(s.purpose),
    takeaway: str(s.takeaway),
    statements: list(s.statements).flatMap((st) => {
      const o = obj(st);
      return typeof o.text === "string"
        ? [{ text: o.text, display_text: typeof o.display_text === "string" ? o.display_text : null }]
        : [];
    }),
    source_ids: strings(s.source_ids),
  };
}

function parseSource(raw: unknown): Source | null {
  const s = obj(raw);
  if (typeof s.id !== "string") return null;
  return {
    id: s.id,
    text: str(s.text),
    resolved: s.resolved === true,
    locations: list(s.locations).map((loc) => {
      const l = obj(loc);
      return { chunk_id: str(l.chunk_id) || undefined, pages: numbers(l.pages), section: str(l.section) || undefined };
    }),
  };
}

/** A presentation result as the API returns it, or null when it lacks the fields the page needs. */
export function parseResult(data: unknown): PresentationResult | null {
  const d = obj(data);
  const plan = obj(d.plan);
  if (typeof d.version !== "string" || !d.version || typeof plan.run_id !== "string" || typeof plan.paper_sha256 !== "string") {
    return null;
  }
  if (!Array.isArray(plan.slides)) return null;
  const report = obj(d.report);
  return {
    version: d.version,
    plan: {
      profile: str(plan.profile),
      run_id: plan.run_id,
      paper_sha256: plan.paper_sha256,
      paper_title: str(plan.paper_title),
      slides: plan.slides.map(parseSlide).filter((s): s is Slide => s !== null),
    },
    sources: list(d.sources).map(parseSource).filter((s): s is Source => s !== null),
    review: list(d.review).flatMap((note) => {
      const n = obj(note);
      return typeof n.code === "string"
        ? [{ code: n.code, title: str(n.title), message: str(n.message), slides: numbers(n.slides) }]
        : [];
    }),
    recovered: d.recovered === true,
    report: {
      core_slides: count(report.core_slides),
      appendix_slides: count(report.appendix_slides),
      notes_style: str(report.notes_style) || undefined,
    },
  };
}

export function parseVersions(data: unknown): VersionInfo[] {
  return list(data).flatMap((raw) => {
    const v = obj(raw);
    return typeof v.version === "string"
      ? [{ version: v.version, profile: str(v.profile), created_at: str(v.created_at) || undefined, renderer_version: str(v.renderer_version) || undefined }]
      : [];
  });
}

/** `GET /api/presentations?profile=`: the saved versions and the newest deck of that profile. */
export function parseListing(data: unknown): Listing | null {
  const d = obj(data);
  if (!Array.isArray(d.versions)) return null;
  const result = d.result === null || d.result === undefined ? null : parseResult(d.result);
  if (d.result && !result) return null;
  return { versions: parseVersions(d.versions), result };
}

export function isProfile(value: unknown): value is Profile {
  return value === "short" || value === "standard";
}

/** The deck must be the selected paper's: both halves of the identity have to match. */
export function matchesRun(result: PresentationResult, identity: RunIdentity | null): boolean {
  return !!identity && result.plan.run_id === identity.run_id && result.plan.paper_sha256 === identity.paper_sha256;
}

export const WRONG_PAPER_MESSAGE = "The server returned a presentation for a different paper, so it was not shown.";

/** Strips evidence markers ([E1], (G2)) and zero-width characters from a statement. */
export function displayText(text: string): string {
  return text
    .replaceAll("\u200b", "")
    .replace(/\[\s*[EG]\d+(?:\s*[,;]\s*[EG]?\d+)*\s*\]|\([EG]\d+\)/g, "")
    .replace(/\s+/g, " ")
    .replace(/ +([.,;:!?])/g, "$1")
    .trim();
}

/** The one line the outline shows for a slide. */
export function slideSummary(slide: Slide): string {
  const first = slide.statements[0];
  return displayText(first?.display_text ?? first?.text ?? slide.takeaway);
}

export function coreSlides(result: PresentationResult): Slide[] {
  return result.plan.slides.filter((slide) => slide.section === "core");
}

/** Sources cited by the outline's slides, in the order the evidence lists them. */
export function citedSources(result: PresentationResult, slides: Slide[]): Source[] {
  const cited = new Set(slides.flatMap((slide) => slide.source_ids));
  return result.sources.filter((source) => cited.has(source.id));
}

/**
 * `presenter-v<N>` is the presenter-notes style of every current deck (v1 in presentation_render.py,
 * v2 in newer saved decks). The audit style and a missing style belong to decks saved earlier.
 */
export function isPresenterNotes(style: string | undefined): boolean {
  return /^presenter-v\d+$/.test(style ?? "");
}

/** Decks saved in an older format: appendix slides, or notes that are not a presenter-v<N> style. */
export function isOldFormat(result: PresentationResult): boolean {
  return result.report.appendix_slides > 0 || !isPresenterNotes(result.report.notes_style);
}

export function versionsForProfile(versions: VersionInfo[], profile: Profile): VersionInfo[] {
  return versions.filter((version) => version.profile === profile);
}

export function slideCount(result: PresentationResult): number {
  return result.report.core_slides + result.report.appendix_slides;
}

export function versionLabel(version: VersionInfo): string {
  if (!version.created_at) return version.version;
  const date = new Date(version.created_at);
  return Number.isNaN(date.getTime()) ? version.version : date.toLocaleString();
}

export function sourceHeading(source: Source): string {
  const sections = source.locations.map((l) => l.section).filter(Boolean);
  return `${sections.join("; ") || "Source passage"}${source.resolved ? "" : " · citation mapping incomplete"}`;
}

export function sourceLocations(source: Source): string {
  return source.locations
    .map((l) => [l.chunk_id, l.section, l.pages.length ? `pages ${l.pages.join(", ")}` : null].filter(Boolean).join(" · "))
    .filter(Boolean)
    .join("; ");
}

// ── What the page remembers for a run ───────────────────────────────────────

export const STORAGE_NAME = "presentation";

/**
 * What is remembered per run (a few bytes, not the deck): the chosen length and, when a deck was on
 * screen, its saved version id. The deck itself is re-read with GET.
 */
export interface StoredChoice {
  v: 1;
  profile: Profile;
  version: string | null;
}

/** The remembered choice, or null when nothing usable is stored. */
export function readStored(raw: unknown): StoredChoice | null {
  const s = obj(raw);
  if (s.v !== 1 || !isProfile(s.profile)) return null;
  return { v: 1, profile: s.profile, version: typeof s.version === "string" && s.version ? s.version : null };
}

export function toStored(profile: Profile, version: string | null): StoredChoice {
  return { v: 1, profile, version };
}

/**
 * The remembered version to load once the listing for its profile is in: only when it is a saved
 * version of that profile and not the deck the listing already shows.
 */
export function versionToRestore(stored: StoredChoice | null, profile: Profile, listing: Listing): string | null {
  if (!stored || stored.profile !== profile || !stored.version) return null;
  if (listing.result?.version === stored.version) return null;
  return versionsForProfile(listing.versions, profile).some((v) => v.version === stored.version) ? stored.version : null;
}

/**
 * After the saved listing for `profile` arrives: keep the deck the user was looking at when it
 * is one of the saved versions (they may have picked an older one), else show the newest saved.
 */
export function reconcile(shown: PresentationResult | null, profile: Profile, listing: Listing): PresentationResult | null {
  if (shown && shown.plan.profile === profile && listing.versions.some((v) => v.version === shown.version)) return shown;
  return listing.result;
}
