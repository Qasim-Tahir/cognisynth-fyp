// Shared by the presentations tests: a raw API deck (as presentation_api.js returns it).

export const IDENTITY = { run_id: "run-a", paper_sha256: "sha-a" };

export function rawDeck(over: { version?: string; profile?: string; run_id?: string; paper_sha256?: string } = {}) {
  return {
    version: over.version ?? "v1",
    plan: {
      profile: over.profile ?? "short",
      run_id: over.run_id ?? IDENTITY.run_id,
      paper_sha256: over.paper_sha256 ?? IDENTITY.paper_sha256,
      paper_title: "A Paper",
      slides: [
        {
          id: "s1",
          section: "core",
          purpose: "title",
          title: "A Paper",
          takeaway: "A Paper",
          statements: [],
          source_ids: [],
        },
        {
          id: "s2",
          section: "core",
          purpose: "method",
          title: "Method",
          takeaway: "takeaway",
          statements: [{ text: "We compress [E1] contexts.", display_text: null }],
          source_ids: ["src-1"],
        },
        { id: "s3", section: "appendix", purpose: "x", title: "Extra", takeaway: "t", statements: [], source_ids: ["src-2"] },
      ],
    },
    sources: [
      { id: "src-1", text: "Passage one.", resolved: true, locations: [{ chunk_id: "chunk_1", pages: [2, 3], section: "Method" }] },
      { id: "src-2", text: "Passage two.", resolved: false, locations: [] },
    ],
    review: [{ code: "numbers", title: "Check reported numbers", message: "m", slides: [2] }],
    recovered: false,
    report: { core_slides: 2, appendix_slides: 0, notes_style: "presenter-v1" },
  };
}

export function rawVersion(version: string, profile: string, created_at = "2026-10-14T19:42:53+00:00") {
  return { version, profile, created_at, renderer_version: "controlled-v3" };
}
