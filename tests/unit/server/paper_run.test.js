const { test, afterEach } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const os = require("node:os");
const runs = require("../../../paper_run");

const roots = [];
afterEach(() => { for (const root of roots.splice(0)) fs.rmSync(root, { recursive: true, force: true }); });
function setup(name = "upload", content = "%PDF-1.7\npaper") {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "paper-run-"));
  roots.push(root);
  const pdf = path.join(root, name);
  fs.writeFileSync(pdf, content);
  const run = runs.beginPaperRun(root, pdf, name);
  return { root, pdf, run };
}
function outputs(root, stem = "upload", title = "Paper") {
  const dir = path.join(root, "scratch/v2");
  for (const [name, data] of Object.entries({
    [`${stem}.json`]: {}, [`${stem}.graph.json`]: { stem, title, chunks: [], relations: [] },
    [`${stem}.figures.json`]: {}, [`${stem}.tables.json`]: {},
  })) fs.writeFileSync(path.join(dir, name), JSON.stringify(data));
  fs.writeFileSync(path.join(root, "paper_summary.md"), "## Problem\nText");
  fs.writeFileSync(path.join(root, "summary_debug_v2.json"), JSON.stringify({ title, field_contexts: {} }));
}

test("paper identity uses bytes, independent of upload filename", () => {
  const a = setup("a"); const b = setup("b"); const c = setup("c", "%PDF-1.7\nother");
  assert.equal(a.run.manifest.paper_sha256, b.run.manifest.paper_sha256);
  assert.notEqual(a.run.manifest.run_id, b.run.manifest.run_id);
  assert.notEqual(a.run.manifest.paper_sha256, c.run.manifest.paper_sha256);
  fs.unlinkSync(a.pdf);
  assert.match(fs.readFileSync(path.join(a.root, path.dirname(a.run.manifest_path), "paper.pdf"), "utf8"), /paper/);
});

test("fresh-stage preparation prevents reuse of an old summary or graph", () => {
  const { root, run } = setup(); outputs(root);
  runs.preparePaperStage(root, run, "summarize");
  assert.equal(fs.existsSync(path.join(root, "summary_debug_v2.json")), false);
  runs.preparePaperStage(root, run, "graph");
  assert.equal(fs.existsSync(path.join(root, "scratch/v2/upload.graph.json")), false);
  assert.throws(() => runs.finishPaperRun(root, run), /ENOENT/);
  assert.equal(runs.currentPaperRun(root).status, "running");
  assert.throws(() => runs.preparePaperStage(root, run, "bogus"), /Unknown/);
});

test("completed snapshots survive replacement of shared outputs and later failures", () => {
  const { root, run, pdf } = setup(); outputs(root);
  const picture = path.join(root, "scratch/v2/pictures/upload/pic_1_#_pictures_0.png");
  fs.mkdirSync(path.dirname(picture), { recursive: true }); fs.writeFileSync(picture, "image");
  const paper = runs.finishPaperRun(root, run);
  assert.equal(paper.status, "complete");
  assert.ok(run.manifest.artifacts["image:pic_1_#_pictures_0.png"]);
  fs.writeFileSync(path.join(root, "paper_summary.md"), "different");
  assert.match(fs.readFileSync(path.join(root, path.dirname(run.manifest_path), "paper_summary.md"), "utf8"), /Text/);
  const next = runs.beginPaperRun(root, pdf, "upload");
  runs.failPaperRun(root, next);
  assert.equal(runs.currentPaperRun(root).status, "failed");
  assert.equal(JSON.parse(fs.readFileSync(path.join(root, run.manifest_path))).status, "complete");
});

test("rebuilding invalidates live identity but preserves the completed snapshot", () => {
  const { root, run } = setup(); outputs(root); runs.finishPaperRun(root, run);
  runs.invalidatePaperRun(root);
  assert.equal(runs.currentPaperRun(root).status, "invalidated");
  assert.equal(JSON.parse(fs.readFileSync(path.join(root, run.manifest_path))).status, "complete");
});
test("a post-snapshot completeness failure preserves the readable partial archive", () => {
  const { root, run } = setup(); outputs(root); runs.finishPaperRun(root, run);
  runs.failPaperRun(root, run);
  assert.equal(runs.currentPaperRun(root).status, "complete");
  assert.equal(JSON.parse(fs.readFileSync(path.join(root, run.manifest_path))).status, "complete");
});

test("mixed paper identities and modified source PDFs cannot be sealed", () => {
  const { root, run } = setup(); outputs(root, "upload", "Paper");
  fs.writeFileSync(path.join(root, "summary_debug_v2.json"), JSON.stringify({ title: "Other paper" }));
  assert.throws(() => runs.finishPaperRun(root, run), /same paper/);
  outputs(root);
  fs.writeFileSync(path.join(root, path.dirname(run.manifest_path), "paper.pdf"), "changed");
  assert.throws(() => runs.finishPaperRun(root, run), /PDF changed/);
});

test("pointer paths and identity are validated; unknown legacy data stays unknown", () => {
  const { root, run } = setup();
  const pointer = path.join(root, "scratch/v2/current_run.json");
  const value = JSON.parse(fs.readFileSync(pointer));
  fs.writeFileSync(pointer, JSON.stringify({ ...value, run_id: "different" }));
  assert.throws(() => runs.currentPaperRun(root), /identity/);
  fs.writeFileSync(pointer, JSON.stringify({ ...value, manifest_path: "../secret" }));
  assert.throws(() => runs.currentPaperRun(root), /path/);
  fs.unlinkSync(pointer);
  assert.equal(runs.currentPaperRun(root), null);
  runs.invalidatePaperRun(root);
  assert.throws(() => runs.beginPaperRun(root, path.join(root, "upload"), "../x"), /stem/);
  assert.equal(run.manifest.status, "running");
});

test("configuration is fingerprinted without serializing credentials", () => {
  process.env.GEMINI_API_KEY = "synthetic-private-value";
  try {
    const { root, run } = setup();
    assert.match(run.manifest.config_sha256, /^[a-f0-9]{64}$/);
    assert.doesNotMatch(fs.readFileSync(path.join(root, run.manifest_path), "utf8"), /synthetic-private-value/);
  } finally { delete process.env.GEMINI_API_KEY; }
});

test("model-chain configuration changes the run fingerprint", () => {
  const previous = process.env.V2_SUMMARY_MODELS;
  try {
    process.env.V2_SUMMARY_MODELS = "gemini:synthetic-a";
    const a = setup();
    process.env.V2_SUMMARY_MODELS = "groq:synthetic-b";
    const b = setup();
    assert.notEqual(a.run.manifest.config_sha256, b.run.manifest.config_sha256);
  } finally {
    if (previous === undefined) delete process.env.V2_SUMMARY_MODELS;
    else process.env.V2_SUMMARY_MODELS = previous;
  }
});
