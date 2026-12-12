// Unit tests for the upload checks, the progress stream and the source / export routes
// of server.js (run: npm test). No Python, no Neo4j: NEO4J_URI points at a closed port.
process.env.NEO4J_URI = "bolt://127.0.0.1:1";
process.env.PIPELINE_VERSION = "v2";
process.env.MAX_UPLOAD_MB = "1";

const { test, after, before } = require("node:test");
const assert = require("node:assert/strict");
const { once } = require("node:events");
const fs = require("node:fs");
const path = require("node:path");
const crypto = require("node:crypto");
const { app, driver, progress, failureDetail } = require("../../../server.js");

const UPLOADS = path.join(__dirname, "..", "..", "..", "uploads");
let server;
let base;

before(async () => {
  server = app.listen(0, "127.0.0.1");
  await once(server, "listening");
  base = `http://127.0.0.1:${server.address().port}`;
});

after(async () => {
  server.closeAllConnections();
  server.close();
  await driver.close();
});

const tempUploads = () =>
  fs.existsSync(UPLOADS) ? fs.readdirSync(UPLOADS).filter((f) => f !== "current_paper.pdf") : [];

function upload(name, type, body) {
  const form = new FormData();
  form.append("pdf", new Blob([body], { type }), name);
  return fetch(`${base}/api/process-pdf`, { method: "POST", body: form });
}

test("a non-PDF upload is refused before it is stored", async () => {
  const res = await upload("notes.txt", "text/plain", "hello");
  assert.equal(res.status, 415);
  assert.match((await res.json()).error, /Only PDF/);
});

test("a .pdf without the %PDF- signature is refused and its temp file removed", async () => {
  const before = tempUploads().length;
  const res = await upload("fake.pdf", "application/pdf", "not really a pdf");
  assert.equal(res.status, 415);
  assert.match((await res.json()).error, /signature/);
  assert.equal(tempUploads().length, before);
});

test("an upload over MAX_UPLOAD_MB is a 413", async () => {
  const big = Buffer.alloc(1.5 * 1024 * 1024, 0x20);
  big.write("%PDF-1.7\n");
  const res = await upload("big.pdf", "application/pdf", big);
  assert.equal(res.status, 413);
  assert.match((await res.json()).error, /larger than 1 MB/);
});

test("pipeline-status carries the progress state", async () => {
  const body = await (await fetch(`${base}/api/pipeline-status`)).json();
  assert.equal(body.running, false);
  assert.ok("progress" in body);
});

test("legacy files do not imply a bound paper or permit the new evidence path", async (t) => {
  const pointer = path.join(__dirname, "..", "..", "..", "scratch/v2/current_run.json");
  if (fs.existsSync(pointer)) return t.skip("a real paper pointer is present; preserving it");
  const identity = await (await fetch(`${base}/api/paper-identity`)).json();
  assert.equal(identity.paper, null);
  assert.equal(identity.provenance, "legacy-unbound");
  const response = await fetch(`${base}/api/presentation-evidence`);
  assert.equal(response.status, 409);
  assert.match((await response.json()).error, /Process a PDF/);
});

test("incomplete, invalidated and inconsistent live identities are rejected", async (t) => {
  const root = path.join(__dirname, "..", "..", "..");
  const pointer = path.join(root, "scratch/v2/current_run.json");
  if (fs.existsSync(pointer)) return t.skip("a real paper pointer is present; preserving it");
  const runId = crypto.randomUUID();
  const relative = `scratch/v2/runs/${runId}/manifest.json`;
  const file = path.join(root, relative);
  fs.mkdirSync(path.dirname(file), { recursive: true });
  t.after(() => {
    fs.rmSync(pointer, { force: true });
    fs.rmSync(path.dirname(file), { recursive: true, force: true });
  });
  for (const status of ["running", "failed", "invalidated"]) {
    const identity = { schema_version: 1, run_id: runId, paper_sha256: "a".repeat(64), status };
    fs.writeFileSync(file, JSON.stringify({ ...identity, status: status === "invalidated" ? "complete" : status }));
    fs.writeFileSync(pointer, JSON.stringify({ ...identity, manifest_path: relative }));
    const body = await (await fetch(`${base}/api/paper-identity`)).json();
    assert.equal(body.paper.status, status);
    assert.equal(body.paper.run_id, runId);
    assert.equal((await fetch(`${base}/api/presentation-evidence`)).status, 409);
  }
  const value = JSON.parse(fs.readFileSync(pointer));
  fs.writeFileSync(pointer, JSON.stringify({ ...value, run_id: "other" }));
  assert.equal((await fetch(`${base}/api/paper-identity`)).status, 409);
});

// Reads SSE `data:` messages until `count` have arrived.
async function readEvents(res, count) {
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  const events = [];
  while (events.length < count) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let sep;
    while ((sep = buf.indexOf("\n\n")) >= 0) {
      const block = buf.slice(0, sep);
      buf = buf.slice(sep + 2);
      const data = block.split("\n").find((l) => l.startsWith("data: "));
      if (data) events.push(JSON.parse(data.slice(6)));
    }
  }
  await reader.cancel();
  return events;
}

test("GET /api/progress streams the whole run state on every change", async () => {
  const ac = new AbortController();
  const res = await fetch(`${base}/api/progress`, { signal: ac.signal });
  assert.equal(res.status, 200);
  assert.match(res.headers.get("content-type"), /text\/event-stream/);
  const pending = readEvents(res, 5);
  await new Promise((r) => setTimeout(r, 50));

  progress.start("paper.pdf", ["enrich", "graph"]);
  progress.stage("enrich", "running");
  progress.event({ kind: "step", label: "Describing figures", done: 3, total: 29 });
  progress.event({ kind: "wait", seconds: 12.5, reason: "requests-per-minute limit", model: "groq:x" });
  const events = await pending;
  ac.abort();

  const last = events[events.length - 1];
  assert.equal(last.file, "paper.pdf");
  assert.deepEqual(last.stages.map((s) => [s.id, s.status]), [["enrich", "running"], ["graph", "pending"]]);
  assert.deepEqual(last.step, { label: "Describing figures", done: 3, total: 29 });
  assert.equal(last.waits.count, 1);
  assert.equal(last.waits.seconds, 12.5);
});

test("a failed run records the stage, message and detail", () => {
  progress.start("paper.pdf", ["enrich", "graph"]);
  progress.stage("enrich", "running");
  progress.event({ kind: "warning", message: "GLiNER could not load" });
  progress.fail("enrich", "The parse stage failed.", "RuntimeError: out of memory");
  const run = progress.run;
  assert.equal(run.status, "failed");
  assert.equal(run.stages[0].status, "failed");
  assert.deepEqual(run.error, { stage: "enrich", message: "The parse stage failed.", detail: "RuntimeError: out of memory" });
  assert.deepEqual(run.warnings, ["GLiNER could not load"]);
  // Events after the end of a run are ignored.
  progress.event({ kind: "step", label: "late" });
  assert.equal(progress.run.step, null);
});

test("failureDetail keeps error lines and drops progress bars", () => {
  const detail = failureDetail([
    "INFO: loading",
    "Batches:  40%|████      | 2/5",
    "Traceback (most recent call last):",
    "  File x.py, line 3",
    "RuntimeError: CUDA out of memory",
  ]);
  assert.equal(detail, "Traceback (most recent call last):\nRuntimeError: CUDA out of memory");
  assert.equal(failureDetail(["a", "b"]), "a\nb");
});

test("chunk ids are validated before Neo4j is asked", async () => {
  const res = await fetch(`${base}/api/chunk/${encodeURIComponent("x' OR 1=1")}`);
  assert.equal(res.status, 400);
});

test("an unknown results-table format is a 400", async () => {
  const res = await fetch(`${base}/api/results-table?format=xlsx`);
  assert.equal(res.status, 400);
  assert.match((await res.json()).error, /json, csv, md, latex/);
});

test("summary sources resolve graph facts to the chunks they were extracted from", async (t) => {
  const debugPath = path.join(__dirname, "..", "..", "..", "summary_debug_v2.json");
  if (fs.existsSync(debugPath)) return t.skip("a real summary_debug_v2.json is present; not overwriting it");
  fs.writeFileSync(debugPath, JSON.stringify({
    title: "FooNet",
    field_contexts: {
      results: {
        chunks: [{ id: "chunk_00004", section: "4 Results", page: "p.5", type: "table" }],
        graph_chunks: [{ id: "chunk_00011", section: "4.2 Ablations", page: "p.7", type: "text" }],
        evidence_ids: { E1: "chunk_00004", G1: ["chunk_00011", "chunk_00004"], G2: [], G3: "graph" },
        citations: ["E1", "G1", "G2", "G3"],
      },
    },
  }));
  t.after(() => fs.rmSync(debugPath, { force: true }));
  const body = await (await fetch(`${base}/api/summary-sources`)).json();
  const { sources, graph_facts } = body.fields.results;
  assert.equal(graph_facts, 3); // G1, G2 (no source chunks) and G3 (a summary from before provenance)
  assert.deepEqual(sources, [
    { eid: "E1", chunk: "chunk_00004", section: "4 Results", page: 5, type: "table" },
    { eid: "G1", chunk: "chunk_00011", section: "4.2 Ablations", page: 7, type: "text", via: "graph" },
  ]);
});
