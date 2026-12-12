// Run provenance for the grounded presentation path. No database or model clients.
const fs = require("node:fs");
const path = require("node:path");
const crypto = require("node:crypto");

const sha256 = (bytes) => crypto.createHash("sha256").update(bytes).digest("hex");
const pointerPath = (root) => path.join(root, "scratch/v2/current_run.json");

function writeJson(file, value) {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  const temp = `${file}.${crypto.randomUUID()}.tmp`;
  fs.writeFileSync(temp, JSON.stringify(value, null, 2));
  fs.renameSync(temp, file);
}

function publish(root, run) {
  writeJson(path.join(root, run.manifest_path), run.manifest);
  writeJson(pointerPath(root), {
    schema_version: 1, manifest_path: run.manifest_path,
    run_id: run.manifest.run_id, paper_sha256: run.manifest.paper_sha256,
    status: run.manifest.status,
  });
}

function beginPaperRun(root, pdf, stem, originalFilename = path.basename(pdf)) {
  if (!/^[\w-]+$/.test(stem)) throw new Error("Invalid artifact stem");
  const bytes = fs.readFileSync(pdf);
  const runId = crypto.randomUUID();
  const directory = `scratch/v2/runs/${runId}`;
  fs.mkdirSync(path.join(root, directory), { recursive: true });
  // Preserve the exact bytes hashed before multer's temporary upload is removed.
  fs.writeFileSync(path.join(root, directory, "paper.pdf"), bytes);
  const code = {};
  for (const file of ["richy_v2.py", "kg_v2.py", "summarize_v2.py", "llm_client.py", "server.js",
    "doc_utils.py", "parse_cache.py", "progress.py", "results_table.py", "results_core.py", "results_settings.py",
    "settings.py", "paper_run.js", "presentation_evidence.py", "package-lock.json"]) {
    if (fs.existsSync(path.join(root, file))) code[file] = sha256(fs.readFileSync(path.join(root, file)));
  }
  const run = {
    manifest_path: `${directory}/manifest.json`,
    manifest: {
      schema_version: 1, pipeline: "v2", run_id: runId, stem,
      original_filename: path.basename(originalFilename),
      paper_sha256: sha256(bytes), status: "running", started_at: new Date().toISOString(),
      completed_at: null, code_sha256: code, artifacts: {},
      // Fingerprint configuration without serializing keys, hosts or passwords.
      config_sha256: sha256(JSON.stringify(Object.entries(process.env)
        .filter(([key]) => /^(V2_|COGNISYNTH_|LLM_|KG_|SUMMARY_|PARSE_|RICHY_|QA_|GEMINI_|GOOGLE_|GROQ_|HF_|TRANSFORMERS_|NEO4J_|PIPELINE_)/.test(key))
        .sort(([a], [b]) => a.localeCompare(b)))),
    },
  };
  publish(root, run);
  return run;
}

function preparePaperStage(root, run, stage) {
  const stem = run.manifest.stem;
  const files = {
    enrich: [`scratch/v2/${stem}.json`, `scratch/v2/${stem}.md`,
      `scratch/v2/${stem}.figures.json`, `scratch/v2/${stem}.tables.json`, `scratch/v2/${stem}.parse_report.json`],
    graph: [`scratch/v2/${stem}.graph.json`, `scratch/v2/${stem}.retrieval.json`,
      `scratch/v2/${stem}.extraction_report.json`],
    summarize: ["paper_summary.md", "summary_debug_v2.json"],
  }[stage];
  if (!files) throw new Error("Unknown pipeline stage");
  // A successful subprocess must produce fresh artifacts, never inherit old outputs.
  for (const file of files) fs.rmSync(path.join(root, file), { force: true });
  if (stage === "enrich") fs.rmSync(path.join(root, "scratch/v2/pictures", stem), { recursive: true, force: true });
}

function finishPaperRun(root, run) {
  const stem = run.manifest.stem;
  const dir = path.dirname(path.join(root, run.manifest_path));
  const artifacts = {};
  const snapshot = (key, file, target) => {
    const bytes = fs.readFileSync(file);
    const dest = path.join(dir, target);
    fs.mkdirSync(path.dirname(dest), { recursive: true });
    fs.writeFileSync(dest, bytes);
    artifacts[key] = { path: target, sha256: sha256(bytes) };
  };
  const paper = fs.readFileSync(path.join(dir, "paper.pdf"));
  if (sha256(paper) !== run.manifest.paper_sha256) throw new Error("Source PDF changed during the run");
  artifacts.pdf = { path: "paper.pdf", sha256: sha256(paper) };
  for (const [key, file] of Object.entries({
    graph: `scratch/v2/${stem}.graph.json`, summary: "paper_summary.md",
    summary_debug: "summary_debug_v2.json", figures: `scratch/v2/${stem}.figures.json`,
    tables: `scratch/v2/${stem}.tables.json`, parsed: `scratch/v2/${stem}.json`,
  })) snapshot(key, path.join(root, file), path.basename(file));
  // Optional artifacts preserved alongside the run when present.
  for (const [key, suffix] of Object.entries({ manuscript: "md", retrieval: "retrieval.json",
    parse_report: "parse_report.json", extraction_report: "extraction_report.json" })) {
    const file = path.join(root, `scratch/v2/${stem}.${suffix}`);
    if (fs.existsSync(file)) snapshot(key, file, path.basename(file));
  }
  const pictures = path.join(root, "scratch/v2/pictures", stem);
  if (fs.existsSync(pictures)) {
    for (const name of fs.readdirSync(pictures).sort()) {
      if (/^pic_.*\.png$/.test(name)) snapshot(`image:${name}`, path.join(pictures, name), `pictures/${name}`);
    }
  }
  const graph = JSON.parse(fs.readFileSync(path.join(dir, artifacts.graph.path)));
  const debug = JSON.parse(fs.readFileSync(path.join(dir, artifacts.summary_debug.path)));
  if (graph.stem !== stem || (debug.title && debug.title !== graph.title)) {
    throw new Error("Graph and summary do not identify the same paper");
  }
  run.manifest.artifacts = artifacts;
  run.manifest.title = graph.title || run.manifest.original_filename || stem;
  run.manifest.status = "complete";
  run.manifest.completed_at = new Date().toISOString();
  publish(root, run);
  return publicIdentity(run.manifest);
}

function failPaperRun(root, run) {
  // A completed snapshot can contain usable partial research. A later completeness
  // rejection must not make its sealed artifacts unreadable in the paper library.
  if (run.manifest.status === "complete") return;
  run.manifest.status = "failed";
  run.manifest.completed_at = null;
  publish(root, run);
}

function currentPaperRun(root) {
  if (!fs.existsSync(pointerPath(root))) return null;
  const pointer = JSON.parse(fs.readFileSync(pointerPath(root)));
  if (!/^scratch\/v2\/runs\/[a-f0-9-]{36}\/manifest\.json$/.test(pointer.manifest_path)) {
    throw new Error("Invalid run manifest path");
  }
  const manifestPath = path.join(root, pointer.manifest_path);
  const manifest = JSON.parse(fs.readFileSync(manifestPath));
  if (manifest.run_id !== pointer.run_id || manifest.paper_sha256 !== pointer.paper_sha256 ||
      (manifest.status !== pointer.status && pointer.status !== "invalidated") || manifest.schema_version !== 1) {
    throw new Error("Run identity does not match the current pointer");
  }
  return { manifest_path: pointer.manifest_path, manifest, status: pointer.status };
}

function invalidatePaperRun(root) {
  const run = currentPaperRun(root);
  if (run) {
    // The snapshot remains available by explicit manifest, but is no longer the live paper.
    writeJson(pointerPath(root), { schema_version: 1, run_id: run.manifest.run_id,
      paper_sha256: run.manifest.paper_sha256, manifest_path: run.manifest_path, status: "invalidated" });
  }
}

function publicIdentity(manifest) {
  return { schema_version: 1, paper_sha256: manifest.paper_sha256,
    run_id: manifest.run_id, status: manifest.status, provenance: "run-bound" };
}

module.exports = { beginPaperRun, preparePaperStage, finishPaperRun, failPaperRun,
  currentPaperRun, invalidatePaperRun, publicIdentity };
