const express = require("express");
const neo4j = require("neo4j-driver");
const cors = require("cors");
const multer = require("multer");
const { spawn } = require("child_process");
const fs = require("fs");
const path = require("path");
const paperRuns = require("./paper_run");
const savedRuns = require("./saved_runs");
const {listPresentations,generateProfile} = require("./presentation_api");
require("dotenv").config();

const app = express();

// ── Uploads ────────────────────────────────────────────────────────
// PDFs only, one file, at most MAX_UPLOAD_MB. The extension/MIME check runs before
// the file is stored; the "%PDF-" signature is checked after (see isPdfFile).
const UPLOAD_DIR = path.join(__dirname, "uploads");
const MAX_UPLOAD_MB = Number(process.env.MAX_UPLOAD_MB) || 50;
// The last paper whose graph was built is kept here, so the UI can open a cited page.
const CURRENT_PDF = path.join(UPLOAD_DIR, "current_paper.pdf");
const upload = multer({
  dest: UPLOAD_DIR,
  limits: { fileSize: MAX_UPLOAD_MB * 1024 * 1024, files: 1 },
  fileFilter: (req, file, cb) => {
    const ok = file.mimetype === "application/pdf" || /\.pdf$/i.test(file.originalname || "");
    if (ok) return cb(null, true);
    const err = new Error("Only PDF files can be processed.");
    err.status = 415;
    cb(err);
  },
});

// multer errors become JSON 4xx answers instead of Express's HTML 500 page.
function acceptPdf(req, res, next) {
  upload.single("pdf")(req, res, (err) => {
    if (!err) return next();
    if (err.code === "LIMIT_FILE_SIZE")
      return res.status(413).json({ error: `The PDF is larger than ${MAX_UPLOAD_MB} MB.` });
    res.status(err.status || 400).json({ error: err.message });
  });
}

function isPdfFile(file) {
  const fd = fs.openSync(file, "r");
  try {
    const head = Buffer.alloc(5);
    fs.readSync(fd, head, 0, 5, 0);
    return head.toString("latin1") === "%PDF-";
  } finally {
    fs.closeSync(fd);
  }
}

function removeFile(file) {
  try {
    if (file && fs.existsSync(file)) fs.unlinkSync(file);
  } catch (err) {
    console.warn(`Could not remove ${file}: ${err.message}`);
  }
}

app.use(cors());
app.use(express.json());
app.use(
  "/assets/pictures",
  express.static(path.join(__dirname, "extracted_assets/pictures")),
);
// Add this function near the top of server.js, after imports
async function clearNeo4jDatabase() {
  const neo4j = require("neo4j-driver");
  const driver = neo4j.driver(
    process.env.NEO4J_URI || "bolt://localhost:7687",
    neo4j.auth.basic(
      process.env.NEO4J_USER || "neo4j",
      process.env.NEO4J_PASSWORD || "password",
    ),
  );
  const session = driver.session();
  try {
    await session.run("MATCH (n) DETACH DELETE n");
    console.log("🗑️  Neo4j database cleared for new paper.");
  } catch (err) {
    console.error("Failed to clear Neo4j:", err);
  } finally {
    await session.close();
    await driver.close();
  }
}
let pipelineRunning = false;
// 1. Initialize Neo4j Driver
const driver = neo4j.driver(
  process.env.NEO4J_URI || "bolt://localhost:7687",
  neo4j.auth.basic(
    process.env.NEO4J_USER || "neo4j",
    process.env.NEO4J_PASSWORD || "password",
  ),
);
let lastProcessedPdf = "data/deepseek.pdf";
let graphBuiltFor = null; // the upload whose graph is in Neo4j now (skips a second build)

// ── Pipeline ───────────────────────────────────────────────────────
// richy_v2.py → kg_v2.py → summarize_v2.py
// Stage 1 is passed --server-compat so it writes enriched_output.md and
// extracted_assets/pictures/ (read by /api/figures), and stage 3 writes paper_summary.md.
const PIPELINE_VERSION = "v2";
const PIPELINE = {
  enrich: { script: "richy_v2.py", args: (pdf) => [pdf, "--server-compat"] },
  graph: { script: "kg_v2.py", args: (pdf) => [pdf] },
  summarize: {
    script: "summarize_v2.py",
    args: () => ["--output", "paper_summary.md"],
  },
  checkpoints: [],
};
console.log(
  `🔧 Pipeline ${PIPELINE_VERSION}: ${PIPELINE.enrich.script} → ${PIPELINE.graph.script} → ${PIPELINE.summarize.script}`,
);

const clearCheckpoints = () => {
  for (const rel of PIPELINE.checkpoints) {
    const p = path.join(__dirname, rel);
    if (fs.existsSync(p)) {
      fs.unlinkSync(p);
      console.log(`🗑️  Cleared checkpoint ${rel}.`);
    }
  }
};

// ── Pipeline progress (Server-Sent Events) ─────────────────────────
// The v2 stages print `@@progress {json}` lines on stderr (progress.py) when
// COGNISYNTH_PROGRESS=1. runPythonScript turns them into calls on `progress`,
// which keeps the state of the current run and pushes the whole state to every
// browser listening on GET /api/progress. One run at a time (pipelineRunning).
const PROGRESS_PREFIX = "@@progress ";
const STAGE_LABELS = {
  enrich: "Parse the PDF and describe figures",
  graph: "Build the knowledge graph",
  summarize: "Write the grounded summary",
};
const MAX_WARNINGS = 20;

const progress = {
  run: null,
  clients: new Set(),

  start(file, stageIds) {
    this.run = {
      id: Date.now(),
      file,
      status: "running", // running | done | failed
      startedAt: Date.now(),
      finishedAt: null,
      stages: stageIds.map((id) => ({
        id,
        label: STAGE_LABELS[id] || id,
        status: "pending", // pending | running | done | failed
        startedAt: null,
        finishedAt: null,
      })),
      step: null, // {label, done, total} from the running stage
      waits: { count: 0, seconds: 0, last: null },
      warnings: [],
      error: null, // {stage, message, detail}
    };
    this.publish();
  },

  stage(id, status) {
    const st = this.run && this.run.stages.find((s) => s.id === id);
    if (!st) return;
    st.status = status;
    if (status === "running") {
      st.startedAt = Date.now();
      this.run.step = null;
    } else st.finishedAt = Date.now();
    this.publish();
  },

  // One parsed `@@progress` event from a stage.
  event(evt) {
    if (!this.run || this.run.status !== "running") return;
    if (evt.kind === "step") {
      this.run.step = { label: evt.label, done: evt.done ?? null, total: evt.total ?? null };
    } else if (evt.kind === "wait") {
      this.run.waits.count += 1;
      this.run.waits.seconds += Number(evt.seconds) || 0;
      this.run.waits.last = { seconds: evt.seconds, reason: evt.reason, model: evt.model || "", at: Date.now() };
    } else if (evt.kind === "warning") {
      this.run.warnings.push(evt.message);
      if (this.run.warnings.length > MAX_WARNINGS) this.run.warnings.shift();
    }
    this.publish();
  },

  finish() {
    if (!this.run) return;
    this.run.status = "done";
    this.run.finishedAt = Date.now();
    this.run.step = null;
    this.publish();
  },

  fail(stageId, message, detail) {
    if (!this.run) return;
    if (stageId) this.stage(stageId, "failed");
    this.run.status = "failed";
    this.run.finishedAt = Date.now();
    this.run.error = { stage: stageId, message, detail: detail || "" };
    this.publish();
  },

  // `serverNow` lets the browser compute elapsed time without trusting its own clock.
  snapshot() {
    return this.run && { ...this.run, serverNow: Date.now() };
  },

  publish() {
    const msg = `data: ${JSON.stringify(this.snapshot())}\n\n`;
    for (const res of this.clients) res.write(msg);
  },
};

// Lines worth showing to a user when a stage dies: the error itself, not tqdm bars.
function failureDetail(lines) {
  const useful = lines.filter((l) => l.trim() && !/\d+%\|/.test(l));
  const errors = useful.filter((l) => /error|exception|traceback|❌|failed/i.test(l));
  return (errors.length ? errors.slice(-4) : useful.slice(-4)).join("\n").slice(0, 1200);
}

// Runs <repo>/.venv/bin/python <script> from the repo root (the stages read and write
// paths relative to it). Resolves with stdout; rejects with err.detail = the last
// useful stderr lines. `onEvent` receives parsed progress events.
const runPythonScript = (scriptName, args, { onEvent } = {}) => {
  return new Promise((resolve, reject) => {
    const pythonPath = path.join(__dirname, ".venv", "bin", "python");
    const scriptPath = path.join(__dirname, scriptName);

    console.log(`🐍 Executing: ${scriptName} with args: ${args}`);
    const pyProcess = spawn(pythonPath, [scriptPath, ...args], {
      cwd: __dirname,
      env: { ...process.env, COGNISYNTH_PROGRESS: onEvent ? "1" : "0", PYTHONUNBUFFERED: "1" },
    });

    let output = "";
    let errBuf = "";
    const tail = [];
    pyProcess.stdout.on("data", (data) => (output += data.toString()));
    pyProcess.stderr.on("data", (data) => {
      errBuf += data.toString();
      let nl;
      while ((nl = errBuf.indexOf("\n")) >= 0) {
        const line = errBuf.slice(0, nl);
        errBuf = errBuf.slice(nl + 1);
        if (line.startsWith(PROGRESS_PREFIX)) {
          try {
            if (onEvent) onEvent(JSON.parse(line.slice(PROGRESS_PREFIX.length)));
          } catch {
            /* a malformed event is dropped, never fatal */
          }
          continue;
        }
        console.error(`[PyError ${scriptName}]: ${line}`);
        tail.push(line);
        if (tail.length > 40) tail.shift();
      }
    });

    pyProcess.on("error", (err) => {
      err.detail = `Could not start ${pythonPath}: ${err.message}`;
      reject(err);
    });
    pyProcess.on("close", (code) => {
      if (errBuf) tail.push(errBuf);
      if (code === 0) return resolve(output);
      const err = new Error(`${scriptName} exited with code ${code}`);
      err.detail = failureDetail(tail);
      reject(err);
    });
  });
};

const activation = require("./chat_activation").createActivation({
  root: __dirname, runPython: runPythonScript, isPipelineRunning: () => pipelineRunning,
  resetWorker: run => {qaWorker.reset(run);graphBuiltFor=null;},
});
savedRuns.registerSavedRoutes(app, {root: __dirname, runPython: runPythonScript,
  listPresentations: run => listPresentations(__dirname, run)});
app.post("/api/runs/activate", async (req, res) => {
  try {res.json(await activation.activate(req.body));}
  catch(error) {res.status(error.status || 409).json({error:error.status ? error.message : "Saved graph activation failed. Research evidence is intact; retry activation."});}
});
app.get("/api/chat-status", (req,res) => res.json(activation.status()));

// --- ROUTES ---

// 2. Step 1: Enrich PDF (Run richy.py)
app.post("/api/process-pdf", acceptPdf, async (req, res) => {
  const isDemo = req.headers["x-demo-mode"] === "true";

  // Resolve an explicit run or the latest valid run for these exact PDF bytes.
  if (isDemo) {
    try {
      let run;
      if (req.body?.runId) run = savedRuns.requestedRun(__dirname,req.body,req.file ? fs.readFileSync(req.file.path) : undefined);
      else if (req.file) {
        if (!isPdfFile(req.file.path)) throw savedRuns.problem("This file is not a PDF.",415);
        const hash = savedRuns.digest(fs.readFileSync(req.file.path));
        const latest = savedRuns.listRuns(__dirname,hash).runs[0];
        if (!latest) throw savedRuns.problem("No completed saved run matches this PDF. Choose Process paper to run it.",404);
        run = savedRuns.readRun(__dirname,latest.run_id,hash);
      } else throw savedRuns.problem("Choose a saved run or provide a PDF for an exact match.",400);
      return res.json({paper:run.paper,markdown:run.payloads.manuscript?.toString() || "",
        summary:run.payloads.summary.toString(),graph_built:true,availability:run.paper.capabilities});
    } catch(error) {return res.status(error.status || 409).json({error:error.message});}
    finally {if(req.file) removeFile(req.file.path);}
  }

  // --- PATH B: REAL UPLOAD PROCESSING ---
  if (!req.file) return res.status(400).json({ error: "No file uploaded" });
  const pdfPath = req.file.path;
  if (!isPdfFile(pdfPath)) {
    removeFile(pdfPath);
    return res.status(415).json({ error: "This file is not a PDF (no %PDF- signature)." });
  }

  // ── Pipeline lock ──────────────────────────────────────────────
  if (pipelineRunning || activation.busy()) {
    removeFile(pdfPath);
    return res.status(429).json({
      error:
        "Pipeline already running. Please wait for the current job to finish.",
    });
  }
  activation.invalidate();
  pipelineRunning = true;
  // ──────────────────────────────────────────────────────────────

  const { enrich, graph, summarize } = PIPELINE;
  const onEvent = (evt) => progress.event(evt);
  let stage = null;
  let paperRun = null;
  progress.start(req.file.originalname, ["enrich", "graph", "summarize"]);

  try {
    if (PIPELINE_VERSION === "v2") {
      paperRun = paperRuns.beginPaperRun(__dirname, pdfPath, path.basename(pdfPath, path.extname(pdfPath)), req.file.originalname);
    } else {
      paperRuns.invalidatePaperRun(__dirname);
    }
    console.log(
      `📄 Received file: ${req.file.originalname}. Starting pipeline...`,
    );

    // Clear old images before processing a new paper
    const picturesDir = path.join(__dirname, "extracted_assets/pictures");
    if (fs.existsSync(picturesDir)) {
      fs.readdirSync(picturesDir).forEach((file) => {
        fs.unlinkSync(path.join(picturesDir, file));
      });
    }

    // Clear stale checkpoints so the graph stage re-processes the new paper
    clearCheckpoints();

    // Stage 1 — Document Enrichment
    stage = "enrich";
    if (paperRun) paperRuns.preparePaperStage(__dirname, paperRun, stage);
    progress.stage(stage, "running");
    console.log(`➡️ Running Stage 1: Document Enrichment (${enrich.script})...`);
    await runPythonScript(enrich.script, enrich.args(pdfPath), { onEvent });
    lastProcessedPdf = pdfPath;
    progress.stage(stage, "done");

    // Stage 2 — Knowledge Graph Construction
    stage = "graph";
    if (paperRun) paperRuns.preparePaperStage(__dirname, paperRun, stage);
    progress.stage(stage, "running");
    progress.event({ kind: "step", label: "Clearing the previous paper from Neo4j" });
    await clearNeo4jDatabase();
    graphBuiltFor = null;
    console.log(`➡️ Running Stage 2: Knowledge Graph Construction (${graph.script})...`);
    await runPythonScript(graph.script, graph.args(pdfPath), { onEvent });
    graphBuiltFor = pdfPath;
    fs.copyFileSync(pdfPath, CURRENT_PDF); // the paper the graph's page numbers refer to
    progress.stage(stage, "done");

    // Stage 3 — Retrieval and Summarisation
    stage = "summarize";
    if (paperRun) paperRuns.preparePaperStage(__dirname, paperRun, stage);
    progress.stage(stage, "running");
    console.log(`➡️ Running Stage 3: Summarisation (${summarize.script})...`);
    await runPythonScript(summarize.script, summarize.args(), { onEvent });
    progress.stage(stage, "done");

    // Read generated files
    const markdownPath = path.join(__dirname, "enriched_output.md");
    const markdownData = fs.readFileSync(markdownPath, "utf8");
    const summaryPath = path.join(__dirname, "paper_summary.md");
    let summaryData = "Summary not generated.";
    if (fs.existsSync(summaryPath)) {
      summaryData = fs.readFileSync(summaryPath, "utf8");
    } else {
      console.warn("⚠️ Warning: paper_summary.md not found.");
    }

    const identity = paperRun ? paperRuns.finishPaperRun(__dirname,paperRun) : null;
    const paper = identity ? savedRuns.readRun(__dirname,identity.run_id).paper : null;
    if (paper && !paper.research_complete) throw new Error("The summary is incomplete. Saved artifacts were retained; the previous completed demo remains available.");
    if (paperRun) {
      for (const profile of ["short","standard"]) {
        try {await generateProfile(__dirname,paperRun,profile,runPythonScript);}
        catch (error) {progress.event({kind:"warning",message:`${profile} presentation unavailable. Generate it later from saved evidence.`});}
      }
    }
    progress.finish();
    console.log("✅ Pipeline complete! Sending data to frontend.");
    res.json({
      markdown: markdownData,
      summary: summaryData,
      graph_built: true,
      paper,
      message: "Enrichment complete.",
    });
  } catch (error) {
    if (paperRun) {
      try { paperRuns.failPaperRun(__dirname, paperRun); }
      catch (identityError) { console.error("Could not mark paper run failed:", identityError); }
    }
    console.error("Pipeline Error:", error);
    const label = STAGE_LABELS[stage] || "pipeline";
    const message = `The "${label}" stage failed.`;
    progress.fail(stage, message, error.detail);
    res.status(500).json({ error: message, stage, detail: error.detail || error.message });
  } finally {
    pipelineRunning = false;
    removeFile(pdfPath); // the temp upload; CURRENT_PDF keeps a copy once the graph is built
  }
});

// ── Pipeline status endpoint ───────────────────────────────────
app.get("/api/pipeline-status", (req, res) => {
  res.json({ running: pipelineRunning, progress: progress.run });
});

// Minimal shared identity contract for presentations and the later notebook (FYP-54).
app.get("/api/paper-identity", (req, res) => {
  try {
    const run = paperRuns.currentPaperRun(__dirname);
    res.json({ paper: run ? { ...paperRuns.publicIdentity(run.manifest), status: run.status } : null,
      provenance: run ? "run-bound" : "legacy-unbound" });
  } catch (error) {
    res.status(409).json({ error: "Current paper identity is inconsistent." });
  }
});

app.get("/api/presentation-evidence", async (req, res) => {
  if (pipelineRunning) return res.status(409).json({ error: "Pipeline is running." });
  try {
    const run = paperRuns.currentPaperRun(__dirname);
    if (!run) return res.status(409).json({ error: "Legacy artifacts have no completed run identity. Process a PDF first." });
    if (run.status !== "complete") return res.status(409).json({ error: "Current paper run is not complete." });
    const output = await runPythonScript("presentation_evidence.py", [
      "--manifest", run.manifest_path, "--expected-run-id", run.manifest.run_id,
      "--expected-paper-sha256", run.manifest.paper_sha256, "--json",
    ]);
    // A new upload may begin while the offline bundle is being read.
    const current = paperRuns.currentPaperRun(__dirname);
    if (pipelineRunning || !current || current.manifest.run_id !== run.manifest.run_id || current.status !== "complete") {
      return res.status(409).json({ error: "Current paper changed while evidence was loading." });
    }
    res.json(JSON.parse(output));
  } catch (error) {
    console.error("Presentation evidence rejected:", error);
    res.status(409).json({ error: "Presentation evidence failed identity or artifact validation." });
  }
});

require("./presentation_api").registerPresentationRoutes(app, {
  root: __dirname,
  getRun: input => savedRuns.requestedRun(__dirname,input),
  isRunning: () => pipelineRunning,
  runPython: runPythonScript,
});

// ── Live progress (Server-Sent Events) ─────────────────────────
// Every message is the full state of the current (or last) run, so a client that
// connects late or reconnects needs no history. A comment line every 15 s keeps
// proxies from closing an idle stream during long Docling or reranker steps.
app.get("/api/progress", (req, res) => {
  res.set({
    "Content-Type": "text/event-stream",
    "Cache-Control": "no-cache, no-transform",
    Connection: "keep-alive",
    "X-Accel-Buffering": "no",
  });
  res.flushHeaders();
  res.write("retry: 3000\n\n");
  res.write(`data: ${JSON.stringify(progress.snapshot())}\n\n`);
  progress.clients.add(res);
  const heartbeat = setInterval(() => res.write(": keep-alive\n\n"), 15000);
  req.on("close", () => {
    clearInterval(heartbeat);
    progress.clients.delete(res);
  });
});

// ── Health (liveness) endpoint ─────────────────────────────────
// Used by the Docker HEALTHCHECK and the post-deploy smoke test. It answers 200
// whenever the HTTP server is up; it does not touch Neo4j or the Python worker,
// so a slow pipeline run or a restarting database never marks the app unhealthy.
const startedAt = Date.now();
app.get("/api/health", (req, res) => {
  res.json({
    status: "ok",
    pipeline: PIPELINE_VERSION,
    uptime_s: Math.round((Date.now() - startedAt) / 1000),
  });
});

// 3. Step 2: Build Graph
app.post("/api/build-graph", async (req, res) => {
  const isDemo = req.headers["x-demo-mode"] === "true";
  if (isDemo) {
    return res.json({ message: "Demo mode: Graph build bypassed." });
  }
  if (pipelineRunning || activation.busy()) {
    return res.status(429).json({
      error: "Pipeline already running. Please wait.",
    });
  }
  // /api/process-pdf already built this paper's graph; rebuilding would wipe Neo4j and
  // re-embed every chunk for nothing. ?force=1 rebuilds anyway.
  if (graphBuiltFor && graphBuiltFor === lastProcessedPdf && req.query.force !== "1") {
    return res.json({ message: "Knowledge Graph already built for this paper.", skipped: true });
  }
  activation.invalidate();
  pipelineRunning = true;
  progress.start(path.basename(lastProcessedPdf), ["graph"]);
  progress.stage("graph", "running");
  try {
    paperRuns.invalidatePaperRun(__dirname);
    clearCheckpoints();

    // Clear existing graph before rebuild
    await clearNeo4jDatabase();
    graphBuiltFor = null;

    // v2 only needs the stem: kg_v2.py reads scratch/v2/<stem>.json written by
    // richy_v2.py, so this works even after the uploaded PDF was deleted.
    await runPythonScript(PIPELINE.graph.script, PIPELINE.graph.args(lastProcessedPdf), {
      onEvent: (evt) => progress.event(evt),
    });
    graphBuiltFor = lastProcessedPdf;
    progress.stage("graph", "done");
    progress.finish();
    res.json({ message: "Knowledge Graph constructed in Neo4j." });
  } catch (error) {
    console.error("Graph construction error:", error);
    progress.fail("graph", "Graph construction failed.", error.detail);
    res.status(500).json({ error: "Graph construction failed.", stage: "graph", detail: error.detail });
  } finally {
    pipelineRunning = false;
  }
});

// 4. Step 3: The whole entity graph. Every entity (including ones with no relations) and every
// (source, relation, target) triple once: SCORED_ON is stored per (dataset, setting), so one
// model-metric pair can carry 100+ edges; `count` keeps how many were collapsed.
app.get("/api/graph-data", async (req, res) => {
  const session = driver.session();
  try {
    const nodeResult = await session.run(
      `MATCH (e:Entity)
       RETURN e.name AS name, e.type AS type, coalesce(e.aliases, []) AS aliases,
              coalesce(e.mention_count, 0) AS mentions`,
    );
    const linkResult = await session.run(
      `MATCH (a:Entity)-[r]->(b:Entity)
       RETURN a.name AS src, b.name AS tgt, type(r) AS rel, count(r) AS n`,
    );
    const nodes = nodeResult.records.map((r) => ({
      id: r.get("name"),
      type: r.get("type"),
      aliases: r.get("aliases"),
      mentions: toNumber(r.get("mentions")),
    }));
    const links = linkResult.records.map((r) => ({
      source: r.get("src"),
      target: r.get("tgt"),
      relType: r.get("rel"),
      count: toNumber(r.get("n")),
    }));
    res.json({ nodes, links });
  } catch (error) {
    console.error("Graph data error:", error.message);
    res.status(503).json({ error: "Could not reach the knowledge graph." });
  } finally {
    await session.close();
  }
});

// 5. One entity's details for the graph view's side panel: every relation touching it, with the
// evidence each edge carries (source chunks, pages; value / dataset / setting for SCORED_ON).
app.get("/api/entity/:name", async (req, res) => {
  const session = driver.session();
  try {
    const result = await session.run(
      `MATCH (e:Entity {name: $name})
       OPTIONAL MATCH (e)-[r]-(o:Entity)
       RETURN e.name AS name, e.type AS type, coalesce(e.aliases, []) AS aliases,
              coalesce(e.mention_count, 0) AS mentions,
              type(r) AS rel, startNode(r) = e AS outgoing, o.name AS other, o.type AS other_type,
              properties(r) AS props`,
      { name: req.params.name },
    );
    if (!result.records.length) return res.status(404).json({ error: "Entity not found." });
    const first = result.records[0];
    const relations = result.records
      .filter((r) => r.get("rel"))
      .map((r) => {
        const p = r.get("props") || {};
        return {
          rel: r.get("rel"),
          dir: r.get("outgoing") ? "out" : "in",
          other: r.get("other"),
          other_type: r.get("other_type"),
          value: p.value || "",
          dataset: p.dataset || "",
          setting: p.setting || "",
          table: p.table || "",
          group: p.group || "",
          higher_is_better: p.higher_is_better || "",
          pages: (p.pages || []).map(toNumber),
          source_chunks: p.source_chunks || [],
        };
      });
    res.json({
      name: first.get("name"),
      type: first.get("type"),
      aliases: first.get("aliases"),
      mentions: toNumber(first.get("mentions")),
      relations,
    });
  } catch (error) {
    console.error("Entity lookup error:", error.message);
    res.status(503).json({ error: "Could not reach the knowledge graph." });
  } finally {
    await session.close();
  }
});
// 6. Fetch Extracted Figures with VLM Labels
app.get("/api/figures", (req, res) => {
  const fs = require("fs");
  const path = require("path");
  const picturesDir = path.join(__dirname, "extracted_assets/pictures");
  const markdownPath = path.join(__dirname, "enriched_output.md");

  try {
    if (!fs.existsSync(picturesDir)) {
      return res.json({ images: [] });
    }

    // ── 1. Parse labels from markdown first ───────────────────────────
    // Extract picture index from self_ref in markdown:
    // "#/pictures/12" → index 12
    // Pattern: [TAG] block followed by <!-- image --> then figure caption
    const labelMap = new Map(); // pictureIndex → { tag, label }

    if (fs.existsSync(markdownPath)) {
      const mdContent = fs.readFileSync(markdownPath, "utf-8");

      // Match [TAG]\ndescription\n\n<!-- image -->\nFig caption
      const tagPattern = /\[([A-Z_]{4,})\]\n([\s\S]*?)\n<!-- image -->/g;
      let match;
      let figureCount = 0;

      while ((match = tagPattern.exec(mdContent)) !== null) {
        const tag = match[1];
        if (tag.startsWith("KV")) continue;
        const desc = match[2]
          .trim()
          .split(/\n\s*\n/)[0]
          .trim();

        // Find the picture index by searching backwards from this match
        // for the nearest <!-- image --> before this [TAG] block
        // which tells us which #/pictures/N this tag belongs to
        const textBefore = mdContent.substring(0, match.index);
        // Count <!-- image --> occurrences before this tag
        const markersBefore = (textBefore.match(/<!-- image -->/g) || [])
          .length;

        labelMap.set(markersBefore, { tag, label: desc });
        figureCount++;
      }

      console.log(`🔍 Found ${figureCount} AI labels in the markdown.`);
    }

    // ── 2. Read and sort image files ───────────────────────────────────
    const allFiles = fs.readdirSync(picturesDir);
    const files = allFiles
      .filter((f) => f.endsWith(".png") || f.endsWith(".jpg"))
      .sort((a, b) => {
        const matchA = a.match(/_(\d+)\.[^.]+$/);
        const matchB = b.match(/_(\d+)\.[^.]+$/);
        return (
          (matchA ? parseInt(matchA[1], 10) : 0) -
          (matchB ? parseInt(matchB[1], 10) : 0)
        );
      });

    console.log(`🖼️  Found ${files.length} image files.`);

    // ── 3. Extract picture index from filename ─────────────────────────
    // filename: "pic_1_#_pictures_12.png" → pictureIndex = 12
    const imagesData = [];

    for (const fileName of files) {
      const idxMatch = fileName.match(/_(\d+)\.[^.]+$/);
      if (!idxMatch) continue;
      const pictureIndex = parseInt(idxMatch[1], 10);

      // Only include files that have a label in the markdown
      const label = labelMap.get(pictureIndex);
      if (!label) continue;

      // Filter out OTHER tags
      if (label.tag === "OTHER") continue;

      imagesData.push({
        url: "/assets/pictures/" + encodeURIComponent(fileName),
        tag: label.tag,
        label: label.label,
        picture_index: pictureIndex,
      });
    }

    console.log(`✅ Serving ${imagesData.length} labelled figures.`);
    res.json({ images: imagesData });
  } catch (error) {
    console.error("Error API Figures:", error);
    res.status(500).json({ error: "Failed to parse figures." });
  }
});
// 7. GraphRAG Q&A Endpoint
// v2 keeps one `qa_engine_v2.py --serve` process alive (JSON lines on stdin/stdout),
// so bge-m3 and the reranker load once instead of on every question. Questions are
// answered one at a time; a crashed worker is restarted on the next question.
const QA_TIMEOUT_MS = 240000;
const qaWorker = {
  proc: null,
  ready: null,
  pending: new Map(),
  nextId: 1,
  queue: Promise.resolve(),

  summaryPath: null,
  reset(run) {
    const proc = this.proc;
    this.proc = null;
    this.ready = null;
    if (proc) proc.kill();
    for (const done of this.pending.values()) done({error:"Paper changed. Try again."});
    this.pending.clear();
    this.summaryPath = run ? path.join(__dirname,path.dirname(run.manifest_path),run.manifest.artifacts.summary.path) : null;
  },
  start() {
    const pythonPath = path.join(__dirname, ".venv", "bin", "python");
    const proc = spawn(pythonPath, [path.join(__dirname, "qa_engine_v2.py"), "--serve"], {
      cwd: __dirname,
      env: {...process.env,...(this.summaryPath ? {QA_SUMMARY_PATH:this.summaryPath} : {})},
    });
    this.proc = proc;
    let buf = "";
    this.ready = new Promise((resolve, reject) => {
      proc.stdout.on("data", (data) => {
        buf += data.toString();
        let nl;
        while ((nl = buf.indexOf("\n")) >= 0) {
          const line = buf.slice(0, nl).trim();
          buf = buf.slice(nl + 1);
          if (!line) continue;
          let msg;
          try {
            msg = JSON.parse(line);
          } catch {
            console.log(`[qa_engine_v2] ${line}`);
            continue;
          }
          if (msg.ready) {
            console.log("💬 Q&A worker ready.");
            resolve();
          } else if (this.pending.has(msg.id)) {
            this.pending.get(msg.id)(msg);
            this.pending.delete(msg.id);
          }
        }
      });
      proc.on("close", (code) => {
        console.error(`💬 Q&A worker exited (code ${code}).`);
        reject(new Error(`qa_engine_v2.py exited with code ${code}`));
        if (this.proc === proc) {
          for (const done of this.pending.values()) done({error:"Q&A worker exited."});
          this.pending.clear();
          this.proc = null;
        }
      });
    });
    proc.stderr.on("data", (data) => process.stderr.write(`[qa_engine_v2] ${data}`));
    this.ready.catch(() => {});
  },

  ask(question, conversation, runId) {
    const run = async () => {
      if (!this.proc) this.start();
      await this.ready;
      const id = this.nextId++;
      return new Promise((resolve) => {
        const timer = setTimeout(() => {
          this.pending.delete(id);
          resolve({ error: "Timed out waiting for the answer." });
        }, QA_TIMEOUT_MS);
        this.pending.set(id, (msg) => {
          clearTimeout(timer);
          resolve(msg);
        });
        this.proc.stdin.write(JSON.stringify({ id, question, conversation, run_id:runId }) + "\n");
      });
    };
    const result = this.queue.then(run, run);
    this.queue = result.catch(() => {});
    return result;
  },
};

const {registerResultsRoutes,chatPayload}=require('./results_api');
const {validateConversation}=require('./chat_conversation');
registerResultsRoutes(app, {
  root: __dirname, getRun: input => savedRuns.requestedRun(__dirname,input), runPython: runPythonScript,
});

app.post("/api/chat", async (req,res) => {
  const {message} = req.body;
  if (typeof message !== "string" || !message.trim()) return res.status(400).json({error:"No message provided"});
  let lease;
  try {
    lease = activation.acquire(req.body);
    const conversation=validateConversation(req.body.conversation,lease.paper?.run_id);
    const result = await qaWorker.ask(message,conversation,lease.paper?.run_id);
    lease.check();
    if (result.error) throw new Error(result.error);
    res.json(chatPayload(result,lease.paper));
  } catch(error) {
    res.status(error.status || 500).json({error:error.status ? error.message : "Failed to generate answer. Check chat activation and server logs."});
  } finally {lease?.release();}
});

// ── Sources: what a citation points at ─────────────────────────
// Chat answers cite `[Ref: chunk_00012]` and summary fields cite evidence ids that map
// to chunks (summary_debug_v2.json). These routes let the UI show the cited passage,
// its page and section, and open the PDF at that page.
const toNumber = (v) => (v && typeof v.toNumber === "function" ? v.toNumber() : v);
const CHUNK_ID = /^chunk_\d{1,6}$/;

app.get("/api/chunk/:id", async (req, res) => {
  const { id } = req.params;
  if (!CHUNK_ID.test(id)) return res.status(400).json({ error: "Expected a chunk id like chunk_00012." });
  const session = driver.session();
  try {
    const result = await session.run(
      `MATCH (c:Chunk {id: $id})
       OPTIONAL MATCH (p:Paper)
       RETURN c.id AS id, c.text AS text, c.page AS page, c.pages AS pages,
              coalesce(c.section_path, c.section) AS section, c.type AS type,
              c.table_ref AS table_ref, c.figure_type AS figure_type, p.title AS paper
       LIMIT 1`,
      { id },
    );
    if (!result.records.length) return res.status(404).json({ error: `${id} is not in the graph.` });
    const r = result.records[0];
    res.json({
      id: r.get("id"),
      text: r.get("text") || "",
      page: toNumber(r.get("page")) ?? null,
      pages: (r.get("pages") || []).map(toNumber),
      section: r.get("section") || "",
      type: r.get("type") || "text",
      table_ref: r.get("table_ref") || "",
      figure_type: r.get("figure_type") || "",
      paper: r.get("paper") || "",
      pdf_available: fs.existsSync(CURRENT_PDF),
    });
  } catch (error) {
    console.error("Chunk lookup error:", error.message);
    res.status(503).json({ error: "Could not reach the knowledge graph." });
  } finally {
    await session.close();
  }
});

// The PDF whose graph is loaded; the UI links to /api/paper.pdf#page=N.
app.get("/api/paper.pdf", (req, res) => {
  if (!fs.existsSync(CURRENT_PDF)) return res.status(404).json({ error: "No processed paper on the server." });
  // dotfiles: "allow" — `send` otherwise 404s any path with a dot-directory (e.g. a checkout under .claude/)
  res.type("application/pdf").sendFile(CURRENT_PDF, { dotfiles: "allow" });
});

// Per summary field: the chunks its answer cites ([E#] → chunk id), with page and section.
const SUMMARY_DEBUG = path.join(__dirname, "summary_debug_v2.json");
app.get("/api/summary-sources", (req, res) => {
  if (!fs.existsSync(SUMMARY_DEBUG))
    return res.status(404).json({ error: "No summary sources yet (summary_debug_v2.json is missing)." });
  try {
    const debug = JSON.parse(fs.readFileSync(SUMMARY_DEBUG, "utf8"));
    const fields = {};
    for (const [name, ctx] of Object.entries(debug.field_contexts || {})) {
      const ids = ctx.evidence_ids || {};
      const meta = new Map([...(ctx.chunks || []), ...(ctx.graph_chunks || [])].map((c) => [c.id, c]));
      const cited = ctx.citations || Object.keys(ids);
      const sources = [];
      let graphFacts = 0;
      const addSource = (eid, chunk, via) => {
        if (sources.some((x) => x.chunk === chunk)) return;
        const m = meta.get(chunk) || {};
        const page = parseInt(String(m.page || "").replace(/\D+/g, ""), 10);
        sources.push({ eid, chunk, section: m.section || "", page: Number.isNaN(page) ? null : page,
                       type: m.type || (via === "graph" ? "text" : "figure"), // figures are not in ctx.chunks
                       ...(via ? { via } : {}) });
      };
      for (const eid of cited) {
        const chunk = ids[eid];
        if (!chunk) continue;
        // [G#]: the chunks its graph edges were extracted from ("graph" in summaries written before that)
        if (Array.isArray(chunk) || chunk === "graph") {
          graphFacts += 1;
          for (const c of Array.isArray(chunk) ? chunk : []) if (CHUNK_ID.test(c)) addSource(eid, c, "graph");
          continue;
        }
        addSource(eid, chunk);
      }
      fields[name] = { sources, graph_facts: graphFacts, row_repaired: Boolean(ctx.row_repaired),
                       repaired: Boolean(ctx.repaired) };
    }
    res.json({ title: debug.title || "", primary_model: debug.primary_model || "", fields });
  } catch (error) {
    console.error("Summary sources error:", error.message);
    res.status(500).json({ error: "Could not read summary_debug_v2.json." });
  }
});

// ── Exports: results table and PowerPoint deck ─────────────────
// Both read the files of the last graph build (scratch/v2/<stem>.*), so neither needs
// Neo4j or an LLM. The stem is the last upload's; after a restart, the newest build.
function currentStemArgs() {
  const stem = path.parse(lastProcessedPdf).name;
  return fs.existsSync(path.join(__dirname, "scratch", "v2", `${stem}.graph.json`)) ? ["--stem", stem] : [];
}

const RESULT_FORMATS = {
  json: { type: "application/json", ext: "json" },
  csv: { type: "text/csv", ext: "csv" },
  md: { type: "text/markdown", ext: "md" },
  latex: { type: "application/x-tex", ext: "tex" },
};

app.get("/api/results-table", async (req, res) => {
  const format = req.query.format || "json";
  const spec = RESULT_FORMATS[format];
  if (!spec) return res.status(400).json({ error: `format must be one of ${Object.keys(RESULT_FORMATS).join(", ")}` });
  try {
    const out = await runPythonScript("results_table.py", ["--format", format, ...currentStemArgs()]);
    if (req.query.download === "1")
      res.attachment(`results.${spec.ext}`);
    res.type(spec.type).send(out);
  } catch (error) {
    const missing = /not found|no \*\.graph\.json/i.test(error.detail || "");
    res.status(missing ? 404 : 500).json({
      error: missing ? "No knowledge graph has been built yet." : "Could not build the results table.",
      detail: error.detail,
    });
  }
});

app.get("/api/export/pptx", async (req, res) => {
  if (pipelineRunning)
    return res.status(409).json({ error: "A paper is being processed; export when it has finished." });
  const stemArgs = currentStemArgs();
  const stem = stemArgs[1] || "latest";
  const output = path.join(__dirname, "scratch", "v2", `${stem}.pptx`);
  try {
    await runPythonScript("export_pptx.py", [
      ...stemArgs,
      "--summary", "paper_summary.md",
      "--summary-debug", "summary_debug_v2.json",
      "--output", output,
    ]);
    res.download(output, "cognisynth_summary.pptx", { dotfiles: "allow" });
  } catch (error) {
    const missing = /not found|no \*\.graph\.json/i.test(error.detail || "");
    res.status(missing ? 404 : 500).json({
      error: missing ? "Process a paper first: the deck needs its summary and graph." : "Could not build the deck.",
      detail: error.detail,
    });
  }
});

const PORT = Number(process.env.PORT) || 5000;
// Listen only when run directly (`node server.js`); tests require() the app instead.
if (require.main === module) {
  app.listen(PORT, () => console.log(`Server running on port ${PORT}`));
}

module.exports = { app, driver, progress, failureDetail };
