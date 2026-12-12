// Read-only, content-addressed paper library. No database or inference clients.
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const UUID = /^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/;
const SHA = /^[a-f0-9]{64}$/;
const SUMMARY_FIELDS=['abstract','problem','approach','architecture','training','evaluation','results','comparisons','contributions','implications','conclusion'];
const digest = bytes => crypto.createHash('sha256').update(bytes).digest('hex');
function problem(message, status = 409) { return Object.assign(new Error(message), {status}); }
function confined(base, relative) {
  if (typeof relative !== 'string' || !relative || path.isAbsolute(relative) || relative.split(/[\\/]/).some(p => ['..', '.', ''].includes(p)))
    throw problem('Unsafe artifact path.');
  let file = base;
  for (const part of relative.split('/')) {
    file = path.join(file, part);
    if (fs.existsSync(file) && fs.lstatSync(file).isSymbolicLink()) throw problem('Symlink artifacts are unavailable.');
  }
  if (!fs.realpathSync(file).startsWith(fs.realpathSync(base) + path.sep)) throw problem('Artifact escaped its archive.');
  return file;
}
function retrievalCompatible(run) {
  if (!run.payloads.retrieval) return false;
  try {
    const state=JSON.parse(run.payloads.retrieval), ids=(run.graph.chunks || []).map(c=>c.id);
    return state.schema_version===1 && state.model==='BAAI/bge-m3' && state.dimensions===1024 &&
      state.preprocessing==='title | section_path joined by > + newline + text; normalized; v1' &&
      state.graph_sha256===run.manifest.artifacts.graph.sha256 && ids.length>0 &&
      JSON.stringify(state.chunk_ids)===JSON.stringify(ids) && state.vectors.length===ids.length &&
      state.vectors.every(v=>Array.isArray(v) && v.length===1024 && v.every(Number.isFinite) && v.some(x=>x!==0));
  } catch {return false;}
}
function readRun(root, runId, paperSha256) {
  if (typeof runId !== 'string' || !UUID.test(runId)) throw problem('Invalid run ID.', 400);
  if (paperSha256 !== undefined && (typeof paperSha256 !== 'string' || !SHA.test(paperSha256))) throw problem('Invalid PDF identity.',400);
  let run;
  try {
    const relative = `scratch/v2/runs/${runId}/manifest.json`;
    const manifest = JSON.parse(fs.readFileSync(confined(root, relative)));
    if (manifest.schema_version !== 1 || manifest.pipeline !== 'v2' || manifest.run_id !== runId || !SHA.test(manifest.paper_sha256) ||
        (paperSha256 && manifest.paper_sha256 !== paperSha256)) throw problem('Saved run identity mismatch.');
    run = {manifest_path: relative, manifest, status: manifest.status, payloads: {}};
    if (manifest.status !== 'complete' || !manifest.completed_at) throw problem('Saved research run is not complete.');
    const base = path.join(root, path.dirname(relative));
    for (const [key, artifact] of Object.entries(manifest.artifacts || {})) {
      const bytes = fs.readFileSync(confined(base, artifact.path));
      if (!SHA.test(artifact.sha256) || digest(bytes) !== artifact.sha256) throw problem(`Saved artifact failed validation: ${key}`);
      run.payloads[key] = bytes;
    }
    for (const key of ['pdf','graph','parsed','summary','summary_debug','figures','tables'])
      if (!run.payloads[key]) throw problem(`Saved artifact unavailable: ${key}`);
    if (digest(run.payloads.pdf) !== manifest.paper_sha256 || !run.payloads.pdf.subarray(0,5).equals(Buffer.from('%PDF-')))
      throw problem('Saved PDF identity mismatch.');
    run.graph = JSON.parse(run.payloads.graph);
    run.debug = JSON.parse(run.payloads.summary_debug);
    if (run.graph.stem !== manifest.stem || (run.debug.title && run.debug.title !== run.graph.title)) throw problem('Saved graph and summary mismatch.');
    run.paper = {schema_version:1, run_id:runId, paper_sha256:manifest.paper_sha256, status:manifest.status,
      title:manifest.title || run.graph.title || manifest.stem, original_filename:manifest.original_filename || null,
      stem:manifest.stem, started_at:manifest.started_at, completed_at:manifest.completed_at,
      provenance:run.payloads.import_receipt ? 'imported-cli' : 'run-bound',
      capabilities:Object.fromEntries(['manuscript','pdf','summary','summary_debug','graph','figures','tables','retrieval'].map(k=>[k,Boolean(run.payloads[k])]))};
    const answers=run.debug.field_answers || {};
    run.paper.summary_fields=SUMMARY_FIELDS.filter(field=>typeof answers[field]==='string' && answers[field].trim() && !/^Error:/i.test(answers[field].trim())).length;
    const missing=SUMMARY_FIELDS.filter(field=>typeof answers[field]!=='string' || !answers[field].trim() || /^Error:/i.test(answers[field].trim()));
    const truncated=SUMMARY_FIELDS.filter(field=>run.debug.field_contexts?.[field]?.truncation?.truncated===true);
    const synthesisTruncated=run.debug.synthesis_truncation?.truncated===true;
    // FYP-154 writes this key even for clean or disabled synthesis. Its absence means
    // legacy/imported text was never checked, rather than a clean token-limit result.
    const checked=Object.hasOwn(run.debug,'synthesis_truncation');
    const reasons=[...missing.map(field=>`${field}: missing or failed answer.`),
      ...truncated.map(field=>`${field}: answer cut off at the token limit.`),
      ...(synthesisTruncated ? ['At a Glance: answer cut off at the token limit.'] : []),
      ...(!checked ? ['Token-limit checks were not recorded for this legacy or imported summary.'] : [])];
    run.paper.research_complete=missing.length===0 && truncated.length===0 && !synthesisTruncated;
    run.paper.summary_completion={state:!run.paper.research_complete ? 'incomplete' : checked ? 'complete' : 'unknown',
      truncation_checked:checked,reasons};
    run.paper.capabilities.retrieval = retrievalCompatible(run);
    return run;
  } catch (error) {
    if (error.status) throw error;
    throw problem('Saved run is missing or invalid.', fs.existsSync(path.join(root,`scratch/v2/runs/${runId}`)) ? 409 : 404);
  }
}
function listRuns(root, paperSha256) {
  if (paperSha256 !== undefined && (typeof paperSha256 !== 'string' || !SHA.test(paperSha256))) throw problem('Invalid PDF identity.',400);
  const base = path.join(root,'scratch/v2/runs');
  const runs = [], unavailable = [];
  if (!fs.existsSync(base)) return {papers:[],runs,unavailable};
  for (const id of fs.readdirSync(base).filter(id=>UUID.test(id))) {
    try { const run=readRun(root,id); if (!paperSha256 || run.paper.paper_sha256===paperSha256) runs.push(run.paper); }
    catch (error) {
      let metadata={};
      try {metadata=JSON.parse(fs.readFileSync(confined(root,`scratch/v2/runs/${id}/manifest.json`)));}catch{}
      if(!paperSha256 || metadata.paper_sha256===paperSha256) unavailable.push({run_id:id,
        status:['running','failed'].includes(metadata.status)?metadata.status:'invalid',
        original_filename:metadata.original_filename || null,started_at:metadata.started_at || null,reason:error.message});
    }
  }
  runs.sort((a,b)=>Number(b.research_complete)-Number(a.research_complete) || b.completed_at.localeCompare(a.completed_at) || b.run_id.localeCompare(a.run_id));
  const papers=[];
  for (const run of runs) {
    let paper=papers.find(p=>p.paper_sha256===run.paper_sha256);
    if (!paper) { paper={paper_sha256:run.paper_sha256,title:run.title,original_filename:run.original_filename,latest_run_id:run.run_id,runs:[]};papers.push(paper); }
    paper.runs.push(run);
  }
  return {papers,runs,unavailable};
}
function requestedRun(root, input, pdfBytes) {
  if (!input.runId || !input.paperSha256) throw problem('Choose a completed run and its PDF identity.',400);
  const run=readRun(root,input.runId,input.paperSha256);
  if(pdfBytes && (digest(pdfBytes)!==run.manifest.paper_sha256 || !pdfBytes.subarray(0,5).equals(Buffer.from('%PDF-'))))
    throw problem('Uploaded PDF does not match the selected saved run.');
  return run;
}
function summarySources(run) {
  const fields = {}, chunks = new Map((run.graph.chunks || []).map(c=>[c.id,c]));
  for (const [name,ctx] of Object.entries(run.debug.field_contexts || {})) {
    const sources=[], ids=ctx.evidence_ids || {}; let graphFacts=0;
    for (const eid of ctx.citations || Object.keys(ids)) {
      const value=ids[eid]; if (!value) continue;
      const graph=Array.isArray(value) || value==='graph'; if(graph) graphFacts++;
      for (const id of Array.isArray(value) ? value : value==='graph' ? [] : [value]) {
        if (sources.some(s=>s.chunk===id)) continue;
        const c=chunks.get(id) || [...(ctx.chunks||[]),...(ctx.graph_chunks||[])].find(c=>c.id===id) || {};
        sources.push({eid,chunk:id,section:Array.isArray(c.section_path)?c.section_path.join(' > '):c.section || '',
          page:c.page || c.pages?.[0] || null,type:c.type || 'text',...(graph ? {via:'graph'} : {})});
      }
    }
    fields[name]={sources,graph_facts:graphFacts,row_repaired:Boolean(ctx.row_repaired),repaired:Boolean(ctx.repaired)};
  }
  return {title:run.graph.title,primary_model:run.debug.primary_model || '',fields,paper:run.paper};
}
function graphView(graph) {
  const nodes=Object.values(graph.entities || {}).map(e=>({id:e.name,type:e.type,aliases:e.aliases||[],mentions:e.mention_count||0}));
  const grouped=new Map();
  for(const r of graph.relations || []) {
    const key=JSON.stringify([r.src,r.tgt,r.type]);
    if(!grouped.has(key)) grouped.set(key,{source:r.src,target:r.tgt,relType:r.type,count:0});
    grouped.get(key).count++;
  }
  return {nodes,links:[...grouped.values()]};
}
function registerSavedRoutes(app, {root, runPython, listPresentations = () => []}) {
  const sendError=(res,e)=>res.status(e.status || 409).json({error:e.message});
  app.get('/api/runs',(req,res)=>{try {
    const library=listRuns(root,req.query.paperSha256);
    for(const paper of library.runs) paper.presentation_profiles=[...new Set(listPresentations(readRun(root,paper.run_id)).map(v=>v.profile))];
    res.json(library);
  }catch(e){sendError(res,e);}});
  app.get('/api/runs/:runId',(req,res)=>{try {
    const run=readRun(root,req.params.runId,req.query.paperSha256);
    res.json({paper:run.paper,presentations:listPresentations(run)});
  }catch(e){sendError(res,e);}});
  app.get('/api/runs/:runId/demo',(req,res)=>{try {
    const run=requestedRun(root,{...req.query,runId:req.params.runId});
    run.paper.presentation_profiles=[...new Set(listPresentations(run).map(v=>v.profile))];
    res.json({paper:run.paper,markdown:run.payloads.manuscript?.toString() || '',summary:run.payloads.summary.toString(),graph_built:true,
      availability:run.paper.capabilities});
  }catch(e){sendError(res,e);}});
  // Intercept only explicit saved reads; never fall through to another paper on error.
  app.use('/api',async (req,res,next)=>{
    if (req.method!=='GET' || (!('runId' in req.query) && !('paperSha256' in req.query))) return next();
    const p=req.path;
    if (!['/paper-identity','/paper.pdf','/graph-data','/summary-sources','/figures','/results-table','/export/pptx','/evaluate','/presentation-evidence'].includes(p) &&
        !p.startsWith('/chunk/') && !p.startsWith('/entity/') && !p.startsWith('/run-image/')) return next();
    try {
      const run=requestedRun(root,req.query), paper=run.paper, g=run.graph;
      res.set('X-Paper-Run-Id',paper.run_id);
      if(p==='/presentation-evidence') {
        const output=await runPython('presentation_evidence.py',['--manifest',run.manifest_path,'--expected-run-id',paper.run_id,'--expected-paper-sha256',paper.paper_sha256,'--json']);
        requestedRun(root,req.query);return res.json(JSON.parse(output));
      }
      if(p==='/evaluate') {
        const reports={ragas:[],chat:[],paper};
        for(const kind of ['ragas','chat']) {
          const bytes=run.payloads[`evaluation:${kind}`];
          if(bytes) reports[kind].push({file:run.manifest.artifacts[`evaluation:${kind}`].path,mtime:run.manifest.completed_at,report:JSON.parse(bytes)});
        }
        return res.json(reports);
      }
      if(p==='/paper-identity') return res.json({paper});
      if(p==='/paper.pdf') return res.type('pdf').send(run.payloads.pdf);
      if(p==='/graph-data') return res.json({...graphView(g),paper});
      if(p==='/summary-sources') return res.json(summarySources(run));
      if(p.startsWith('/chunk/')) {
        const id=decodeURIComponent(p.slice(7));
        if(!/^chunk_\d{1,6}$/.test(id)) throw problem('Invalid chunk ID.',400);
        const c=(g.chunks||[]).find(c=>c.id===id); if(!c) throw problem('Chunk unavailable in this run.',404);
        return res.json({...c,section:Array.isArray(c.section_path)?c.section_path.join(' > '):c.section || '',paper:g.title,identity:paper,pdf_available:true});
      }
      if(p.startsWith('/entity/')) {
        const name=decodeURIComponent(p.slice(8)), entity=Object.values(g.entities||{}).find(e=>e.name===name);
        if(!entity) throw problem('Entity unavailable in this run.',404);
        return res.json({...entity,mentions:entity.mention_count || 0,paper,relations:(g.relations||[]).filter(r=>r.src===name || r.tgt===name).map(r=>({
          ...r,rel:r.type,dir:r.src===name?'out':'in',other:r.src===name?r.tgt:r.src,
          other_type:Object.values(g.entities||{}).find(e=>e.name===(r.src===name?r.tgt:r.src))?.type || ''}))});
      }
      if(p.startsWith('/run-image/')) {
        const name=decodeURIComponent(p.slice(11)), bytes=run.payloads[`image:${name}`];
        if(!bytes) throw problem('Figure image unavailable.',404);
        return res.type('png').send(bytes);
      }
      if(p==='/figures') {
        const metadata=JSON.parse(run.payloads.figures), query=new URLSearchParams({runId:paper.run_id,paperSha256:paper.paper_sha256});
        const images=Object.entries(run.payloads).filter(([k])=>k.startsWith('image:')).flatMap(([key])=>{
          const name=key.slice(6), index=name.match(/_pictures_(\d+)\.png$/)?.[1];
          const f=metadata[`#/pictures/${index}`]; if(!f || f.type==='OTHER') return [];
          return [{url:`/api/run-image/${encodeURIComponent(name)}?${query}`,tag:f.type || 'FIGURE',label:f.description || f.caption || '',pages:f.pages||[],picture_index:Number(index)}];
        });
        return res.json({images,paper});
      }
      if(p==='/export/pptx') throw problem('Open Presentations to load a saved profile or generate it once.',409);
      if(p==='/results-table') {
        const format=req.query.format || 'json'; if(!['json','csv','md','latex'].includes(format)) throw problem('Invalid results format.',400);
        const graphFile=path.join(root,path.dirname(run.manifest_path),run.manifest.artifacts.graph.path);
        const output=await runPython('results_table.py',['--graph-json',graphFile,'--format',format]);
        // Revalidate after offline conversion before publishing the result.
        requestedRun(root,req.query);
        if(format==='json') return res.json({...JSON.parse(output),identity:paper});
        if(req.query.download==='1') res.attachment(`results.${format==='latex'?'tex':format}`);
        return res.type(format==='csv'?'text/csv':'text/plain').send(output);
      }
    } catch(e){sendError(res,e);}
  });
}
module.exports={UUID,SHA,digest,confined,problem,readRun,listRuns,requestedRun,summarySources,graphView,registerSavedRoutes};
