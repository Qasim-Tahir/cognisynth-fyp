// Immutable run-scoped exports and cache lookup. Reading a saved deck never invokes Python.
const fs = require('node:fs');
const path = require('node:path');
const {UUID,SHA,digest,confined,problem} = require('./saved_runs');
const VERSION = /^[0-9a-f]{16}-\d{8}T\d{6}Z-[0-9a-f]{8}$/;
const directory = (root,run) => path.join(root,'scratch/v2/runs',run.manifest.run_id,'presentations');
function reviewNotes(plan,report) {
  const groups=new Map(), descriptions={
    numbers:['Check reported numbers','Some selected claims or result labels carry saved uncertainty flags. Check their source passages before presenting.'],
    sources:['Check source support','Some selected statements have incomplete citation mappings. Review the saved source context.'],
    figures:['Check figures','An original image could not be rendered. Check the affected slide before using the deck.'],
  };
  for(const issue of report.warnings || []) {
    const slide=(plan.slides || []).findIndex(s=>s.id===issue.slide_id); if(slide<0) continue;
    let category;
    if(issue.code==='unavailable_image') category='figures';
    else if(issue.code==='evidence_warning') {
      if(/unverified|conflict|multiple_values/.test(issue.message)) category='numbers';
      else if(/unresolved|without_local_citation/.test(issue.message)) category='sources';
    }
    if(category) {if(!groups.has(category))groups.set(category,new Set());groups.get(category).add(slide+1);}
  }
  const notes=[...groups].map(([code,slides])=>({code,title:descriptions[code][0],message:descriptions[code][1],slides:[...slides].sort((a,b)=>a-b)}));
  if((plan.warnings || []).some(w=>w.startsWith('profile_constraint_unmet'))) notes.push({code:'length',title:'Limited saved evidence',message:'There was not enough suitable saved content to fill the selected length without adding filler.',slides:[]});
  if((plan.warnings || []).some(w=>w.startsWith('omitted_unverified_claim:'))) notes.push({code:'omissions',title:'Uncertain claims excluded',message:'Saved claims marked unverified were left out of the presentation. Their original text remains in the saved evidence.',slides:[]});
  return notes;
}
function readPresentation(root,run,version) {
  if (!VERSION.test(version)) throw problem('Invalid presentation version.',400);
  const folder=confined(root,`scratch/v2/runs/${run.manifest.run_id}/presentations/${version}`);
  const manifest=JSON.parse(fs.readFileSync(confined(folder,'manifest.json')));
  if (manifest.version!==version || manifest.run_id!==run.manifest.run_id || manifest.paper_sha256!==run.manifest.paper_sha256)
    throw problem('Presentation identity mismatch.');
  const payloads={};
  for (const [name,hash] of Object.entries(manifest.artifacts || {})) {
    const bytes=fs.readFileSync(confined(folder,name));
    if(digest(bytes)!==hash) throw problem('Presentation failed artifact validation.');
    payloads[name]=bytes;
  }
  if(!payloads['deck.pptx']) throw problem('Presentation deck is missing.',404);
  // Historical download-only manifests remain usable for checked downloads.
  if(!payloads['plan.json'] || !payloads['validation.json'] || !payloads['evidence.json']) return {manifest,payloads};
  const saved=JSON.parse(payloads['plan.json']), plan=saved.plan, report=JSON.parse(payloads['validation.json']), evidence=JSON.parse(payloads['evidence.json']);
  if(!report.valid || plan.run_id!==run.manifest.run_id || plan.paper_sha256!==run.manifest.paper_sha256 ||
     evidence.run_id!==plan.run_id || evidence.paper_sha256!==plan.paper_sha256) throw problem('Saved presentation evidence is invalid.');
  const result={version,plan,report,sources:evidence.sources || [],review:reviewNotes(plan,report),
    recovered:Boolean(evidence.manifest?.artifacts?.import_receipt), producing_code:manifest,
    qa:{status:'saved',limitation:report.limitation},reused:true};
  return {manifest,payloads,result};
}
function listPresentations(root,run) {
  const folder=directory(root,run); if(!fs.existsSync(folder)) return [];
  return fs.readdirSync(folder).filter(v=>VERSION.test(v)).flatMap(version=>{
    try {
      const saved=readPresentation(root,run,version);if(!saved.result) return [];
      return [{version,profile:saved.result.plan.profile,created_at:saved.manifest.created_at,renderer_version:saved.manifest.renderer_version}];
    } catch {return [];}
  }).sort((a,b)=>(b.created_at || b.version).localeCompare(a.created_at || a.version));
}
const pending = new Map();
const pendingPreviews = new Map();
let previewQueue = Promise.resolve();
function readPreview(root,run,version) {
  const saved=readPresentation(root,run,version);
  const folder=confined(root,`scratch/v2/runs/${run.manifest.run_id}/presentations/${version}/preview`);
  const record=JSON.parse(fs.readFileSync(confined(folder,'preview.json')));
  if(record.schema_version!==1 || record.run_id!==run.manifest.run_id || record.version!==version ||
     record.deck_sha256!==digest(saved.payloads['deck.pptx'])) throw problem('Preview no longer matches the saved presentation.');
  if(!['ready','unavailable'].includes(record.status) || !Array.isArray(record.pages)) throw problem('Invalid preview metadata.');
  const payloads={};
  for(const [name,hash] of Object.entries(record.artifacts || {})) {
    if(!/^(deck\.pdf|slide-\d+\.png)$/.test(name) || !SHA.test(hash)) throw problem('Invalid preview asset.');
    const bytes=fs.readFileSync(confined(folder,name));
    if(digest(bytes)!==hash) throw problem('Preview failed artifact validation.');
    payloads[name]=bytes;
  }
  if(record.status==='ready') {
    if(!record.pages.length || !payloads['deck.pdf'] || Object.keys(payloads).length!==record.pages.length+1 ||
       record.pages.some((name,index)=>{const match=typeof name==='string' && name.match(/^slide-(\d+)\.png$/);return !match || Number(match[1])!==index+1 || !payloads[name];}))
      throw problem('Preview pages are incomplete or not in slide order.');
  }
  return {record,payloads};
}
let exportQueue = Promise.resolve();
async function generateProfile(root, run, profile, runPython, regenerate = false) {
  if (!regenerate) {
    const existing = listPresentations(root,run).find(v=>v.profile===profile);
    if (existing) return readPresentation(root,run,existing.version).result;
  }
  const code = {};
  for (const name of ['presentation_service.py','presentation_render.py','presentation_plan.py','presentation_validate.py',
    'presentation_evidence.py','presentation_numeric.py','presentation_copy.py','presentation_selection.py','presentation_context.py']) {
    const file=path.join(root,name);if(fs.existsSync(file))code[name]=digest(fs.readFileSync(file));
  }
  const identity=digest(JSON.stringify({artifacts:run.manifest.artifacts,code}));
  const key = `${root}:${run.manifest.run_id}:${profile}:${identity}`;
  if (!pending.has(key)) {
    const job = exportQueue.then(async()=>{
      const parent=path.dirname(directory(root,run));
      // Never let an archive's export directory redirect generation through a symlink.
      confined(root,path.relative(root,parent));
      fs.mkdirSync(directory(root,run),{recursive:true});
      const output=confined(root,path.relative(root,directory(root,run)));
      const result = JSON.parse(await runPython('presentation_service.py',[
        '--manifest',run.manifest_path,'--output-root',output,'--profile',profile,
      ]));
      if(!VERSION.test(result.version || '') || result.plan.run_id!==run.manifest.run_id || result.plan.paper_sha256!==run.manifest.paper_sha256)
        throw problem('Python returned a mismatched presentation identity.');
      return result;
    });
    exportQueue = job.catch(()=>{});
    pending.set(key,job);
    job.finally(()=>pending.delete(key)).catch(()=>{});
  }
  return pending.get(key);
}
function registerPresentationRoutes(app,{root,getRun,isRunning,runPython}) {
  function current(input) {
    if(typeof input.runId!=='string' || !UUID.test(input.runId) || typeof input.paperSha256!=='string' || !SHA.test(input.paperSha256))
      throw problem('A valid paper run and PDF identity are required.',400);
    const run=getRun(input);
    if(!run || run.status!=='complete' || run.manifest.run_id!==input.runId || run.manifest.paper_sha256!==input.paperSha256)
      throw problem('The paper has no matching completed run.');
    return run;
  }
  function fail(res,error) {
    const status=error.status || (error.code==='ENOENT'?404:500);
    res.status(status).json({error:error.status?error.message:status===404?'Presentation artifact was not found.':'Could not generate or read the presentation. Check the server logs.'});
  }
  app.get('/api/presentations',(req,res)=>{
    try {
      const run=current(req.query),versions=listPresentations(root,run);
      if(req.query.profile && !['short','standard'].includes(req.query.profile)) throw problem('Choose short or standard.',400);
      const matches=versions.filter(v=>!req.query.profile || v.profile===req.query.profile);
      res.json({paper:{run_id:run.manifest.run_id,paper_sha256:run.manifest.paper_sha256},versions,
        result:req.query.profile && matches.length ? readPresentation(root,run,matches[0].version).result : null});
    }catch(e){fail(res,e);}
  });
  app.get('/api/presentations/:version',(req,res)=>{
    try { const saved=readPresentation(root,current(req.query),req.params.version);
      if(!saved.result) throw problem('Saved outline unavailable.',404);res.json(saved.result);
    }catch(e){fail(res,e);}
  });
  app.post('/api/presentations',async(req,res)=>{
    try {
      if(!['short','standard'].includes(req.body.profile)) throw problem('Choose short or standard.',400);
      const run=current(req.body), profile=req.body.profile;
      if(req.body.regenerate!==true) {
        const existing=listPresentations(root,run).find(v=>v.profile===profile);
        if(existing) return res.json(readPresentation(root,run,existing.version).result);
      }
      if(isRunning()) throw problem('A paper is being processed. Wait until it completes.');
      const result = await generateProfile(root,run,profile,runPython,req.body.regenerate===true);
      current(req.body);
      res.json(result);
    }catch(e){fail(res,e);}
  });
  app.get('/api/presentations/:version/download',(req,res)=>{
    try {
      if(!VERSION.test(req.params.version)) throw problem('Invalid presentation version.',400);
      const run=current(req.query),saved=readPresentation(root,run,req.params.version);
      res.attachment(`cognisynth_${saved.result?.plan.profile || 'presentation'}.pptx`);
      res.type('application/vnd.openxmlformats-officedocument.presentationml.presentation').send(saved.payloads['deck.pptx']);
    }catch(e){fail(res,e);}
  });
  app.get('/api/presentations/:version/preview',(req,res)=>{
    try {res.json(readPreview(root,current(req.query),req.params.version).record);}catch(e){fail(res,e);}
  });
  app.get('/api/presentations/:version/preview/:asset',(req,res)=>{
    try {
      if(!/^(deck\.pdf|slide-\d+\.png)$/.test(req.params.asset)) throw problem('Invalid preview asset.',400);
      const preview=readPreview(root,current(req.query),req.params.version),bytes=preview.payloads[req.params.asset];
      if(!bytes) throw problem('Preview asset was not found.',404);
      res.type(req.params.asset==='deck.pdf'?'application/pdf':'image/png').send(bytes);
    }catch(e){fail(res,e);}
  });
  app.post('/api/presentations/:version/preview',async(req,res)=>{
    try {
      const run=current(req.body),version=req.params.version;
      const saved=readPresentation(root,run,version);
      const key=`${root}:${run.manifest.run_id}:${version}`;
      try {
        const cached=readPreview(root,run,version);
        if(cached.record.status==='ready') return res.json(cached.record);
      }catch(e){if(e.code!=='ENOENT')throw e;}
      if(!pendingPreviews.has(key)) {
        const job=previewQueue.then(async()=>{
          const folder=confined(root,`scratch/v2/runs/${run.manifest.run_id}/presentations/${version}`);
          await runPython('presentation_preview.py',['--deck',confined(folder,'deck.pptx'),'--output',path.join(folder,'preview'),
            '--run-id',run.manifest.run_id,'--version',version]);
          const preview=readPreview(root,run,version);
          if(preview.record.deck_sha256!==digest(saved.payloads['deck.pptx']))throw problem('Presentation changed while rendering.');
          return preview.record;
        });
        previewQueue=job.catch(()=>{});
        pendingPreviews.set(key,job);job.finally(()=>pendingPreviews.delete(key)).catch(()=>{});
      }
      const record=await pendingPreviews.get(key);current(req.body);res.json(record);
    }catch(e){fail(res,e);}
  });
}
module.exports={registerPresentationRoutes,listPresentations,readPresentation,generateProfile,readPreview};
