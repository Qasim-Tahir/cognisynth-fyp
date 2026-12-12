// Isolated saved papers; every research/model/database client is absent or a rejecting fake.
const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const crypto = require('node:crypto');
const express = require('express');
const runs = require('../../../paper_run');
const saved = require('../../../saved_runs');
const {createActivation} = require('../../../chat_activation');
const {registerPresentationRoutes,listPresentations} = require('../../../presentation_api');
function fixture(t) {
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'saved-runs-'));
  t.after(()=>fs.rmSync(root,{recursive:true,force:true}));
  function build(text, filename='paper.pdf',partial=false, debugPatch={}) {
    const pdf=path.join(root,filename);fs.writeFileSync(pdf,`%PDF-1.7\n${text}`);
    const run=runs.beginPaperRun(root,pdf,'paper',filename), chunks=[{id:'chunk_00000',text,section_path:['Results'],pages:[2]}];
    const graph={stem:'paper',title:text,chunks,entities:{a:{name:'Model',type:'MODEL',aliases:[]},b:{name:'Score',type:'METRIC'}},relations:[{src:'Model',tgt:'Score',type:'SCORED_ON',value:text,source_chunks:['chunk_00000']}]};
    const outputs={'scratch/v2/paper.graph.json':graph,'summary_debug_v2.json':{title:text,corpus_chunks:chunks,field_answers:Object.fromEntries((partial===true?['abstract']:['abstract','problem','approach','architecture','training','evaluation','results','comparisons','contributions','implications','conclusion']).map(field=>[field,partial==='error' && field==='results' ? ' Error: provider unavailable' : text])),field_contexts:{results:{evidence_ids:{E1:'chunk_00000'},citations:['E1']}}},
      'scratch/v2/paper.figures.json':{'#/pictures/0':{type:'ARCHITECTURE',caption:text},'#/pictures/3':{type:'CHART',caption:text+' chart'}},'scratch/v2/paper.tables.json':{},'scratch/v2/paper.json':{},
      'scratch/v2/paper.retrieval.json':{fake:true}};
    Object.assign(outputs['summary_debug_v2.json'],debugPatch);
    for(const [file,obj] of Object.entries(outputs)){const p=path.join(root,file);fs.mkdirSync(path.dirname(p),{recursive:true});fs.writeFileSync(p,JSON.stringify(obj));}
    fs.writeFileSync(path.join(root,'scratch/v2/paper.retrieval.json'),JSON.stringify({schema_version:1,model:'BAAI/bge-m3',dimensions:1024,
      preprocessing:'title | section_path joined by > + newline + text; normalized; v1',graph_sha256:saved.digest(fs.readFileSync(path.join(root,'scratch/v2/paper.graph.json'))),
      chunk_ids:['chunk_00000'],vectors:[[1,...Array(1023).fill(0)]]}));
    fs.writeFileSync(path.join(root,'paper_summary.md'),`summary ${text}`);
    fs.writeFileSync(path.join(root,'scratch/v2/paper.md'),`manuscript ${text}`);
    const pic=path.join(root,'scratch/v2/pictures/paper/pic_1_#_pictures_0.png');fs.mkdirSync(path.dirname(pic),{recursive:true});fs.writeFileSync(pic,text);
    fs.writeFileSync(path.join(path.dirname(pic),'pic_2_#_pictures_3.png'),text+' chart');
    runs.finishPaperRun(root,run);return run;
  }
  return {root,build};
}
async function serve(t,app) {
  const server=app.listen(0,'127.0.0.1');await new Promise(r=>server.once('listening',r));
  t.after(()=>{server.closeAllConnections();server.close();});
  return `http://127.0.0.1:${server.address().port}`;
}
test('registry uses PDF bytes, retains history, rejects corrupt/incomplete paths and survives restart',t=>{
  const {root,build}=fixture(t),a=build('A'),a2=build('A','renamed.pdf'),b=build('B');
  let library=saved.listRuns(root);assert.equal(library.papers.length,2);assert.equal(library.runs.length,3);
  assert.throws(()=>saved.requestedRun(root,{runId:a.manifest.run_id,paperSha256:a.manifest.paper_sha256},Buffer.from('%PDF-1.7\nB')),/does not match/);
  assert.equal(a.manifest.paper_sha256,a2.manifest.paper_sha256);assert.notEqual(a.manifest.paper_sha256,b.manifest.paper_sha256);
  assert.equal(saved.listRuns(root,a.manifest.paper_sha256).runs.length,2);
  const read=saved.readRun(root,a.manifest.run_id);assert.equal(read.payloads.manuscript.toString(),'manuscript A');
  const failed=runs.beginPaperRun(root,path.join(root,'paper.pdf'),'paper');runs.failPaperRun(root,failed);
  assert.equal(saved.listRuns(root).runs.length,3);
  assert.equal(saved.listRuns(root).unavailable[0].status,'failed');
  fs.writeFileSync(path.join(root,path.dirname(a.manifest_path),a.manifest.artifacts.summary.path),'tampered');
  assert.throws(()=>saved.readRun(root,a.manifest.run_id),/validation/);
  assert.equal(saved.listRuns(root).runs.length,2);
  b.manifest.artifacts.summary.path='../outside';fs.writeFileSync(path.join(root,b.manifest_path),JSON.stringify(b.manifest));
  assert.throws(()=>saved.readRun(root,b.manifest.run_id),/Unsafe/);
  const dir=path.join(root,path.dirname(a2.manifest_path));fs.renameSync(dir,dir+'.real');fs.symlinkSync(dir+'.real',dir);
  assert.throws(()=>saved.readRun(root,a2.manifest.run_id),/Symlink/);
  assert.throws(()=>saved.readRun(root,'../x'),/Invalid/);
});
test('a newer partial CLI summary remains readable but never replaces the complete default',t=>{
  const {root,build}=fixture(t),full=build('A'),partial=build('A','partial.pdf',true),failed=build('A','failed-fields.pdf','error');
  const library=saved.listRuns(root,full.manifest.paper_sha256);
  assert.equal(library.papers[0].latest_run_id,full.manifest.run_id);
  const paper=saved.readRun(root,partial.manifest.run_id).paper;
  assert.equal(paper.research_complete,false);assert.equal(paper.summary_fields,1);
  assert.equal(saved.readRun(root,failed.manifest.run_id).paper.summary_fields,10);
  assert.equal(library.runs.length,3);
});
test('explicit unresolved truncation blocks completion without changing the usable field count',t=>{
  const {root,build}=fixture(t);
  const field=build('A','field.pdf',false,{synthesis_truncation:null,field_contexts:{training:{truncation:{truncated:true,call:'answer',finish_reason:'MAX_TOKENS'}}}});
  const synthesis=build('A','synthesis.pdf',false,{synthesis_truncation:{truncated:true,call:'synthesis'}});
  const repaired=build('A','repaired.pdf',false,{synthesis_truncation:null,field_contexts:{training:{truncation:{truncated:false,retried:true}}}});
  for(const run of [field,synthesis]) {
    const paper=saved.readRun(root,run.manifest.run_id).paper;
    assert.equal(paper.summary_fields,11);
    assert.equal(paper.research_complete,false);
    assert.equal(paper.summary_completion.state,'incomplete');
    assert.match(paper.summary_completion.reasons.join(' '),/cut off/i);
    assert.ok(saved.readRun(root,run.manifest.run_id).payloads.summary);
  }
  assert.equal(saved.readRun(root,repaired.manifest.run_id).paper.research_complete,true);
  assert.equal(saved.readRun(root,repaired.manifest.run_id).paper.summary_completion.state,'complete');
});
test('legacy and imported artifacts retain text-based compatibility with explicit unknown token checks',t=>{
  const {root,build}=fixture(t),legacy=build('Legacy');
  const paper=saved.readRun(root,legacy.manifest.run_id).paper;
  assert.equal(paper.research_complete,true);
  assert.equal(paper.summary_completion.state,'unknown');
  assert.equal(paper.summary_completion.truncation_checked,false);
  assert.match(paper.summary_completion.reasons.join(' '),/not recorded/i);
});
test('two clients alternate archived artifacts with repeated chunk IDs and no research or live database calls',async t=>{
  const {root,build}=fixture(t),a=build('A'),b=build('B'),app=express();
  saved.registerSavedRoutes(app,{root,runPython:(script,args)=>{
    assert.equal(script,'results_table.py');
    const graph=JSON.parse(fs.readFileSync(args[1]));
    const format=args[3];
    return format==='json' ? JSON.stringify({paper:graph.title,count:1,tables:[{rows:[{value:graph.relations[0].value}]}]}) : `${format}:${graph.title}`;
  }});
  const base=await serve(t,app);
  for(const run of [a,b,a]) {
    const q=`runId=${run.manifest.run_id}&paperSha256=${run.manifest.paper_sha256}`,title=run.manifest.title;
    const get=async endpoint=>{const r=await fetch(`${base}/api/${endpoint}${endpoint.includes('?')?'&':'?'}${q}`);assert.equal(r.status,200);return r.json();};
    assert.equal((await get('chunk/chunk_00000')).text,title);
    assert.equal((await get('entity/Model')).relations[0].value,title);
    assert.equal((await get('graph-data')).paper.run_id,run.manifest.run_id);
    assert.equal((await get('results-table?format=json')).tables[0].rows[0].value,title);
    for(const format of ['csv','md','latex']) {
      const exported=await fetch(`${base}/api/results-table?format=${format}&download=1&${q}`);
      assert.equal(exported.headers.get('x-paper-run-id'),run.manifest.run_id);
      assert.equal(await exported.text(),`${format}:${title}`);
    }
    const images=(await get('figures')).images;assert.equal(images[0].label,title);
    assert.equal(await (await fetch(base+images[0].url)).text(),title);
    assert.deepEqual(images.map(i=>i.picture_index).sort(),[0,3]);
    for(const i of images) assert.equal(typeof i.picture_index,'number');
    assert.equal(images.find(i=>i.tag==='CHART').picture_index,3);
    assert.equal((await get('summary-sources')).fields.results.sources[0].page,2);
    const demo=await (await fetch(`${base}/api/runs/${run.manifest.run_id}/demo?paperSha256=${run.manifest.paper_sha256}`)).json();
    assert.equal(demo.markdown,`manuscript ${title}`);assert.equal(demo.summary,`summary ${title}`);
    assert.deepEqual((await get('evaluate')).ragas,[]);
    assert.match(await (await fetch(`${base}/api/paper.pdf?${q}`)).text(),new RegExp(title));
  }
  assert.equal((await fetch(`${base}/api/graph-data?runId=${a.manifest.run_id}&paperSha256=${b.manifest.paper_sha256}`)).status,409);
  assert.equal((await fetch(`${base}/api/chunk/chunk_99999?runId=${a.manifest.run_id}&paperSha256=${a.manifest.paper_sha256}`)).status,404);
});
test('activation serializes builds and answers; rejects stale clients, rolls back readiness and resets worker',async t=>{
  const {root,build}=fixture(t),a=build('A'),b=build('B');let pipeline=false,calls=0,reset=0,fail=false;
  let release=null;
  const activation=createActivation({root,isPipelineRunning:()=>pipeline,resetWorker:()=>reset++,runPython:async(script,args)=>{
    assert.equal(script,'saved_retrieval.py');calls++;if(release)await new Promise(r=>release=r);
    if(fail)throw new Error('transaction failed');
    return JSON.stringify({run_id:args[3],paper_sha256:args[5],chat_ready:true});
  }});
  const input=run=>({runId:run.manifest.run_id,paperSha256:run.manifest.paper_sha256});
  await activation.activate(input(a));await activation.activate(input(a));assert.equal(calls,1);
  assert.throws(()=>activation.acquire(input(b)),/Activate/);
  const lease=activation.acquire(input(a));assert.equal(activation.busy(),true);
  await assert.rejects(activation.activate(input(b)),/busy/);lease.release();
  pipeline=true;await assert.rejects(activation.activate(input(b)),/busy/);pipeline=false;
  await activation.activate(input(b));assert.throws(()=>activation.acquire(input(a)),/Activate/);
  await activation.activate(input(a));assert.equal(calls,3);assert.ok(reset>=6);
  fail=true;await assert.rejects(activation.activate(input(b)),/transaction/);assert.equal(activation.status().paper,null);
  assert.throws(()=>activation.acquire(input(a)),/Activate/);
});
test('saved profiles survive restart, bypass generation, deduplicate misses and reject tampering',async t=>{
  const {root,build}=fixture(t),a=build('A'),b=build('B'),app=express();app.use(express.json());let calls=0;
  const version='b'.repeat(16)+'-20261012T000000Z-12345678';
  registerPresentationRoutes(app,{root,getRun:input=>saved.requestedRun(root,input),isRunning:()=>false,runPython:async()=>{
    calls++;await new Promise(r=>setTimeout(r,30));return JSON.stringify({version,plan:{run_id:a.manifest.run_id,paper_sha256:a.manifest.paper_sha256}});
  }});
  const base=await serve(t,app),q=new URLSearchParams({runId:a.manifest.run_id,paperSha256:a.manifest.paper_sha256});
  const post=()=>fetch(base+'/api/presentations',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({runId:a.manifest.run_id,paperSha256:a.manifest.paper_sha256,profile:'short'})});
  await Promise.all([post(),post()]);assert.equal(calls,1);
  const folder=path.join(root,path.dirname(a.manifest_path),'presentations',version);fs.mkdirSync(folder,{recursive:true});
  const plan={profile:'short',run_id:a.manifest.run_id,paper_sha256:a.manifest.paper_sha256,slides:[{id:'s1'}]};
  const artifacts={'deck.pptx':'actual deck','plan.json':JSON.stringify({plan}),'evidence.json':JSON.stringify({...plan,sources:[]}), 'validation.json':JSON.stringify({valid:true,warnings:[{slide_id:'s1',code:'evidence_warning',message:'unverified_numbers'}]})},hashes={};
  for(const [name,bytes] of Object.entries(artifacts)){fs.writeFileSync(path.join(folder,name),bytes);hashes[name]=saved.digest(bytes);}
  fs.writeFileSync(path.join(folder,'manifest.json'),JSON.stringify({version,...plan,artifacts:hashes}));
  const result=await (await fetch(`${base}/api/presentations?${q}&profile=short`)).json();assert.equal(result.result.version,version);assert.equal(result.result.review[0].code,'numbers');
  assert.equal((await (await post()).json()).reused,true);assert.equal(calls,1);
  const download=await fetch(`${base}/api/presentations/${version}/download?${q}`);assert.equal(await download.text(),'actual deck');
  assert.equal(listPresentations(root,saved.readRun(root,a.manifest.run_id)).length,1);
  const wrong=new URLSearchParams({runId:b.manifest.run_id,paperSha256:b.manifest.paper_sha256});
  assert.equal((await fetch(`${base}/api/presentations/${version}/download?${wrong}`)).status,404);
  fs.writeFileSync(path.join(folder,'deck.pptx'),'changed');
  assert.equal((await fetch(`${base}/api/presentations/${version}/download?${q}`)).status,409);
  assert.equal(listPresentations(root,saved.readRun(root,a.manifest.run_id)).length,0);
});
