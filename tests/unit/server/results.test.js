const {test}=require('node:test');
const assert=require('node:assert/strict');
const express=require('express');
const {registerResultsRoutes}=require('../../../results_api');
test('inspection validates selection, bounds row ids, rechecks archives and never calls a model',async t=>{
  const app=express(); let calls=0,reads=0,tamper=false;
  const paper={run_id:'run-a',paper_sha256:'sha'};
  registerResultsRoutes(app,{root:'/archive',getRun(input){
    reads++;
    if(input.runId!=='run-a' || input.paperSha256!=='sha') throw Object.assign(new Error('Wrong paper'),{status:409});
    if(tamper && reads%2===0) throw Object.assign(new Error('Saved artifact changed'),{status:409});
    return {paper,manifest_path:'runs/run-a/manifest.json',manifest:{artifacts:{graph:{path:'artifacts/paper.graph.json'}}}};
  },runPython:async(script,args)=>{
    calls++; assert.equal(script,'results_compare.py');assert.equal(args[1],'/archive/runs/run-a/artifacts/paper.graph.json');
    return JSON.stringify({rows:[],comparison:{compatible:false,reason:'The metric and dataset must match.'}});
  }});
  const server=app.listen(0,'127.0.0.1');await new Promise(r=>server.once('listening',r));
  t.after(()=>{server.closeAllConnections();server.close();});
  const base=`http://127.0.0.1:${server.address().port}/api/results-inspect`;
  const q='runId=run-a&paperSha256=sha';
  const good=await fetch(`${base}?${q}&left=0&right=1`);
  assert.equal(good.status,200);assert.equal(good.headers.get('x-paper-run-id'),'run-a');
  assert.equal((await good.json()).comparison.compatible,false);assert.equal(reads,2);
  assert.equal((await fetch(`${base}?${q}&left=-1&right=1`)).status,400);
  assert.equal((await fetch(`${base}?${q}&left=0&right=1&mode=bad`)).status,400);
  assert.equal((await fetch(`${base}?runId=run-b&paperSha256=sha`)).status,409);
  assert.equal(calls,1);
  reads=0;tamper=true;assert.equal((await fetch(`${base}?${q}`)).status,409);
});

test('chat payload forwards optional route/results unchanged and accepts legacy answers',()=>{
  const {chatPayload}=require('../../../results_api');
  const route={route:'comparison'},results=[{kind:'comparison',text:'A wins',source_chunks:['chunk_00001']}];
  const payload=chatPayload({answer:'  A wins. ',route,results,retrieval_meta:{model:'test'}},{run_id:'run-a'});
  assert.equal(payload.answer,'A wins.');assert.deepEqual(payload.route,route);assert.deepEqual(payload.results,results);
  assert.equal(payload.model,'test');assert.equal(chatPayload({answer:' old '},{}).answer,'old');
  const completion={complete:false,truncated:true,retried:true,producer:'generation',model:'m',finish_reason:'MAX_TOKENS'};
  const partial=chatPayload({answer:' partial ',verified:true,completion},{});
  assert.deepEqual(partial.completion,completion);assert.equal(partial.verified,true);
});
