const {test} = require('node:test');
const assert = require('node:assert/strict');
const express = require('express');
const fs = require('fs');
const os = require('os');
const path = require('path');
const crypto = require('crypto');
const {registerPresentationRoutes} = require('../../../presentation_api');
const runId='00000000-0000-0000-0000-000000000001', paperSha256='a'.repeat(64);
const version='b'.repeat(16)+'-20261012T000000Z-12345678';
async function harness(t, overrides={}) {
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'presentation-api-'));
  fs.mkdirSync(path.join(root,'scratch/v2/runs',runId),{recursive:true});
  const state={running:false,run:{status:'complete',manifest:{run_id:runId,paper_sha256:paperSha256},manifest_path:'/internal/manifest.json'}};
  const app=express();app.use(express.json());
  registerPresentationRoutes(app,{root,getRun:()=>state.run,isRunning:()=>state.running,
    runPython:async()=>JSON.stringify({version,plan:{run_id:runId,paper_sha256:paperSha256}}),...overrides});
  const server=app.listen(0,'127.0.0.1');await new Promise(r=>server.once('listening',r));
  t.after(()=>{server.close();fs.rmSync(root,{recursive:true,force:true});});
  const base=`http://127.0.0.1:${server.address().port}`;
  const post=(body={profile:'short',runId,paperSha256})=>fetch(base+'/api/presentations',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  return {root,state,base,post};
}
test('profiles require completed matching paper and block active runs',async t=>{
  const h=await harness(t);
  assert.equal((await h.post()).status,200);
  for (const profile of ['other','../../x',null]) assert.equal((await h.post({profile,runId,paperSha256})).status,400);
  assert.equal((await h.post({profile:'short',runId:'bad',paperSha256})).status,400);
  h.state.running=true;assert.equal((await h.post()).status,409);
  h.state.running=false;h.state.run=null;assert.equal((await h.post()).status,409);
});
test('Python failures and changed paper cannot return a presentation',async t=>{
  const h=await harness(t,{runPython:async()=>{throw new Error('private path /secret');}});
  const res=await h.post();assert.equal(res.status,500);assert.doesNotMatch(await res.text(),/secret/);
  let h2;h2=await harness(t,{runPython:async()=>{h2.state.run.manifest.paper_sha256='c'.repeat(64);return JSON.stringify({version,plan:{run_id:runId,paper_sha256:paperSha256}});}});
  assert.equal((await h2.post()).status,409);
});
test('downloads check run, whitelist, presence, manifest and file hash',async t=>{
  const h=await harness(t);
  const url=h.base+`/api/presentations/${version}/download?runId=${runId}&paperSha256=${paperSha256}`;
  assert.equal((await fetch(url)).status,404);
  const folder=path.join(h.root,'scratch/v2/runs',runId,'presentations',version);fs.mkdirSync(folder,{recursive:true});
  const bytes=Buffer.from('saved deck');
  const manifest={version,run_id:runId,paper_sha256:paperSha256,artifacts:{'deck.pptx':crypto.createHash('sha256').update(bytes).digest('hex')}};
  fs.writeFileSync(path.join(folder,'manifest.json'),JSON.stringify(manifest));
  assert.equal((await fetch(url)).status,404);
  fs.writeFileSync(path.join(folder,'deck.pptx'),bytes);
  const res=await fetch(url);assert.equal(res.status,200);assert.deepEqual(Buffer.from(await res.arrayBuffer()),bytes);
  fs.writeFileSync(path.join(folder,'deck.pptx'),'changed');assert.equal((await fetch(url)).status,409);
  h.state.running=true;assert.equal((await fetch(url)).status,409);
  h.state.running=false;h.state.run.manifest.run_id='00000000-0000-0000-0000-000000000002';assert.equal((await fetch(url)).status,409);
  assert.equal((await fetch(h.base+'/api/presentations/invalid/download')).status,400);
});
test('concurrent generation is bounded and lock releases after completion', async t => {
  let release, started;
  const began=new Promise(resolve=>{started=resolve;});
  const pending=new Promise(resolve=>{release=resolve;});
  const h=await harness(t,{runPython:async()=>{started();await pending;return JSON.stringify({version,plan:{run_id:runId,paper_sha256:paperSha256}});}});
  const first=h.post();await began;
  const second=h.post();
  release();assert.equal((await first).status,200);
  assert.equal((await second).status,200);
  assert.equal((await h.post()).status,200);
  assert.equal((await h.post({profile:'short',runId:[runId],paperSha256})).status,400);
});

function saveDeck(h) {
  const folder=path.join(h.root,'scratch/v2/runs',runId,'presentations',version);
  fs.mkdirSync(folder,{recursive:true});
  const bytes=Buffer.from('immutable deck');
  fs.writeFileSync(path.join(folder,'deck.pptx'),bytes);
  fs.writeFileSync(path.join(folder,'manifest.json'),JSON.stringify({version,run_id:runId,paper_sha256:paperSha256,
    artifacts:{'deck.pptx':crypto.createHash('sha256').update(bytes).digest('hex')}}));
  return folder;
}
function savePreview(folder) {
  const output=path.join(folder,'preview');fs.mkdirSync(output,{recursive:true});
  const artifacts={};
  for(const [name,bytes] of [['slide-1.png','rendered image'],['deck.pdf','rendered pdf']]) {
    fs.writeFileSync(path.join(output,name),bytes);artifacts[name]=crypto.createHash('sha256').update(bytes).digest('hex');
  }
  const record={schema_version:1,run_id:runId,version,deck_sha256:crypto.createHash('sha256').update('immutable deck').digest('hex'),
    status:'ready',pages:['slide-1.png'],artifacts};
  fs.writeFileSync(path.join(output,'preview.json'),JSON.stringify(record));return record;
}
test('preview creation deduplicates, preserves original and cached GET never invokes Python',async t=>{
  let calls=0,folder;
  const h=await harness(t,{runPython:async(script)=>{
    assert.equal(script,'presentation_preview.py');calls++;
    await new Promise(resolve=>setTimeout(resolve,30));return JSON.stringify(savePreview(folder));
  }});folder=saveDeck(h);
  const before=fs.readFileSync(path.join(folder,'manifest.json'));
  const url=h.base+`/api/presentations/${version}/preview`;
  const query=`?runId=${runId}&paperSha256=${paperSha256}`;
  assert.equal((await fetch(url+query)).status,404);assert.equal(calls,0);
  const post=()=>fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({runId,paperSha256})});
  const results=await Promise.all([post(),post()]);assert.ok(results.every(r=>r.status===200));assert.equal(calls,1);
  assert.equal((await post()).status,200);assert.equal(calls,1);
  assert.equal((await fetch(url+query)).status,200);
  assert.equal(await (await fetch(url+'/slide-1.png'+query)).text(),'rendered image');
  assert.equal(await (await fetch(url+'/deck.pdf'+query)).text(),'rendered pdf');
  assert.deepEqual(fs.readFileSync(path.join(folder,'manifest.json')),before);
  assert.equal(fs.readFileSync(path.join(folder,'deck.pptx'),'utf8'),'immutable deck');
});
test('preview reads reject changed image, PDF, deck, wrong identity and unsafe paths',async t=>{
  const h=await harness(t),folder=saveDeck(h);
  const base=h.base+`/api/presentations/${version}/preview`;
  const query=`?runId=${runId}&paperSha256=${paperSha256}`;
  for(const asset of ['slide-1.png','deck.pdf']) {
    savePreview(folder);fs.writeFileSync(path.join(folder,'preview',asset),'tampered');
    assert.equal((await fetch(base+query)).status,409);
    assert.equal((await fetch(base+'/'+asset+query)).status,409);
  }
  savePreview(folder);
  assert.equal((await fetch(base+`?runId=${runId}&paperSha256=${'f'.repeat(64)}`)).status,409);
  assert.equal((await fetch(base+'/preview.json'+query)).status,400);
  const record=savePreview(folder);record.artifacts['../deck.pptx']=record.deck_sha256;
  fs.writeFileSync(path.join(folder,'preview/preview.json'),JSON.stringify(record));
  assert.equal((await fetch(base+query)).status,409);
  for(const pages of [[],['slide-2.png'],['slide-1.png','slide-1.png']]) {
    const invalid=savePreview(folder);invalid.pages=pages;
    fs.writeFileSync(path.join(folder,'preview/preview.json'),JSON.stringify(invalid));
    assert.equal((await fetch(base+query)).status,409);
  }
  savePreview(folder);fs.unlinkSync(path.join(folder,'preview/deck.pdf'));
  fs.symlinkSync(path.join(folder,'deck.pptx'),path.join(folder,'preview/deck.pdf'));
  assert.equal((await fetch(base+query)).status,409);
  fs.unlinkSync(path.join(folder,'preview/deck.pdf'));savePreview(folder);
  fs.writeFileSync(path.join(folder,'deck.pptx'),'changed deck');
  assert.equal((await fetch(base+query)).status,409);
});

for (const dependency of ['presentation_selection.py', 'presentation_context.py']) {
  test(`generation keeps different ${dependency} revisions out of the same in-flight job`, async t => {
    let release, started, secondEntered;
    const gate = new Promise(resolve => { release = resolve; });
    const began = new Promise(resolve => { started = resolve; });
    const entered = new Promise(resolve => { secondEntered = resolve; });
    let calls = 0, reads = 0;
    const run = {status:'complete', manifest:{run_id:runId,paper_sha256:paperSha256},manifest_path:'/internal/manifest.json'};
    const h = await harness(t, {
      getRun: () => { if (++reads === 2) secondEntered(); return run; },
      runPython: async () => {
        calls++;
        if (calls === 1) { started(); await gate; }
        return JSON.stringify({version,plan:{run_id:runId,paper_sha256:paperSha256}});
      },
    });
    const file = path.join(h.root, dependency);
    fs.writeFileSync(file, 'first revision');
    const first = h.post({profile:'short',runId,paperSha256,regenerate:true});
    await began;
    fs.writeFileSync(file, 'second revision');
    const second = h.post({profile:'short',runId,paperSha256,regenerate:true});
    await entered;
    release();
    assert.equal((await first).status, 200);
    assert.equal((await second).status, 200);
    assert.equal(calls, 2);
  });
}
