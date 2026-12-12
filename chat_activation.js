// Serializes graph replacement, builds and chat answers. Artifact browsing never takes this lock.
const {requestedRun,problem} = require('./saved_runs');
function createActivation({root,runPython,resetWorker,isPipelineRunning}) {
  let activating=false, readers=0, active=null;
  const busy=()=>activating || readers>0;
  function invalidate() {active=null;resetWorker(null);}
  async function activate(input) {
    const run=requestedRun(root,input);
    if(!run.paper.capabilities.retrieval) throw problem('Chat unavailable: saved retrieval state is missing or incompatible.');
    if(isPipelineRunning() || busy()) throw problem('Graph is busy. Wait for processing, activation or chat to finish.');
    if(active?.run_id===input.runId && active?.paper_sha256===input.paperSha256) return {paper:run.paper,chat_ready:true};
    activating=true;
    // Clear identity before restore. Even a post-commit index failure must never publish stale readiness.
    active=null; resetWorker(null);
    try {
      const output=JSON.parse(await runPython('saved_retrieval.py',['--manifest',run.manifest_path,'--run-id',input.runId,'--paper-sha256',input.paperSha256]));
      if(output.run_id!==input.runId || output.paper_sha256!==input.paperSha256 || !output.chat_ready) throw problem('Restored chat identity mismatch.');
      requestedRun(root,input);
      resetWorker(run);
      active={run_id:input.runId,paper_sha256:input.paperSha256};
      return {paper:run.paper,chat_ready:true};
    }finally{activating=false;}
  }
  function acquire(input) {
    if(isPipelineRunning() || activating) throw problem('Graph is being changed. Try again when it is ready.');
    if(input.runId || input.paperSha256) {
      requestedRun(root,input);
      if(!active || active.run_id!==input.runId || active.paper_sha256!==input.paperSha256) throw problem('Activate this saved paper for chat first.');
    } else if(active) throw problem('The active saved paper requires a run identity for chat.');
    readers++;
    const identity=active;
    return {paper:identity,check:()=>{
      if(isPipelineRunning() || activating || identity!==active) throw problem('Paper changed while answering.');
    },release:()=>{readers--;}};
  }
  return {activate,acquire,invalidate,busy,status:()=>({paper:active,busy:activating})};
}
module.exports={createActivation};
