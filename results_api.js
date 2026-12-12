// Read-only result inspection on a validated saved graph. Arithmetic remains in Python.
const path = require('node:path');
function registerResultsRoutes(app, {root, getRun, runPython}) {
  app.get('/api/results-inspect', async (req,res) => {
    try {
      const run=getRun(req.query), paper=run.paper;
      const graph=path.join(root,path.dirname(run.manifest_path),run.manifest.artifacts.graph.path);
      const args=['--graph-json',graph];
      if ('left' in req.query || 'right' in req.query) {
        if (![req.query.left,req.query.right].every(v=>typeof v==='string' && /^\d{1,6}$/.test(v)))
          return res.status(400).json({error:'Choose two valid row ids.'});
        const mode=req.query.mode || 'comparison',changed=req.query.changed || 'model';
        if (!['comparison','ablation'].includes(mode) || !['model','setting'].includes(changed))
          return res.status(400).json({error:'Invalid comparison mode or changed condition.'});
        args.push('--left',req.query.left,'--right',req.query.right,'--mode',mode,'--changed',changed);
      }
      const output=await runPython('results_compare.py',args);
      getRun(req.query); // revalidate the archive before publishing its conversion
      res.set('X-Paper-Run-Id',paper.run_id);
      res.json({...JSON.parse(output),identity:paper});
    } catch (error) {
      res.status(error.status || 500).json({error:error.status ? error.message : 'Could not inspect saved results.'});
    }
  });
}
function chatPayload(result, paper) {
  return {...result, answer:result.answer.trim(), paper, model:result.retrieval_meta?.model};
}
module.exports={registerResultsRoutes,chatPayload};
