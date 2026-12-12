// FYP-168: bounded conversation supplied by the selected run, never server-global memory.
function validateConversation(value, runId) {
  if (value === undefined || value === null) return undefined;
  const invalid = message => Object.assign(new Error(message), {status:400});
  if (!value || typeof value !== 'object' || Array.isArray(value) || !runId || value.run_id !== runId)
    throw invalid('Conversation must belong to the selected run.');
  if (!Array.isArray(value.turns) || value.turns.length > 8 || value.turns.length % 2)
    throw invalid('Conversation must contain at most four bounded question/answer pairs.');
  let total=0;
  const turns=value.turns.map((turn,index)=>{
    if (!turn || turn.role !== (index % 2 ? 'assistant' : 'user') || typeof turn.content !== 'string' || !turn.content.trim())
      throw invalid('Conversation roles must alternate user and assistant in complete pairs.');
    total += turn.content.length;
    if (turn.content.length > 2000 || total > 8000) throw invalid('Conversation exceeds its character bounds.');
    return {role:turn.role,content:turn.content.trim()};
  });
  return {run_id:runId,turns};
}
module.exports={validateConversation};
