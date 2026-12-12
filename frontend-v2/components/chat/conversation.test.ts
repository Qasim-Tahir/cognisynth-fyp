import { describe, expect, it } from "vitest";
import { conversationBefore } from "./conversation";
import type { ChatMessage } from "./messages";
const msg=(id:string,role:"user"|"assistant",content=id):ChatMessage=>({id,role,content,timestamp:"now"});
describe("bounded conversation",()=>{
  it("uses only completed pairs before the target, so retries cannot see later turns",()=>{
    const messages=[msg("u1","user"),msg("a1","assistant"),msg("retry","user"),msg("later","assistant")];
    expect(conversationBefore(messages,"retry","A")).toEqual({run_id:"A",turns:[{role:"user",content:"u1"},{role:"assistant",content:"a1"}]});
    expect(conversationBefore(messages,"u1","A")).toBeUndefined();
  });
  it("excludes failed questions and partial answers; keeps the newest four pairs within the bound",()=>{
    const messages:ChatMessage[]=[];
    for(let i=0;i<7;i++) messages.push(msg(`u${i}`,"user","x".repeat(3000)),msg(`a${i}`,"assistant","a".repeat(3000)));
    messages.push({...msg("bad","user"),status:"failed"},msg("bad-a","assistant"),msg("target","user"));
    const context=conversationBefore(messages,"target","A");
    expect(context?.turns.length).toBeLessThanOrEqual(8);
    expect(context!.turns.reduce((n,t)=>n+t.content.length,0)).toBeLessThanOrEqual(8000);
    expect(context?.turns.every(t=>t.content.length<=2000)).toBe(true);
    expect(context?.turns.some(t=>t.content==="bad")).toBe(false);
  });
  it("withholds partial answer text from later context",()=>{
    const partial = {...msg("a","assistant"), completion:{complete:false,truncated:true,retried:true,producer:"generation",model:"m",finish_reason:"length"}};
    expect(conversationBefore([msg("u","user"),partial,msg("target","user")],"target","A")).toBeUndefined();
  });
});
