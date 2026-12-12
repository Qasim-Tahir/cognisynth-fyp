import { describe, expect, it } from "vitest";
import { answerToMessage } from "@/components/chat/messages";
import { parseMessage } from "@/components/chat/history";
import { parseInspection, parseResultEvidence, parseResultRoute } from "./evidence";
const fact = { kind: "comparison", text: "A 80 > B 60. Best: A.", label: "R1", metric: "Accuracy", source_chunks: ["chunk_00001", "bad"], conflicts: ["multiple_values"] };
describe("result evidence", () => {
  it("keeps valid cards, filters bad sources, and accepts old replies", () => {
    expect(parseResultEvidence([null, {}, fact])?.[0].source_chunks).toEqual(["chunk_00001"]);
    expect(parseResultEvidence({})).toBeUndefined();
    expect(parseResultRoute({ route: "unknown" })).toBeUndefined();
    expect(answerToMessage({ answer: "old" }, { id: "a", now: new Date() })?.results).toBeUndefined();
  });
  it("preserves routed facts through message parsing and history reload", () => {
    const reply = answerToMessage({ answer: "A wins.", results: [fact], route: { route: "comparison", rows_found: 2, computed: 1 } }, { id: "a", now: new Date() });
    expect(parseMessage(JSON.parse(JSON.stringify(reply)))?.results).toEqual(reply?.results);
    expect(parseMessage(reply)?.route?.route).toBe("comparison");
  });
  it("reads rejected comparisons without manufacturing arithmetic", () => {
    const parsed = parseInspection({ rows: [{ id: 0, model: "A", value: "80%", source_chunks: ["chunk_00001"] }], comparison: { compatible: false, reason: "Units differ." } });
    expect(parsed?.comparison?.reason).toBe("Units differ.");
    expect(parsed?.rows[0].model).toBe("A");
    expect(parseInspection({})).toBeNull();
  });
});
