import { describe, expect, it } from "vitest";

import { ApiError } from "@/lib/api";

import {
  answerToMessage,
  chatReducer,
  classifySendError,
  isWaiting,
  starterQuestions,
  type ChatMessage,
} from "./messages";

const NOW = new Date("2026-10-15T10:00:00Z");
const user = (id: string, extra: Partial<ChatMessage> = {}): ChatMessage => ({
  id,
  role: "user",
  content: `question ${id}`,
  timestamp: NOW.toISOString(),
  ...extra,
});
const reply = (id: string): ChatMessage => ({ id, role: "assistant", content: `answer ${id}`, timestamp: NOW.toISOString() });

describe("chatReducer", () => {
  it("adds, marks pending, fails and answers in place", () => {
    let messages = chatReducer([], { type: "add", message: user("u1", { status: "pending" }) });
    expect(isWaiting(messages)).toBe(true);

    messages = chatReducer(messages, { type: "fail", id: "u1", error: { kind: "unreachable", message: "down", status: 0 } });
    expect(messages[0]).toMatchObject({ status: "failed", error: { kind: "unreachable" } });
    expect(isWaiting(messages)).toBe(false);

    messages = chatReducer(messages, { type: "pending", id: "u1" });
    expect(messages[0].status).toBe("pending");
    expect(messages[0].error).toBeUndefined();

    messages = chatReducer(messages, { type: "answer", id: "u1", reply: reply("a1") });
    expect(messages.map((m) => m.id)).toEqual(["u1", "a1"]);
    expect(messages[0].status).toBeUndefined();
  });

  it("puts a retried answer right after its question, not at the end", () => {
    const messages = chatReducer([user("u1", { status: "failed" }), user("u2"), reply("a2")], {
      type: "answer",
      id: "u1",
      reply: reply("a1"),
    });
    expect(messages.map((m) => m.id)).toEqual(["u1", "a1", "u2", "a2"]);
  });

  it("keeps the identity of untouched messages", () => {
    const first = user("u1");
    const second = user("u2", { status: "pending" });
    const next = chatReducer([first, second], { type: "fail", id: "u2", error: { kind: "server", message: "x", status: 500 } });
    expect(next[0]).toBe(first);
  });

  it("drops an answer whose question was cleared", () => {
    const empty: ChatMessage[] = [];
    expect(chatReducer(empty, { type: "answer", id: "gone", reply: reply("a1") })).toBe(empty);
  });

  it("clears", () => {
    expect(chatReducer([user("u1"), reply("a1")], { type: "clear" })).toEqual([]);
  });
});

describe("answerToMessage", () => {
  const meta = { id: "a1", now: NOW };

  it("keeps answer completeness separate from supported claims", () => {
    const completion = { complete: false, truncated: true, retried: true, producer: "generation", model: "m", finish_reason: "MAX_TOKENS" };
    expect(answerToMessage({ answer: "A partial answer.", verified: true, completion }, meta)).toMatchObject({ verified: true, completion });
    expect(answerToMessage({ answer: "old" }, meta)?.completion).toBeUndefined();
    expect(answerToMessage({ answer: "bad", completion: { complete: "true" } }, meta)?.completion).toBeUndefined();
  });

  it("maps a v2 answer with its verdict and model", () => {
    const message = answerToMessage(
      {
        answer: " Text [Ref: chunk_00001] ",
        verified: false,
        flags: [{ claim: "X is 5", chunk_id: "chunk_00001", reason: "source says 4" }, { nope: 1 }],
        unchecked: [{ claim: "Y", reason: "no citation" }],
        checks: { claims: 3, supported: 1, flagged: 1, unchecked: 1 },
        model: "gemini-3-flash",
      },
      meta,
    );
    expect(message).toEqual({
      id: "a1",
      role: "assistant",
      content: "Text [Ref: chunk_00001]",
      timestamp: NOW.toISOString(),
      verified: false,
      flags: [{ claim: "X is 5", chunk_id: "chunk_00001", reason: "source says 4" }],
      unchecked: [{ claim: "Y", reason: "no citation" }],
      checks: { claims: 3, supported: 1, flagged: 1, unchecked: 1 },
      model: "gemini-3-flash",
    });
  });

  it("keeps verified: null, and leaves out a verdict a v1 answer doesn't have", () => {
    expect(answerToMessage({ answer: "a", verified: null }, meta)?.verified).toBeNull();
    expect(answerToMessage({ answer: "a" }, meta)).not.toHaveProperty("verified");
  });

  it("ignores malformed check counts", () => {
    expect(answerToMessage({ answer: "a", checks: { claims: "3" } }, meta)).not.toHaveProperty("checks");
  });

  it("returns null without answer text", () => {
    expect(answerToMessage(null, meta)).toBeNull();
    expect(answerToMessage({ answer: "" }, meta)).toBeNull();
    expect(answerToMessage({ answer: 4 }, meta)).toBeNull();
    expect(answerToMessage("<html>", meta)).toBeNull();
  });
});

describe("classifySendError", () => {
  it("keeps the server's text and separates the kinds", () => {
    expect(classifySendError(new ApiError("Cannot reach", 0))).toEqual({ kind: "unreachable", message: "Cannot reach", status: 0 });
    expect(classifySendError(new ApiError("Activate this saved paper for chat first.", 409)).kind).toBe("not-active");
    expect(classifySendError(new ApiError("slow down", 429)).kind).toBe("rate-limit");
    expect(classifySendError(new ApiError("Groq rate limit reached", 500)).kind).toBe("rate-limit");
    expect(classifySendError(new ApiError("Failed to generate answer.", 500))).toMatchObject({
      kind: "server",
      message: "Failed to generate answer.",
    });
  });

  it("never returns a blank message", () => {
    expect(classifySendError("weird").message).toBe("Something went wrong.");
    expect(classifySendError(new Error("boom")).message).toBe("boom");
  });
});

describe("starterQuestions", () => {
  it("builds four questions from the title and sends none", () => {
    const questions = starterQuestions("DeepSeek-OCR: Contexts Optical Compression");
    expect(questions).toHaveLength(4);
    expect(questions[0]).toContain('"DeepSeek-OCR: Contexts Optical Compression"');
  });

  it("shortens a long title at a word and falls back without one", () => {
    const long = starterQuestions(`${"Word ".repeat(40)}end`)[0];
    expect(long).toContain("…");
    expect(long.length).toBeLessThan(160);
    expect(starterQuestions(null)[0]).toContain("this paper");
    expect(starterQuestions("   ")[0]).toContain("this paper");
  });
});
