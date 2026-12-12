import type { ChatMessage } from "./messages";

export interface Conversation {
  run_id: string;
  turns: { role: "user" | "assistant"; content: string }[];
}

/** Only answered pairs preceding this question. Retrying cannot introduce later messages. */
export function conversationBefore(messages: ChatMessage[], targetId: string, runId: string): Conversation | undefined {
  const at = messages.findIndex((message) => message.id === targetId);
  if (at < 0) return undefined;
  const pairs: Conversation["turns"][] = [];
  for (let i = 0; i + 1 < at; i++) {
    const user = messages[i], answer = messages[i + 1];
    if (user.role !== "user" || user.status || answer.role !== "assistant" || answer.completion?.complete === false) continue;
    const content = (message: ChatMessage) => message.content.trim().slice(0, 1000);
    if (!content(user) || !content(answer)) continue;
    pairs.push([{ role: "user", content: content(user) }, { role: "assistant", content: content(answer) }]);
    i++;
  }
  const turns = pairs.slice(-4).flat();
  return turns.length ? { run_id: runId, turns } : undefined;
}
