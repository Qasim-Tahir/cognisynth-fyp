// The tab's one ChatController, created on first use and kept for the life of the page
// (like lib/upload-controller.ts for uploads). The Chat page subscribes to it, so leaving the
// page or switching papers neither loses a question that is being answered nor starts a
// second controller that doesn't know about it.

import { ChatController } from "./chat-controller";

let controller: ChatController | null = null;

export function getChatController(): ChatController {
  if (!controller) controller = new ChatController();
  return controller;
}
