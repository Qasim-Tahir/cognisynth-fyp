"use client";

// Binds the tab's ChatController (chat-store.ts) to the selected paper. The controller holds
// every rule and outlives this page; the hook feeds it the paper, re-reads the chat status
// when the tab regains focus (another tab may have activated a different paper), polls it
// only while the server reports it is switching papers, and shows another tab's history writes.

import { useEffect, useSyncExternalStore } from "react";

import { usePaper } from "@/context/paper-context";

import { availabilityLabel, type Availability } from "./availability";
import { getChatController } from "./chat-store";
import { INITIAL_CHAT_STATE, type ChatController, type ChatState } from "./chat-controller";
import { isWaiting } from "./messages";

/** While the server is busy switching papers, look again this often. */
export const BUSY_POLL_MS = 3000;

export interface UseChat {
  controller: ChatController;
  state: ChatState;
  availability: Availability;
  /** The one status text: what chat is doing right now. */
  label: string;
  /** Why the composer is disabled, or null. */
  block: string | null;
  waiting: boolean;
  /** False for the one render between a paper switch and its history loading. */
  ready: boolean;
}

export function useChat(): UseChat {
  const { identity, paper, pipelineRunning } = usePaper();
  const controller = getChatController();
  const state = useSyncExternalStore(controller.subscribe, controller.getState, () => INITIAL_CHAT_STATE);
  const retrieval = paper?.capabilities?.retrieval;

  useEffect(() => {
    controller.setContext({ identity, retrieval, pipelineRunning });
  }, [controller, identity, retrieval, pipelineRunning]);

  useEffect(() => {
    const onFocus = () => void controller.refreshStatus();
    const onStorage = (event: StorageEvent) => controller.handleStorage(event.key);
    window.addEventListener("focus", onFocus);
    window.addEventListener("storage", onStorage);
    return () => {
      window.removeEventListener("focus", onFocus);
      window.removeEventListener("storage", onStorage);
    };
  }, [controller]);

  const availability = controller.availability();
  const busy = availability.kind === "busy";
  useEffect(() => {
    if (!busy) return;
    const timer = window.setInterval(() => void controller.refreshStatus(), BUSY_POLL_MS);
    return () => window.clearInterval(timer);
  }, [busy, controller]);

  return {
    controller,
    state,
    availability,
    label: state.activation.phase === "activating" ? "Activating chat…" : availabilityLabel(availability),
    block: controller.composerBlock(),
    waiting: isWaiting(state.messages),
    ready: !!identity && state.runId === identity.run_id,
  };
}
