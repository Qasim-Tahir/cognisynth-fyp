// Back / forward through the entities a reader has opened. Pure, so the odd cases are tested:
// after "Close" the selection is empty but "back" still returns to the entity that was open.

export interface SelectionHistory {
  stack: string[];
  /** Position of the current entity; -1 before the first. */
  index: number;
}

export const EMPTY_HISTORY: SelectionHistory = { stack: [], index: -1 };

/** Opens `id` as a new step (dropping the forward steps). Re-opening the current one is not a step. */
export function visit(history: SelectionHistory, id: string): SelectionHistory {
  if (history.stack[history.index] === id) return history;
  const stack = [...history.stack.slice(0, history.index + 1), id];
  return { stack, index: stack.length - 1 };
}

/** Where "back" goes, or null. With an entity open it is the step before; after Close, the one just closed. */
export function backIndex(history: SelectionHistory, hasSelection: boolean): number | null {
  const index = hasSelection ? history.index - 1 : history.index;
  return index >= 0 ? index : null;
}

export function forwardIndex(history: SelectionHistory): number | null {
  return history.index < history.stack.length - 1 ? history.index + 1 : null;
}

export function moveTo(history: SelectionHistory, index: number): SelectionHistory {
  return { ...history, index };
}
