// The reader's colour scheme: "system" follows prefers-color-scheme, "light" and "dark" force
// the paper or ink scheme by setting data-theme on <html> (app/globals.css reads it). The
// choice is a per-browser preference, not paper data, so it is stored once, not per run.

export type ThemeChoice = "system" | "light" | "dark";

export const THEME_CHOICES: readonly ThemeChoice[] = ["system", "light", "dark"];

export const THEME_STORAGE_KEY = "cognisynth:v2:theme";

export function parseTheme(value: unknown): ThemeChoice {
  return value === "light" || value === "dark" ? value : "system";
}

/** Sets or clears data-theme on the root element. */
export function applyTheme(choice: ThemeChoice, root: { dataset: DOMStringMap }): void {
  if (choice === "system") delete root.dataset.theme;
  else root.dataset.theme = choice;
}

export function readTheme(storage: Pick<Storage, "getItem"> | null): ThemeChoice {
  try {
    return parseTheme(storage?.getItem(THEME_STORAGE_KEY));
  } catch {
    return "system";
  }
}

export function writeTheme(storage: Pick<Storage, "setItem" | "removeItem"> | null, choice: ThemeChoice): void {
  try {
    if (choice === "system") storage?.removeItem(THEME_STORAGE_KEY);
    else storage?.setItem(THEME_STORAGE_KEY, choice);
  } catch {
    // Blocked storage: the choice lasts for this page only.
  }
}

/**
 * Runs in <head> before the page paints, so a forced scheme never flashes the other one.
 * Kept in sync with readTheme / applyTheme (the test checks the key and values).
 */
export const THEME_BOOT_SCRIPT = `try{var t=localStorage.getItem("${THEME_STORAGE_KEY}");if(t==="light"||t==="dark")document.documentElement.dataset.theme=t}catch(e){}`;
