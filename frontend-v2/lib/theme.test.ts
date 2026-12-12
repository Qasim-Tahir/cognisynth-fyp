import { describe, expect, it } from "vitest";

import { THEME_BOOT_SCRIPT, THEME_STORAGE_KEY, applyTheme, parseTheme, readTheme, writeTheme } from "./theme";

function memoryStorage(initial: Record<string, string> = {}) {
  const data = new Map(Object.entries(initial));
  return {
    data,
    getItem: (key: string) => data.get(key) ?? null,
    setItem: (key: string, value: string) => void data.set(key, value),
    removeItem: (key: string) => void data.delete(key),
  };
}

describe("parseTheme", () => {
  it("accepts light and dark, anything else is system", () => {
    expect(parseTheme("light")).toBe("light");
    expect(parseTheme("dark")).toBe("dark");
    for (const value of [null, undefined, "", "system", "Dark", 1]) expect(parseTheme(value)).toBe("system");
  });
});

describe("applyTheme", () => {
  it("sets data-theme for a forced scheme and clears it for system", () => {
    const root = { dataset: {} as DOMStringMap };
    applyTheme("dark", root);
    expect(root.dataset.theme).toBe("dark");
    applyTheme("system", root);
    expect(root.dataset.theme).toBeUndefined();
  });
});

describe("readTheme / writeTheme", () => {
  it("round-trips a forced scheme and forgets system", () => {
    const storage = memoryStorage();
    writeTheme(storage, "light");
    expect(readTheme(storage)).toBe("light");
    writeTheme(storage, "system");
    expect(storage.data.has(THEME_STORAGE_KEY)).toBe(false);
    expect(readTheme(storage)).toBe("system");
  });

  it("treats missing or blocked storage as system", () => {
    expect(readTheme(null)).toBe("system");
    const blocked = {
      getItem: () => {
        throw new Error("blocked");
      },
      setItem: () => {
        throw new Error("blocked");
      },
      removeItem: () => {
        throw new Error("blocked");
      },
    };
    expect(readTheme(blocked)).toBe("system");
    expect(() => writeTheme(blocked, "dark")).not.toThrow();
  });
});

describe("THEME_BOOT_SCRIPT", () => {
  it("applies the stored choice before paint, with the same key and values", () => {
    const root = { dataset: {} as DOMStringMap };
    const run = new Function("localStorage", "document", THEME_BOOT_SCRIPT);
    run(memoryStorage({ [THEME_STORAGE_KEY]: "dark" }), { documentElement: root });
    expect(root.dataset.theme).toBe("dark");
    const untouched = { dataset: {} as DOMStringMap };
    run(memoryStorage({ [THEME_STORAGE_KEY]: "purple" }), { documentElement: untouched });
    expect(untouched.dataset.theme).toBeUndefined();
  });
});
