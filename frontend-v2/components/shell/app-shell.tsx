"use client";

// The workspace frame. From `lg` up the sidebar is fixed; below it a top bar opens the same
// sidebar as a drawer (Escape or the backdrop closes it, and so does navigating or widening
// the window; focus moves in, returns to the menu button after a plain close and goes to
// <main> after navigation; the page behind is inert while it is open). `children` render in <main>.

import { useEffect, useRef, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { Menu, X } from "lucide-react";

import { PaperCard } from "@/components/paper/paper-card";
import { StaleBanner } from "@/components/paper/stale-banner";
import { ThemeSwitch } from "@/components/ui/theme-switch";
import { cn } from "@/lib/utils";

import { NavList } from "./nav-list";
import { PaperSwitcher } from "./paper-switcher";

function Brand() {
  return (
    <Link href="/" className="rounded-sm font-serif text-xl font-semibold text-foreground">
      CogniSynth
    </Link>
  );
}

export function AppShell({ children }: { children: React.ReactNode }) {
  const [drawerOpen, setDrawerOpen] = useState(false);
  const menuButtonRef = useRef<HTMLButtonElement>(null);
  const closeButtonRef = useRef<HTMLButtonElement>(null);
  const mainRef = useRef<HTMLElement>(null);

  const pathname = usePathname();
  const returnFocus = useRef<"menu" | "main" | null>(null);

  const closeDrawer = (focusTarget: "menu" | "main") => {
    returnFocus.current = focusTarget;
    setDrawerOpen(false);
  };

  // Focus moves once the drawer state has rendered: the top bar and content are inert while
  // it is open, so neither can take focus until after that render.
  useEffect(() => {
    if (drawerOpen) {
      closeButtonRef.current?.focus();
      return;
    }
    const target = returnFocus.current;
    returnFocus.current = null;
    if (target === "menu") menuButtonRef.current?.focus();
    else if (target === "main") mainRef.current?.focus();
  }, [drawerOpen]);

  // Escape closes the open drawer wherever focus is. The paper switcher's own Escape (which
  // closes only its panel) calls preventDefault, so it is skipped here.
  useEffect(() => {
    if (!drawerOpen) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !event.defaultPrevented) closeDrawer("menu");
    };
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [drawerOpen]);

  // Any navigation closes the drawer (the nav links also close it for a click on the current page).
  const lastPathname = useRef(pathname);
  useEffect(() => {
    if (lastPathname.current === pathname) return;
    lastPathname.current = pathname;
    closeDrawer("main");
  }, [pathname]);

  // Widening the window to `lg` turns the drawer into the fixed sidebar: nothing is left open.
  useEffect(() => {
    const query = window.matchMedia("(min-width: 1024px)");
    const onChange = (event: MediaQueryListEvent) => {
      if (event.matches) closeDrawer("main");
    };
    query.addEventListener("change", onChange);
    return () => query.removeEventListener("change", onChange);
  }, []);

  return (
    <div className="flex h-dvh flex-col overflow-hidden bg-background lg:flex-row">
      <a
        href="#main"
        className="sr-only rounded-md bg-accent px-3 py-2 text-sm font-medium text-accent-foreground focus:not-sr-only focus:fixed focus:left-3 focus:top-3 focus:z-50"
      >
        Skip to content
      </a>

      <header inert={drawerOpen} className="flex shrink-0 items-center gap-2 border-b border-border bg-background px-3 py-2 lg:hidden">
        <button
          ref={menuButtonRef}
          type="button"
          onClick={() => setDrawerOpen(true)}
          aria-label="Open menu"
          aria-expanded={drawerOpen}
          aria-controls="app-sidebar"
          className="rounded-md p-2 text-muted hover:bg-surface-2 hover:text-foreground"
        >
          <Menu aria-hidden className="h-5 w-5" />
        </button>
        <Brand />
      </header>

      {drawerOpen && <div aria-hidden onClick={() => closeDrawer("menu")} className="fixed inset-0 z-30 bg-foreground/40 lg:hidden" />}

      <aside
        id="app-sidebar"
        aria-label="Sidebar"
        className={cn(
          "fixed inset-y-0 left-0 z-40 flex w-72 max-w-[85vw] flex-col border-r border-border bg-background",
          "lg:static lg:w-64 lg:max-w-none lg:shrink-0 lg:translate-x-0 lg:border-r-0",
          drawerOpen ? "translate-x-0" : "max-lg:invisible max-lg:-translate-x-full",
        )}
      >
        <div className="flex shrink-0 items-center justify-between px-5 pb-2 pt-5">
          <Brand />
          <button
            ref={closeButtonRef}
            type="button"
            onClick={() => closeDrawer("menu")}
            aria-label="Close menu"
            className="rounded-md p-2 text-muted hover:bg-surface-2 hover:text-foreground lg:hidden"
          >
            <X aria-hidden className="h-5 w-5" />
          </button>
        </div>
        <div className="custom-scrollbar flex-1 space-y-6 overflow-y-auto px-3 pb-6">
          <div className="space-y-1 border-b border-border px-2 pb-4">
            <PaperCard />
            <PaperSwitcher />
          </div>
          <NavList onNavigate={() => closeDrawer("main")} />
        </div>
        <div className="shrink-0 border-t border-border px-5 py-3">
          <ThemeSwitch />
        </div>
      </aside>

      <div inert={drawerOpen} className="flex min-h-0 min-w-0 flex-1 flex-col">
        <StaleBanner />
        <main ref={mainRef} id="main" tabIndex={-1} className="custom-scrollbar relative min-h-0 flex-1 overflow-y-auto [scrollbar-gutter:stable] focus:outline-none">
          {/*
            The page is one sheet on the desk: full bleed on small screens, and from `lg` a sheet that
            fills the space beside the sidebar. The title and its rule span the sheet; content starts
            at the same left edge on every page. Wide pages (graph, results, figures, ...) fill it;
            reading pages keep their text to a 50rem measure and use the rest for a contents rail
            (summary, manuscript) or a wider layout (chat, upload).
          */}
          <div className="min-h-full bg-surface px-4 py-6 sm:px-8 sm:py-8 lg:m-4 lg:min-h-[calc(100%-2rem)] lg:rounded-sm lg:border lg:border-border lg:px-10 lg:py-10">
            {children}
          </div>
        </main>
      </div>
    </div>
  );
}
