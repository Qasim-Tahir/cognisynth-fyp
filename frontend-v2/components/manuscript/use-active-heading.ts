"use client";

// Which heading is the reader in. An IntersectionObserver over the headings wakes this up
// whenever one crosses the top of the page (it also catches layout shifts); a throttled
// scroll listener covers jumps that skip the band entirely (dragging the scrollbar, End),
// which the observer never sees. The answer comes from `pickActiveId`
// (components/manuscript/toc.ts) on the headings' current positions.
//
// The page scrolls inside <main>, below the mobile top bar, and headings carry a scroll
// margin (`scroll-mt-20`): a link jump leaves the heading exactly that far under <main>'s
// top. So the "reached" line is <main>'s top + the scroll margin (+ a pixel or two of slack),
// not a fraction of the window.

import { useCallback, useEffect, useState } from "react";

import { pickActiveId } from "./toc";

const FALLBACK_SCROLL_MARGIN_PX = 80;
const SLACK_PX = 4;
const BAND_PX = 48;
const SCROLL_THROTTLE_MS = 80;

export function useActiveHeading(ids: readonly string[]): [string | null, (id: string) => void] {
  const [active, setActive] = useState<string | null>(null);
  // A new id list is a new key; hold the ids by value so a re-render with an equal list is free.
  const key = ids.join("\n");

  useEffect(() => {
    const list = key ? key.split("\n") : [];
    const first = list.length ? document.getElementById(list[0]) : null;
    if (!first || typeof IntersectionObserver === "undefined") return;
    const scroller = first.closest("main");

    const reachedLine = () => {
      const margin = Number.parseFloat(getComputedStyle(first).scrollMarginTop) || FALLBACK_SCROLL_MARGIN_PX;
      return (scroller?.getBoundingClientRect().top ?? 0) + margin + SLACK_PX;
    };
    const update = () => {
      const tops = list.map((id) => document.getElementById(id)?.getBoundingClientRect().top ?? Infinity);
      const atBottom = !!scroller && scroller.scrollTop > 0 && scroller.scrollTop + scroller.clientHeight >= scroller.scrollHeight - 2;
      setActive(pickActiveId(list, tops, reachedLine(), atBottom));
    };

    // Watch a band from the top of the screen to a little below the reached line.
    const bottomMargin = Math.min(0, -(window.innerHeight - (reachedLine() + BAND_PX)));
    const observer = new IntersectionObserver(update, { rootMargin: `0px 0px ${Math.round(bottomMargin)}px 0px` });
    for (const id of list) {
      const element = document.getElementById(id);
      if (element) observer.observe(element); // the first callback is the initial position
    }

    let timer = 0;
    const onScroll = () => {
      if (timer) return;
      timer = window.setTimeout(() => {
        timer = 0;
        update();
      }, SCROLL_THROTTLE_MS);
    };
    // Capture: the page scrolls inside <main>, and scroll events don't bubble.
    window.addEventListener("scroll", onScroll, { capture: true, passive: true });

    return () => {
      observer.disconnect();
      window.removeEventListener("scroll", onScroll, { capture: true });
      window.clearTimeout(timer);
    };
  }, [key]);

  // After a click on a link the page jumps; say so at once instead of waiting for the observer.
  const choose = useCallback((id: string) => setActive(id), []);
  const current = active !== null && ids.includes(active) ? active : (ids[0] ?? null);
  return [current, choose];
}
