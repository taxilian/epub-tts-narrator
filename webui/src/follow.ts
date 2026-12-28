// A box whose newest entry is its last keeps it in view as entries come. A person who scrolls back is left where they
// are until they return to the end, or until an entry comes more than HOLD_MS after they last scrolled. The terminal's
// `tui_widgets.FollowsNewest` keeps the same rule.
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import type { UIEvent } from "react";

export const HOLD_MS = 60_000;
const NEAR_END = 40;

type Sizes = Pick<Element, "scrollHeight" | "clientHeight">;

/** When the person last scrolled away from the end, after a scroll left the box here; null when it follows. A box whose
 *  sizes are no longer those last `drawn` was moved by the page (another width, a closed section), not by a person. */
export function movedAway(box: Sizes & Pick<Element, "scrollTop">, drawn: Sizes, before: number | null, now: number): number | null {
  if (box.clientHeight !== drawn.clientHeight || box.scrollHeight !== drawn.scrollHeight) return before;
  return box.scrollHeight - box.scrollTop - box.clientHeight < NEAR_END ? null : now;
}

export function follows(away: number | null, now: number): boolean {
  return away === null || now - away > HOLD_MS;
}

/** `newest` names the last entry: an ID or a number that changes when one is added. */
export function useFollowNewest(newest: string | number | undefined) {
  const [box, setBox] = useState<HTMLElement | null>(null);
  const away = useRef<number | null>(null);
  const drawn = useRef<Sizes>({ scrollHeight: 0, clientHeight: 0 });
  const settle = useCallback((element: HTMLElement) => {
    if (away.current === null) element.scrollTop = element.scrollHeight;
    drawn.current = { scrollHeight: element.scrollHeight, clientHeight: element.clientHeight };
  }, []);
  useLayoutEffect(() => {
    if (follows(away.current, Date.now())) away.current = null;
  }, [newest]);
  // Every drawing: an entry's own words can grow too (a job's error).
  useLayoutEffect(() => {
    if (box) settle(box);
  });
  // Another size of the window, or the closed "What was done here" around the box opened.
  useEffect(() => {
    if (!box) return;
    const resized = new ResizeObserver(() => settle(box));
    resized.observe(box);
    return () => resized.disconnect();
  }, [box, settle]);
  const onScroll = useCallback((event: UIEvent<HTMLElement>) => {
    away.current = movedAway(event.currentTarget, drawn.current, away.current, Date.now());
  }, []);
  return { ref: setBox, onScroll };
}
