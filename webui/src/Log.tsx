// Messages of a command or a page, in a box of their own that follows the newest until the person scrolls back.
import { useEffect, useState } from "react";
import type { Job } from "./api.gen";
import type { LogScope } from "./Run";

export function inScope(line: Job["logs"][number], scope: LogScope): boolean {
  return (scope.book === null || line.book === scope.book) && (scope.chapter === null || line.chapter === scope.chapter);
}

interface Line {
  seq: number;
  text: string;
  severity?: string;
}

export function Log({ lines, failures = [] }: { lines: readonly Line[]; failures?: readonly string[] }) {
  const [follow, setFollow] = useState(true);
  const [box, setBox] = useState<HTMLDivElement | null>(null);
  useEffect(() => {
    if (follow && box) box.scrollTop = box.scrollHeight;
  }, [lines, follow, box]);
  // A log inside a closed "What was done here" has no size to scroll until it is opened.
  useEffect(() => {
    if (!follow || !box) return;
    const resized = new ResizeObserver(() => { box.scrollTop = box.scrollHeight; });
    resized.observe(box);
    return () => resized.disconnect();
  }, [follow, box]);
  return (
    <div className="log" ref={setBox}
         onScroll={(event) => {
           const element = event.currentTarget;
           setFollow(element.scrollHeight - element.scrollTop - element.clientHeight < 40);
         }}>
      {failures.map((text, index) => <div key={`f${index}`} className="line error">{text}</div>)}
      {lines.map((line) => <div key={line.seq} className={`line ${line.severity ?? ""}`}>{line.text}</div>)}
      {lines.length === 0 && failures.length === 0 && <div className="quiet">Nothing yet.</div>}
    </div>
  );
}

