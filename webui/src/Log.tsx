// Messages of a command or a page, in a box of their own that follows the newest (follow.ts).
import type { Job } from "./api.gen";
import { useFollowNewest } from "./follow";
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
  const follow = useFollowNewest(lines[lines.length - 1]?.seq);
  return (
    <div className="log" ref={follow.ref} onScroll={follow.onScroll}>
      {failures.map((text, index) => <div key={`f${index}`} className="line error">{text}</div>)}
      {lines.map((line) => <div key={line.seq} className={`line ${line.severity ?? ""}`}>{line.text}</div>)}
      {lines.length === 0 && failures.length === 0 && <div className="quiet">Nothing yet.</div>}
    </div>
  );
}

