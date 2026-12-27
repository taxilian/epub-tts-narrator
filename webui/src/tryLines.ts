// Lines chosen on the Read page to hear in another voice: the book's cast page takes them over once it is open.

export interface LinesToTry {
  slug: string;
  /** Whose lines they are: the voice of the cast the other one is tried for. */
  voiceId: string;
  segments: string[];
}

let given: LinesToTry | null = null;

export function giveLines(lines: LinesToTry): void {
  given = lines;
}

/** The lines given to this book's cast, once. */
export function takeLines(slug: string): LinesToTry | null {
  if (given?.slug !== slug) return null;
  const lines = given;
  given = null;
  return lines;
}

export interface SelectedPassage {
  chapter: number;
  segment: string;
}

/** The passages with selected words, in the book's order; one merely touched at its edge is not one of them. */
export function selectedPassages(selection: Selection | null, within: HTMLElement | null): SelectedPassage[] {
  if (!selection || selection.isCollapsed || selection.rangeCount === 0 || !within) return [];
  const range = selection.getRangeAt(0);
  if (!range.intersectsNode(within)) return [];
  const found: SelectedPassage[] = [];
  for (const element of within.querySelectorAll<HTMLElement>("[data-segment]")) {
    const segment = element.dataset.segment;
    const chapter = element.closest<HTMLElement>("[data-chapter]")?.dataset.chapter;
    if (segment === undefined || chapter === undefined || !range.intersectsNode(element)) continue;
    const part = document.createRange();
    part.selectNodeContents(element);
    if (part.compareBoundaryPoints(Range.START_TO_START, range) < 0) part.setStart(range.startContainer, range.startOffset);
    if (part.compareBoundaryPoints(Range.END_TO_END, range) > 0) part.setEnd(range.endContainer, range.endOffset);
    if (part.toString().trim()) found.push({ chapter: Number(chapter), segment });
  }
  return found;
}
