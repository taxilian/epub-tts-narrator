// A dialog's help says at its end which keys answer it ("… Ctrl+S saves · Escape cancels"); a touch screen has the
// buttons instead, so there the help is said without them.
const KEYS = /(^|[.:;)] +| · )(Ctrl\+[A-Z]|Enter|Escape|Space|Tab|↑\/↓|type to filter|[a-z]) ?[^·.]*$/;
const KEY_WORDS = /^(Ctrl\+[A-Z]|Enter|Escape|Space|Tab|↑\/↓|type to filter|[a-z] [a-z])/;

export function withoutKeys(help: string): string {
  return help.split("\n").map(withoutKeysInLine).filter(Boolean).join("\n");
}

function withoutKeysInLine(help: string): string {
  let left = help;
  for (;;) {
    const found = KEYS.exec(left);
    if (!found) return left;
    const tail = left.slice(found.index + (found[1] ?? "").length);
    if (!KEY_WORDS.test(tail)) return left;
    left = left.slice(0, found.index) + (/^[.:;)]/.exec(found[1] ?? "")?.[0] ?? "");
  }
}
