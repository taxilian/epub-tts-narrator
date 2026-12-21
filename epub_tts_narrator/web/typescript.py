"""Generate ``webui/src/api.gen.ts`` from ``web/schema.py`` (stdlib; no Node needed).

    python -m epub_tts_narrator.web.typescript          # write the file
    python -m epub_tts_narrator.web.typescript --check  # exit 1 when it is out of date

A test runs the check, so a changed shape without regenerated types fails the suite.
"""

from __future__ import annotations

import sys
import types
import typing
from pathlib import Path

from . import schema

OUTPUT = Path(__file__).resolve().parents[2] / "webui" / "src" / "api.gen.ts"
HEADER = ("// Generated from epub_tts_narrator/web/schema.py by `python -m epub_tts_narrator.web.typescript`.\n"
          "// Do not edit: change the Python shapes and regenerate.\n")


def _type(annotation) -> str:
    origin = typing.get_origin(annotation)
    arguments = typing.get_args(annotation)
    if annotation is str:
        return "string"
    if annotation in (int, float):
        return "number"
    if annotation is bool:
        return "boolean"
    if annotation is type(None):
        return "null"
    if origin is typing.Literal:
        return " | ".join(f'"{value}"' for value in arguments)
    if origin in (typing.Union, types.UnionType):
        return " | ".join(_type(argument) for argument in arguments)
    if origin is list:
        inner = _type(arguments[0])
        return f"({inner})[]" if "|" in inner else f"{inner}[]"
    if origin is dict:
        return f"Record<string, {_type(arguments[1])}>"
    if typing.is_typeddict(annotation):
        return annotation.__name__
    for name, union in schema.UNIONS.items():
        if annotation == union:
            return name
    raise TypeError(f"No TypeScript type for {annotation!r}")


def interface(shape) -> str:
    hints = typing.get_type_hints(shape)
    fields = "\n".join(f"  {name}: {_type(annotation)};" for name, annotation in hints.items())
    return f"export interface {shape.__name__} {{\n{fields}\n}}\n"


def generate() -> str:
    unions = "".join(f"export type {name} = {' | '.join(_type(part) for part in typing.get_args(union))};\n"
                     for name, union in schema.UNIONS.items())
    return HEADER + "\n" + "\n".join(interface(shape) for shape in schema.EXPORTED) + "\n" + unions


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    text = generate()
    if "--check" in argv:
        current = OUTPUT.read_text(encoding="utf-8") if OUTPUT.is_file() else ""
        if current != text:
            print(f"{OUTPUT} is out of date: run python -m epub_tts_narrator.web.typescript", file=sys.stderr)
            return 1
        return 0
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(text, encoding="utf-8")
    print(f"Wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
