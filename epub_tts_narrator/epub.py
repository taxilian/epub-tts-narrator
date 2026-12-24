"""Bounded, dependency-free EPUB text extraction in package spine order.

This is a text extractor, not an EPUB renderer or a DRM remover. Each emitted
block refers to the XHTML resource and nearest containing block element.
"""

from __future__ import annotations

import hashlib
from bisect import bisect_left, bisect_right
from pathlib import Path, PurePosixPath
import re
import stat
from urllib.parse import unquote, urlsplit
import xml.etree.ElementTree as ET
import zipfile
import zlib


MAX_ARCHIVE_BYTES = 512 * 1024 * 1024
MAX_MEMBERS = 10_000
MAX_MEMBER_BYTES = 32 * 1024 * 1024
MAX_TOTAL_BYTES = 256 * 1024 * 1024
MAX_COMPRESSION_RATIO = 1000
MAX_XML_DEPTH = 256

_XHTML = "application/xhtml+xml"
_DC = "http://purl.org/dc/elements/1.1/"
_BLOCK_TAGS = frozenset({
    "address", "article", "aside", "blockquote", "body", "caption", "center",
    "dd", "details", "dialog", "div", "dl", "dt", "fieldset", "figcaption",
    "figure", "footer", "form", "h1", "h2", "h3", "h4", "h5", "h6", "header",
    "hgroup", "hr", "legend", "li", "main", "nav", "ol", "p", "pre", "section",
    "summary", "table", "tbody", "td", "tfoot", "th", "thead", "tr", "ul",
})
_SKIP_TAGS = frozenset({"script", "style", "template", "svg", "math", "canvas"})
_NON_TEXT_TAGS = frozenset({"img", "image", "audio", "video", "object", "embed", "iframe"})
_HEADINGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
# Royal Road wraps each author's note (its "A note from ..." heading and its text) in an element of
# this class, and converters such as FanFicFare keep it. Notes are the author talking to readers
# (thanks, donation links), never the story, so extraction leaves the whole element out.
AUTHOR_NOTE_CLASSES = frozenset({"author-note-portlet"})
AUTHOR_NOTE_REASON = "author's note omitted (Royal Road author-note markup)"
_FONT_CUES = {"font-style": ("emphasis", "italic"), "font-weight": ("strong", "bold")}


def _css_syntax(text: str) -> tuple[str, bool]:
    """Hide strings/comments from structural matching without interpreting CSS.

    Keep string tokens visibly opaque: a quoted "italic" is not an italic
    keyword, and removing an extra string must not make an invalid value valid.
    Escapes outside strings remain visible for the conservative caller to reject.
    """
    masked = list(text)
    index = 0
    while index < len(text):
        if text.startswith("/*", index):
            end = text.find("*/", index + 2)
            if end < 0:
                return "".join(masked), False
            end += 2
            masked[index:end] = " " * (end - index)
            index = end
        elif text[index] in {"'", '"'}:
            start, quote = index, text[index]
            index += 1
            while index < len(text):
                if text[index] == "\\":
                    index += 2
                    # A backslash CRLF is one escaped newline.
                    if index <= len(text) and text[index - 1:index + 1] == "\r\n":
                        index += 1
                elif text[index] == quote:
                    index += 1
                    masked[start:index] = "?" * (index - start)
                    break
                elif text[index] in "\r\n\f":
                    return "".join(masked), False
                else:
                    index += 1
            else:
                return "".join(masked), False
        else:
            index += 1
    return "".join(masked), True


def _font_declarations(text: str, warn) -> dict[str, bool | None]:
    """Read explicit source cues, conservatively declining CSS expressions."""
    text, valid = _css_syntax(text)
    if not valid or "\\" in text:
        warn("Complex CSS declarations were not interpreted as emphasis.")
        return {"emphasis": None, "strong": None}
    if re.search(r"[{}()]", text):
        if re.search(r"\b(?:font(?:-style|-weight)?|all)\s*:", text, re.IGNORECASE):
            warn("Complex CSS declarations were not interpreted as emphasis.")
            return {"emphasis": None, "strong": None}
        return {}
    values: dict[str, set[bool | None]] = {}
    for declaration in text.split(";"):
        prop, separator, value = declaration.partition(":")
        if not separator:
            continue
        prop = prop.strip().lower()
        value = re.sub(r"\s*!\s*important\s*$", "", value.strip().lower())
        if prop in {"font", "all"}:
            values.setdefault("emphasis", set()).add(None)
            values.setdefault("strong", set()).add(None)
        elif prop in _FONT_CUES:
            kind, positive = _FONT_CUES[prop]
            values.setdefault(kind, set()).add(True if value == positive else False if value == "normal" else None)
    result = {}
    for kind, choices in values.items():
        result[kind] = next(iter(choices)) if len(choices) == 1 else None
        if result[kind] is None:
            warn("Conflicting or unsupported CSS emphasis declarations were left unresolved.")
    return result


def _class_emphasis(root: ET.Element, href: str, read, warn) -> dict[str, dict[str, bool | None]]:
    """Recognize flat .class rules only; do not render CSS or resolve a cascade."""
    texts = []
    blocked: set[str] = set()
    for node in root.iter():
        if _tag(node) == "style":
            if node.get("media", "all").strip().lower() in {"", "all"}:
                texts.append("".join(node.itertext()))
            else:
                warn(f"{href}: conditional stylesheet emphasis unavailable; class cues left unresolved.")
                blocked.update({"emphasis", "strong"})
        elif _tag(node) == "link" and "stylesheet" in node.get("rel", "").lower().split():
            try:
                name = _resolve_href(href, node.get("href", ""), remote_ok=True)
                if name is None or node.get("media", "all").strip().lower() not in {"", "all"}:
                    raise ValueError("remote or conditional stylesheet")
                texts.append(read(name).decode("utf-8-sig"))
            except (ValueError, UnicodeDecodeError) as exc:
                warn(f"{href}: stylesheet emphasis unavailable ({exc}); class cues left unresolved.")
                blocked.update({"emphasis", "strong"})
    choices: dict[str, dict[str, set[bool | None]]] = {}
    for text in texts:
        text, valid = _css_syntax(text)
        # Quoted editorial metadata/font-family names are not stylesheet syntax.
        # Real conditional rules, imports, nesting, and unquoted escapes still
        # require a CSS parser/cascade; never match their inner rules as flat CSS.
        rules = list(re.finditer(r"([^{}]+)\{([^{}]*)\}", text))
        residue = re.sub(r"([^{}]+)\{([^{}]*)\}", "", text).strip()
        if not valid or residue or re.search(r"[@\\]", text):
            relevant = {kind for prop, (kind, _) in _FONT_CUES.items()
                        if re.search(r"\b" + prop + r"\s*:", text, re.IGNORECASE)}
            if (not valid or "\\" in text
                    or re.search(r"\b(?:font|all)\s*:|@import\b", text, re.IGNORECASE)):
                relevant.update({"emphasis", "strong"})
            if relevant:
                warn(f"{href}: complex stylesheet rules were not resolved; class emphasis may be unavailable.")
                blocked.update(relevant)
            continue
        for rule in rules:
            declarations = _font_declarations(rule[2], lambda message: warn(f"{href}: {message}"))
            if not declarations:
                continue
            selector = rule[1].strip()
            if not re.fullmatch(r"\.[A-Za-z_][A-Za-z0-9_-]*", selector):
                blocked.update(declarations)
                warn(f"{href}: unsupported CSS selector for emphasis; class cues left unresolved.")
                continue
            entry = choices.setdefault(selector[1:], {})
            for kind, value in declarations.items():
                entry.setdefault(kind, set()).add(value)
    result = {}
    for class_name, entry in choices.items():
        result[class_name] = {}
        for kind, values in entry.items():
            value = next(iter(values)) if len(values) == 1 and kind not in blocked else None
            result[class_name][kind] = value
            if value is None:
                warn(f"{href}: conflicting or unsupported CSS emphasis for .{class_name} was left unresolved.")
    return result


def _normalized_spans(chunks: list[tuple[str, frozenset]]) -> tuple[str, list[dict]]:
    """Map raw source cue ranges into the existing whitespace-normalized text."""
    raw = "".join(text for text, _ in chunks)
    words = list(re.finditer(r"\S+", raw))
    text = " ".join(word[0] for word in words)
    if not words:
        return text, []
    starts, ends, offsets = [], [], []
    offset = 0
    for word in words:
        starts.append(word.start())
        ends.append(word.end())
        offsets.append(offset)
        offset += len(word[0]) + 1
    ranges: dict[tuple[str, str], list[list[int]]] = {}
    position = 0
    for chunk, cues in chunks:
        for cue in cues:
            previous = ranges.setdefault(cue, [])
            if previous and previous[-1][1] == position:
                previous[-1][1] += len(chunk)
            else:
                previous.append([position, position + len(chunk)])
        position += len(chunk)
    spans = []
    for (kind, origin), intervals in ranges.items():
        for start, end in intervals:
            first, last = bisect_right(ends, start), bisect_left(starts, end) - 1
            if first <= last:
                spans.append({"start": offsets[first] + max(0, start - starts[first]),
                              "end": offsets[last] + min(end, ends[last]) - starts[last],
                              "kind": kind, "origin": origin})
    return text, sorted(spans, key=lambda span: (span["start"], span["end"], span["kind"], span["origin"]))


_STYLED = {"emphasis", "strong"}
# A side is repaired only when the book glues at least this many runs to a
# neighbouring word and keeps a space at no more than 1 in 20 of them.
_GLUED_MINIMUM, _GLUED_RATIO = 20, 20


def _style_runs(chunks: list[tuple[str, frozenset]]) -> list[list]:
    """Consecutive nonempty pieces grouped by whether they are italic or bold: [styled, text, first index]."""
    runs: list[list] = []
    for index, (text, cues) in enumerate(chunks):
        if not text:
            continue
        styled = any(kind in _STYLED for kind, _ in cues)
        if runs and runs[-1][0] == styled:
            runs[-1][1] += text
        else:
            runs.append([styled, text, index])
    return runs


def _boundaries(chunks):
    """(side, kind, insert index) for each italic/bold run edge: kind glued, spaced or other."""
    runs = _style_runs(chunks)
    for left, right in zip(runs, runs[1:]):
        side = "before" if right[0] else "after"
        a, b = left[1][-1], right[1][0]
        kind = ("spaced" if a.isspace() or b.isspace() else
                "glued" if a.isalnum() and b.isalnum() else "other")
        yield side, kind, right[2]


def _restore_boundary_spaces(rows: list[dict], warn) -> None:
    """Restore the space a converter dropped at every italic/bold run edge on one side.

    Some EPUB conversions drop the space before (or after) every italic run, so
    "They <i>do</i> need" becomes "They<i>do</i> need" and the words run together.
    Mid-word emphasis is rare in real books, so a side is repaired only when the
    book as a whole glues runs to a word on that side and almost never keeps a
    space there; a book that keeps its spaces is left exactly as it is.
    """
    counts = {(side, kind): 0 for side in ("before", "after") for kind in ("glued", "spaced", "other")}
    for row in rows:
        for side, kind, _ in _boundaries(row["_chunks"]):
            counts[side, kind] += 1
    sides = {side for side in ("before", "after")
             if counts[side, "glued"] >= _GLUED_MINIMUM
             and counts[side, "spaced"] * _GLUED_RATIO <= counts[side, "glued"]}
    restored = 0
    for row in rows:
        chunks = row.pop("_chunks")
        inserts = [index for side, kind, index in _boundaries(chunks) if side in sides and kind == "glued"]
        if not inserts:
            continue
        for index in reversed(inserts):
            # The space takes the unstyled side's cues, so emphasis spans keep their words only.
            cues = chunks[index][1] if not any(kind in _STYLED for kind, _ in chunks[index][1]) else next(
                (cues for text, cues in reversed(chunks[:index]) if text), frozenset())
            chunks.insert(index, (" ", cues))
        restored += len(inserts)
        text, spans = _normalized_spans(chunks)
        row["text"] = text
        if spans:
            row["inline_spans"] = spans
        else:
            row.pop("inline_spans", None)
    if restored:
        warn(f"The EPUB leaves out the space {' and '.join(sorted(sides))} its italic or bold runs; "
             f"restored {restored} missing space(s) between words.")


def _tag(element: ET.Element) -> str:
    return element.tag.rsplit("}", 1)[-1].lower() if isinstance(element.tag, str) else ""


def _normalize(text: str) -> str:
    return " ".join(text.split())


def _member_name(name: str) -> str:
    """Validate an archive member name without decoding literal ZIP filenames."""
    parts = name.rstrip("/").split("/")
    if (not name or name.startswith("/") or "\\" in name or ":" in parts[0]
            or any(ord(char) < 32 for char in name)
            or any(part in {"", ".", ".."} for part in parts)):
        raise ValueError(f"Unsafe ZIP member path: {name!r}")
    return name


def _resolve_href(base: str, href: str, *, remote_ok: bool = False) -> str | None:
    """Resolve a resource URL relative to an archive file, without leaving ZIP."""
    if not href or any(ord(char) < 32 for char in href) or "\\" in href:
        raise ValueError(f"Unsafe or empty EPUB resource URL: {href!r}")
    try:
        parsed = urlsplit(href)
    except ValueError as exc:
        raise ValueError(f"Invalid EPUB resource URL: {href!r}") from exc
    if parsed.scheme or parsed.netloc:
        if remote_ok and parsed.scheme.lower() in {"http", "https"} and parsed.netloc:
            return None
        raise ValueError(f"External EPUB resource is not supported: {href!r}")
    if parsed.query or parsed.fragment:
        raise ValueError(f"EPUB resource URL must not contain query or fragment: {href!r}")
    if re.search(r"%(?![0-9a-fA-F]{2})", parsed.path):
        raise ValueError(f"Invalid URL escape in EPUB resource: {href!r}")
    try:
        decoded = unquote(parsed.path, encoding="utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Invalid UTF-8 URL escape in EPUB resource: {href!r}") from exc
    if not decoded or decoded.startswith("/") or "\\" in decoded or any(ord(c) < 32 for c in decoded):
        raise ValueError(f"Unsafe EPUB resource path: {href!r}")
    parts = base.split("/")[:-1] if base else []
    for part in decoded.split("/"):
        if part == "..":
            if not parts:
                raise ValueError(f"EPUB resource escapes the archive root: {href!r}")
            parts.pop()
        elif part not in {"", "."}:
            parts.append(part)
    result = "/".join(parts)
    _member_name(result)
    return result


def _parse_xml(data: bytes, name: str) -> ET.Element:
    # NUL removal also catches declarations encoded as UTF-16 or UTF-32.
    # Ordinary external XHTML DOCTYPE declarations are safe: ElementTree never
    # loads their external DTD. Internal subsets and entity declarations are not.
    probe = data.replace(b"\x00", b"")
    if re.search(br"<!ENTITY\b|<!DOCTYPE\b[^>]*\[", probe, re.IGNORECASE):
        raise ValueError(f"XML entity declarations/internal DTDs are not supported: {name}")
    try:
        root = ET.fromstring(data)
    except (ET.ParseError, LookupError, ValueError) as exc:
        raise ValueError(f"Malformed XML in {name}: {exc}") from exc
    stack = [(root, 1)]
    while stack:
        element, depth = stack.pop()
        if depth > MAX_XML_DEPTH:
            raise ValueError(f"XML nesting exceeds safety limit in {name}")
        stack.extend((child, depth + 1) for child in element)
    if any("{http://www.w3.org/XML/1998/namespace}base" in node.attrib for node in root.iter()):
        raise ValueError(f"xml:base is unsupported; resource resolution would be ambiguous: {name}")
    return root


class _Archive:
    def __init__(self, archive: zipfile.ZipFile):
        self.archive = archive
        entries = archive.infolist()
        if len(entries) > MAX_MEMBERS:
            raise ValueError("EPUB archive has too many members")
        self.entries: dict[str, zipfile.ZipInfo] = {}
        total = 0
        for info in entries:
            if info.orig_filename != info.filename:
                raise ValueError(f"Unsafe ZIP member path: {info.orig_filename!r}")
            _member_name(info.filename)
            if info.filename in self.entries:
                raise ValueError(f"Duplicate ZIP member: {info.filename}")
            if stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError(f"Symbolic link ZIP member is unsupported: {info.filename}")
            if info.file_size > MAX_MEMBER_BYTES:
                raise ValueError(f"ZIP member exceeds safety size limit: {info.filename}")
            total += info.file_size
            if total > MAX_TOTAL_BYTES:
                raise ValueError("EPUB expanded size exceeds safety limit")
            if (info.file_size > 1024 * 1024
                    and info.file_size / max(info.compress_size, 1) > MAX_COMPRESSION_RATIO):
                raise ValueError(f"Suspicious ZIP compression ratio: {info.filename}")
            self.entries[info.filename] = info

    def read(self, name: str) -> bytes:
        info = self.entries.get(name)
        if info is None or info.is_dir():
            raise ValueError(f"Missing EPUB resource: {name}")
        if info.flag_bits & 1:
            raise ValueError(f"Encrypted ZIP content is unsupported: {name}")
        try:
            with self.archive.open(info) as stream:
                result = stream.read(MAX_MEMBER_BYTES + 1)
        except (OSError, RuntimeError, NotImplementedError, zipfile.BadZipFile, zlib.error) as exc:
            raise ValueError(f"Unable to read EPUB resource {name}: {exc}") from exc
        if len(result) > MAX_MEMBER_BYTES or len(result) != info.file_size:
            raise ValueError(f"Invalid or oversized ZIP member: {name}")
        return result


# Characters a book indents a paragraph with when it separates paragraphs by
# line breaks instead of paragraph elements (NBSP, figure/en/em/ideographic space).
_INDENT_CHARACTERS = "\u00a0\u2002\u2003\u2007\u3000"
_WIDE_INDENTS = "\u2003\u3000"
# A line at least this long is prose, not a verse line.
_PROSE_LINE = 150


def _indented(text: str) -> bool:
    """True when a line opens with a typographic paragraph indent (source formatting whitespace ignored)."""
    text = text.lstrip(" \t\r\n")
    width = len(text) - len(text.lstrip(_INDENT_CHARACTERS))
    return width >= 2 or (width == 1 and text[0] in _WIDE_INDENTS)


def _line_break_paragraphs(chunks: list[tuple[str, frozenset]], breaks: list[int]) -> list[tuple[int, int]]:
    """Chunk ranges of the paragraphs in one element whose paragraphs are separated by ``<br>``.

    Some conversions put a whole chapter in one element and start each paragraph
    with a line break followed by an indent. A break followed by an indent starts
    a new paragraph when the element reads as indented prose: its first line is
    indented too, or an indented line is prose-length. Other line breaks (verse
    lines, a heading's two lines) stay inside their paragraph.
    """
    whole = [(0, len(chunks))]
    if not breaks:
        return whole
    edges, marked = [0, *breaks, len(chunks)], set(breaks)
    lines = ["".join(text for text, _ in chunks[start + (1 if start in marked else 0):end])
             for start, end in zip(edges, edges[1:])]
    starts = [index for index, line in zip(breaks, lines[1:]) if _indented(line)]
    if not starts or not (_indented(lines[0]) or any(
            _indented(line) and len(_normalize(line)) >= _PROSE_LINE for line in lines[1:])):
        return whole
    ranges, start = [], 0
    for index in starts:
        ranges.append((start, index))
        start = index + 1
    ranges.append((start, len(chunks)))
    return ranges


def _body_blocks(root: ET.Element, href: str, warn, class_styles: dict,
                 anchors: frozenset[str] = frozenset(), found: dict[str, int] | None = None,
                 report: dict | None = None) -> list[dict]:
    """Rows of one XHTML body in DOM order.

    ``found`` receives, for each element ID or ``<a name>`` in ``anchors``, the
    index of the row it starts (navigation targets inside a resource). ``report``
    gets ``line_break_paragraphs`` set when an element's ``<br>``-separated
    paragraphs became separate rows, and ``author_notes`` counts the author's
    notes (``AUTHOR_NOTE_CLASSES``) left out.
    """
    bodies = [node for node in root if _tag(node) == "body"]
    if _tag(root) != "html" or len(bodies) != 1:
        raise ValueError(f"XHTML resource must have one html/body element: {href}")
    body = bodies[0]
    rows: list[dict] = []
    chunks: list[tuple[str, frozenset]] = []
    breaks: list[int] = []
    marks: list[tuple[str, int]] = []
    pending_blank = False

    def flush(owner: ET.Element) -> None:
        ranges = _line_break_paragraphs(chunks, breaks) if _tag(owner) not in _HEADINGS else [(0, len(chunks))]
        pieces = [chunks[start:end] for start, end in ranges]
        emitted = []
        for (start, end), piece in zip(ranges, pieces):
            before = len(rows)
            emit(owner, piece)
            if len(rows) > before:
                emitted.append((end, before))
        if len(emitted) > 1 and report is not None:
            report["line_break_paragraphs"] = True
        if found is not None:
            for name, position in marks:
                found.setdefault(name, next((row for end, row in emitted if end > position), len(rows)))
        chunks.clear()
        breaks.clear()
        marks.clear()

    def emit(owner: ET.Element, piece: list[tuple[str, frozenset]]) -> None:
        nonlocal pending_blank
        text, spans = _normalized_spans(piece)
        chunks_copy = list(piece)
        if text:
            row = {"text": text, "source": {
                "href": href,
                "element_id": owner.get("id") or owner.get("{http://www.w3.org/XML/1998/namespace}id"),
                "tag": _tag(owner),
            }}
            if spans:
                row["inline_spans"] = spans
            # Raw pieces, for the book-wide boundary-space repair in extract_epub.
            row["_chunks"] = list(chunks_copy)
            if pending_blank:
                row["break_before"] = "blank_paragraph"
                pending_blank = False
            rows.append(row)

    def node_cues(node: ET.Element, inherited: frozenset) -> frozenset:
        cues = set(inherited)
        tag = _tag(node)
        if tag in {"em", "i"}:
            cues.add(("emphasis", "tag"))
        elif tag in {"strong", "b"}:
            cues.add(("strong", "tag"))
        declarations: dict[str, set[bool | None]] = {}
        for class_name in node.get("class", "").split():
            for kind, value in class_styles.get(class_name, {}).items():
                declarations.setdefault(kind, set()).add(value)
        for kind, value in _font_declarations(node.get("style", ""), lambda message: warn(f"{href}: {message}")).items():
            declarations.setdefault(kind, set()).add(value)
        for kind, values in declarations.items():
            cues.discard((kind, "style"))
            if values == {True}:
                cues.add((kind, "style"))
            elif len(values) > 1 or None in values:
                warn(f"{href}: conflicting or unsupported CSS emphasis on an element was left unresolved.")
        return frozenset(cues)

    def walk(node: ET.Element, owner: ET.Element, inherited: frozenset) -> None:
        nonlocal pending_blank
        if anchors:
            names = {node.get("id"), node.get("{http://www.w3.org/XML/1998/namespace}id"),
                     node.get("name") if _tag(node) == "a" else None}
            marks.extend((name, len(chunks)) for name in sorted(names & anchors))
        cues = node_cues(node, inherited)
        if node.get("hidden") is not None or node.get("aria-hidden") == "true":
            warn(f"{href}: hidden/aria-hidden text is retained; visibility is not rendered.")
        if node.text:
            chunks.append((node.text, cues))
        for child in node:
            tag = _tag(child)
            if AUTHOR_NOTE_CLASSES & set(child.get("class", "").split()):
                # Text before the note stays its own paragraph; an anchor inside it starts the next one.
                flush(owner)
                if anchors:
                    for inner in child.iter():
                        names = {inner.get("id"), inner.get("{http://www.w3.org/XML/1998/namespace}id"),
                                 inner.get("name") if _tag(inner) == "a" else None}
                        marks.extend((name, 0) for name in sorted(names & anchors))
                if report is not None:
                    report["author_notes"] = report.get("author_notes", 0) + 1
            elif tag in _SKIP_TAGS:
                warn(f"{href}: skipped <{tag}> content; no rendering or speech conversion was performed.")
            elif tag in _NON_TEXT_TAGS:
                warn(f"{href}: <{tag}> media and alternative text are not narrated; review the source.")
                # A media element can contain a textual HTML fallback. Retain
                # that fallback in DOM order, but do not invent image narration.
                if tag not in {"img", "image", "embed"}:
                    walk(child, owner, cues)
            elif tag == "br":
                breaks.append(len(chunks))
                chunks.append(("\n", cues))
            elif tag in _BLOCK_TAGS:
                flush(owner)
                walk(child, child, cues)
                flush(child)
            else:
                walk(child, owner, cues)
            if child.tail:
                chunks.append((child.tail, cues))
        if (_tag(node) == "p" and not _normalize("".join(node.itertext()))
                and not any(_tag(child) in _SKIP_TAGS | _NON_TEXT_TAGS for child in node.iter())):
            pending_blank = True

    walk(body, body, frozenset())
    flush(body)
    return rows


def _navigation_parts(rows: list[dict], entries: list[tuple[str | None, str]],
                      found: dict[str, int]) -> list[tuple[int, int, str | None]]:
    """(first row, end row, table-of-contents label) for each chapter of one spine resource.

    A resource whose table-of-contents entries start at two or more different
    rows (a conversion that packed several chapters into one file, linked by
    fragment anchors) becomes one chapter per entry, each named by its entry;
    rows before the first entry stay a chapter of their own. A target that is
    not in the resource is ignored, and an entry whose chapter would hold no
    rows adds none. Otherwise the resource stays one chapter.
    """
    starts: dict[int, str] = {}
    for fragment, label in entries:
        start = 0 if fragment is None else found.get(fragment)
        if start is not None and start < len(rows):
            starts.setdefault(start, label)
    if len(starts) < 2:
        return [(0, len(rows), None)]
    edges = sorted(starts)
    parts = [(0, edges[0], None)] if edges[0] else []
    parts += [(start, end, starts[start]) for start, end in zip(edges, [*edges[1:], len(rows)])]
    return parts


_NUMBER_WORDS = ("zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|"
                 "sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred")
# A paragraph that is only a chapter or part heading: "CHAPTER ONE", "Chapter 12", "PART TWO: AFTER",
# "Book III", "Prologue", "Epilogue: Home". No sentence punctuation, quotes or longer text.
_CHAPTER_HEADING = re.compile(
    r"(?:(?:chapter|part|book)\s+(?:\d{1,3}|[ivxlc]{1,8}|(?:" + _NUMBER_WORDS + r")(?:[- ](?:" + _NUMBER_WORDS
    + r"))*)|prologue|epilogue|interlude|afterword|foreword)(?:\s*[:.\u2014\u2013-]\s*[^.!?\"\u201c\u201d]{1,60})?",
    re.IGNORECASE)


_BARE_HEADING_WORD = re.compile(r"chapter|part|book", re.IGNORECASE)


def chapter_heading(text: str) -> bool:
    """True for a paragraph that is only a chapter or part heading (``_CHAPTER_HEADING``)."""
    text = _normalize(text)
    return len(text) <= 80 and _CHAPTER_HEADING.fullmatch(text) is not None


_UNITS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
          "seventeen eighteen nineteen").split()
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_ROMAN = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100}
# A numbered heading with nothing after its number: "CHAPTER THIRTEEN", "Chapter 12", "PART TWENTY-ONE".
_NUMBERED_HEADING = (r"(?P<word>chapter|part|book)\s+(?P<number>\d{1,3}|[ivxlc]{1,8}|(?:" + _NUMBER_WORDS
                     + r")(?:[- ](?:" + _NUMBER_WORDS + r"))*)")
_STANDALONE_NUMBERED = re.compile(_NUMBERED_HEADING, re.IGNORECASE)
# A heading run into the start of a paragraph ("CHAPTER THIRTEEN Milla drew her sword."), or its end
# after the last sentence, optionally after a stray page number ("…a push. 121 CHAPTER SEVENTEEN").
_RUN_IN_START = re.compile(_NUMBERED_HEADING + r" (?=\S)", re.IGNORECASE)
_RUN_IN_END = re.compile(r"(?<=[.!?\"'”’]) (?:(?P<page>\d{1,4}) )?(?P<heading>" + _NUMBERED_HEADING + r")$",
                         re.IGNORECASE)


def heading_number(text: str) -> int | None:
    """The number of a numbered heading's number part ("13", "XIII", "thirteen", "TWENTY-ONE"), or None."""
    text = text.lower()
    if text.isdigit():
        return int(text)
    if re.fullmatch(r"[ivxlc]+", text):
        values = [_ROMAN[letter] for letter in text]
        return sum(-value if index + 1 < len(values) and value < values[index + 1] else value
                   for index, value in enumerate(values))
    total, current = 0, 0
    for word in re.split(r"[- ]", text):
        if word in _UNITS:
            current += _UNITS.index(word)
        elif word in _TENS:
            current += _TENS[word]
        elif word == "hundred":
            current = max(current, 1) * 100
        else:
            return None
    return total + current


def _heading_shape(match: re.Match) -> tuple[str, int | None, tuple[bool, bool]]:
    """(heading word, number, (word all capitals, number all capitals)) of a numbered heading match."""
    word, number = match.group("word"), match.group("number")
    return word.lower(), heading_number(number), (word.isupper(), number.isupper())


def _slice_chunks(chunks: list[tuple[str, frozenset]], low: int, high: int) -> list[tuple[str, frozenset]]:
    """The raw pieces covering raw characters ``[low, high)``, each keeping its cues."""
    result, position = [], 0
    for text, cues in chunks:
        start, end = max(low, position), min(high, position + len(text))
        if start < end:
            result.append((text[start - position:end - position], cues))
        position += len(text)
    return result


def _split_row(row: dict, *pieces: tuple[int, int]) -> list[dict]:
    """``row`` divided into one row per ``(start, end)`` range of its text, each starting and ending at a word.

    Each new row is built from its own slice of the paragraph's raw pieces, so its
    inline spans and the book-wide boundary-space repair work as for any paragraph.
    Text between the ranges is left out. The first row keeps a blank-paragraph break.
    """
    chunks = row["_chunks"]
    raw_words = list(re.finditer(r"\S+", "".join(text for text, _ in chunks)))
    starts, offset = {}, 0
    for word in raw_words:
        starts[offset] = word
        offset += len(word[0]) + 1
    result = []
    for number, (start, end) in enumerate(pieces):
        first = starts[start]
        last = next(word for at, word in starts.items() if at < end <= at + len(word[0]))
        piece = _slice_chunks(chunks, first.start(), last.end())
        text, spans = _normalized_spans(piece)
        if text != row["text"][start:end]:
            raise AssertionError("a divided paragraph must keep its words")
        part = {"text": text, **{key: value for key, value in row.items()
                                 if key not in {"text", "inline_spans", "_chunks"}
                                 and (number == 0 or key != "break_before")}, "_chunks": piece}
        if spans:
            part["inline_spans"] = spans
        result.append(part)
    return result


def _split_run_in_headings(rows: list[dict]) -> tuple[list[dict], bool]:
    """``rows`` with a chapter heading run into a paragraph made a paragraph of its own.

    Some conversions lose the paragraph break around a heading, so "CHAPTER THIRTEEN"
    starts the chapter's first paragraph or ends the last paragraph of the chapter
    before, sometimes after a stray printed page number, which is dropped. Only in a
    file whose chapters are already marked by two or more heading paragraphs, and
    only for a heading written like the heading paragraphs around it whose number
    is missing from them and falls between the numbers before and after it, so a
    sentence that happens to start "Chapter one of the manual…" is left alone.
    Returns the rows and whether any changed.
    """
    standalone = []
    for index, row in enumerate(rows):
        match = _STANDALONE_NUMBERED.fullmatch(_normalize(row["text"]))
        if match:
            standalone.append((index, *_heading_shape(match)))
    if len(standalone) < 2:
        return rows, False
    numbers = {(word, number) for _, word, number, _ in standalone}

    def fills_gap(index, match):
        word, number, shape = _heading_shape(match)
        if number is None or (word, number) in numbers:
            return False
        before = [item for item in standalone if item[0] < index and item[1] == word]
        after = [item for item in standalone if item[0] > index and item[1] == word]
        return bool(before and after and before[-1][3] == shape == after[0][3]
                    and before[-1][2] is not None and after[0][2] is not None
                    and before[-1][2] < number < after[0][2])

    result, changed = [], False
    for index, row in enumerate(rows):
        text = row["text"]
        start = _RUN_IN_START.match(text)
        if start and not _STANDALONE_NUMBERED.fullmatch(text) and fills_gap(index, start):
            result += _split_row(row, (0, start.end() - 1), (start.end(), len(text)))
            changed = True
            continue
        end = _RUN_IN_END.search(text)
        if end and fills_gap(index, end):
            result += _split_row(row, (0, end.start()), (end.start("heading"), len(text)))
            changed = True
            continue
        result.append(row)
    return result, changed


def piece_offsets(text: str, pieces: list[str], *, whole: bool = True) -> list[int] | None:
    """Where each of ``pieces`` starts in ``text`` when they are ``text`` divided into paragraphs, else None.

    The pieces are ``text`` in order, separated by single spaces (how a line break
    joins), except that a bare page number before a piece that is a chapter
    heading may be left out between them (``_split_run_in_headings``). With
    ``whole`` false the pieces need only be how ``text`` begins, up to a space.
    """
    offsets, position = [], 0
    for number, piece in enumerate(pieces):
        if number:
            gap = re.match(r" (?:\d{1,4} )?", text[position:])
            if gap is None:
                return None
            if gap.end() > 1 and not (text.startswith(piece, position + gap.end()) and chapter_heading(piece)):
                gap = re.match(" ", text[position:])
            position += gap.end()
        if not text.startswith(piece, position):
            return None
        offsets.append(position)
        position += len(piece)
    return offsets if position == len(text) or (not whole and text[position] == " ") else None


def _heading_parts(rows: list[dict]) -> list[tuple[int, int, str | None]] | None:
    """(first row, end row, title) per chapter of a resource whose chapters are marked only by heading paragraphs.

    Some conversions put a whole book in one file with no table of contents for its chapters and
    write each heading as an ordinary paragraph ("CHAPTER ONE"). With two or more such headings,
    each starts a chapter titled by it; headings with no text between them ("PART ONE: BEFORE",
    "CHAPTER ONE") start one chapter, titled by both; rows before the first stay a chapter of their
    own. Otherwise None: the resource stays one chapter.
    """
    starts: list[list] = []  # [first row, row after the heading, [titles]]
    index = 0
    while index < len(rows):
        text, size = _normalize(rows[index]["text"]), 1
        # "CHAPTER" and "TWO" as two paragraphs are one heading.
        if (_BARE_HEADING_WORD.fullmatch(text) and index + 1 < len(rows)
                and chapter_heading(f"{text} {_normalize(rows[index + 1]['text'])}")):
            text, size = f"{text} {_normalize(rows[index + 1]['text'])}", 2
        if chapter_heading(text):
            if starts and starts[-1][1] == index:
                starts[-1][1] += size
                starts[-1][2].append(text)
            else:
                starts.append([index, index + size, [text]])
        index += size
    if len(starts) < 2:
        return None
    parts = [(0, starts[0][0], None)] if starts[0][0] else []
    ends = [start for start, _, _ in starts[1:]] + [len(rows)]
    parts += [(start, end, " \u2014 ".join(titles)) for (start, _, titles), end in zip(starts, ends)]
    return parts


def extract_epub(path: str | Path, *, include_auxiliary: bool = False) -> dict:
    """Extract XHTML text in spine order, raising ValueError for unsafe/lost input.

    By default navigation documents and spine entries marked ``linear="no"``
    are excluded and recorded. ``include_auxiliary`` includes those *in the
    spine*. Non-spine documents are always excluded. Repeated spine resources
    remain repeated, with distinct chapter/block IDs and a warning.
    """
    path = Path(path)
    try:
        if path.stat().st_size > MAX_ARCHIVE_BYTES:
            raise ValueError("EPUB archive exceeds safety size limit")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        archive = zipfile.ZipFile(path)
    except (OSError, zipfile.BadZipFile) as exc:
        raise ValueError(f"Unable to open EPUB: {exc}") from exc

    warnings: list[str] = []
    exclusions: list[dict] = []

    def warn(message: str) -> None:
        if message not in warnings:
            warnings.append(message)

    def exclude(href: str, reason: str) -> None:
        entry = {"href": href, "reason": reason}
        if entry not in exclusions:
            exclusions.append(entry)

    with archive:
        resources = _Archive(archive)
        if "mimetype" in resources.entries:
            if resources.read("mimetype").strip() != b"application/epub+zip":
                raise ValueError("Archive mimetype is not application/epub+zip")
        else:
            warn("EPUB has no mimetype member; continuing with its container/package documents.")
        encrypted: set[str] = set()
        if "META-INF/encryption.xml" in resources.entries:
            encryption = _parse_xml(resources.read("META-INF/encryption.xml"), "META-INF/encryption.xml")
            for node in encryption.iter():
                if _tag(node) == "cipherreference":
                    encrypted.add(_resolve_href("", node.get("URI", "")))

        def xml(name: str) -> ET.Element:
            if name in encrypted:
                raise ValueError(f"Encrypted EPUB content is unsupported: {name}")
            return _parse_xml(resources.read(name), name)

        container = xml("META-INF/container.xml")
        rootfiles = [node for node in container.iter() if _tag(node) == "rootfile"
                     and node.get("media-type") == "application/oebps-package+xml"]
        if not rootfiles:
            raise ValueError("EPUB container has no OPF package rootfile")
        if len(rootfiles) > 1:
            warn("EPUB has multiple package renditions; only the first OPF rootfile is processed.")
        package_path = _resolve_href("", rootfiles[0].get("full-path", ""))
        package = xml(package_path)
        if _tag(package) != "package":
            raise ValueError("EPUB rootfile is not an OPF package")

        def section(tag: str) -> ET.Element:
            found = [node for node in package if _tag(node) == tag]
            if len(found) != 1:
                raise ValueError(f"OPF package must contain exactly one {tag} section")
            return found[0]

        metadata, manifest, spine = section("metadata"), section("manifest"), section("spine")

        def values(tag: str) -> list[str]:
            return [text for node in metadata if node.tag == f"{{{_DC}}}{tag}"
                    if (text := _normalize("".join(node.itertext())))]

        titles, languages = values("title"), values("language")
        # A conversion tool's stand-in for a missing author ("Unknown") is no author:
        # ``analyze`` then works it out from the book's front matter (``author_review``).
        from .book_details import real_authors
        authors = real_authors(values("creator"))
        if not titles:
            warn("OPF title is missing; using the EPUB filename.")
        if not languages:
            warn("OPF language is missing; recorded as 'und'.")
        book = {"id": digest, "title": titles[0] if titles else path.stem,
                "authors": authors, "language": languages[0] if languages else "und"}
        items: dict[str, dict] = {}
        for node in manifest:
            if _tag(node) != "item":
                continue
            item_id = node.get("id")
            if not item_id or item_id in items:
                raise ValueError("OPF manifest contains a missing or duplicate item id")
            href = node.get("href", "")
            items[item_id] = {
                "href": href, "path": _resolve_href(package_path, href, remote_ok=True),
                "type": node.get("media-type", ""), "properties": node.get("properties", "").split(),
                "fallback": node.get("fallback"),
            }

        def supported(item_id: str) -> dict:
            visited: set[str] = set()
            while True:
                if item_id in visited:
                    raise ValueError("OPF manifest fallback chain contains a cycle")
                visited.add(item_id)
                if item_id not in items:
                    raise ValueError(f"OPF references an unknown manifest item: {item_id}")
                item = items[item_id]
                if item["type"] == _XHTML and item["path"] is not None:
                    return item
                if not item["fallback"]:
                    raise ValueError(f"Unsupported spine resource without a local XHTML fallback: {item['href']} ({item['type']})")
                warn(f"Using XHTML fallback for unsupported spine resource: {item['href']}")
                item_id = item["fallback"]

        # Lazy import avoids a module cycle: the helper shares the safe primitives above.
        from .epub_navigation import navigation_entries, navigation_titles
        navigation_titles_by_path = navigation_titles(items, spine, xml)
        navigation_entries_by_path = navigation_entries(items, spine, xml)
        layout: dict = {}

        chapters: list[dict] = []
        blocks: list[dict] = []
        heading_ids: dict[str, str] = {}
        heading_chapters: set[str] = set()  # chapters a heading paragraph starts (_heading_parts)
        used_paths: set[str] = set()
        referenced_ids: set[str] = set()
        spine_entries = [node for node in spine if _tag(node) == "itemref"]
        if not spine_entries:
            raise ValueError("EPUB package has an empty spine")
        for entry in spine_entries:
            item_id = entry.get("idref", "")
            if item_id not in items:
                raise ValueError(f"Spine references an unknown manifest item: {item_id}")
            referenced_ids.add(item_id)
            original = items[item_id]
            href = original["path"] or original["href"]
            if entry.get("linear", "yes") not in {"yes", "no"}:
                raise ValueError(f"Invalid spine linear value for {href}")
            if not include_auxiliary:
                if "nav" in original["properties"]:
                    exclude(href, "navigation document")
                    continue
                if entry.get("linear") == "no":
                    exclude(href, "auxiliary spine entry (linear=no)")
                    continue
            item = supported(item_id)
            href = item["path"]
            if not include_auxiliary and "nav" in item["properties"]:
                exclude(href, "navigation document used as fallback")
                continue
            if href in used_paths:
                warn(f"Repeated spine resource is preserved as another chapter: {href}")
            used_paths.add(href)
            root = xml(href)
            def read_stylesheet(name: str) -> bytes:
                if name in encrypted:
                    raise ValueError(f"Encrypted EPUB stylesheet is unsupported: {name}")
                return resources.read(name)

            class_styles = _class_emphasis(root, href, read_stylesheet, warn)
            entries = navigation_entries_by_path.get(href, [])
            found: dict[str, int] = {}
            notes_before = layout.get("author_notes", 0)
            rows = _body_blocks(root, href, warn, class_styles,
                                frozenset(fragment for fragment, _ in entries if fragment), found, layout)
            if layout.get("author_notes", 0) > notes_before:
                exclude(href, AUTHOR_NOTE_REASON)
            document_title = next((_normalize("".join(node.itertext())) for node in root.iter()
                                   if _tag(node) == "title"), "")
            parts = _navigation_parts(rows, entries, found)
            if len(parts) == 1:
                rows, run_in = _split_run_in_headings(rows)
                if run_in:
                    layout["run_in_headings"] = True
            headed = _heading_parts(rows) if len(parts) == 1 else None
            if headed:
                # No table of contents divides this file, but its paragraphs name its chapters.
                parts = headed
                layout["heading_chapters"] = True
            for start, end, label in parts:
                part = rows[start:end]
                if headed and label is None and chapters and chapters[-1]["id"] in heading_chapters:
                    # A conversion split the file mid-chapter: its first rows end the chapter before.
                    for row in part:
                        block_id = f"b{len(blocks) + 1:06d}"
                        blocks.append({"id": block_id, "chapter_id": chapters[-1]["id"], **row})
                        chapters[-1]["block_ids"].append(block_id)
                    continue
                chapter_id = f"ch{len(chapters) + 1:04d}"
                heading_row = next((row for row in part if row["source"]["tag"] in _HEADINGS), None)
                heading = heading_row["text"] if heading_row else None
                titled = label if start or end < len(rows) else navigation_titles_by_path.get(href)
                chapter = {"id": chapter_id, "title": titled or heading or document_title or PurePosixPath(href).stem,
                           "source_href": href, "block_ids": []}
                for row in part:
                    block_id = f"b{len(blocks) + 1:06d}"
                    blocks.append({"id": block_id, "chapter_id": chapter_id, **row})
                    chapter["block_ids"].append(block_id)
                    if row is heading_row and not titled:
                        heading_ids[chapter_id] = block_id
                chapters.append(chapter)
                if headed and label is not None:
                    heading_chapters.add(chapter_id)
                if (end < len(rows) or start) and not layout.get("heading_chapters"):
                    layout["navigation_chapters"] = True
            if not rows:
                warn(f"{href}: spine document contains no extractable body text.")

        for item_id, item in items.items():
            if item_id not in referenced_ids and item["path"] not in used_paths and item["type"] == _XHTML:
                exclude(item["path"] or item["href"], "navigation document outside spine" if "nav" in item["properties"] else "document outside reading-order spine")
        _restore_boundary_spaces(blocks, warn)
        by_id = {block["id"]: block for block in blocks}
        for chapter in chapters:
            if chapter["id"] in heading_ids:
                chapter["title"] = by_id[heading_ids[chapter["id"]]]["text"]
        if not blocks:
            raise ValueError("EPUB has no extractable text in the selected spine documents")
        warn("Text follows XHTML DOM order with normalized whitespace; CSS, scripts, and visual layout are not rendered.")
        return {"book": book, "chapters": chapters, "blocks": blocks,
                "exclusions": exclusions, "warnings": warnings,
                "extraction_policy": "spine-xhtml-dom-v1; whitespace=collapse; footnotes=retain; "
                + ("auxiliary-spine=include" if include_auxiliary else "auxiliary-spine=exclude")
                + "; inline-cues=source-v1; blank-paragraphs=mark"
                # Named only when they changed this book, so books they leave alone keep their saved policy.
                + ("; toc-anchor-chapters=split" if layout.get("navigation_chapters") else "")
                + ("; line-break-paragraphs=indent" if layout.get("line_break_paragraphs") else "")
                + ("; heading-paragraph-chapters=split" if layout.get("heading_chapters") else "")
                + ("; run-in-heading-paragraphs=split" if layout.get("run_in_headings") else "")
                + ("; author-notes=omit" if layout.get("author_notes") else "")}
