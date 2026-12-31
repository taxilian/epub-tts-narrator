"""Turn one parsed HamBook section into the passages a reader says, in order.

The input is the token tree ``md-to-speech/md-to-json/parser`` makes from a section's Markdown. Each
passage is ``{"class", "text"}``: what it is (a paragraph, a table row, a question) and the words said
for it. A class decides who reads a passage (``hambook.JOBS``); this module only decides the words, and
follows hambook-print's own narration (``json2speech.js`` and ``blocks2speech.js``) in how it does.
"""

from __future__ import annotations

import re

from .spoken_units import UNITS
from .technical_speech import keep_said, speak_text
from .tex_speech import speak as speak_tex

# What the page has for its own readers and a listener has no use for.
DROPPED = frozenset({"link", "web-only", "print-only", "audiobook-never", "questionList", "get-app"})
# Text for listeners, or for every edition but the web page.
KEPT = frozenset({"qid", "audiobook-only", "web-skip", "captioned"})
SHORT, LIMIT = 90, 260   # characters: short list items and table rows are read together up to LIMIT
_MATH = re.compile(r"(?<!\\)\$\$(?P<block>.+?)(?<!\\)\$\$|(?<![\\$])\$(?=\S)(?P<inline>[^$]*?[^\s\\$]|[^\s$])\$(?!\d)", re.S)
_UNIT_NAMES = frozenset(many for _, many in UNITS.values())
_ALL_UNITS = "|".join(sorted(map(re.escape, _UNIT_NAMES), key=len, reverse=True))
_STATED_UNIT = re.compile(rf"\bin ({_ALL_UNITS})\b")
_BARE = r"\d[\d,]*(?:\.\d+)?"
_BARE_NUMBERS = re.compile(rf"{_BARE}(?: to {_BARE})?(?:\s*;\s*{_BARE}(?: to {_BARE})?)*")
_MARKUP = r"(?:[*_`~\[]|\]\([^)\s]*\)|\])*"


class Section:
    def __init__(self, markdown, parse, *, title="", wording=None):
        self.wording = wording or (lambda text: text)   # hambook-print's special cases (``hambook.Wording``)
        self.markdown = markdown
        self.parse = parse
        self.title = title
        self.passages, self.warnings = [], []
        self.dropped = {}
        self.pause = False

    # Passages -----------------------------------------------------------------------------------

    def add(self, kind, text, *, tag=None):
        text = finish(text)
        if not re.search(r"\w", text):
            return
        passage = {"class": kind, "text": text}
        if tag:
            passage["tag"] = tag
        if self.passages and (self.pause or kind == "heading"):
            passage["pause"] = True
        elif (self.passages and self.passages[-1]["class"] == kind and self.passages[-1]["text"].endswith(":")
              and len(self.passages[-1]["text"]) <= 40):
            # "Key Information:" belongs with what it announces.
            self.passages[-1]["text"] += " " + text
            return
        self.pause = False
        self.passages.append(passage)

    def add_grouped(self, kind, texts):
        """Short items share a passage: a take of two words is hard to say well and to check."""
        held = ""
        for text in map(finish, texts):
            if not re.search(r"\w", text):
                continue
            if held and (len(text) > SHORT or len(held) + len(text) > LIMIT):
                self.add(kind, held)
                held = ""
            held = f"{held} {text}" if held else text
            if len(text) > SHORT:
                self.add(kind, held)
                held = ""
        if held:
            self.add(kind, held)

    # Inline text --------------------------------------------------------------------------------

    def leaves(self, node, pictures):
        """The pieces of plain text under ``node``, in order; pictures are collected apart."""
        kind = node["type"]
        if kind == "*ast.Text":
            yield node.get("content", "")
        elif kind == "*ast.CodeSpan":
            yield node.get("content") or "".join(child.get("content", "") for child in node.get("children") or [])
        elif kind == "*ast.Image":
            if pictures is None:
                attributes = node.get("attributes") or {}
                if attributes.get("alt") and "hide-audio" not in (attributes.get("class") or "").split():
                    yield " Image: " + attributes["alt"] + " "
            else:
                pictures.append(node)
        elif kind in {"*ast.RawHTML", "*ast.HTMLBlock"}:
            yield " "
        elif kind == "hugo.Shortcode":
            name = (node.get("attributes") or {}).get("name")
            if self.keeps(name):
                raw = "".join(child.get("content", "") for child in node.get("children") or [])
                yield " " + re.sub(r"\*\*|__|(?<!\w)[*_](?=\w)|(?<=\w)[*_](?!\w)", "", raw) + " "
        elif kind == "*ast.AutoLink":
            yield node.get("content") or (node.get("attributes") or {}).get("destination", "")
        else:
            for child in node.get("children") or []:
                yield from self.leaves(child, pictures)

    def keeps(self, name):
        if name in KEPT:
            return True
        self.dropped[name] = self.dropped.get(name, 0) + 1
        if name not in DROPPED:
            self.warnings.append(f"The shortcode {name!r} is not one this import knows; what it holds is left out")
        return False

    def raw(self, node, pictures=None):
        """The text under ``node`` with the spaces of its line breaks put back.

        The parser drops the break between two lines and also splits a word at a character that could
        have been markup ("R_" + "1"); the section's own Markdown tells the two apart.
        """
        result = ""
        for piece in self.leaves(node, pictures):
            if result and piece and not result[-1].isspace() and not piece[0].isspace():
                left, right = result.split("\n")[-1].split()[-1][-16:], piece.split()[0][:16]
                if not re.search(re.escape(left) + _MARKUP + re.escape(right), self.markdown):
                    result += " "
            result += piece
        return result

    def say(self, raw):
        """Words for a line of text that may hold formulas between dollar signs."""
        kept = []

        def formula(match):
            tex = match["block"] or match["inline"]
            spoken, unknown = speak_tex(tex)
            if unknown:
                self.warnings.append(f"The formula {' '.join(tex.split())!r} uses "
                                     f"{', '.join(sorted(set(unknown)))}, which this import cannot say; "
                                     "that part is left out")
            before = match.string[:match.start()].rstrip()
            # A formula set apart from the sentence before it starts after a pause.
            lead = " " if not match["block"] or not before or before[-1] in ".:;,!?" else ", "
            closing = "." if match["block"] and re.match(r"\s*[A-Z]", match.string[match.end():]) else ""
            glue = "" if re.match(r"[\w(]", match.string[match.end():]) is None else " "
            return lead + keep_said(spoken, kept) + closing + glue

        text, at = "", 0
        for match in _MATH.finditer(raw):
            text += self.wording(raw[at:match.start()]) + formula(match)
            at = match.end()
        text += self.wording(raw[at:])
        return speak_text(text.replace("\\$", "$"), said=kept)

    def inline(self, node, pictures=None):
        return self.say(self.raw(node, pictures))

    # Blocks -------------------------------------------------------------------------------------

    def read(self, nodes, within=None):
        """``within``: the class everything here belongs to (a key information box keeps its reader)."""
        for node in nodes:
            kind = node["type"]
            if kind in {"*ast.Heading"}:
                level = min(6, max(1, node.get("level") or 1))
                self.add(within or "heading", self.inline(node), tag=f"h{level}")
            elif kind in {"*ast.Paragraph", "*ast.TextBlock"}:
                self.paragraph(node, within)
            elif kind == "*ast.List":
                self.list(node, within)
            elif kind == "*ast.Blockquote":
                self.quotation(node, within)
            elif kind == "*ast.Table":
                self.table(node, within)
            elif kind == "*ast.Image":
                self.picture(node, within)
            elif kind == "*ast.ThematicBreak":
                self.pause = True
            elif kind in {"*ast.HTMLBlock", "*ast.RawHTML"}:
                continue
            elif kind in {"*ast.FencedCodeBlock", "*ast.CodeBlock"}:
                self.add(within or "text", self.inline(node))
            elif kind == "hugo.Shortcode":
                self.shortcode(node, within)
            elif node.get("children"):
                self.read(node["children"], within)
            elif node.get("content"):
                self.add(within or "text", self.say(node["content"]))

    def shortcode(self, node, within):
        attributes = node.get("attributes") or {}
        name = attributes.get("name")
        if not self.keeps(name):
            return
        if name == "captioned" and attributes.get("param.caption"):
            self.add(within or "caption", self.say(attributes["param.caption"]))
        children = node.get("children") or []
        if children and all(child["type"] == "*ast.Text" for child in children):
            # The parser leaves what such a shortcode holds as written: it is Markdown of its own.
            source = "\n".join(child.get("content", "") for child in children)
            inner = Section(source, self.parse, title=self.title, wording=self.wording)
            inner.passages, inner.warnings, inner.dropped, inner.pause = (
                self.passages, self.warnings, self.dropped, self.pause)
            inner.read(self.parse(source), within)
            self.pause = inner.pause
        else:
            self.read(children, within)

    def paragraph(self, node, within):
        pictures = []
        raw = self.raw(node, pictures)
        alone = re.fullmatch(r"\s*\$\$.+\$\$\s*[.,;:]?\s*", raw, re.S)
        self.add(within or ("equation" if alone else "text"), self.say(raw), tag="p")
        for picture in pictures:
            self.picture(picture, within)

    def describe(self, node):
        """What to say for a picture, or ``""`` for one that is only decoration."""
        attributes = node.get("attributes") or {}
        if "hide-audio" in (attributes.get("class") or "").split():
            return ""
        alt = " ".join((attributes.get("alt") or "").split())
        if not alt:
            self.warnings.append("A picture has no description, so nothing is said for it: "
                                 + (attributes.get("destination") or "unknown file").rsplit("/", 1)[-1])
            return ""
        return "Image: " + self.say(alt)

    def picture(self, node, within):
        if spoken := self.describe(node):
            self.add("image", spoken, tag="figure")

    def quotation(self, node, within):
        opening = self.raw(node).lstrip("*_ ")
        key = re.match(r"\W*key information\b", opening, re.I)
        self.read(node.get("children") or [], within or ("key_information" if key else "note"))

    def list(self, node, within):
        items, pictures, attributes = [], [], node.get("attributes") or {}
        kind = within or "list"
        ordered = str(attributes.get("ordered", attributes.get("isOrdered", ""))).lower() == "true"
        number = int(attributes.get("start") or 1)
        held = []

        def flush():
            series = _series([spoken for spoken, _, _ in held]) if flat and not ordered else None
            self.add_grouped(kind, [series] if series else [
                (("And " if last else "") + f"{index}: " if ordered else "And " if last else "") + spoken
                for spoken, index, last in held])
            held.clear()

        children = [child for child in node.get("children") or [] if child["type"] == "*ast.ListItem" and self.speaks(child)]
        flat = all(len(item.get("children") or []) == 1 for item in children)
        for item in children:
            texts, rest = [], []
            for child in item.get("children") or []:
                if child["type"] in {"*ast.TextBlock", "*ast.Paragraph"} and not rest:
                    texts.append(child)
                elif self.speaks(child):
                    rest.append(child)
            pictures.clear()
            spoken = " ".join(filter(None, (finish(self.inline(child, pictures)) if len(texts) > 1
                                            else self.inline(child, pictures) for child in texts)))
            if spoken:
                held.append((spoken, number, item is children[-1] and len(children) > 1))
            number += 1
            if pictures or rest:
                flush()
                for picture in pictures:
                    self.picture(picture, within)
                self.read(rest, within)
        flush()

    def speaks(self, node):
        """Whether anything under ``node`` is said (a list item only the web page shows is not counted)."""
        trial = Section(self.markdown, self.parse, wording=self.wording)
        trial.read([node])
        if not trial.passages:
            self.warnings += trial.warnings
            for name, count in trial.dropped.items():
                self.dropped[name] = self.dropped.get(name, 0) + count
        return bool(trial.passages)

    def table(self, node, within):
        rows = [self.cells(row) for row in node.get("children") or []]
        header, body = (rows[0] if rows else []), [row for row in rows[1:] if any(row)]
        width = max((len(row) for row in rows), default=0)
        header += [""] * (width - len(header))
        body = [row + [""] * (width - len(row)) for row in body]
        # "Letter | Phonetic | Letter | Phonetic" is one list set in two columns to save paper: read it down, not across.
        for part in range(2, width // 2 + 1):
            if len(body) > 1 and width % part == 0 and header[:part] * (width // part) == header and all(header):
                body = [row[at:at + part] for at in range(0, width, part) for row in body if any(row[at:at + part])]
                header, width = header[:part], part
                break
        shown = [column for column in range(width) if any(row[column] for row in body) or not body and header[column]]
        header, body = [header[column] for column in shown], [[row[column] for column in shown] for row in body]
        kind = within or "table"
        if not body or not shown:
            self.add_grouped(kind, [", ".join(filter(None, header))])
            return
        named = [name for name in header if name]
        if len(body) == 1 and named and all(self.pictured(node, shown)):
            kind = "image"
        for column in range(len(shown)):
            # A column of codes in ones and zeros: "0 1 1" and, like it, "1 0 0".
            if any(re.fullmatch(r"0(?: [01])+", row[column]) for row in body):
                for row in body:
                    if re.fullmatch(r"[01]{2,}", row[column]):
                        row[column] = " ".join(row[column])
            self.capitals(body, column)
            self.give_units(header[column], body, column)
        # Every value after its column's name, so a row is understood by itself.
        self.add_grouped(kind, [", ".join(f"{_plain(name)}: {_open(value)}" if name else _open(value)
                                          for name, value in zip(header, row) if value) for row in body])

    @staticmethod
    def capitals(body, column):
        """"m" is milli and "M" is mega: where a column has a letter both ways, the capital is said."""
        letters = {row[column] for row in body if re.fullmatch(r"[A-Za-z]", row[column])}
        for row in body:
            if row[column] in letters and row[column].isupper() and row[column].lower() in letters:
                row[column] = "capital " + row[column]

    def give_units(self, name, body, column):
        """Bare numbers take the unit the paragraph before the table gives them ("privileges ..., in MHz")."""
        before = self.passages[-1] if self.passages else {}
        units = set(_STATED_UNIT.findall(before.get("text", ""))) if before.get("class") == "text" else set()
        if (len(units) != 1 or _STATED_UNIT.search(_plain(name))
                or any(re.search(rf"\d (?:{_ALL_UNITS})\b", row[column]) for row in body)):
            return
        for row in body:
            if _BARE_NUMBERS.fullmatch(row[column]):
                row[column] = re.sub(r"\s*;\s*", ", and ", row[column]) + " " + next(iter(units))

    def cells(self, row):
        result = []
        for cell in row.get("children") or []:
            text = re.sub(r"^\(([^()]*)\)$", r"\1", self.inline(cell))
            result.append("" if re.fullmatch(r"[\s–—-]*", text) else text)
        return result

    @staticmethod
    def pictured(node, shown):
        row = (node.get("children") or [None, {}])[1]
        cells = row.get("children") or []
        return [column < len(cells) and any(child["type"] == "*ast.Image" for child in cells[column].get("children") or [])
                for column in shown]


def _open(text):
    return re.sub(r"[.;:,\s]+$", "", text)


def _plain(name):
    """A column's name before its value: "Frequency (kHz)" is "Frequency in kilohertz"."""
    name = re.sub(r"\s*\((?:in )?([^)]*)\)", lambda match: " in " + match[1] if match[1] in _UNIT_NAMES else match[0], _open(name))
    return name


def _and(items):
    if len(items) < 3:
        return " and ".join(items)
    return ", ".join(items[:-1]) + ", and " + items[-1]


def _series(items):
    """Bare fragments ("Resistors", "Capacitors") as one sentence, or ``None``: anything longer keeps its own."""
    if (not 2 <= len(items) <= 8 or any(len(item.split()) > 6 or re.search(r"[.!?:;,]", item) for item in items)):
        return None
    return _and(items)


def finish(text):
    """``text`` ending the way a sentence does, so the reader's voice falls and stops."""
    text = " ".join(text.split())
    if text and not re.search(r"[.!?…:;][\"”’')\]]*$", text):
        text = re.sub(r"[,—–-]+$", "", text).rstrip() + "."
    return re.sub(r"[;]$", ".", text)


def read_section(tokens, markdown, parse, *, title="", wording=None):
    section = Section(markdown, parse, title=title, wording=wording)
    section.read(tokens)
    return section


def read_questions(section, ids, questions):
    """The exam questions a section covers, each with its right answer."""
    found = [(identifier, questions[identifier]) for identifier in ids if identifier in questions]
    for identifier in ids:
        if identifier not in questions:
            section.warnings.append(f"Question {identifier} is not in questions.json, so it is not read")
    if not found:
        return
    section.pause = True
    section.add("question_intro", "Here are the related exam questions with their correct answers:")
    for identifier, question in found:
        read_as = question.get("answerReadAs") or {}
        answers = [(answer, section.say(read_as.get(answer.get("letter")) or answer["text"]))
                   for answer in question["answers"]]
        section.add("question", f"Question {speak_text(identifier)}: "
                                + section.say(question.get("questionReadAs") or question["text"]))
        right = [spoken for answer, spoken in answers if answer.get("correct")]
        if right and (question.get("allCorrect") or re.search(r"(?i)all of these|all these choices", right[0])):
            section.add("answer", " ".join(finish(spoken) for spoken in (
                "Answer: " + right[0], *(spoken for answer, spoken in answers if not answer.get("correct")),
                "So on the exam you will choose " + right[0])))
        elif right:
            section.add("answer", "Answer: " + "; or ".join(right))
        else:
            section.warnings.append(f"Question {identifier} has no answer marked correct")
