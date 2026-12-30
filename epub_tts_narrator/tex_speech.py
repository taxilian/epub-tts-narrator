"""Say a TeX formula the way a teacher reading it aloud would.

``speak(tex)`` returns ``(words, unknown)``: the spoken form and every command this module has no
words for. An unknown command is never guessed at or silently dropped; the caller reports it.

The reading follows a few general conventions rather than a table of formulas: a unit after a
number is said in full ("80 ohms"), a sum inside a fraction, a power or a product is "the quantity
...", a second equals sign in one line is "which equals", and each line of an aligned derivation is
its own sentence.
"""

from __future__ import annotations

import re

from .spoken_units import UNITS, ordinal_fraction, unit_words

GREEK = {name: name for name in (
    "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi pi rho sigma tau upsilon "
    "phi chi psi omega").split()}
GREEK.update({name.capitalize(): "capital " + name for name in ("gamma", "theta", "lambda", "xi", "pi",
                                                               "sigma", "upsilon", "phi", "psi")})
GREEK.update({"Delta": "delta", "Omega": "omega", "varepsilon": "epsilon", "varphi": "phi", "vartheta": "theta",
              "ell": "ell", "infty": "infinity", "Gamma": "gamma"})
_BINARY = {"+": "plus", "-": "minus", "−": "minus", "\\times": "times", "\\cdot": "times", "×": "times", "*": "times",
           "\\div": "divided by", "÷": "divided by", "\\pm": "plus or minus", "±": "plus or minus",
           "\\mp": "minus or plus"}
_RELATIONS = {"=": ("equals", "which equals"), "\\approx": ("is about", "which is about"),
              "≈": ("is about", "which is about"), "\\neq": ("is not equal to",) * 2, "\\ne": ("is not equal to",) * 2,
              "<": ("is less than",) * 2, ">": ("is greater than",) * 2, "\\lt": ("is less than",) * 2,
              "\\gt": ("is greater than",) * 2, "\\le": ("is at most",) * 2, "\\leq": ("is at most",) * 2,
              "≤": ("is at most",) * 2, "\\ge": ("is at least",) * 2, "\\geq": ("is at least",) * 2,
              "≥": ("is at least",) * 2, "\\propto": ("is proportional to",) * 2, "\\to": ("goes to",) * 2,
              "\\rightarrow": ("goes to",) * 2, "\\equiv": ("is equivalent to",) * 2, "\\sim": ("is about",) * 2}
_FUNCTIONS = {"\\log": "log", "\\ln": "natural log", "\\sin": "sine", "\\cos": "cosine", "\\tan": "tangent",
              "\\arctan": "inverse tangent", "\\arcsin": "inverse sine", "\\arccos": "inverse cosine",
              "\\exp": "exponential"}
_TEXT = {"\\text", "\\mathrm", "\\textrm", "\\mathbf", "\\textbf", "\\mathit", "\\textit", "\\operatorname",
         "\\mathsf", "\\mbox"}
_SPACES = {"\\,", "\\;", "\\:", "\\!", "\\ ", "~", "\\quad", "\\qquad", "\\left", "\\right", "\\displaystyle",
           "\\big", "\\Big", "\\bigl", "\\bigr", "\\Bigl", "\\Bigr", "\\limits", "\\nonumber"}
_SUBSCRIPTS = {"p-p": "peak to peak", "pp": "peak to peak", "avg": "average", "max": "maximum", "min": "minimum",
               "RMS": "R M S", "rms": "R M S", "0": "zero"}
_POWERS = {"2": "squared", "3": "cubed"}
_TOKEN = re.compile(r"\\[A-Za-z]+\*?|\\.|\d(?:[\d,]|\{,\})*(?:\.\d+)?|\.\d+|\s+|.", re.S)
_PAUSE = re.compile(r",(?!\d{3})")
_ORDINALS = ("zero first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth "
             "fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth").split()


class _Item:
    """One spoken piece. ``kind``: value, op, rel, sep; ``sum``: holds an addition said without brackets."""

    def __init__(self, kind, words, **facts):
        self.kind, self.words = kind, words
        self.number = facts.get("number", False)      # a plain number, which a unit may follow
        self.measured = facts.get("measured", False)  # a number, with or without its unit
        self.sum = facts.get("sum", False)
        self.product = facts.get("product", False)
        self.word = facts.get("word", False)          # ordinary words, not a symbol
        self.group = facts.get("group", False)        # stood in brackets
        self.function = facts.get("function", False)
        self.fraction = facts.get("fraction", False)
        self.slash = facts.get("slash", False)
        self.greek = facts.get("greek", False)
        self.value = facts.get("value")


def _letters(run):
    """A run of plain letters: a word is a word, anything else is said letter by letter."""
    if len(run) > 3 and run.islower():
        return run
    return " ".join(run)


def _join(words):
    text = " ".join(word for word in words if word)
    text = re.sub(r"\s+([,.])", r"\1", text)
    text = re.sub(r",(?:\s*,)+", ",", text)
    return re.sub(r"\s+", " ", text).strip()


class _Reader:
    def __init__(self, tex):
        self.unknown = []
        self.tokens = [token for token in _TOKEN.findall(tex)]
        self.at = 0

    # Reading ------------------------------------------------------------------------------------

    def peek(self):
        return self.tokens[self.at] if self.at < len(self.tokens) else None

    def skip(self):
        while self.peek() is not None and (self.peek().isspace() or self.peek() in _SPACES):
            self.at += 1

    def raw_group(self):
        """The next braced group's source, or the next token."""
        self.skip()
        if self.peek() != "{":
            token = self.peek() or ""
            self.at += 1
            if token in _TEXT:  # ``N_\text{primary}``, without braces of its own
                return token + "{" + self.raw_group() + "}"
            return token
        depth, start = 0, self.at + 1
        while self.at < len(self.tokens):
            depth += {"{": 1, "}": -1}.get(self.tokens[self.at], 0)
            self.at += 1
            if depth == 0:
                return "".join(self.tokens[start:self.at - 1])
        return "".join(self.tokens[start:])

    def argument(self):
        """The next group as items; ``\\frac34`` gives one digit at a time."""
        self.skip()
        token = self.peek()
        if token != "{" and token is not None and re.fullmatch(r"\d{2,}", token):
            self.tokens[self.at:self.at + 1] = [token[0], token[1:]]
        return self.nested(self.raw_group())

    def nested(self, source):
        reader = _Reader(source)
        reader.unknown = self.unknown
        return reader.items()

    def text_group(self):
        """``\\text{...}``, whose words may hold mathematics continued in the next group."""
        return re.sub(r"\s+", " ", self.raw_group().replace("\\ ", " ").replace("\\%", "%").replace("{,}", ","))

    def items(self, until=None):
        result = []
        while True:
            self.skip()
            token = self.peek()
            if token is None:
                break
            self.at += 1
            if until is not None and token == until:
                break
            self.read(token, result)
        return result

    def read(self, token, result):
        previous = result[-1] if result else None
        value = lambda words, **facts: result.append(_Item("value", words, **facts))
        if re.match(r"\.?\d", token):
            text = token.replace("{,}", ",").rstrip(",")
            if token.endswith(",") and not token.endswith("{,}"):
                self.tokens.insert(self.at, ",")
            value(text, number=True, measured=True, value=text)
        elif token in _BINARY:
            # A sign after another operator is the number's own: "25 minus negative 25".
            unary = previous is None or previous.kind in {"op", "rel", "sep"} or previous.function
            words = _BINARY[token]
            if unary and previous is not None and previous.kind == "op" and words == "minus":
                words = "negative"
            result.append(_Item("sign" if unary else "op", words))
        elif token in _RELATIONS:
            result.append(_Item("rel", token))
        elif token == "/":
            result.append(_Item("op", "over", slash=True))
        elif token == ":":
            result.append(_Item("op", "to"))
        elif token in {",", ";"}:
            result.append(_Item("sep", ","))
        elif token in {".", "\\ldots", "\\dots", "\\cdots", "&", "'"}:
            if token.startswith("\\"):
                if previous is not None and previous.kind == "op":
                    result.pop()
                result.append(_Item("sep", ","))
                value("and so on")
        elif token in {"\\%", "%"}:
            value("percent", word=True)
        elif token in {"(", "[", "\\{"}:
            self.group(self.items({"(": ")", "[": "]", "\\{": "\\}"}[token]), result)
        elif token == "{":
            self.at -= 1
            inner = self.nested(self.raw_group())
            if len(inner) == 1:
                result.append(inner[0])
            elif inner:
                self.group(inner, result)
        elif token == "|":
            value("the magnitude of " + self.render(self.items("|")), product=True)
        elif token == "^":
            self.power(result)
        elif token == "_":
            self.subscript(result)
        elif token in {"\\frac", "\\dfrac", "\\tfrac"}:
            top, bottom = self.argument(), self.argument()
            result.append(self.fraction(top, bottom))
        elif token == "\\sqrt":
            inside = self.argument()
            value("the square root of " + self.quantity(inside, bare_product=True), product=True)
        elif token in _FUNCTIONS:
            if previous is not None and previous.measured:
                result.append(_Item("op", "times"))
            value(_FUNCTIONS[token], function=True)
        elif token in _TEXT:
            self.words(self.text_group(), result)
        elif token in {"\\Omega", "Ω", "\\mu", "µ", "μ"}:
            self.symbol_unit(token, result)
        elif token == "°":
            value("degrees", word=True)
        elif token[1:] in GREEK and token.startswith("\\"):
            value(GREEK[token[1:]], greek=True)
        elif token in {"\\begin", "\\end"}:
            self.raw_group()
        elif re.fullmatch(r"[^\W\d_]", token):
            while re.fullmatch(r"[A-Za-z]", self.peek() or "") and token.isascii():
                token += self.peek()
                self.at += 1
            self.run(token, result)
        else:
            self.unknown.append(token)

    def run(self, letters, result):
        previous = result[-1] if result else None
        if previous is not None and previous.number and letters in UNITS and letters not in {"C", "F", "S", "s", "d", "h"}:
            return self.unit(letters, result)
        spoken = _letters(letters)
        # "Rj" never occurs, but the imaginary unit before a number is one symbol: "minus j 25".
        result.append(_Item("value", spoken, word=len(letters) > 3 and letters.islower()))

    def symbol_unit(self, token, result):
        previous = result[-1] if result else None
        micro = token in {"\\mu", "µ", "μ"}
        if micro:
            mark = self.at
            self.skip()
            following = self.peek()
            if following in _TEXT:
                self.at += 1
                unit = "µ" + self.text_group().strip()
                if unit in UNITS:
                    return self.unit(unit, result)
            elif following and "µ" + following in UNITS and previous is not None and previous.number:
                self.at += 1
                return self.unit("µ" + following, result)
            self.at = mark
            return result.append(_Item("value", "mu", greek=True))
        if previous is not None and previous.measured:
            return self.unit("Ω", result)
        result.append(_Item("value", "omega", greek=True))

    def unit(self, unit, result):
        """Say ``unit`` after the number before it, or on its own."""
        previous = result[-1] if result else None
        if previous is not None and previous.measured:
            result[-1] = _Item("value", previous.words + " " + unit_words(unit, previous.value), measured=True,
                               group=previous.group, product=previous.product, value=previous.value)
        else:
            result.append(_Item("value", unit_words(unit, None), word=True))

    def words(self, text, result):
        from .technical_speech import speak_text
        stripped = text.strip()
        previous = result[-1] if result else None
        # ``\mathrm{k}\Omega`` and ``\mathrm{M}\Omega``: a prefix written apart from its unit.
        if stripped in {"k", "M", "m", "G"}:
            mark = self.at
            self.skip()
            if self.peek() in {"\\Omega", "Ω"}:
                self.at += 1
                return self.unit(stripped + "Ω", result)
            self.at = mark
        if stripped in UNITS and previous is not None and previous.measured:
            return self.unit(stripped, result)
        if not stripped or not re.search(r"\w", stripped):
            if re.search(r"[()]", stripped):
                result.append(_Item("sep", ","))
            return None
        if re.fullmatch(r"[A-Z]{2,}", stripped):
            return result.append(_Item("value", " ".join(stripped)))
        # "Length (feet)" is said "length in feet"; other brackets are a short aside.
        spoken = re.sub(r"\((?:in )?(feet|inches|meters|hours|minutes|seconds|MHz|kHz|Hz|watts|volts|ohms)\)",
                        r"in \1", stripped)
        spoken = re.sub(r"\s*[()]\s*", ", ", spoken)
        lead, tail = spoken.startswith(","), spoken.rstrip().endswith(",")
        spoken = speak_text(spoken.strip(" ,"))
        if lead:
            result.append(_Item("sep", ","))
        result.append(_Item("value", spoken, word=True, measured=False))
        if tail:
            result.append(_Item("sep", ","))
        return None

    # Structure ----------------------------------------------------------------------------------

    @staticmethod
    def _is_sum(items):
        return any(item.kind == "op" and item.words in {"plus", "minus", "plus or minus"} or item.sum for item in items)

    @staticmethod
    def _is_product(items):
        return sum(item.kind != "sign" for item in items) > 1

    def quantity(self, items, bare_product=False):
        words = self.render(items)
        if self._is_sum(items) or self._is_product(items) and not bare_product:
            return "the quantity " + words
        return words

    def group(self, inner, result):
        previous = result[-1] if result else None
        compound = self._is_product(inner) or any(item.fraction or item.product for item in inner)
        spoken = self.render(inner)
        if not spoken:
            return
        plain = not self._is_sum(inner)
        measured = inner[-1].measured
        if previous is not None and previous.function:
            previous.words = "the " + previous.words + " of " + (spoken if plain else "the quantity " + spoken)
            previous.function, previous.product = False, True
            return
        if any(item.kind == "sep" for item in inner):  # a coordinate pair
            result.append(_Item("value", spoken, group=True))
            return
        if previous is not None and previous.kind == "value":
            result.append(_Item("op", "times"))
        if inner[0].kind == "sign" and inner[0].words == "minus" and result and result[-1].kind == "op":
            spoken = "negative " + spoken.removeprefix("minus ")
        result.append(_Item("value", spoken if plain else "the quantity " + spoken, group=True, measured=measured,
                            sum=False, product=compound, value=inner[-1].value))

    def fraction(self, top, bottom):
        a, b = self.render(top), self.render(bottom)
        simple = (len(top) == len(bottom) == 1 and top[0].number and bottom[0].number
                  and ordinal_fraction(top[0].value, bottom[0].value))
        if simple:
            return _Item("value", f"{a} over {b}", fraction=True, value=simple, measured=True)
        plain_numbers = len(top) == len(bottom) == 1 and top[0].number and bottom[0].number
        numeric = all(items and items[-1].measured for items in (top, bottom)) and a != "1"
        words = b if len(bottom) == 1 and bottom[0].word else None
        over = "divided by" if numeric or (words and a != "1") else "over"
        if self._is_product(top) and len(top) > 2 or _PAUSE.search(a):
            a += ","
        if self._is_sum(top):
            a = ("the quantity " if not self._is_sum(bottom) else "") + a.rstrip(",") + ","
        if any(item.kind == "op" for item in bottom):
            b = "the quantity " + b + ("," if self._is_product(bottom) else "")
        return _Item("value", f"{a} {over} {b}", fraction=True, measured=bool(plain_numbers), product=len(top) > 1 or len(bottom) > 1,
                     value=None)

    def power(self, result):
        exponent = self.raw_group()
        base = result[-1] if result else None
        if exponent.strip() in {"\\circ", "°"}:
            words = "degree" if base is not None and base.value in {"1", "-1"} else "degrees"
            if base is None:
                result.append(_Item("value", words, word=True))
            else:
                base.words, base.number = f"{base.words} {words}", False
            return
        if base is None:
            self.unknown.append("^")
            return
        if base.function and exponent.strip() == "-1":
            base.words = "inverse " + base.words
            return
        if base.group and base.product or base.fraction:
            base.words = ("" if base.words.startswith("the quantity ") else "the quantity ") + base.words + ","
        elif base.group and base.words.startswith("the quantity "):
            base.words += ","
        base.words = f"{base.words} {self.exponent(exponent.strip())}"
        base.number, base.fraction = False, False
        base.product = base.product and not base.group

    def exponent(self, source):
        if source in _POWERS:
            return _POWERS[source]
        if match := re.fullmatch(r"([-−]?)(\d{1,2})", source):
            number = int(match[2])
            minus = "minus " if match[1] else ""
            if number < len(_ORDINALS):
                return "to the " + minus + _ORDINALS[number]
        words = self.render(self.nested(source))
        return ("to the " if re.fullmatch(r"[A-Za-z]", source) else "to the power of ") + words

    def subscript(self, result):
        source = self.raw_group()
        base = result[-1] if result else None
        inner = re.sub(r"\\(?:text|mathrm|textrm)\s*\{([^{}]*)\}", r"\1", source).strip()
        if base is None:
            self.unknown.append("_")
            return
        if base.function:
            base.words += " base " + self.render(self.nested(source))
            return
        if inner in _SUBSCRIPTS:
            words = _SUBSCRIPTS[inner]
        elif inner in UNITS and len(inner) > 1:
            words = "in " + unit_words(inner, None)
        elif re.fullmatch(r"\d{2,}", inner):
            words = " ".join(inner)
        elif re.fullmatch(r"\d", inner):
            words = inner
        elif re.fullmatch(r"[A-Za-z]", inner):
            words = "sub " + inner
        elif re.fullmatch(r"[A-Z]{2,}", inner):
            words = " ".join(inner)
        elif re.fullmatch(r"[A-Za-z][A-Za-z -]+", inner):
            words = inner
        else:
            words = "sub " + self.render(self.nested(source))
        base.words += " " + words
        base.number = False

    # Speaking -----------------------------------------------------------------------------------

    def render(self, items):
        self.slashes(items)
        fractions = [item for item in items if item.fraction and isinstance(item.value, tuple)]
        # "One tenth" beside "1 over 20" would sound like two kinds of number.
        small = all(int(item.value[1]) <= 10 for item in fractions) and not any(
            item.fraction and item.measured and not isinstance(item.value, tuple) for item in items)
        for item in fractions:
            if small:
                item.words = item.value[0]
            item.value = None
        for item in items:
            item.fraction = False
        words, relations = [], 0
        for index, item in enumerate(items):
            before = items[index - 1] if index else None
            following = items[index + 1] if index + 1 < len(items) else None
            if item.kind == "rel":
                spoken = _RELATIONS[item.words][1 if relations else 0]
                if relations or before is not None and _PAUSE.search(before.words):
                    words.append(",")
                words.append(spoken)
                relations += 1
            elif item.kind == "op":
                # A pause keeps "A times B, plus C times D" and a finished fraction apart.
                if before is not None and (before.words.count(" over ") and (before.product or _PAUSE.search(before.words))
                                           or before.group and before.product
                                           or _PAUSE.search(before.words)
                                           or item.words in {"plus", "minus"} and before.words.startswith("the quantity")):
                    words.append(",")
                words.append(item.words)
            elif item.kind == "sep":
                words.append(",")
            else:
                words.append(item.words)
                if item.function and following is not None and following.kind in {"value", "sign"}:
                    words[-1:] = ["the", item.words, "of"]
        return _join(words).strip(", ")

    def slashes(self, items):
        """Decide how each ``/`` is said from what stands on its two sides."""
        index = 0
        while index < len(items):
            item = items[index]
            if not item.slash or not 0 < index < len(items) - 1:
                index += 1
                continue
            left, right = items[index - 1], items[index + 1]
            simple = (left.number and right.number and (index < 2 or items[index - 2].kind != "op"
                                                        or items[index - 2].words in {"plus", "minus"})
                      and ordinal_fraction(left.value, right.value))
            if simple and int(simple[1]) <= 10:
                items[index - 1:index + 2] = [_Item("value", simple[0], measured=True)]
                continue
            if left.measured and right.measured and left.words != "1" or right.word and left.words != "1":
                item.words = "divided by"
            item.slash = False
            index += 1


def _lines(tex):
    body = re.sub(r"\\(?:begin|end)\s*\{(?:align|aligned|gather|gathered|equation|split|cases)\*?\}", " ", tex)
    return [line for line in re.split(r"\\\\(?:\s*\[[^\]]*\])?", body) if line.strip(" \n\t&")]


def speak(tex):
    """``(spoken, unknown)`` for one formula written in TeX, without its dollar signs."""
    unknown, sentences = [], []
    for line in _lines(tex):
        reader = _Reader(line)
        items = reader.items()
        unknown.extend(reader.unknown)
        continued = bool(items) and items[0].kind == "rel" and bool(sentences)
        spoken = reader.render(items)
        if not spoken:
            continue
        if continued:
            first = _RELATIONS[items[0].words]
            sentences[-1] += ", " + first[1] + spoken.removeprefix(first[0])
        else:
            sentences.append(spoken)
    return ". ".join(sentences), unknown
