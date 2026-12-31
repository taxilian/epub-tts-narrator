"""Say technical writing in words: units, ranges, signs, call signs, addresses.

``speak_text`` takes a line of a textbook ("144-148 MHz (2m band)") and returns what a person reading it
aloud says ("144 to 148 megahertz (2 meter band)"). Every rule is about how something is written, never
about one word: how a name or an acronym is pronounced is a choice made in ``audiobook-render pronounce``.
"""

from __future__ import annotations

import html
import re
import unicodedata
from urllib.parse import unquote

from .spoken_units import UNITS, is_one, long_decimal, ordinal_fraction, unit_words

_NUMBER = r"\d+(?:,\d{3})*(?:\.\d+)?"
_UNIT = "|".join(sorted((re.escape(unit) for unit in UNITS), key=len, reverse=True))
# Units that are also ordinary words or letters: only straight after a number, never on their own.
_ALONE = frozenset("kHz MHz GHz Hz dBm dBi dBd pF nF µF uF mH µH uH kΩ MΩ Ω mA mV kV mW kW mAh Ah dB cm km kWh Wh".split())
_MONTHS = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*"
_LETTER_UNITS = frozenset("A F V W H S T s m g h L".split())
_LABELS = (r"(?i:figure|fig|part|rule|section|table|element|class|group|chapter|step|appendix|subelement|question|"
           r"version|type|model|item|option|channel|region|zone|element)")
_VULGAR = {"½": "1/2", "¼": "1/4", "¾": "3/4", "⅓": "1/3", "⅔": "2/3", "⅛": "1/8", "⅜": "3/8", "⅝": "5/8", "⅞": "7/8"}
_CALL = re.compile(r"(?<![\w-])([A-Z]{1,2}\d[A-Z]{1,4})(?![\w])(?:/([A-Z0-9]{1,4})(?!\w))?")
_QUESTION = re.compile(r"(?<![\w-])([A-Z]\d[A-Z]\d{2})(?!\w)")
_GRID = re.compile(r"(?<!\w)([A-R]{2}\d{2}[a-x]{2})(?!\w)")
_SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
_SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
_SIGNS = {"±": " plus or minus ", "≈": " about ", "≤": " at most ", "≥": " at least ", "≠": " is not equal to ",
          "×": " times ", "÷": " divided by ", "√": " the square root of ", "∞": " infinity ", "→": " to ",
          "⇒": " to ", "↔": " to ", "←": " from ", "∠": " at an angle of ", "λ": "lambda", "π": "pi", "µ": "mu", "ƒ": "f", "ℓ": "ell", "ω": "omega", "θ": "theta", "Γ": "gamma", "Δ": "delta ",
          "Ω": " ohms ", "°": " degrees ", "¢": " cents", "•": ", ", "·": " ", "™": "", "®": "", "©": "copyright "}


def _spell(text):
    return " ".join(text)


def _address(match):
    """An address as a person gives it: the site, and a short page after it, never a long path."""
    address = re.sub(r"^(?:https?://)?(?:www\.)?", "", match[0])
    tail = ""
    while address and address[-1] in ".,;:!?)":
        address, tail = address[:-1], address[-1] + tail
    host, _, path = address.partition("/")
    if scheme := re.match(r"(?i)https?(?=://)", match[0]):
        # Written out in full, it is read out in full, as hambook-print does.
        path = re.sub(r"[-_]+", " ", unquote(path.split("?")[0].split("#")[0].strip("/")).replace("/", " slash "))
        www = "www." if re.match(r"(?i)https?://www\.", match[0]) else ""
        return f"{scheme[0].lower()} {(www + host).replace('.', ' dot ')}{' slash ' + path if path else ''}{tail}"
    path = path.split("?")[0].split("#")[0].strip("/")
    if path and len(path) <= 24 and path.count("/") <= 1 and not re.search(r"\d{4,}|%|_|\.", path):
        host += " slash " + path.replace("/", " slash ").replace("-", " dash ")
    return host + tail


def _range(match):
    before, low, middle, high = match["before"], match["low"], match["unit"] or "", match["high"]
    try:
        rising = float(low.replace(",", "")) < float(high.replace(",", ""))
    except ValueError:
        return match[0]
    telephone = len(low) == 3 and len(high) == 4 and "." not in low + high
    telephone = telephone and not re.match(rf"\s?(?:{_UNIT})(?!\w)", match.string[match.end():])
    if match["dash"] == "-" and (not rising or telephone):
        return match[0]
    return f"{before}{low}{middle} to {high}"


def _measure(match):
    number, joint, unit = match["number"], match["joint"], match["unit"]
    before = match.string[max(0, match.start() - 24):match.start()]
    if unit in _LETTER_UNITS and joint == "" and re.search(_LABELS + r"\s+$", before):
        return match[0]
    if unit == "s" and joint == "" or unit == "h" and joint == "":
        return match[0]
    following = match.string[match.end():match.end() + 24]
    # "a 50 Ω load", "the 70 cm band": before a noun the unit stays singular.
    adjective = joint == "-" or bool(re.match(r"\s?(?:bands?|antennas?|dipoles?|repeaters?|channels?|signals?|"
                                                    r"gain|loss|boost|change|increase|decrease|drop|range|scale|fuses?|loads?|resistors?|feed ?lines?|coax|supply|outlets?|circuits?)\b", following))
    words = unit_words(unit, "1" if adjective and unit not in {"%"} else number)
    if joint == "-":
        return f"{number}-{words}"
    per = re.match(r"/(cm|m|s|km|h|kg|L|ft|V)(²|2|\^2)?(?!\w)", following)
    if per:
        return f"{number} {words}\0{per[0]}\0"
    return f"{number} {words}"


def _letters_of(unit):
    return "omega" if unit == "Ω" else _spell(unit)


def _alone(match):
    """A unit with no number: said in full, except where the text is about the abbreviation itself."""
    unit, text = match[1], match.string
    before, after = text[max(0, match.start() - 40):match.start()], text[match.end():match.end() + 24]
    named = re.search(r"([\w°]+) \($", before)
    if (named and after.startswith(")") and named[1].lower() in {words.lower() for words in UNITS[unit]}
            or re.search(r"(?i)\b(?:abbreviations?|abbreviated|symbols?|letters?|written)(?: (?:as|is|for))? [\"“'‘]?$", before)
            or re.match(r"[\"”'’]? (?:stands for|is short for|is the (?:abbreviation|symbol)|abbreviates)\b", after)):
        return _letters_of(unit)
    noun = re.match(r" (?:values?|scale|readings?|figures?|gain|loss|change|range|increase|decrease)\b", after)
    return unit_words(unit, "1" if noun else None)


def _per(match):
    unit = re.match(r"/([A-Za-z]+)(.*)", match[1])
    return " per " + ("square " if unit[2] else "") + unit_words(unit[1], "1")


def _fraction(match):
    whole, top, bottom, joint = match["whole"], match["top"], match["bottom"], match["joint"] or ""
    named = ordinal_fraction(top, bottom)
    if named is None:
        small = not whole and 0 < int(bottom) <= 32 and int(top) <= 32
        return f"{top} over {bottom}{joint}" if small else match[0]
    words = named[0]
    if whole:
        return f"{whole} and {words}{' ' if joint else ''}"
    if joint and words.startswith("one "):
        return words.replace(" ", "-") + "-"
    return words.replace(" ", "-") + "-" if joint else words


def _signed(text):
    text = re.sub(r"(?<![\w)])[−-](?=\.?\d)", "minus ", text)
    text = re.sub(r"−", " minus ", text)
    return re.sub(r"(?<![\w)])\+(?=\.?\d)", "plus ", text)


def is_symbol(character):
    """An emoji or a pictograph: decoration on the page, never said."""
    code = ord(character)
    return (unicodedata.category(character) in {"So", "Cs", "Co", "Cn"} and character not in "°©®™"
            or code in {0xFE0E, 0xFE0F, 0x200D, 0x20E3} or 0x1F000 <= code <= 0x1FAFF or 0x2600 <= code <= 0x27BF)


def keep_said(words, kept):
    """Put ``words`` (a formula already in words) into a line that ``speak_text(…, said=kept)`` will say.

    Its last number stays in the open, so a unit written after the formula still belongs to it."""
    match = re.fullmatch(r"(?s)(.*?)((?<![\w.])\d[\d,]*(?:\.\d+)?)?", words)
    kept.append(match[1])
    return f"\1{len(kept) - 1}\1" + (match[2] or "")


def _without_brackets(text):
    """Square and angle brackets are never said, and Drama 3 would take them for its own commands.

    What they hold is said as it stands ("this is [your callsign]"); brackets set against each other
    ("[Prefix][Number][Suffix]") are separate things, so they are said as a list.
    """
    text = re.sub(r"(?<=[^\s\[<])[\]>]\s?[\[<](?=[^\s\]>])", ", ", text)
    return re.sub(r"[\[\]<>]", "", text)


def speak_text(text, *, said=()):
    text = html.unescape(text)
    text = re.sub(r"\\([\\`*_{}\[\]()#+\-.!|$~<>&%])", r"\1", text)
    text = "".join("" if is_symbol(character) and character not in _SIGNS else character for character in text)
    text = text.replace("\u00a0", " ").replace("\u202f", " ").replace("‐", "-").replace("‑", "-").replace("μ", "µ")
    text = text.replace("Ω", "Ω")
    # "C₀" is "C sub zero"; the small number in a chemical formula ("CO₂", "H₂O") is only said.
    text = re.sub(r"(?<![A-Za-z])((?!(?:CO|SO|NO|[HNO])[₀-₉])[A-Za-z]+)([₀-₉]+)(?!\w)", lambda match: (
        f"{match[1]} sub {'zero' if match[2] == '₀' else _spell(match[2].translate(_SUBSCRIPTS))}"), text)
    text = text.translate(_SUBSCRIPTS)
    # Addresses first: nothing inside one is a range, a fraction or a unit.
    kept = list(said)

    def keep(words):
        kept.append(words)
        return f"\1{len(kept) - 1}\1"

    text = re.sub(r"(?:https?://|www\.)[^\s<>\"”]+|(?<![\w@.])(?:[a-z0-9-]+\.)+(?:org|com|net|gov|edu|io|us)"
                  r"(?:/[^\s<>\"”)]*)?(?!\w)", lambda match: keep(_address(match)), text, flags=re.I)
    text = re.sub(r"(?<=\w)@(?=\w)", " at ", text)
    text = _QUESTION.sub(lambda match: keep(_spell(match[1])), text)
    text = _GRID.sub(lambda match: keep(_spell(match[1].upper())), text)
    text = _CALL.sub(lambda match: keep(_spell(match[1]) + (" slash " + _spell(match[2]) if match[2] else "")), text)
    for sign, plain in _VULGAR.items():
        text = re.sub(rf"(?<=\d)\s?{sign}", " " + plain, text).replace(sign, plain)
    text = re.sub(r"(?i)\be\.g\.,?", "for example,", text)
    text = re.sub(r"(?i)\bi\.e\.,?", "that is,", text)
    text = re.sub(r"(?i)\bvs\.?(?=\s)", "versus", text)
    text = re.sub(r"(?i)\bapprox\.(?=\s)", "approximately", text)
    text = re.sub(r"\bN/A\b", "not applicable", text)
    text = re.sub(r"\bw/(?=\s?\w)", "with ", text)
    text = re.sub(r"§§\s*", "sections ", text)
    text = re.sub(r"§\s*", "section ", text)
    text = re.sub(r"(?<!\w)#(?=\d)", "number ", text)
    text = re.sub(r"(?<!\w)~\s?(?=\$?\d)", "about ", text)
    # Powers of ten and squares.
    text = re.sub(r"(?<=\w)([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)", lambda match: "^" + match[1].translate(_SUPERSCRIPTS), text)
    text = re.sub(rf"(?<=\d) [-–−] (?={_NUMBER} = )", " minus ", text)
    # Ranges, before a hyphen can be taken for a minus sign.
    text = re.sub(rf"(?P<before>^|[^\w.,/§-]|[^\w][+−-])(?P<low>{_NUMBER})(?P<unit>\s?(?:{_UNIT}))?\s?(?P<dash>[-–—])\s?"
                  rf"(?P<high>{_NUMBER})(?![-–]?\d|-[A-Z0-9]|\.\d)", _range, text)
    text = re.sub(r"(?<=\d)–(?=\d)", " to ", text)
    text = re.sub(rf"(?<=\d) – (?=\d|{_MONTHS}\b)", " to ", text)
    text = re.sub(r"\s?(?:->|=>)\s?", " to ", text)
    # A code in ones and zeros is read digit by digit, also where it does not begin with a zero.
    if any(set(code) <= {"0", "1"} for code in re.findall(r"(?<![\w.:,/-])0\d+(?![\w:-]|\.\d)", text)):
        text = re.sub(r"(?<![\w.:,/-])[01]{2,}(?![\w:-]|[.,]\d)", lambda match: _spell(match[0]), text)
    # Formulas and comparisons written in plain characters.
    text = re.sub(r"(?<=[\w)]) [x×✕] (?=[\w(])", " times ", text)
    text = re.sub(rf"(?<![\w.])({_NUMBER})\s?[x×](?=[ ,.;:)-]|$)", r"\1 times", text)
    text = re.sub(r"(?<![\w.])[x×](?=\d+\b)", "times ", text)
    text = re.sub(r"(?<![\w.])(\d+)\s?[x×]\s?(\d+)(?!\w)", r"\1 by \2", text)
    text = re.sub(r"\s=\s|(?<=[\w)])=(?=[\w(.-])", " equals ", text)
    text = re.sub(r"\s\+\s", " plus ", text)
    text = re.sub(r"\(\+\)", "plus", text)
    text = re.sub(r"\([−-]\)", "minus", text)
    text = re.sub(r"(?<=\w)\+(?=[\s,.;:)]|$)", " plus", text)
    text = re.sub(r"(?<=[A-Z])-(?! (?:or|and)\b)(?=[\s,.;:)]|$)", " minus", text)
    text = re.sub(r"(?<![\w+])\+(?=[A-Z])", "plus ", text)
    text = re.sub(r"(?<=[a-z]-)dB(?!\w)", "decibel", text)
    text = re.sub(r"\s<(?:\s?(?=[\d$])|\s(?=\S))", " less than ", text)
    text = re.sub(r"\s>(?:\s?(?=[\d$])|\s(?=\S))", " more than ", text)
    text = re.sub(r"(?<=[A-Z]) / (?=[A-Z](?!\w))|(?<=\bequals [A-Z])/(?=[A-Z]\b)", " over ", text)
    text = re.sub(r"\s&\s", " and ", text)
    # A square after a unit is left for the unit ("per square centimeter").
    text = re.sub(r"(?<!/cm)(?<!/m)\^2(?!\d)", " squared", text)
    text = re.sub(r"\^3(?!\d)", " to the power of 3", text)
    text = re.sub(r"\^-(\d+)", r" to the power of negative \1", text)
    text = re.sub(r"(?<!/cm)(?<!/m)\^(\d+)", r" to the power of \1", text)
    text = re.sub(r"(?<=(?:us|es) )j(?=\d)", "j ", text)
    text = re.sub(r"(?<![\w:.])(\d+(?:\.\d+)?):(\d(?:\.\d+)?)(?![\d:])", r"\1 to \2", text)
    text = re.sub(r"(?<![\w.:,-])0\d+(?![\w.:-])", lambda match: _spell(match[0]), text)
    text = _signed(text)
    text = re.sub(rf"(?<=\d)(\s?(?:{_UNIT}))/(?={_NUMBER}\s?(?!°)(?:{_UNIT})(?!\w))", r"\1 per ", text)   # "4.5 dB/100 ft"
    # A score is "9 out of 10", not nine tenths; "f/2" is a division.
    text = re.sub(r"(?<=: )(\d+(?:\.\d+)?)\s?/\s?10(?=[\s.]*$)", r"\1 out of 10", text)
    text = re.sub(r"(?<![\w/])([a-z])/(?=\d)", r"\1 over ", text)
    text = re.sub(r"(?<![\w./])24/7(?![\w/])", "twenty-four seven", text)
    # Fractions, then the units after a number, then units on their own.
    text = re.sub(r"(?<![\w./])(?:(?P<whole>\d+)[ -])?(?P<top>\d{1,2})/(?P<bottom>\d{1,2})(?![\d/])(?P<joint>-(?=[a-z]))?",
                  _fraction, text)
    text = re.sub(r"(?<![\w./])1/(?=\d+(?![\d/]))", "1 over ", text)
    text = re.sub(rf"(?<![\w.])(?P<number>{_NUMBER})(?P<joint>\s?|-)(?P<unit>{_UNIT})(?![\w°])", _measure, text)
    text = re.sub("\0([^\0]+)\0" + r"(?:/(?:cm|m|s|km|h|kg|L|ft|V)(?:²|2|\^2)?)?", _per, text)
    text = re.sub(rf"(?<![\w-])({'|'.join(sorted(map(re.escape, _ALONE), key=len, reverse=True))})(?!\w)",
                  _alone, text)
    text = re.sub(r"(?<![\w.,])\d+\.\d{4,}(?![\w.]*\d)", lambda match: long_decimal(match[0]), text)
    for sign, words in _SIGNS.items():
        text = text.replace(sign, words)
    # Every stroke still here is said: "VHF slash UHF", "80 slash 75 meters". (Fractions, "per" and the like are done.)
    text = re.sub(r"\s?/\s?(?=[\w(])", " slash ", text)
    text = re.sub(r"\s-{1,3}\s|\s–\s|--+", " — ", text)
    # "$10^6$ Hz": the unit after a formula that ends in a power.
    text = re.sub(f"\1(\\d+)\1 ({_UNIT})(?!\\w)", lambda match: f"\1{match[1]}\1 " + (
        unit_words(match[2], None) if re.search(r" to the [\w ]+$", kept[int(match[1])]) else match[2]), text)
    text = re.sub("\1(\\d+)\1", lambda match: kept[int(match[1])], text)
    text = _without_brackets(text)
    text = re.sub(r"\s+([,.;:!?)])", r"\1", text)
    text = re.sub(r"(^|[(“])\s+", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def _separated(text):
    # A digit after a letter, or a string of digits said one at a time ("0 3" and "03").
    text = re.sub(r"(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])", " ", text)
    return re.sub(r"(?<![\d.,])0\d+(?![\d.,]*\d)", lambda match: " ".join(match[0]), text)


def spelled_forms(text):
    """``text`` for comparing a transcript with its script: as written, then with its symbols in words.

    A script already in words has nothing left to turn into a unit: the "5 A" of "T 5 A 0 5" is part of a
    question's number, never "5 amps", so what is written comes first.
    """
    return tuple(dict.fromkeys((_separated(text), _separated(speak_text(text)))))


__all__ = ["speak_text", "spelled_forms", "is_symbol", "is_one"]
