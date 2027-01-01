"""The numbers a passage says, digit for digit, however a recognizer writes them.

"0.00001", "zero point zero zero zero zero one" and ".00001" are one number;
"0.0001" is another. ``wrong_numbers`` says whether a transcript lacks, adds
or changes a digit, a decimal point or a minus sign of its passage: a take
heard that way by every recognizer is never used (``acceptance_gate``).
``number_equivalence`` accepts a transcript that differs from its passage only
in how a number is written.

Words that are only sometimes numbers ("to", "second", "a half", the numeral
"IV") may stand for one but never have to. How digits are grouped is not
compared by ``wrong_numbers`` (a recognizer writes "one forty six" as "1 46"
or "146"); it is by ``number_equivalence``.
"""

from __future__ import annotations

from decimal import Decimal
from functools import lru_cache
import re
import unicodedata

VERSION = 2
_UNITS = {word: value for value, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen".split())}
_TENS = {word: value * 10 for value, word in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
_SCALES = {"hundred": 100, "thousand": 10**3, "million": 10**6, "billion": 10**9, "trillion": 10**12}
# Sound like a digit, or are a number only sometimes: may match one, never must.
_SOUNDS_LIKE = {"to": "2", "too": "2", "for": "4", "fore": "4", "won": "1", "ate": "8"}
_ORDINALS = {word: str(value) for value, word in enumerate(
    "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth "
    "fifteenth sixteenth seventeenth eighteenth nineteenth twentieth".split(), 1)}
_ORDINALS.update({word + "s": value for word, value in list(_ORDINALS.items())[2:]})
_PARTS = {**{month: str(value) for value, month in enumerate(
    "january february march april may june july august september october november december".split(), 1)},
          "half": "12", "halves": "2", "quarter": "14", "quarters": "4"}
# "one thousandth" and "1000th" are one number.
_ORDINALS.update({f"{word}th{plural}": str(value)[1:] for word, value in _SCALES.items() for plural in ("", "s")})
_ROMAN = re.compile(r"(?=[IVXLCDM])(X{0,3})(IX|IV|V?I{0,3})\Z")
_ROMAN_VALUES = {"X": 10, "V": 5, "I": 1}
# "H0st" is a word written with a digit in it.
_TOKEN = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?(?!\d)|(?<![\w.])[^\W\d_]\d+[a-z]{2,}|\d+(?:\.\d+)?|(?<![\w.])\.\d+|[^\W\d_]+|[-−/$€£:]", re.UNICODE)


def _roman(word):
    if not _ROMAN.match(word):
        return None
    values = [_ROMAN_VALUES[letter] for letter in word]
    return str(sum(-value if any(later > value for later in values[index + 1:index + 2]) else value
                   for index, value in enumerate(values)))


def _tokens(text):
    """``(token, start, end)``; a word keeps its case for numerals ("IV"), everything else is casefolded."""
    text = unicodedata.normalize("NFKC", text)
    return text, [(match[0], match.start(), match.end()) for match in _TOKEN.finditer(text)]


def _cardinal(words, index):
    """The value of the number words from ``index`` and where they end, reading as many as make one number."""
    total, current, end, last = 0, None, index, None
    while end < len(words):
        word = words[end]
        if word == "a" and end + 1 < len(words) and words[end + 1] in _SCALES and current is None:
            current, last = 1, "a"
        elif word in _UNITS and (current is None or last in {"hundred"}
                                 or last == "tens" and 1 <= _UNITS[word] <= 9):
            current, last = (current or 0) + _UNITS[word], "unit"
        elif word in _TENS and (current is None or last == "hundred"):
            current, last = (current or 0) + _TENS[word], "tens"
        elif word == "hundred" and current is not None and current < 100 and last != "hundred":
            current, last = current * 100, "hundred"
        elif word in _SCALES and word != "hundred" and current:
            total, current, last = total + current * _SCALES[word], None, "scale"
        elif (word == "and" and last in {"hundred", "scale"} and end + 1 < len(words)
              and (words[end + 1] in _UNITS or words[end + 1] in _TENS or words[end + 1] in _ORDINALS)):
            pass
        elif (word in _ORDINALS and _ORDINALS[word].strip("0") and not word.endswith("s")
              # "a thirty-second count" is thirty seconds.
              and word != "second"
              and (last == "tens" and len(_ORDINALS[word]) == 1 or last in {"hundred", "scale"})):
            # "eighty-third", "one hundred and first"
            return total + (current or 0) + int(_ORDINALS[word]), end + 1
        else:
            break
        end += 1
        if last == "scale" and not (end < len(words) and (words[end] in _UNITS or words[end] in _TENS
                                                          or words[end] == "and" or words[end] in _ORDINALS)):
            break
    return total + (current or 0), end


def _plain(value):
    return format(value.quantize(1) if value == value.to_integral_value() else value.normalize(), "f")


@lru_cache(maxsize=8192)
def numbers(text):
    """The numbers in ``text``, in order: ``(digits, required, start, end, money, joined)``.

    ``digits`` holds the digits, "." for a decimal point and "-" for a minus
    sign. Digits said one at a time after a point, or from a zero on, are one
    number ("zero zero one" is "001"). ``money``: a currency sign precedes it.
    ``joined``: its "-" is a hyphen, not surely a sign.
    """
    source, tokens = _tokens(text)
    # The hyphen of "twenty-four", "five-hundred" or "point-seven" joins one number.
    joining = {*_UNITS, *_TENS, *_SCALES, *_ORDINALS, "point"}
    tokens = [token for index, token in enumerate(tokens) if not (
        token[0] == "-" and 0 < index < len(tokens) - 1 and tokens[index - 1][0].casefold() in joining
        and tokens[index + 1][0].casefold() in joining)]
    raw = [token for token, _, _ in tokens]
    words = [token.casefold() for token in raw]
    found, index = [], 0

    def numeric(position):
        if not 0 <= position < len(words):
            return False
        return words[position][0].isdigit() or words[position] in _UNITS or words[position] in _TENS

    def digit(position):
        """One digit said on its own; "oh" is a zero among digits."""
        if not 0 <= position < len(words):
            return None
        word = words[position]
        if word in {"oh", "o"} and (numeric(position - 1) or words[position - 1:position] in (["point"], ["oh"], ["o"])):
            return "0"
        if word in _UNITS and _UNITS[word] < 10:
            return str(_UNITS[word])
        return word if word.isdigit() else None

    def beside(position):
        """Whether only a space (or nothing) is between this word and the next."""
        return source[tokens[position][2]:tokens[position + 1][1]].strip(" ") == ""

    def said_zero(position):
        """"nine eight one oh nine", "nineteen oh five": an "oh" between a number and a digit is a zero."""
        return (words[position] in {"oh", "o"} and 0 < position < len(words) - 1
                and (numeric(position - 1) or words[position - 1] in {"oh", "o"}) and digit(position + 1) is not None
                and beside(position - 1) and beside(position))

    def letter_zero(position):
        """"T six C O seven", "T6CO2": an O after a code's letter and before its digits may be a zero."""
        if position + 1 >= len(words) or digit(position + 1) is None or not beside(position):
            return False
        if words[position] in {"oh", "o"}:
            return position > 0 and len(raw[position - 1]) == 1 and raw[position - 1].isupper() and beside(position - 1)
        return (re.fullmatch(r"[A-Z]O", raw[position]) is not None
                and tokens[position][2] == tokens[position + 1][1])

    while index < len(words):
        word, start = words[index], tokens[index][1]
        sign, joined = "", False
        if word in {"minus", "negative"} and (numeric(index + 1) or words[index + 1:index + 2] == ["point"]):
            sign, index = "-", index + 1
        elif word in "-−" and numeric(index + 1) and tokens[index][2] == tokens[index + 1][1] and (
                start == 0 or source[start - 1] in " (=\t\n"):
            sign, index = "-", index + 1
        elif word == "-" and numeric(index + 1) and tokens[index][2] == tokens[index + 1][1]:
            # "PL-259", "144-148": a hyphen, which a recognizer may write as "minus".
            sign, joined, index = "-", True, index + 1
        word, begin = words[index], index
        value, required = None, True
        if word[0].isdigit() or word[0] == "." and len(word) > 1:
            value, index = word.replace(",", ""), index + 1
        elif word in _UNITS or word in _TENS or word == "a" and words[index + 1:index + 2] and words[index + 1] in _SCALES:
            amount, index = _cardinal(words, index)
            value = str(amount)
        elif word == "point" and digit(index + 1) is not None:
            value = ""
        elif said_zero(index):
            value, index = "0", index + 1
        if value is not None:
            if value.startswith("0") and "." not in value:
                while (more := digit(index)) is not None:
                    value, index = value + more, index + 1
            if (index < len(words) and words[index] == "point" and "." not in value and digit(index + 1) is not None):
                value, index = value + ".", index + 1
                if words[index] in _UNITS and words[index + 1:index + 2] == ["hundred"]:
                    # "twenty eight point three hundred" is 28.300.
                    amount, after = _cardinal(words, index)
                    if amount < 1000:
                        value, index = value + str(amount), after
                while (more := digit(index)) is not None:
                    value, index = value + more, index + 1
            elif "." in value:
                # "0.00 01": a long decimal broken up by the recognizer.
                while index < len(words) and words[index].isdigit() and source[tokens[index - 1][2]:tokens[index][1]] == " ":
                    value, index = value + words[index], index + 1
            scale = 1
            while index < len(words) and words[index] in _SCALES and words[begin][0].isdigit() | ("." in value):
                scale, index = scale * _SCALES[words[index]], index + 1
            if scale != 1:
                value = _plain(Decimal(value) * scale)
            if value.startswith("."):
                value = "0" + value
        elif letter_zero(index):
            value, required, index = "0", False, index + 1
        elif word in _SOUNDS_LIKE:
            value, required, index = _SOUNDS_LIKE[word], False, index + 1
        elif word in _ORDINALS:
            value, required, index = _ORDINALS[word], False, index + 1
        elif word in _PARTS:
            value, required, index = _PARTS[word], False, index + 1
        elif (numeral := _roman(raw[index])) is not None:
            value, required, index = numeral, False, index + 1
        else:
            index += 1
            continue
        if value == "00" and begin > 0 and words[begin - 1] == ":":
            required = False  # "8:00" is said "eight"
        if index < len(words) and words[index] == ":" and re.fullmatch(r"0\d", value) and (
                index + 1 < len(words) and words[index + 1].isdigit() and tokens[index][2] == tokens[index + 1][1]):
            value = value[1:]  # "08:30" is said "eight thirty"
        money = begin > 0 and words[begin - 1] in "$€£"
        if money and value.endswith(".00"):
            value = value[:-3]
        if found and found[-1][0] == sign + value and source[found[-1][3]:start].strip() == "(":
            required = False  # "ninety (90) days" may be said once
        found.append((sign + value, required, start, tokens[index - 1][2], money, joined))
    return tuple(found)


def _characters(text):
    """Each digit, point and sign of ``text``'s numbers, and whether it has to be matched."""
    result = []
    for value, required, _, _, money, joined in numbers(text):
        whole = value.lstrip("-").split(".")[0]
        for position, character in enumerate(value):
            optional = (not required or character == "." and money or character == "-" and joined
                        # ".5" and "0.5" are one number.
                        or character == "0" and whole == "0" and "." in value and position == value.index("0"))
            result.append((character, not optional))
    return result


def _agree(left, right):
    """Whether the two character lists are the same but for characters that need no match."""
    reached = {0}
    for character, required in [*left, (None, False)]:
        # Skip what the right side need not have matched.
        for start in sorted(reached):
            position = start
            while position < len(right) and not right[position][1]:
                position += 1
                reached.add(position)
        if character is None:
            break
        following = {position + 1 for position in reached if position < len(right) and right[position][0] == character}
        reached = following if required else following | reached
        if not reached:
            return False
    return len(right) in reached


def _forms(text):
    from epub_tts_narrator.technical_speech import spelled_forms
    return tuple(dict.fromkeys((text, *spelled_forms(text))))


def says_numbers(expected_text, transcript):
    """Whether ``transcript`` has every digit of the passage's numbers and no other."""
    heard = [_characters(form) for form in _forms(transcript)]
    return any(_agree(_characters(form), other) for form in _forms(expected_text) for other in heard)


def has_numbers(text):
    return any(required for _, required, *_ in numbers(text))


def described(text):
    return ", ".join(_required(text)) or "no number"


def _required(text):
    return [value.lstrip("-") if joined else value for value, required, *_, joined in numbers(text) if required]


def changed_number(expected_text, transcript):
    """Whether ``transcript`` has another number where the passage has one (never one it only leaves out).

    A recognizer's habits of writing are no other number: "T6A03" for a said
    "T6A 3", "7.30" for "seven thirty", "0830".
    """
    if says_numbers(expected_text, transcript):
        return False
    from difflib import SequenceMatcher

    def plain(values):
        return [value if "." in value else value.lstrip("0") or "0" for value in values]

    heard = plain(_required(transcript))

    def differs(expected):
        for operation, a, b, c, d in SequenceMatcher(None, expected, heard, autojunk=False).get_opcodes():
            left, right = expected[a:b], heard[c:d]
            if operation != "replace" or "".join(left) == "".join(right):
                continue
            if left != plain([part for value in right for part in value.split(".")]):
                return True
        return False

    return all(differs(plain(_required(form))) for form in _forms(expected_text))


def wrong_numbers(expected_text, transcripts):
    """Why no transcript has the passage's numbers right, or ``None``; a passage without a number has none wrong."""
    from .quality import normalize_words, word_spacing_equivalence
    transcripts = [text for text in transcripts if isinstance(text, str) and text.strip()]
    words = normalize_words(expected_text)
    if any(normalize_words(text) == words or word_spacing_equivalence(expected_text, text) for text in transcripts):
        return None
    if not transcripts or not has_numbers(expected_text) or any(says_numbers(expected_text, text) for text in transcripts):
        return None
    return f"{described(expected_text)} heard as {' / '.join(dict.fromkeys(map(described, transcripts)))}"


def number_equivalence(expected_text, transcript):
    """The same words and the same numbers, written differently ("zero point zero five", "0.05"), or ``None``."""
    from .quality import normalize_words

    def canonical(text):
        # "T-2", "RG-59" and "RG59" are a letter and a number, not a minus sign.
        text = re.sub(r"(?<=[^\W\d_])-?(?=\d)", " ", text)
        words, position = [], 0
        for value, required, start, end, *_ in numbers(text):
            if required:
                between = text[position:start]
                # "eighteen twenty six" and "nineteen oh five" are how 1826 and 1905 are said.
                pair = (words and not between.strip() and re.fullmatch(r"#[1-9]\d", words[-1])
                        and re.fullmatch(r"\d\d", value))
                if pair:
                    words[-1] += value
                else:
                    words += [*normalize_words(between), f"#{value}"]
                position = end
        return [*words, *normalize_words(text[position:])]

    transcript, expected_text = (unicodedata.normalize("NFKC", text) for text in (transcript, expected_text))
    heard = {tuple(canonical(form)): form for form in _forms(transcript)}
    for form in _forms(expected_text):
        words = tuple(canonical(form))
        if any(word.startswith("#") for word in words) and words in heard:
            return {"method": f"same_numbers_v{VERSION}", "expected": form, "transcript": heard[words]}
    return None
