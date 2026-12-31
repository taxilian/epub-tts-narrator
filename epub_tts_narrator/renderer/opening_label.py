"""A line's short opening label is sent to Drama 3 with a full stop for its colon.

"Key Information: You can renew…" lost its first two words in most takes that
heard an earlier line opening with the same label: the model takes the label
as already said. Sent as "Key Information. You can renew…", on the line and
on the earlier lines it hears, the label was kept in every measured take
(``DRAMA3_SAMPLING.md``, 2026-12-31).

This changes only what the model is sent, composed last
(``engines.HistorySynthesis``). The book's text, what verification expects and
a request's identity keep the colon, so a take made before this stays the
line's take; a take's codes file records the words it was really sent.
"""

import re

MAX_CHARACTERS = 40
MAX_WORDS = 3

_PHONEMES = r"<\|phoneme_start\|>[^<>]*<\|phoneme_end\|>"
# A turn's start, its speaker and delivery tags, then words up to a colon with
# more words after it. Punctuation inside means a sentence, not a label.
_OPENING = re.compile(
    r"((?:\A|<\|speaker:\d+\|>)\s*(?:\[[^\]\n]*\]\s*|<(?:whisper|slow)>\s*)*)"
    rf"((?:{_PHONEMES}|[^:.,;!?\[\]<>\n])+):(?=[^\S\n]+\S)")


def _is_label(words):
    plain = re.sub(_PHONEMES, "name", words).strip()
    # Single letters and digits spell a code ("Question T 5 A 0 5"); they are not words of a sentence.
    named = [word for word in re.findall(r"[^\W_]+(?:['’-][^\W_]+)*", plain) if len(word) > 1]
    return (any(char.isalnum() for char in plain) and len(plain) <= MAX_CHARACTERS and len(named) <= MAX_WORDS)


def with_full_stops(text):
    """``text`` (one or more speaker-tagged turns) with each turn's opening label ended by a full stop."""
    return _OPENING.sub(
        lambda match: f"{match[1]}{match[2].rstrip()}." if _is_label(match[2]) else match[0], text)


def as_sent(text, history):
    """The composed request's line and history turns as Drama 3 is sent them."""
    return with_full_stops(text), [(with_full_stops(words), codes) for words, codes in history]


def left_out(expected_text, transcripts):
    """The passage's opening label when no transcript has any word of it, or ``None``.

    A label heard in part, or as another word, is not left out: names are
    often misheard, and that is judged elsewhere.
    """
    match = _OPENING.match(expected_text)
    transcripts = [text for text in transcripts if isinstance(text, str) and text.strip()]
    if match is None or not _is_label(match[2]) or not transcripts:
        return None
    from .close_match import _alignment
    from .quality import normalize_words
    label = normalize_words(match[2])
    expected = normalize_words(expected_text)[:400]
    if not label or expected[:len(label)] != label:
        return None
    for transcript in transcripts:
        changes = _alignment(expected, normalize_words(transcript)[:400])
        if any(change["expected_start"] < len(label) and change["operation"] != "deleted"
               for change in changes if change["expected"]):
            return None
    return match[2].strip()
