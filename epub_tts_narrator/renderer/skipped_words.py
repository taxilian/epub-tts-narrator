"""A run of the passage's words that no recognizer heard: the take skipped them.

A listener who does not follow the text cannot tell that "The station licensee
is responsible" was left out of a line that otherwise sounds fine, so a take
that skips words is never a best-effort choice (``acceptance_gate.unsaid``).

Only words missing altogether count. A word heard as another word, a name
written differently or across other word breaks, a unit written as its symbol
and a vocal sound ("oh") are not skipped, and one word alone is left to the
chooser: recognizers often leave a small word out. Numbers are compared digit
for digit by ``spoken_numbers``, so they are not looked at here.
"""

from __future__ import annotations

MIN_RUN = 2
MIN_LETTERS = 5  # "of the" alone is no phrase a listener misses.


def _counted(words):
    """The positions of the ``words`` that are compared here."""
    from .close_match import _ignorable, _number
    from .quality import _NUMBER_COMPONENTS
    return [index for index, word in enumerate(words)
            if not _ignorable(word) and not _number(word) and word not in _NUMBER_COMPONENTS]


def _unheard(expected, heard):
    """The positions in ``expected`` of words that ``heard`` has nothing for."""
    from .close_match import _alignment
    start = 0
    while start < min(len(expected), len(heard)) and expected[start] == heard[start]:
        start += 1
    end = 0
    while end < min(len(expected), len(heard)) - start and expected[-1 - end] == heard[-1 - end]:
        end += 1
    missing, gap, said = set(), [], []

    def close():
        # Words heard in the gap stand for as many letters of the passage's.
        letters = sum(len(expected[index]) for index in gap)
        if len(gap) - len(said) >= MIN_RUN and sum(map(len, said)) < letters / 2:
            missing.update(gap)
        gap.clear()
        said.clear()

    for change in _alignment(expected[start:len(expected) - end], heard[start:len(heard) - end]):
        if change["operation"] in {"equal", "near"}:
            close()
            continue
        gap.extend(range(start + change["expected_start"], start + change["expected_end"]))
        said.extend(change["actual"])
    close()
    return missing


def skipped_run(expected_text, transcripts):
    """The longest run of the passage's words that is in none of ``transcripts``, or ``None``."""
    from epub_tts_narrator.technical_speech import spelled_forms
    from .quality import normalize_words

    def compared(text):
        words = normalize_words(text)
        return [words[index] for index in _counted(words)]

    transcripts = [text for text in transcripts if isinstance(text, str) and text.strip()]
    if not transcripts:
        return None
    found = None
    for form in spelled_forms(expected_text):
        words = normalize_words(form)
        places = _counted(words)
        expected = [words[index] for index in places]
        missing = set(range(len(expected)))
        for transcript in transcripts:
            missing &= min((_unheard(expected, compared(heard)) for heard in spelled_forms(transcript)), key=len)
            if not missing:
                return None
        runs, run = [], []
        for index in range(len(expected) + 1):
            if index in missing:
                run.append(index)
            elif run:
                runs.append(run)
                run = []
        runs = [run for run in runs if len(run) >= MIN_RUN and sum(len(expected[index]) for index in run) >= MIN_LETTERS]
        if not runs:
            return None
        if found is None:
            longest = max(runs, key=len)
            found = " ".join(words[places[longest[0]]:places[longest[-1]] + 1])
    return found
