"""Reject a take whose chosen pronunciation came out with its syllables rearranged.

A confirmed pronunciation reaches the engine as phonemes, but Drama 3 does not
always follow them: a name read ``M AH0 R EH1 N D R AH0`` (muh-REN-druh) can
come out as "MARN-eh-druh". The recognizer hears that difference ("Marendra"
against "Marnedra"), but every word-level check accepts both: Double Metaphone ignores
vowels, so both spellings reduce to the same consonants.

This check compares the *shape* of the chosen reading with the shape of what
was heard for that word: how many consonants come before, between and after
its vowels. A recognizer spelling a name differently keeps the shape
(``Marendra``, ``Morendra`` and ``Marindra`` all have one consonant, a vowel,
one consonant, a vowel, three consonants and a vowel), while the misreading
moves a consonant across a vowel (``Marnedra``: one, two, two). The take is rejected
only when the heard word has the same number of vowel groups and the same
number of consonants as the reading but they sit differently. Anything else
(a heard word with other consonants, a dropped syllable, a dictionary word in
its place) is left to the ordinary checks, which already decided the take.

Only person-chosen CMU readings are checked (``pronunciation`` controls with
``cmu_arpabet``), one word at a time; respellings and multi-word readings are
not. It runs on chapter speech that otherwise passed verification.
"""

from __future__ import annotations

from pathlib import Path
import re
import time

NAME_SHAPE_VERSION = 3  # 2: a possessive heard as a name ending in s (``Marendras``); 3: a final consonant + "le" is "-ul"
REASON = "pronunciation_mismatch"
_VOWELS = frozenset("aeiou")
_DIGRAPHS = ("th", "sh", "ch", "ph", "wh", "gh", "ck")
_POSSESSIVE = re.compile(r"['’]s$")
# A consonant + "le" ending (tuple, table, ankle; tuples, tupled) is one syllable said "-ul": its "e" is silent.
_SYLLABIC_LE = re.compile(r"(?<=[b-df-hj-np-tv-xz])le([sd]?)$")
SWEEP_FILENAME = "name-shape-sweep.json"
# 2: best-effort choices are swept too (every acceptance is read again once).
# 3: a best-effort choice is also retired when a chosen name is missing from
#    it (``misread(require_heard=True)``). (A partial replay of history is a
#    history echo, retired where its history is known: ``history_echo``.)
# 4: every take in use with a chosen reading is also heard by its phonemes
#    (``name_phonemes``), once, when the phoneme model is present.
SWEEP_POLICY = 4
_STRETCH = 40  # words: a longer differing stretch is not a misheard name
_MTIME_SLACK = 120  # seconds: an acceptance written while a sweep ran is read by the next one


def _clusters(units):
    """Consonant counts before, between and after each run of vowels: ``[1, 1, 2, 0]``."""
    clusters, run, after_vowel = [], 0, False
    for unit in units:
        if unit is None:  # a vowel
            if not after_vowel:
                clusters.append(run)
                run = 0
            after_vowel = True
        else:
            run += unit
            after_vowel = False
    clusters.append(run)
    return clusters


def reading_shape(phonemes):
    """The shape of a CMU reading: vowels carry a stress digit, everything else is one consonant."""
    from ..performance_plan import phoneme_symbols
    phones = phoneme_symbols(phonemes)  # boundary marks are not sounds
    return _clusters([None if phone[-1:].isdigit() else 1 for phone in phones])


def spelling_shape(word):
    """The shape of a heard spelling, reading English letter groups as one sound each.

    A final consonant + "le" is read as its sound, "-ul" (``tuple`` is
    too-pul, not tu-pl-e), so a correct ``T UW1 P AH0 L`` heard as "tuple"
    keeps its shape.
    """
    letters = _SYLLABIC_LE.sub(r"el\1", re.sub(r"[^a-z]", "", word.lower()))
    units, index = [], 0
    while index < len(letters):
        letter = letters[index]
        following = letters[index + 1] if index + 1 < len(letters) else ""
        if letter in _VOWELS or (letter == "y" and following not in _VOWELS):
            units.append(None)
        elif letters[index:index + 2] in _DIGRAPHS:
            units.append(1)
            index += 1
        elif letter == "h" and units and units[-1] is not None:
            pass  # A breathy "h" after a consonant (dh, nh, kh) adds no consonant of its own.
        elif index and letters[index - 1] == letter:
            pass  # A doubled letter is one sound.
        else:
            units.append(2 if letter == "x" else 1)
        index += 1
    return _clusters(units)


def rearranged(phonemes, heard):
    """Whether ``heard`` has the reading's vowels and consonants but in other places."""
    expected, actual = reading_shape(phonemes), spelling_shape(heard)
    return len(expected) == len(actual) and sum(expected) == sum(actual) and expected != actual


def _readings(performance):
    """Person-chosen one-word CMU readings of a passage: ``[(control, phonemes)]``."""
    from .quality import normalize_words
    found = []
    for control in (performance or {}).get("controls", []):
        if (control.get("kind") != "pronunciation" or control.get("alphabet") != "cmu_arpabet"
                or len(normalize_words(control.get("text") or "")) != 1):
            continue
        phonemes = control["phonemes"].strip()
        if _POSSESSIVE.search(control["text"]):
            # The reading of a possessive ends in its "s" sound; the name itself is the rest.
            phonemes = re.sub(r"\s+[SZ]$", "", phonemes)
        found.append((control, phonemes))
    return found


def reading_key(phonemes):
    """One chosen reading, whatever its group and boundary marks and spacing: ``S EH2 N EH1 D R AH0``."""
    from ..performance_plan import phoneme_symbols
    return " ".join(phoneme_symbols(phonemes))


def chosen_readings(performance):
    """Keys of the passage's person-chosen one-word CMU readings (possessives share the name's key)."""
    return {reading_key(phonemes) for _, phonemes in _readings(performance)}


def _heard(expected_text, transcript, performance):
    """``[(control, phonemes, heard)]`` per chosen reading: ``heard`` is the word heard in its place.

    ``heard`` is ``True`` when the recognizer wrote the word as written,
    ``None`` when nothing in the transcript can be placed against it.
    """
    from difflib import SequenceMatcher
    from .close_match import _alignment
    from .quality import normalize_words
    readings = _readings(performance)
    if not readings or not isinstance(transcript, str) or not transcript.strip():
        return []
    expected, heard = normalize_words(expected_text), normalize_words(transcript)
    if not heard:
        return []
    # Matching runs come from difflib; only the differing stretch around a
    # name is aligned word by word, so long paragraphs stay cheap.
    opcodes = SequenceMatcher(None, expected, heard, autojunk=False).get_opcodes()
    found = []
    for control, phonemes in readings:
        index = len(normalize_words(expected_text[:control["start"]]))
        opcode = next((item for item in opcodes if item[1] <= index < item[2]), None)
        if opcode is not None and opcode[0] == "equal":
            found.append((control, phonemes, True))
            continue
        if opcode is None or opcode[0] != "replace" or opcode[2] - opcode[1] > _STRETCH or opcode[4] - opcode[3] > _STRETCH:
            found.append((control, phonemes, None))
            continue
        _, first, last, heard_first, heard_last = opcode
        change = next((item for item in _alignment(expected[first:last], heard[heard_first:heard_last])
                       if item["expected_start"] <= index - first < item["expected_end"]), None)
        if (change is None or change["operation"] in {"equal", "deleted", "added"}
                or change["expected_end"] - change["expected_start"] != 1 or not change["actual"]):
            found.append((control, phonemes, None))
            continue
        found.append((control, phonemes, "".join(change["actual"])))
    return found


def _compared(control, phonemes, heard):
    """``(phonemes, word)`` to compare for one heard word.

    A possessive heard with its own ``'s`` compares the name itself. One heard
    otherwise (``Marendras``: the recognizer wrote the
    possessive as a name ending in its "s" sound) compares the whole reading,
    possessive sound included, with the whole heard word.
    """
    if _POSSESSIVE.search(control["text"]) and not _POSSESSIVE.search(heard):
        return control["phonemes"].strip(), heard
    return phonemes, _POSSESSIVE.sub("", heard)


def check(expected_text, transcript, performance):
    """``[{"text", "heard", "expected_shape", "heard_shape"}]`` for every chosen reading heard rearranged."""
    found = []
    for control, phonemes, heard in _heard(expected_text, transcript, performance):
        if not isinstance(heard, str):
            continue
        phonemes, word = _compared(control, phonemes, heard)
        if rearranged(phonemes, word):
            found.append({"text": control["text"], "heard": heard,
                          "expected_shape": reading_shape(phonemes), "heard_shape": spelling_shape(word)})
    return found


def heard_right(expected_text, transcript, performance):
    """Keys of the chosen readings this take was heard saying in their own shape.

    A word written exactly as in the text, or spelled another way with the
    reading's shape (``Morendra`` for ``Marendra``), counts; a rearranged,
    missing or unplaceable word does not. Chapter history uses these takes as
    examples of the reading (``continuity.ChapterContinuity.takes``).
    """
    right = set()
    for control, phonemes, heard in _heard(expected_text, transcript, performance):
        if heard is True:
            right.add(reading_key(phonemes))
        elif isinstance(heard, str):
            compared, word = _compared(control, phonemes, heard)
            if spelling_shape(word) == reading_shape(compared):
                right.add(reading_key(phonemes))
    return right


def apply(report, expected_text, performance, *, purpose="speech"):
    """Fail a passed chapter-speech report whose chosen readings were heard rearranged; the report."""
    if purpose != "speech" or report.get("passed") is not True or performance is None:
        return report
    transcript = report.get("verified_transcript") or report.get("transcript")
    found = check(expected_text, transcript, performance)
    if not found:
        return report
    return {**report, "passed": False, "reasons": [REASON],
            "name_shape": {"version": NAME_SHAPE_VERSION, "words": found,
                           "passed_method": report.get("text_confirmation_method")},
            "text_confirmation_method": None}


def describe(report):
    """``Marendra heard as Marnedra`` for a rejected report, or ``""``."""
    words = (report.get("name_shape") or {}).get("words") or []
    found = "; ".join(f"{item['text']} heard as {item['heard']}" for item in words)
    if not found:
        from .name_phonemes import describe as by_phonemes
        found = by_phonemes((report.get("name_phonemes") or {}).get("words"))
    return found


def misread(record, *, require_heard=False, directory=None):
    """``Marendra heard as Marnedra`` when a take misread a chosen reading, else ``""``.

    Judged from its saved transcript as well as its report: a take verified
    by a path that once skipped this check carries no rejection reason, yet
    must never be published either. With ``require_heard`` (a take accepted
    without ordinary word verification: a learned spelling, a skipped word, a
    resolver's vote or a best-effort choice) a chosen reading that cannot be
    placed in the transcript at all, or a take with no transcript, counts too
    (``Marendra not heard``): a take that dropped or replaced the name says it
    no better than one that rearranged it. A different spelling in the name's
    place is still left to ``check``, as in ordinary verification. Given the
    take's ``directory``, a name the transcript cannot place is heard by its
    phonemes instead (``name_phonemes``): said as chosen, it was not dropped.
    A take whose chosen readings cannot be read is reported, never passed.
    """
    report = record.get("report") if isinstance(record, dict) else None
    if not isinstance(report, dict):
        return ""
    if REASON in (report.get("reasons") or []):
        return describe(report) or "a chosen pronunciation heard rearranged"
    request = record.get("request")
    if not isinstance(request, dict):
        return ""
    try:
        from .performance_runtime import verification_options
        performance = verification_options(request).get("performance")
    except (ValueError, KeyError, TypeError):
        import json
        return ("its chosen pronunciations could not be checked"
                if '"cmu_arpabet"' in json.dumps(request, ensure_ascii=False) else "")
    readings = _readings(performance)
    if not readings:
        return ""
    expected = report.get("expected_text")
    if not expected:  # older records: the passage's own text
        from .clip_repair_contract import logical_text
        try:
            expected = logical_text(request)
        except (KeyError, TypeError, ValueError):
            expected = ""
    transcript = report.get("verified_transcript") or report.get("transcript")
    found = [f"{item['text']} heard as {item['heard']}" for item in check(expected, transcript, performance) or []]
    if require_heard and not found:
        heard = _heard(expected, transcript, performance)
        if not heard:  # no transcript to place them in
            missing = list(range(len(readings)))
        else:
            missing = [index for index, (_, _, word) in enumerate(heard) if word is None]
        if missing and directory is not None:
            from .name_phonemes import judge
            verdicts = judge(record, directory)
            if verdicts and len(verdicts) == len(readings):
                missing = [index for index in missing if not verdicts[index]["ok"]]
        found = [f"{readings[index][0]['text']} not heard" for index in missing]
    return "; ".join(found)


def retire_misread(work):
    """Retire every take in use whose chosen reading was heard rearranged; their take folders.

    Takes accepted before this check existed are found from their saved
    transcripts (no recognition runs), so the passages render again under the
    check. So are best-effort choices: a take that misreads a name a person
    chose the pronunciation of is never published. A take a person chose or
    marked good is kept: a person already decided it.
    """
    from .common import read_json, write_json
    from .performance_runtime import verification_options
    from .take_feedback import load
    from .take_review import retire_acceptance
    work = Path(work)
    clips = work / "clips"
    if not clips.is_dir() or clips.is_symlink():
        return []
    good = {entry.get("audio_sha256") for entry in load(work)["takes"].values() if entry.get("verdict") == "good"}
    # Takes accepted under this check passed it already; only acceptances
    # written since the last sweep (by any renderer) are read again.
    marker = work / SWEEP_FILENAME
    saved = read_json(marker) if marker.is_file() and not marker.is_symlink() else {}
    from . import name_phonemes
    phonemes = name_phonemes.STRICTNESS if name_phonemes.available() else None
    since = (saved.get("checked_through", 0) if saved.get("version") == NAME_SHAPE_VERSION
             and saved.get("policy") == SWEEP_POLICY and saved.get("phonemes") == phonemes else 0)
    started = time.time()
    retired = []
    for path in sorted([*clips.glob("*/accepted.json"), *clips.glob("*/parts/*/accepted.json")]):
        if path.is_symlink() or not path.is_file() or path.stat().st_mtime < since - _MTIME_SLACK:
            continue
        data = path.read_bytes()
        if b'"cmu_arpabet"' not in data and b'"exhaustion_selection"' not in data:
            continue
        record = read_json(path)
        if not isinstance(record, dict) or not isinstance(record.get("report"), dict):
            continue
        report, metadata = record["report"], record.get("engine_metadata") or {}
        if (report.get("passed") is not True or "manual_selection" in metadata
                or record.get("audio_sha256") in good or not isinstance(record.get("request"), dict)
                or record["request"].get("kind") not in {"speech", "paragraph_speech", "speech_recovery_part"}):
            continue
        try:
            performance = verification_options(record["request"]).get("performance")
        except (ValueError, KeyError, TypeError):
            continue
        found = check(report.get("expected_text") or "", report.get("verified_transcript") or report.get("transcript"),
                      performance)
        evidence = {"reason": REASON, "version": NAME_SHAPE_VERSION, "words": found}
        if not found and "exhaustion_selection" in metadata:
            # A best-effort choice already failed ordinary verification: it
            # must still say every chosen name.
            missing = misread(record, require_heard=True, directory=path.parent)
            if missing:
                evidence = {"reason": REASON, "version": NAME_SHAPE_VERSION, "missing": missing}
                found = True
        if not found and phonemes is not None:
            verdicts = name_phonemes.judge(record, path.parent)
            if verdicts and not all(verdict["ok"] for verdict in verdicts):
                evidence = {"reason": REASON, "version": NAME_SHAPE_VERSION, "phonemes": verdicts}
                found = True
        if found:
            retire_acceptance(path.parent, record, "name-shape", evidence)
            retired.append(path.parent)
    if phonemes is not None:
        name_phonemes.flush(work)
    write_json(marker, {"version": NAME_SHAPE_VERSION, "policy": SWEEP_POLICY, "phonemes": phonemes,
                        "checked_through": started})
    return retired
