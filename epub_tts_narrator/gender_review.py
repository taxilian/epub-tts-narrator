"""Rerunning ``analyze BOOK`` checks each character's gender against the book and fixes wrong voice descriptions.

A voice is designed from its description, which begins with the gender
("Male, ..."). Each character's given gender is checked against paragraphs
that mention them (``rerun_review_prompts.GENDER_CHECK``: the gender the text
shows, with an exact quote), and a person's character notes
(``renderer/character_notes``, gender) win over the model. A wrong gender is
fixed in the description at once when the character has no voice yet, so the
voice is designed right. When a voice already exists the fix cannot change
it: the mismatch is shown and, in a terminal or the run shell, the
description may be fixed for the next recast ([F] fix the description /
[L] leave it; the run shell shows the description before and after,
``rerun_review_tui.GenderScreen``); without a terminal it is listed. Publication goes through the
``voice-profiles`` revision scope with backups (audition bindings follow). A save refused while a book
is in use (``BookBusy``) goes to ``analyze``'s wait/retry/skip question, and a retry keeps the answers
already given in this run instead of asking again. [L] is remembered beside the book (``gender-review.json``,
by voice, its description and the gender the check found), so a later rerun does not ask again until one of
them changes.
Answers are cached in the book's request cache.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

from .names import mentions, names_of
from .voice_gender import GENDERS, voice_gender, with_gender  # noqa: F401  (with_gender: used below)

# This process's answers to "fix the description?", so a retried save does not ask again.
_ANSWERS = {}
BATCH = 25
KEPT_FILENAME = "gender-review.json"


def _kept_key(voice_id, description, wanted):
    from .digests import text_digest
    return f"{voice_id}:{wanted}:{text_digest(description)}"


def kept(directory):
    """The answers a person gave "leave it" to: kept keys (``_kept_key``)."""
    file = Path(directory) / KEPT_FILENAME
    if not file.is_file() or file.is_symlink():
        return set()
    return {key for key in json.loads(file.read_text(encoding="utf-8")).get("left", []) if isinstance(key, str)}


def keep(directory, voice_id, description, wanted):
    """Remember that a person left this voice's description as it is."""
    from .analysis_revision import update_book_file
    key = _kept_key(voice_id, description, wanted)

    def change(record):
        return dict(record, left=sorted(set(record.get("left", [])) | {key}))
    update_book_file(directory, KEPT_FILENAME, change, default={"version": 1, "left": []})


given_gender = voice_gender


def check_genders(document, requests, rows, *, workers=1):
    """``{character_id: (gender, quote)}`` the text shows, for ``rows`` (cast characters)."""
    from .narrator_read import _item_row, _numbers, _parallel, _render_blocks, _unwrap
    from .batching import batches as request_batches, request_chars
    from .quote_evidence import ELSEWHERE, verify_item_quote
    from .rerun_review_prompts import GENDER_CHECK, GENDER_REVIEW_VERSION
    voices = {voice["id"]: voice for voice in document["cast"]["voices"]}
    numbers = _numbers(document["source"])
    items = []
    for index, row in enumerate(rows, 1):
        found = mentions(document["source"]["blocks"], names_of(row), limit=4)
        if not found:
            continue
        items.append({"id": f"g{index}", "who": "|".join([row["name"], ";".join(row.get("aliases", [])),
                                                         given_gender(voices[row["voice_id"]]["description"])]),
                      "text": _render_blocks(found, numbers), "_row": row, "_blocks": {numbers[b["id"]]: b for b in found}})
    batches = request_batches(items, count=BATCH, chars=request_chars(requests, GENDER_CHECK, {"mode": "gender_review", "v": GENDER_REVIEW_VERSION}))

    def run(batch):
        payload = {"mode": "gender_review", "v": GENDER_REVIEW_VERSION,
                   "items": [{key: value for key, value in item.items() if not key.startswith("_")} for item in batch]}
        by_id = {item["id"]: item for item in batch}
        # A quote must come from the item's own paragraphs; one shown only for another item makes it unsure.
        request = {number: block for item in batch for number, block in item["_blocks"].items()}

        def validate(response):
            answers = _unwrap(response.get("r")) if isinstance(response, dict) else None
            if not isinstance(answers, list):
                raise ValueError('response must be {"r":[[item_id,gender,N,quote]]}')
            result = {}
            for answer in answers:
                answer = _item_row(answer, "g")
                if not (isinstance(answer, list) and answer and answer[0] in by_id):
                    raise ValueError("each answer must start with an item id from the request")
                if answer[1:2] == ["?"]:
                    result[answer[0]] = None
                    continue
                if len(answer) < 4 or answer[1] not in GENDERS:
                    raise ValueError(f'{answer[0]}: give [item_id,"Male"|"Female"|"Androgynous",N,quote] or [item_id,"?"]')
                found = verify_item_quote(answer[3], by_id[answer[0]]["_blocks"], request, prefer=answer[2])
                if found is None:
                    raise ValueError(f"{answer[0]}: the quote must be exact text from a paragraph shown in this item")
                if found == ELSEWHERE:
                    result[answer[0]] = None
                    continue
                result[answer[0]] = (answer[1], found["quote"])
            missing = sorted(set(by_id) - set(result))
            if missing:
                raise ValueError("missing answers for items: " + ", ".join(missing[:20]))
            return result
        return requests.run(GENDER_CHECK, payload, validate)
    answers = {}
    for result in _parallel(run, batches, workers):
        answers.update(result)
    return {item["_row"]["id"]: answers[item["id"]] for item in items if answers.get(item["id"])}


def _decide(row, description, current, wanted, why):
    """"f" or "l": on the run shell's own screen when one is open, else on the line."""
    from .rerun_questions import decide, gender_view
    return decide("GenderScreen", gender_view(row, description, current, wanted, why, with_gender(description, wanted)),
                  "[F] fix the description now (used when you recast) / [L] leave it: ", "fl")


def review_genders(directory, config, config_path, client_factory, progress, *, interactive=None, recheck_cache=None,
                   notes=None):
    """``analyze BOOK``: fix voice descriptions whose gender the book (or a person's notes) contradicts."""
    from .analysis_progress import analysis_cache_directory
    from .analysis_revision import publish, read_for_revision
    from .cast_review import _renderer_context
    from .pipeline import CachedRequests
    from .renderer.character_notes import _gender
    from .renderer.character_merge_command import _voice_state
    directory = Path(directory).resolve()
    interactive = (sys.stdin.isatty() and sys.stdout.isatty()) if interactive is None else interactive
    document, _, receipt = read_for_revision(directory)
    rows = document["cast"]["characters"]
    if not rows:
        return False
    if not config["provider"]["model"]:
        raise ValueError("Rerunning analyze checks the cast's genders; set provider.model in epub-tts-narrator.toml, "
                         "or select a TOML file with --config")
    context = _renderer_context(directory, config_path)
    person_notes = context["notes"] if context else {}
    voices = {voice["id"]: voice for voice in document["cast"]["voices"]}
    settings = config["analysis"]
    client = client_factory(config["provider"])
    print(f"Checking the gender of {len(rows)} character(s) against the book with {client.model} at "
          f"{client.base_url}; passages naming them will be sent to this endpoint.", file=sys.stderr)
    requests = CachedRequests(client, recheck_cache or analysis_cache_directory(directory, settings["cache_dir"]),
                              repair_attempts=settings["repair_attempts"],
                              max_request_chars=settings["max_request_chars"], progress=progress)
    from .series_notes_prompts import noted_requests
    shown = check_genders(document, noted_requests(requests, notes), rows,
                          workers=min(5, settings["attribution_workers"]))
    fixes = {}
    for row in rows:
        voice = voices[row["voice_id"]]
        current = given_gender(voice["description"])
        wanted = {"female": "Female", "male": "Male"}.get(_gender((person_notes.get(row["voice_id"]) or {}).get("gender", "")))
        why = "your notes say so" if wanted else ""
        if not wanted and row["id"] in shown:
            wanted, quote = shown[row["id"]]
            why = f"the book says: “{quote}”"
        if not wanted or wanted == current:
            continue
        state = _voice_state(context["store"], row["voice_id"])[0] if context else "own"
        message = (f"Gender check: {row['name']}'s voice description reads {current or 'no gender'}, but "
                   f"{why} ({wanted}).")
        if state == "none":
            print(message + " Fixed in the description; the voice will be designed with it.")
            fixes[voice["id"]] = with_gender(voice["description"], wanted)
            continue
        print(message + " A voice already exists, so recast it (cast BOOK) to change how it sounds.")
        if _kept_key(voice["id"], voice["description"], wanted) in kept(directory):
            continue  # a person left it as it is
        if not interactive:
            continue
        # A save refused while a book is in use runs this check again: the answer already given stands.
        key = (str(directory), voice["id"], voice["description"], wanted)
        if key not in _ANSWERS:
            from .analysis_revision import refuse_before_asking
            refuse_before_asking([directory], "voice-profiles", action=f"fixing {row['name']}'s voice description")
            _ANSWERS[key] = _decide(row, voice["description"], current, wanted, why)
            if _ANSWERS[key] == "l":
                keep(directory, voice["id"], voice["description"], wanted)
        if _ANSWERS[key] == "f":
            fixes[voice["id"]] = with_gender(voice["description"], wanted)
    if not fixes:
        print("Gender check: every character's voice description agrees with the book.")
        return False
    revised = json.loads(json.dumps(document))
    for voice in revised["cast"]["voices"]:
        if voice["id"] in fixes:
            voice["description"] = fixes[voice["id"]]
    # The audition records and scripts are rebound to the corrected cast when it is published.
    publish({directory: revised}, "voice-profiles", receipt, progress=print, label="gender check")
    print(f"Gender check: {len(fixes)} voice description(s) corrected.")
    return True
