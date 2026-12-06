"""Experimental "narrator read" analysis: one sequential prep read, then markup.

A human narrator reads the book in order keeping a running cast list, then marks
up the script. This module does the same with few, terse requests:

1. prep: sequential chapter-aligned windows; the model returns only ledger
   deltas (new characters, aliases, voice quotes, merges, questions).
2. merge check: one batched yes/no check of merges made during prep.
3. markup: parallel chapter groups; the model labels locally detected
   quotation IDs with ledger IDs (plus rare explicit-anchor spans).
4. verify: one batched check of unresolved labels and labels that disagree
   with an explicit speech tag, with wider context.
5. voices: batched terse voice design for non-inherited voices.

Code owns source text, offsets, IDs, segments and validation; every response is
cached by CachedRequests, so rerunning replays completed calls without model
requests. Book text is untrusted data in every prompt. Remaining uncertainty
stays unresolved for the human speaker menu; nothing falls back to the narrator.
"""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import re
import threading
import time

from .narrator_ledger import (EFFECT_PRESETS, IDENTITY_CHANGES, apply_delta, character, contextual_series_evidence, exact_quote, ledger_id, main_narrator, merge, merge_refused, narration_owners,
                              name_index, new_ledger, recheck_aliases, render, tag_character, undo_merge, _clean, _norm)
from .direction_policy import VERSION as DIRECTION_POLICY
from .narrator_prompts import (HINTS, MARKUP, MERGE_CHECK, PREP, SERIES_CHECK, SERIES_NAME_CHECK, VERIFY, VERIFY_TIEBREAK, VOICE,
                               VERSION as PROMPT_VERSION)
from .performance_plan import DELIVERY_TAGS, VOCAL_SOUNDS
from .italic_speech import split_span
from .provider import OutputTruncatedError
from .quote_spans import _NOT_NAMES, quote_spans, spans_by_block
from .speech_cues import REASON as CUE_REASON, SCOPED_TONES, line_cues, speakers, tone_direction
from .speech_traits import ACCENT_FREE, accent_words, validate_speech_traits

VERSION = 1
STRATEGY = "narrator_read"
PREP_WINDOW_CHARS = 48000
MARKUP_CHARS = 30000
VERIFY_BATCH = 25
VOICE_BATCH = 40
CONTEXT_BEFORE = 800
CONTEXT_AFTER = 1500
MARKER_OPEN, MARKER_CLOSE = "‹", "›"
HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
STAGES = ("prep", "identity_check", "markup", "verify", "voices", "performance")
# Which operator notes each request mode receives: cast notes steer the ledger
# and identity checks, attribution notes steer markup and verification.
CAST_HINT_MODES = frozenset({"narrator_prep", "narrator_merge_check", "narrator_alias_check",
                             "narrator_duplicate_check", "narrator_series_check", "narrator_series_name_check"})
ATTRIBUTION_HINT_MODES = frozenset({"narrator_markup", "narrator_verify", "narrator_verify_tiebreak"})
# Request mode -> the topics of a person's series notes it receives (``series_notes``, SERIES_NOTES.md §5).
SERIES_NOTE_TOPICS = {
    # The prep read marks where a voice changes (a disguise a person's notes describe): "voices" reach it.
    "narrator_prep": ("cast", "narration", "voices"),
    "narrator_merge_check": ("cast",), "narrator_alias_check": ("cast",), "narrator_duplicate_check": ("cast",),
    "narrator_series_check": ("cast",), "narrator_series_name_check": ("cast",), "name_review_nominate": ("cast",), "name_review_check": ("cast",),
    "narrator_markup": ("speakers", "delivery"),
    "narrator_verify": ("speakers",), "narrator_verify_tiebreak": ("speakers",),
    "narrator_voices": ("cast", "voices"),
}
# Modes whose notes say how the book is performed rather than what it means.
PERFORMANCE_NOTE_MODES = frozenset({"narrator_voices"})


def settings_notes(settings):
    """The narrator read's notes from ``[analysis]`` settings, combined as the
    consensus pipeline combines them: cast review plus reconciliation notes for
    the cast, attribution review notes (else cast review notes) for attribution."""
    cast_review = settings.get("cast_review_notes") or ""
    cast = "\n".join(note for note in [cast_review, *(settings.get("cast_reconciliation_notes") or [])] if note)
    return {"cast_notes": cast, "attribution_notes": settings.get("attribution_review_notes") or cast_review}


def series_note_modes(notes):
    """Request mode -> a person's series notes (``[(text, topics)]``) for the modes whose topics they meet."""
    found = {}
    for mode, topics in SERIES_NOTE_TOPICS.items():
        text = "\n".join(text.strip() for text, note_topics in notes or () if set(topics) & set(note_topics))
        if text.strip():
            found[mode] = text
    return found


def hint_modes(cast_notes="", attribution_notes=""):
    """Request mode -> operator notes, for the modes whose notes are non-empty."""
    hints = {}
    for modes, notes in ((CAST_HINT_MODES, cast_notes), (ATTRIBUTION_HINT_MODES, attribution_notes)):
        if not isinstance(notes, str):
            raise ValueError("Narrator-read notes must be strings")
        if notes.strip():
            hints.update(dict.fromkeys(modes, notes.strip()))
    return hints


class Meter:
    """The narrator read's request gate: adds operator notes, and accounts
    requests per stage from provider usage reports (numbers only)."""

    def __init__(self, client, hints=None, series_notes=None):
        self.hints = dict(hints or {})
        self.series_notes = dict(series_notes or {})
        self.lock = threading.Lock()
        self.local = threading.local()
        self.stats = {stage: {"logical_requests": 0, "provider_calls": 0, "prompt_tokens": 0,
                              "completion_tokens": 0, "reasoning_tokens": 0, "cached_tokens": 0,
                              "usage_missing": 0, "provider_seconds": 0.0, "request_bytes": 0,
                              "response_bytes": 0, "wall_seconds": 0.0} for stage in STAGES}
        self.client = client
        # Calls made outside meter.run (the shared inline-performance review runs in
        # its own worker threads) are attributed to this stage while it is set.
        self.default_stage = None
        self.previous = getattr(client, "usage_observer", None)
        if hasattr(client, "usage_observer"):
            client.usage_observer = self.observe
        if hasattr(client, "include_usage"):
            client.include_usage = True

    def close(self):
        if hasattr(self.client, "usage_observer"):
            self.client.usage_observer = self.previous

    def observe(self, record):
        stage = getattr(self.local, "stage", None) or self.default_stage
        if self.previous is not None:
            try:
                self.previous(record)
            except Exception:
                pass
        if stage not in self.stats:
            return
        with self.lock:
            row = self.stats[stage]
            row["provider_calls"] += 1
            for key in ("prompt_tokens", "completion_tokens", "reasoning_tokens", "cached_tokens"):
                if type(record.get(key)) is int:
                    row[key] += record[key]
            if record.get("prompt_tokens") is None:
                row["usage_missing"] += 1
            row["provider_seconds"] += float(record.get("elapsed_seconds") or 0)
            row["request_bytes"] += int(record.get("request_bytes") or 0)
            row["response_bytes"] += int(record.get("response_bytes") or 0)

    def run(self, requests, stage, system, payload, validate):
        self.local.stage = stage
        try:
            with self.lock:
                self.stats[stage]["logical_requests"] += 1
            hint = self.hints.get(payload.get("mode"))
            if hint:
                system, payload = system + HINTS, {**payload, "hints": hint}
            notes = self.series_notes.get(payload.get("mode"))
            if notes:
                from .series_notes_prompts import KNOWLEDGE, PERFORMANCE, with_notes
                system, payload = with_notes(system, payload, notes, framing=(
                    PERFORMANCE if payload.get("mode") in PERFORMANCE_NOTE_MODES else KNOWLEDGE))
            return requests.run(system, payload, validate)
        finally:
            self.local.stage = None

    def timed(self, stage, seconds):
        with self.lock:
            self.stats[stage]["wall_seconds"] += seconds

    def summary(self):
        total = {key: sum(row[key] for row in self.stats.values()) for key in next(iter(self.stats.values()))}
        return {"stages": deepcopy(self.stats), "total": total}


def _numbers(source):
    return {block["id"]: index for index, block in enumerate(source["blocks"], 1)}


def _render_blocks(blocks, numbers, spans=None):
    lines = []
    for block in blocks:
        text = block["text"]
        for span in reversed((spans or {}).get(block["id"], [])):
            text = text[:span["start"]] + f"{MARKER_OPEN}{span['id']}{MARKER_CLOSE}" + text[span["start"]:]
        lines.append(f"{numbers[block['id']]}|{text}")
    return "\n".join(lines)


def _context(blocks, limit, *, tail):
    text, size = [], 0
    for block in (reversed(blocks) if tail else blocks):
        text.append(block["text"])
        size += len(block["text"])
        if size >= limit:
            break
    joined = "\n".join(reversed(text) if tail else text)
    return joined[-limit:] if tail else joined[:limit]


def chapter_groups(source, limit):
    """Group whole chapters up to ``limit`` characters; split only oversized chapters."""
    chapters = []
    for block in source["blocks"]:
        if not chapters or chapters[-1][0]["chapter_id"] != block["chapter_id"]:
            chapters.append([])
        chapters[-1].append(block)
    groups, current, size = [], [], 0
    for chapter in chapters:
        length = sum(len(block["text"]) for block in chapter)
        if length > limit:
            if current:
                groups.append(current)
                current, size = [], 0
            part, part_size = [], 0
            for block in chapter:
                if part and part_size + len(block["text"]) > limit:
                    groups.append(part)
                    part, part_size = [], 0
                part.append(block)
                part_size += len(block["text"])
            if part:
                groups.append(part)
            continue
        if current and size + length > limit:
            groups.append(current)
            current, size = [], 0
        current.extend(chapter)
        size += length
    if current:
        groups.append(current)
    return groups


def _parallel(function, items, workers):
    if workers <= 1 or len(items) <= 1:
        return [function(item) for item in items]
    with ThreadPoolExecutor(max_workers=min(workers, len(items))) as executor:
        futures = [executor.submit(function, item) for item in items]
        return [future.result() for future in futures]


def _is(value, options):
    """Type-safe membership: unexpected lists or objects are simply not members."""
    return isinstance(value, str) and value in options


def _unwrap(rows):
    """Accept one redundant nesting level: [[[...], [...]]] -> [[...], [...]]."""
    if (isinstance(rows, list) and len(rows) == 1 and isinstance(rows[0], list) and rows[0]
            and all(isinstance(item, list) for item in rows[0])):
        return rows[0]
    return rows


def _item_row(row, prefix):
    """Normalize a batched answer row's item ID: 3 or "3" means prefix + "3"."""
    if isinstance(row, list) and row and (type(row[0]) is int or (isinstance(row[0], str) and row[0].strip().isdigit())):
        return [f"{prefix}{int(row[0])}", *row[1:]]
    return row


_COMMON = frozenset("""about after also back been from have into just like more only over says said that their
them then they this very what when where which while with would your character book series""".split())


def _words(text):
    return re.findall(r"\w+", (text or "").casefold())


def _cast_line(row):
    return "|".join([row["id"], row["name"], ";".join(row["aliases"]), row["sex"], row["note"]])


# ---------------------------------------------------------------------------
# Pass 1: sequential prep read

def prep_read(source, requests, meter, ledger, *, window_chars=PREP_WINDOW_CHARS, progress=lambda message: None):
    blocks = {block["id"]: block["text"] for block in source["blocks"]}
    numbers = _numbers(source)
    windows = chapter_groups(source, window_chars)
    progress(f"Narrator read: preparing the cast in {len(windows)} sequential window(s)")

    def read(ledger, window):
        cast_text, prior_text = render(ledger)
        payload = {"mode": "narrator_prep", "v": PROMPT_VERSION, "cast": cast_text,
                   "text": _render_blocks(window, numbers)}
        if prior_text:
            payload["prior"] = prior_text
        window_numbers = {numbers[block["id"]]: block["id"] for block in window}

        def validate(response, ledger=ledger, window_numbers=window_numbers):
            return apply_delta(ledger, response, blocks, window_numbers)

        try:
            return meter.run(requests, "prep", PREP, payload, validate)
        except OutputTruncatedError:
            if len(window) < 2:
                raise
            # A runaway reply: read the two halves in order instead, as markup does.
            middle = len(window) // 2
            progress(f"Narrator read: prep output was cut off; reading {len(window)} paragraphs in two halves")
            return read(read(ledger, window[:middle]), window[middle:])

    for index, window in enumerate(windows, 1):
        ledger = read(ledger, window)
        seen = sum(1 for row in ledger["characters"] if row["series"] is None or row["seen"])
        progress(f"Narrator read: prep window {index}/{len(windows)} complete; {seen} character(s) in the ledger")
    return recheck_aliases(ledger), len(windows)


def _entry_names(row):
    from .character_merge import name_key
    return {name_key(name) for name in [row["name"], *row["aliases"]] if name.strip()}


def check_merges(source, requests, meter, ledger, *, workers=1, progress=lambda message: None, kept_apart=()):
    """One batched yes/no check of prep merges; rejected or uncertain merges are split back.

    ``kept_apart`` (``cast_review.apart_names``): names a person kept apart in this series; a merge joining
    them is split back without asking.
    """
    from .cast_review import apart_by_name
    applied = [row for row in ledger["merges"] if row["status"] == "applied"]
    # A merge into an entry that was itself merged later (A into B, then B into C)
    # is covered by the later merge's check; only merges whose result still
    # exists as an entry are checked.
    superseded = [row for row in applied if character(ledger, row["into"]) is None
                  or not any(item["id"] == row["from"] for item in character(ledger, row["into"])["merged"])]
    applied = [row for row in applied if row not in superseded]
    refused = []
    for row in applied:
        target = character(ledger, row["into"])
        snapshot = next(item for item in target["merged"] if item["id"] == row["from"])
        rest = dict(target, aliases=[alias for alias in target["aliases"]
                                     if alias not in {snapshot["name"], *snapshot["aliases"]}])
        if kept_apart and apart_by_name(_entry_names(snapshot), _entry_names(rest), kept_apart):
            refused.append(row)
    for row in refused:
        ledger = undo_merge(ledger, row["from"], row["into"])
    applied = [row for row in applied if row not in refused]
    kept_outcomes = [{"from": row["from"], "into": row["into"], "verdict": "kept_apart"} for row in refused]
    if not applied:
        return ledger, kept_outcomes + [{"from": row["from"], "into": row["into"], "verdict": "superseded"}
                                        for row in superseded]
    numbers = _numbers(source)
    positions = {block["id"]: index for index, block in enumerate(source["blocks"])}
    items = []
    for index, row in enumerate(applied, 1):
        target = character(ledger, row["into"])
        snapshot = next(item for item in target["merged"] if item["id"] == row["from"])
        target_view = dict(target, aliases=[alias for alias in target["aliases"]
                                            if alias not in {snapshot["name"], *snapshot["aliases"]}])
        wanted = {row["evidence"]["block_id"], *(value for value in (snapshot["first"], target["first"]) if value)}
        selected = set()
        for block_id in wanted:
            position = positions[block_id]
            selected.update(range(max(0, position - 1), min(len(source["blocks"]), position + 2)))
        context = [source["blocks"][position] for position in sorted(selected)]
        items.append({"id": f"m{index}", "a": _cast_line(snapshot), "b": _cast_line(target_view),
                      "evidence": [numbers[row["evidence"]["block_id"]], row["evidence"]["quote"]],
                      "text": _render_blocks(context, numbers), "_merge": row})
    progress(f"Narrator read: checking {len(items)} merge(s) found during prep")
    verdicts = {}
    batches = [items[start:start + VERIFY_BATCH] for start in range(0, len(items), VERIFY_BATCH)]

    def run(batch):
        payload = {"mode": "narrator_merge_check", "v": PROMPT_VERSION,
                   "items": [{key: value for key, value in item.items() if not key.startswith("_")} for item in batch]}
        expected = {item["id"] for item in batch}

        def validate(response):
            rows = _unwrap(response.get("r")) if isinstance(response, dict) else None
            if not isinstance(rows, list):
                raise ValueError('response must be {"r":[[item_id,"y"|"n"|"?"]]}')
            result = {}
            for row in rows:
                row = _item_row(row, "m")
                if isinstance(row, list) and len(row) >= 2 and _is(row[0], expected) and _is(row[1], {"y", "n", "?"}):
                    result[row[0]] = row[1]
            missing = sorted(expected - set(result))
            if missing:
                raise ValueError(f"missing or invalid verdicts for items: {', '.join(missing[:20])}")
            return result

        return meter.run(requests, "identity_check", MERGE_CHECK, payload, validate)

    for result in _parallel(run, batches, workers):
        verdicts.update(result)
    outcomes = []
    for item in items:
        row, verdict = item["_merge"], verdicts[item["id"]]
        outcomes.append({"from": row["from"], "into": row["into"], "verdict": verdict})
        if verdict != "y":
            ledger = undo_merge(ledger, row["from"], row["into"])
    outcomes += [{"from": row["from"], "into": row["into"], "verdict": "superseded"} for row in superseded]
    return ledger, kept_outcomes + outcomes


def alias_conflicts(source, ledger, *, limit=2):
    """Aliases that may name a different person: a separate capitalized name (not a
    part or shortening of the main name) that appears in a paragraph together with
    the main name. Returns [(entry_id, alias, blocks)]."""
    found = []
    for row in ledger["characters"]:
        if row["series"] is not None and not row["seen"]:
            continue
        main_words = _norm(row["name"]).split()
        if not main_words:
            continue
        for alias in row["aliases"]:
            words = alias.split()
            if not words or not all(word[:1].isupper() for word in words):
                continue
            key = _norm(alias)
            if not key or any(word.startswith(part) or part.startswith(word)
                              for word in main_words for part in key.split()):
                continue
            name_pattern = re.compile(r"\b" + re.escape(row["name"].split()[0]) + r"\b")
            alias_pattern = re.compile(r"\b" + re.escape(alias) + r"\b")
            blocks = [block for block in source["blocks"]
                      if name_pattern.search(block["text"]) and alias_pattern.search(block["text"])][:limit]
            if blocks:
                found.append((row["id"], alias, blocks))
    return found


def check_aliases(source, requests, meter, ledger, *, workers=1, progress=lambda message: None):
    """Batched same-person check for suspicious aliases; split an alias off on "n"."""
    conflicts = alias_conflicts(source, ledger)
    if not conflicts:
        return ledger, []
    numbers = _numbers(source)
    items = []
    for index, (entry_id, alias, blocks) in enumerate(conflicts, 1):
        row = character(ledger, entry_id)
        items.append({"id": f"m{index}", "a": f"{alias}|(given as an alias)", "b": _cast_line(row),
                      "text": _render_blocks(blocks, numbers), "_conflict": (entry_id, alias)})
    progress(f"Narrator read: checking {len(items)} alias(es) that may name a different person")
    batches = [items[start:start + VERIFY_BATCH] for start in range(0, len(items), VERIFY_BATCH)]

    def run(batch):
        payload = {"mode": "narrator_alias_check", "v": PROMPT_VERSION,
                   "items": [{key: value for key, value in item.items() if not key.startswith("_")} for item in batch]}
        expected = {item["id"] for item in batch}

        def validate(response):
            rows = _unwrap(response.get("r")) if isinstance(response, dict) else None
            if not isinstance(rows, list):
                raise ValueError('response must be {"r":[[item_id,"y"|"n"|"?"]]}')
            result = {}
            for row in rows:
                row = _item_row(row, "m")
                if isinstance(row, list) and len(row) >= 2 and _is(row[0], expected) and _is(row[1], {"y", "n", "?"}):
                    result[row[0]] = row[1]
            missing = sorted(expected - set(result))
            if missing:
                raise ValueError(f"missing or invalid verdicts for items: {', '.join(missing[:20])}")
            return result

        return meter.run(requests, "identity_check", MERGE_CHECK, payload, validate)

    verdicts = {}
    for result in _parallel(run, batches, workers):
        verdicts.update(result)
    ledger = deepcopy(ledger)
    outcomes = []
    for item in items:
        entry_id, alias = item["_conflict"]
        verdict = verdicts[item["id"]]
        outcomes.append({"entry": entry_id, "alias": alias, "verdict": verdict})
        if verdict != "n":
            continue
        row = character(ledger, entry_id)
        row["aliases"] = [value for value in row["aliases"] if value != alias]
        prior = [other for other in ledger["characters"] if other["series"] is not None and not other["seen"]
                 and _norm(alias) in {_norm(other["name"]), *map(_norm, other["aliases"])}]
        if len(prior) == 1:
            prior[0]["seen"] = True        # provisional; the series check confirms it
        else:
            ledger["characters"].append({"id": str(ledger["next"]), "name": alias, "aliases": [], "sex": "?",
                                         "note": f"Distinct from {row['name']}.", "first": None,
                                         "voice": [], "series": None, "series_evidence": [], "seen": True,
                                         "merged": [], "changes": []})
            ledger["next"] += 1
    return ledger, outcomes


def duplicate_candidates(ledger):
    """Pairs of active entries whose names overlap (shared name, shared first
    name, or one name contained in the other): a name only nominates a check.

    Returns (from_id, into_id) with ``into`` preferring the prior-book entry, then
    the earlier entry. Two different prior-book characters are never paired.
    """
    active = [row for row in ledger["characters"] if row["series"] is None or row["seen"]]
    pairs = []
    for left_index, left in enumerate(active):
        for right in active[left_index + 1:]:
            if left["series"] and right["series"] and left["series"] != right["series"]:
                continue
            left_names = {_norm(name) for name in [left["name"], *left["aliases"]]} - {""}
            right_names = {_norm(name) for name in [right["name"], *right["aliases"]]} - {""}
            first_word = ({name.split()[0] for name in left_names if " " in name} & right_names
                          or {name.split()[0] for name in right_names if " " in name} & left_names)
            # One name's words all inside the other's ("Andurs" / "Captain Andurs").
            contained = any(set(a.split()) < set(b.split()) or set(b.split()) < set(a.split())
                            for a in left_names for b in right_names)
            if not (left_names & right_names or first_word or contained):
                continue
            into, source = ((left, right) if left["series"] or not right["series"] and int(left["id"]) < int(right["id"])
                            else (right, left))
            if source.get("voice_of") and not into.get("voice_of"):
                into, source = source, into  # a changed voice's entry keeps its place
            if merge_refused(source, into):
                continue
            pairs.append((source["id"], into["id"]))
    return pairs


def described_candidates(source, ledger):
    """Pairs of a new entry and an earlier book's character whose earlier description uses the new
    entry's name ("Draven" for the earlier "Charter scion", described "Draven; silver magistrate"):
    a returning character the earlier book listed under a description. A name only nominates the
    same-person check. The name must be a personal name (every word capitalized and never written in
    lowercase in the book) that no earlier character goes by, so "Wes's father" never pairs Wes.

    Returns (from_id, into_id) with ``into`` the earlier character, seen in this book or not.
    """
    lowercase = {word for block in source["blocks"] for word in re.findall(r"\b[a-z][\w'’-]*", block["text"])}
    earlier_names = {_norm(name) for row in ledger["characters"] if row["series"] is not None
                     for name in [row["name"], *row["aliases"]]}
    pairs = []
    for row in ledger["characters"]:
        if row["series"] is not None or not row["seen"] or row.get("voice_of"):
            continue
        words = re.findall(r"[^\W\d_][\w'’-]*", row["name"])
        if (not words or not all(word[:1].isupper() and word.casefold() not in lowercase for word in words)
                or _norm(row["name"]) in earlier_names):
            continue
        pattern = re.compile(r"\b" + r"\W+".join(re.escape(word) for word in words) + r"\b")
        for other in ledger["characters"]:
            if other["series"] is not None and pattern.search(other.get("prior_note") or ""):
                pairs.append((row["id"], other["id"]))
    return pairs


def check_duplicates(source, requests, meter, ledger, labels, extras, spans=(), *, workers=1,
                     progress=lambda message: None, kept_apart=()):
    """Batched same-person check for name-overlapping entries, and for a new entry an earlier
    character's description names (``described_candidates``); merge only on "y". Entries carrying
    names a person kept apart (``kept_apart``) are not asked about."""
    from .cast_review import apart_by_name
    candidates = duplicate_candidates(ledger)
    candidates += [pair for pair in described_candidates(source, ledger)
                   if pair not in candidates and pair[::-1] not in candidates]
    pairs = [pair for pair in candidates if not (kept_apart and apart_by_name(
        _entry_names(character(ledger, pair[0])), _entry_names(character(ledger, pair[1])), kept_apart))]
    if not pairs:
        return ledger, labels, extras, []
    numbers = _numbers(source)
    by_id = {block["id"]: block for block in source["blocks"]}
    spoken = {}
    for span in spans:
        who = labels.get(span["id"], {}).get("who", ("",))
        if who[0] == "char":
            spoken.setdefault(who[1], [])
            if span["block_id"] not in spoken[who[1]]:
                spoken[who[1]].append(span["block_id"])
    items = []
    for index, (from_id, into_id) in enumerate(pairs, 1):
        context = []
        for identifier in (from_id, into_id):
            row = character(ledger, identifier)
            names = [name for name in [row["name"], *row["aliases"]] if name]
            pattern = re.compile(r"\b(?:" + "|".join(re.escape(name) for name in names) + r")\b")
            hits = [block for block in source["blocks"] if pattern.search(block["text"])][:2]
            hits += [by_id[block_id] for block_id in spoken.get(identifier, [])[:2]]
            context.extend(block for block in hits if block not in context)
        # Paragraphs naming both entries: two names in one scene usually mean two people.
        first_names = []
        for identifier in (from_id, into_id):
            row = character(ledger, identifier)
            first_names.append(re.compile(r"\b" + re.escape(row["name"]) + r"\b"))
        together = [block for block in source["blocks"]
                    if all(pattern.search(block["text"]) for pattern in first_names)][:2]
        context.extend(block for block in together if block not in context)
        context.sort(key=lambda block: numbers[block["id"]])
        items.append({"id": f"m{index}", "a": _cast_line(character(ledger, from_id)),
                      "b": _cast_line(character(ledger, into_id)), "text": _render_blocks(context, numbers),
                      "_pair": (from_id, into_id)})
    progress(f"Narrator read: checking {len(items)} possible duplicate character entr(y/ies)")
    batches = [items[start:start + VERIFY_BATCH] for start in range(0, len(items), VERIFY_BATCH)]

    def run(batch):
        payload = {"mode": "narrator_duplicate_check", "v": PROMPT_VERSION,
                   "items": [{key: value for key, value in item.items() if not key.startswith("_")} for item in batch]}
        expected = {item["id"] for item in batch}

        def validate(response):
            rows = _unwrap(response.get("r")) if isinstance(response, dict) else None
            if not isinstance(rows, list):
                raise ValueError('response must be {"r":[[item_id,"y"|"n"|"?"]]}')
            result = {}
            for row in rows:
                row = _item_row(row, "m")
                if isinstance(row, list) and len(row) >= 2 and _is(row[0], expected) and _is(row[1], {"y", "n", "?"}):
                    result[row[0]] = row[1]
            missing = sorted(expected - set(result))
            if missing:
                raise ValueError(f"missing or invalid verdicts for items: {', '.join(missing[:20])}")
            return result

        return meter.run(requests, "identity_check", MERGE_CHECK, payload, validate)

    verdicts = {}
    for result in _parallel(run, batches, workers):
        verdicts.update(result)
    ledger, labels, extras = deepcopy(ledger), deepcopy(labels), deepcopy(extras)
    outcomes, renamed = [], {}
    for item in items:
        from_id, into_id = item["_pair"]
        from_id, into_id = renamed.get(from_id, from_id), renamed.get(into_id, into_id)
        verdict = verdicts[item["id"]]
        outcomes.append({"from": from_id, "into": into_id, "verdict": verdict})
        if verdict == "n" and character(ledger, from_id) is not None and character(ledger, into_id) is not None:
            # Two people: drop any alias that is the other person's own name.
            left, right = character(ledger, from_id), character(ledger, into_id)
            for owner, other in ((left, right), (right, left)):
                owner["aliases"] = [alias for alias in owner["aliases"] if _norm(alias) != _norm(other["name"])]
        if verdict != "y" or from_id == into_id or character(ledger, from_id) is None or character(ledger, into_id) is None:
            continue
        if character(ledger, from_id)["series"] not in (None, character(ledger, into_id)["series"]):
            continue    # an entry that already took one earlier character in never joins another
        if merge_refused(character(ledger, from_id), character(ledger, into_id)):
            continue
        merge(ledger, from_id, into_id, None)
        ledger["merges"][-1]["status"] = "applied_after_duplicate_check"
        renamed = {key: (into_id if value == from_id else value) for key, value in renamed.items()}
        renamed[from_id] = into_id
    if renamed:
        def remap(who):
            if who[0] == "char":
                return ("char", renamed.get(who[1], who[1]))
            if who[0] in {"unresolved", "multi"}:
                values = list(dict.fromkeys(renamed.get(value, value) for value in who[1]))
                if who[0] == "multi" and len(values) < 2:
                    return ("char", values[0])
                return (who[0], values)
            return who
        for item in [*labels.values(), *extras]:
            item["who"] = remap(item["who"])
    return ledger, labels, extras, outcomes


def own_name_words(source, ledger, row):
    """Words of ``row``'s multi-word main name that name it alone: no other entry's name or alias
    has the word and the book never writes it in lowercase ("John" of John Malcolm, never "The"
    of The Stag Lord or a "Malcolm" two entries share)."""
    words = re.findall(r"[^\W\d_][\w'’-]*", row["name"])
    if len(words) < 2:
        return []
    others = {word for other in ledger["characters"] if other["id"] != row["id"]
              for name in [other["name"], *other["aliases"]] for word in _norm(name).split()}
    lowercase = {word for block in source["blocks"] for word in re.findall(r"\b[a-z][\w'’-]*", block["text"])}
    return [word for word in words if word[:1].isupper() and word.casefold() not in lowercase
            and _norm(word) not in others]


def check_series(source, requests, meter, ledger, labels=None, spans=(), *, workers=1, only=None,
                 progress=lambda message: None):
    """Confirm every returning series character seen in this book.

    One batched check per 25 characters replaces the consensus jury: "y" needs an
    exact quote beyond the bare name and authorizes voice reuse; "n" makes the
    entry a new character of this book (and an advisory issue); "?" leaves the
    series link to the conservative name rule and human review. Each item shows
    the paragraphs naming the character by its own names first (its main name, or
    a word of it no one else has), then those found through other aliases. A
    character still unsure after the wider look that goes by its earlier name,
    which no other earlier character has, is asked once more as a same-name
    question (``SERIES_NAME_CHECK``): a shared name with text that does not
    contradict the earlier description is the returning character, still only
    with an exact quote beyond the name. ``only`` limits the check to those
    ledger IDs (characters given lines after the first check).
    """
    targets = [row for row in ledger["characters"] if row["series"] is not None and row["seen"]
               and (only is None or row["id"] in only)]
    if not targets:
        return ledger, []
    ledger = deepcopy(ledger)
    targets = [character(ledger, row["id"]) for row in targets]
    numbers = _numbers(source)
    by_id = {block["id"]: block for block in source["blocks"]}
    spoken = {}
    for span in spans:
        who = (labels or {}).get(span["id"], {}).get("who", ("",))
        for identifier in ([who[1]] if who[0] == "char" else who[1] if who[0] == "multi" else []):
            spoken.setdefault(identifier, [])
            if span["block_id"] not in spoken[identifier]:
                spoken[identifier].append(span["block_id"])

    def name_pattern(names):
        return re.compile(r"\b(?:" + "|".join(re.escape(name) for name in names) + r")\b") if names else None

    def evidence_blocks(row, *, mentions, lines, same_name=False):
        """Paragraphs naming the character and lines it speaks, those that share the
        most words with the earlier description first (then in book order). Paragraphs
        naming it by its own names come before those found only through other aliases,
        which may be another person's ("Dad" in a chapter another character tells)."""
        own = [row["name"], *own_name_words(source, ledger, row)] if row["name"] else []
        names = own if same_name else [name for name in [*own, *row["aliases"]] if name]
        own_pattern, pattern = name_pattern(own), name_pattern(names)
        name_words = {word for name in [row["name"], *row["aliases"]] for word in _words(name)}
        described = {word for word in _words(row.get("prior_note", row["note"]))
                     if len(word) > 3 and word not in name_words and word not in _COMMON}

        def ranked(blocks):
            return sorted(blocks, key=lambda block: (-len(described & set(_words(block["text"]))),
                                                     numbers[block["id"]]))

        hits = [block for block in source["blocks"] if pattern is not None and pattern.search(block["text"])]
        named = [block for block in hits if own_pattern is not None and own_pattern.search(block["text"])]
        hits = (ranked(named) + ranked([block for block in hits if block not in named]))[:mentions]
        hits += [block for block in ranked([by_id[block_id] for block_id in spoken.get(row["id"], [])])
                 if block not in hits][:lines]
        if not hits and row["first"]:
            hits = [by_id[row["first"]]]
        return sorted(hits, key=lambda block: numbers[block["id"]])

    def items_for(rows, *, mentions, lines, same_name=False):
        items = []
        for index, row in enumerate(rows, 1):
            hits = evidence_blocks(row, mentions=mentions, lines=lines, same_name=same_name)
            note = row.get("prior_note", row["note"])
            if row.get("known"):
                note = f"{note}; a listener's notes: {row['known']}"
            prior = "|".join([row["name"], ";".join(row["aliases"]), note])
            items.append({"id": f"p{index}", "prior": prior, "text": _render_blocks(hits, numbers),
                          "_row": row["id"], "_numbers": {numbers[block["id"]]: block["id"] for block in hits}})
        return items

    def runner(mode, prompt):
        def run(batch):
            payload = {"mode": mode, "v": PROMPT_VERSION,
                       "items": [{key: value for key, value in item.items() if not key.startswith("_")} for item in batch]}
            expected = {item["id"]: item for item in batch}

            def validate(response):
                rows = _unwrap(response.get("r")) if isinstance(response, dict) else None
                if not isinstance(rows, list):
                    raise ValueError('response must be {"r":[[item_id,"y",N,quote],[item_id,"n"],[item_id,"?"]]}')
                result = {}
                for row in rows:
                    row = _item_row(row, "p")
                    if not isinstance(row, list) or len(row) < 2 or not _is(row[0], expected) or not _is(row[1], {"y", "n", "?"}):
                        continue
                    verdict, evidence = row[1], None
                    if verdict == "y":
                        shown = expected[row[0]]["_numbers"]
                        named = shown.get(row[2]) if len(row) > 3 and type(row[2]) is int else None
                        quote = row[3] if len(row) > 3 else None
                        # The named paragraph first, then any other paragraph shown in the item.
                        for block_id in dict.fromkeys([named, *shown.values()]) if quote is not None else ():
                            exact = exact_quote(quote, by_id[block_id]["text"]) if block_id else None
                            if exact:
                                evidence = {"block_id": block_id, "quote": exact}
                                break
                        else:
                            verdict = "?"
                    result[row[0]] = (verdict, evidence)
                missing = sorted(set(expected) - set(result))
                if missing:
                    raise ValueError(f"missing or invalid verdicts for items: {', '.join(missing[:20])}")
                return result

            return meter.run(requests, "identity_check", prompt, payload, validate)
        return run

    def ask(rows, *, mentions, lines, same_name=False):
        items = items_for(rows, mentions=mentions, lines=lines, same_name=same_name)
        batches = [items[start:start + VERIFY_BATCH] for start in range(0, len(items), VERIFY_BATCH)]
        run = (runner("narrator_series_name_check", SERIES_NAME_CHECK) if same_name
               else runner("narrator_series_check", SERIES_CHECK))
        verdicts = {}
        for result in _parallel(run, batches, workers):
            verdicts.update(result)
        answers = {}
        for item in items:
            verdict, evidence = verdicts[item["id"]]
            row = character(ledger, item["_row"])
            if verdict == "y" and evidence is not None:
                if evidence not in row["series_evidence"]:
                    row["series_evidence"].insert(0, evidence)
                verdict = "y" if contextual_series_evidence(row) else "?"
            answers[row["id"]] = verdict
        return answers

    def goes_by_earlier_name(row):
        """The entry still carries its earlier name, no other entry (earlier or of this book) has that
        name, and the book uses it."""
        # A this-book entry that took the earlier entry in keeps its own name; the earlier one is the snapshot's.
        earlier = next((snapshot["name"] for snapshot in row["merged"] if snapshot.get("series") == row["series"]),
                       row["name"])
        key = _norm(earlier)
        if not key or key != _norm(row["name"]):
            return False
        if any(other["id"] != row["id"] and key in {_norm(name) for name in [other["name"], *other["aliases"]]}
               for other in ledger["characters"]):
            return False
        pattern = name_pattern([row["name"]])
        return any(pattern.search(block["text"]) for block in source["blocks"])

    progress(f"Narrator read: confirming {len(targets)} returning series character(s)")
    answers = ask(targets, mentions=2, lines=2)
    unsure = [row for row in targets if answers[row["id"]] == "?"]
    if unsure:
        # One wider look: more of the paragraphs that best match the earlier description.
        progress(f"Narrator read: a wider look at {len(unsure)} unconfirmed returning character(s)")
        answers.update(ask(unsure, mentions=4, lines=4))
    same_name = [row for row in targets if answers[row["id"]] == "?" and goes_by_earlier_name(row)]
    asked_by_name = {row["id"] for row in same_name}
    if same_name:
        progress(f"Narrator read: asking about {len(same_name)} unconfirmed character(s) with an earlier character's name")
        answers.update(ask(same_name, mentions=4, lines=4, same_name=True))
    outcomes = []
    for row in targets:
        verdict = answers[row["id"]]
        outcomes.append({"id": row["id"], "series": row["series"], "verdict": verdict,
                         **({"same_name": True} if row["id"] in asked_by_name else {})})
        if verdict == "y":
            row["series_confirmed"] = True
        elif verdict == "n":
            # A different person who shares the name: a new character in this book.
            row["series"], row["series_evidence"], row["note"] = None, [], ""
            row.pop("prior_note", None)
    return ledger, outcomes


# ---------------------------------------------------------------------------
# Pass 2: parallel markup

def _parse_who(who, ledger, index):
    if type(who) is int:
        who = str(who)
    if not isinstance(who, str) or not who.strip():
        raise ValueError("who must be a cast id, '-', '?id,id' or '+Name'")
    who = who.strip()
    if who == "-":
        return ("narrator",)
    if "&" in who and not who.startswith(("+", "?")):
        # "3&7": these characters say the same words together.
        performers = []
        for token in who.split("&"):
            token = token.strip()
            row = character(ledger, token)
            resolved = row["id"] if row is not None else index.get(_norm(token)) if token else None
            if resolved and resolved not in performers:
                performers.append(resolved)
        if len(performers) >= 2:
            return ("multi", performers)
        if performers:
            return ("char", performers[0])
        raise ValueError(f"unknown speakers in {who[:60]!r}; use cast ids like '3&7'")
    if who.startswith("?") or ("," in who and not who.startswith("+")):
        # "?3,7" (or a bare "3,7") lists candidates; it never picks one.
        candidates = []
        for token in re.split(r"[,;/ ]+", who.lstrip("?")):
            token = token.strip()
            row = character(ledger, token)
            resolved = row["id"] if row is not None else index.get(_norm(token)) if token else None
            if resolved and resolved not in candidates:
                candidates.append(resolved)
        return ("unresolved", candidates)
    if who.startswith("+"):
        name = _clean(who[1:], 80)
        if not re.search(r"[^\W\d_]", name) or name.casefold() == "name":
            # "+?", "+" alone, or the prompt's own placeholder: no name to give a new speaker.
            return ("unresolved", [])
        # Same resolution as an explicit speech tag: exact name, or a first name
        # unique in the cast ("+Barry" with one "Barry Francis").
        existing = tag_character(index, name)
        return ("char", existing) if existing else ("new", name)
    row = character(ledger, who)
    if row is not None:
        return ("char", row["id"])
    resolved = index.get(_norm(who))
    if resolved:
        return ("char", resolved)
    raise ValueError(f"unknown speaker {who[:60]!r}; use a cast id from the cast list, '-', '?id,id' or '+Name'")


def _markup_validator(ledger, index, targets, blocks_by_number, block_spans):
    expected = [span["id"] for span in targets]
    expected_set = set(expected)

    def validate(response):
        if not isinstance(response, dict):
            raise ValueError("response must be an object")
        rows = _unwrap(response.get("q", []))
        if not isinstance(rows, list):
            raise ValueError('"q" must be an array of [qid, who, kind?, delivery?] arrays')
        labels, errors = {}, []
        line_notes = [[], 0]
        for row in rows:
            if not isinstance(row, list) or len(row) < 2 or type(row[0]) not in {str, int}:
                errors.append("each q entry must be [qid, who, ...]")
                continue
            # Bare numbers ("16" or 16) unambiguously name quotation q16.
            qid = str(row[0]).strip().strip(MARKER_OPEN + MARKER_CLOSE)
            if qid.isdigit():
                qid = "q" + qid
            if not _is(qid, expected_set):
                errors.append(f"{qid[:20]!r} is not a quotation id in text")
                continue
            if qid in labels:
                errors.append(f"{qid} labeled twice")
                continue
            try:
                who = _parse_who(row[1], ledger, index)
            except ValueError as error:
                errors.append(f"{qid}: {error}")
                continue
            kind = row[2] if len(row) > 2 and _is(row[2], {"t", "l"}) else None
            delivery = _clean(row[3], 80) if len(row) > 3 and isinstance(row[3], str) else ""
            quote = row[4] if len(row) > 4 and isinstance(row[4], str) and 0 < len(row[4]) <= 240 else ""
            labels[qid] = {"who": who, "kind": kind, "delivery": delivery, "quote": quote}
            # Optional changes partway through the line: [[first words, delivery], ...].
            for change in _changes(row[5]) if len(row) > 5 else ():
                note = (_parse_note([qid, "then", change[0], change[1]], expected_set, blocks_by_number)
                        if isinstance(change, list) and len(change) == 2 and isinstance(change[0], str) else None)
                if note is None:
                    line_notes[1] += 1
                else:
                    line_notes[0].append(note)
        missing = [qid for qid in expected if qid not in labels]
        if missing:
            errors.append(f"missing labels for {len(missing)} quotation id(s): {', '.join(missing[:30])}")
        if errors:
            raise ValueError("; ".join(errors[:12]))
        extras, dropped = [], 0
        for row in response.get("x", []) if isinstance(response.get("x", []), list) else []:
            try:
                number, start_text, end_text, who = row[0], row[1], row[2], row[3]
                block = blocks_by_number[number]
                text = block["text"]
                if text.count(start_text) != 1 or not end_text:
                    raise ValueError
                start = text.index(start_text)
                end = text.index(end_text, start) + len(end_text)
                if any(span["start"] < end and span["end"] > start for span in block_spans.get(block["id"], [])):
                    raise ValueError
                parsed = _parse_who(who, ledger, index)
                kind = row[4] if len(row) > 4 and _is(row[4], {"t", "l"}) else None
                # Speech the book sets in italics is cut at the roman tag between its runs
                # ("*Awaken,* the words said. *For you are the hope…*"): the narrator reads the tag.
                for low, high in split_span(block, start, end):
                    extras.append({"block_id": block["id"], "start": low, "end": high,
                                   "who": parsed, "kind": kind, "delivery": ""})
            except (ValueError, TypeError, KeyError, IndexError):
                dropped += 1
        notes, dropped_notes = line_notes
        raw_notes = _unwrap(response.get("p", []))
        for row in raw_notes if isinstance(raw_notes, list) else []:
            note = _parse_note(row, expected_set, blocks_by_number)
            if note is None:
                dropped_notes += 1
            else:
                notes.append(note)
        return {"labels": labels, "extras": extras, "dropped_extras": dropped, "notes": notes,
                "dropped_notes": dropped_notes}

    return validate


def _changes(value):
    """A line's mid-line changes as [[words, delivery], ...], also from one pair or its JSON text."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return []
    if isinstance(value, list) and len(value) == 2 and all(isinstance(item, str) for item in value):
        value = [value]
    return value if isinstance(value, list) else []


NOTE_REASON = "The source text explicitly supports this performance note."
# Directions with the standing of a line's delivery: no remove-only review.
SHIFT_REASON = "The scene changes how the line is performed from these words."
ITALIC_REASON = "The book sets these words in italics."


def _direction(value, limit=80):
    """A plain direction: brackets are engine control syntax."""
    return " ".join(re.sub(r"[\[\]<>{}]", " ", value).split())[:limit].strip() if isinstance(value, str) else ""


def prekept_direction(kind, spec):
    """Scene-read delivery changes, the book's own italics, and what the narration says
    about how a line is spoken (``speech_cues``) skip the inline review."""
    return ((kind == "delivery" and spec.get("reason") in (SHIFT_REASON, ITALIC_REASON))
            or spec.get("reason") == CUE_REASON)


def _parse_note(row, qids, blocks_by_number):
    """One terse performance note -> {"target", "kind", "raw"} in the inline-proposal shape, or None."""
    if not isinstance(row, list) or len(row) < 3 or not isinstance(row[1], str) or not isinstance(row[2], str):
        return None
    target, op, original = row[0], row[1].strip().lower(), row[2]
    if isinstance(target, str) and target.strip().lower().startswith("q"):
        qid = target.strip().strip(MARKER_OPEN + MARKER_CLOSE)
        if qid not in qids:
            return None
        target = ("q", qid)
    else:
        try:
            number = int(target)
        except (TypeError, ValueError):
            return None
        if number not in blocks_by_number:
            return None
        target = ("n", blocks_by_number[number]["id"])
    if not original:
        return None
    if op == "read":
        # A direction for the narration of paragraph N: ["N","read","tense, hushed"].
        direction = _direction(original)
        return {"target": target, "kind": "read", "raw": {"direction": direction}} if target[0] == "n" and direction else None
    if op == "then":
        # The line's delivery changes from these words on: ["q12","then","But it means","uncertain"].
        direction = _direction(row[3]) if len(row) > 3 else ""
        if target[0] != "q" or not direction:
            return None
        return {"target": target, "kind": "shift", "raw": {"original": original, "direction": direction}}
    if op == "as":
        # A per-line exception to the voice changes in effect: "normal", or one effect preset.
        value = original.strip().casefold()
        if target[0] != "q" or value not in {"normal", *EFFECT_PRESETS}:
            return None
        return {"target": target, "kind": "voice_as", "raw": {"as": value}}
    if op == "sp":
        if len(row) < 4 or not isinstance(row[3], str) or not row[3] or row[3] == original:
            return None
        note = row[4] if len(row) > 4 and isinstance(row[4], str) and row[4].strip() else "Say the normal spelling naturally."
        return {"target": target, "kind": "edit",
                "raw": {"original": original, "replacement": row[3], "reason": NOTE_REASON, "direction": note[:240]}}
    if op == "tag":
        op = "style"
    if op in DELIVERY_TAGS:
        note = row[3] if len(row) > 3 and isinstance(row[3], str) else ""
        if op == "style" and not note.strip():
            return None
        return {"target": target, "kind": "control",
                "raw": {"kind": "delivery", "tag": op, "original": original, "reason": NOTE_REASON,
                        "direction": note[:240]}}
    if op == "pause":
        if len(row) < 5 or type(row[3]) is not int or not isinstance(row[4], str):
            return None
        return {"target": target, "kind": "control",
                "raw": {"kind": "pause", "duration_ms": row[3], "position": row[4], "original": original,
                        "reason": NOTE_REASON}}
    if op in VOCAL_SOUNDS:
        if len(row) < 4 or not isinstance(row[3], str):
            return None
        return {"target": target, "kind": "control",
                "raw": {"kind": "vocalization", "sound": op, "position": row[3], "original": original,
                        "reason": NOTE_REASON}}
    return None


def markup(source, requests, meter, ledger, spans, *, policy, workers=1, group_chars=MARKUP_CHARS,
           progress=lambda message: None):
    numbers = _numbers(source)
    block_spans = spans_by_block(spans)
    groups = chapter_groups(source, group_chars)
    # The full cast, including prior-book characters not yet seen: a returning
    # character can be labeled by ID; the series check still confirms identity.
    index = name_index(ledger, include_unseen=True)
    cast_text, prior_text = render(ledger, include_questions=False)
    cast_text = "\n".join(text for text in (cast_text, prior_text) if text)
    compact_policy = {key: value for key, value in policy.items() if key in {"thoughts", "letters", "nested_quotations"}}
    positions = {block["id"]: position for position, block in enumerate(source["blocks"])}
    progress(f"Narrator read: labeling {len(spans)} quotation(s) in {len(groups)} chapter group(s)")
    done = [0]
    lock = threading.Lock()

    empty = {"labels": {}, "extras": [], "dropped_extras": 0, "notes": [], "dropped_notes": 0}

    def request(group):
        targets = [span for block in group for span in block_spans.get(block["id"], [])]
        if not targets:
            return dict(empty)
        first, last = positions[group[0]["id"]], positions[group[-1]["id"]]
        payload = {"mode": "narrator_markup", "v": PROMPT_VERSION, "cast": cast_text, "policy": compact_policy,
                   "before": _context(source["blocks"][max(0, first - 20):first], CONTEXT_BEFORE, tail=True),
                   "text": _render_blocks(group, numbers, block_spans),
                   "after": _context(source["blocks"][last + 1:last + 21], CONTEXT_AFTER, tail=False)}
        blocks_by_number = {numbers[block["id"]]: block for block in group}
        validate = _markup_validator(ledger, index, targets, blocks_by_number, block_spans)
        try:
            return meter.run(requests, "markup", MARKUP, payload, validate)
        except OutputTruncatedError:
            # An explicit output-capacity signal: split at a paragraph boundary
            # and label each half with its own neighbouring context.
            if len(group) < 2:
                raise
            with lock:
                subdivided[0] += 1
            middle = len(group) // 2
            halves = [request(group[:middle]), request(group[middle:])]
            return {"labels": {**halves[0]["labels"], **halves[1]["labels"]},
                    "extras": halves[0]["extras"] + halves[1]["extras"],
                    "dropped_extras": halves[0]["dropped_extras"] + halves[1]["dropped_extras"],
                    "notes": halves[0]["notes"] + halves[1]["notes"],
                    "dropped_notes": halves[0]["dropped_notes"] + halves[1]["dropped_notes"]}

    subdivided = [0]

    def run(group):
        result = request(group)
        with lock:
            done[0] += 1
            progress(f"Narrator read: markup {done[0]}/{len(groups)} complete")
        return result

    labels, extras, notes, dropped = {}, [], [], {"extras": 0, "notes": 0}
    for result in _parallel(run, groups, workers):
        labels.update(result["labels"])
        extras.extend(result["extras"])
        notes.extend(result["notes"])
        dropped["extras"] += result["dropped_extras"]
        dropped["notes"] += result["dropped_notes"]
    dropped["subdivided_groups"] = subdivided[0]
    return labels, extras, notes, dropped, len(groups)


def add_new_speakers(ledger, labels, extras):
    """Turn markup '+Name' speakers into ledger entries (deduplicated by name).

    Prior-book characters labeled during markup become seen (without evidence:
    the series check must still confirm them).
    """
    ledger = deepcopy(ledger)
    created = {}
    for item in [*labels.values(), *extras]:
        who = item["who"]
        for identifier in ([who[1]] if who[0] == "char" else who[1] if who[0] in {"unresolved", "multi"} else []):
            row = character(ledger, identifier)
            if row is not None and who[0] in {"char", "multi"}:
                row["seen"] = True
        if who[0] != "new":
            continue
        key = _norm(item["who"][1])
        if key not in created:
            identifier = str(ledger["next"])
            ledger["next"] += 1
            ledger["characters"].append({"id": identifier, "name": item["who"][1], "aliases": [], "sex": "?",
                                         "note": "Minor speaker added during markup.", "first": None,
                                         "voice": [], "series": None, "series_evidence": [], "seen": True,
                                         "merged": [], "changes": []})
            created[key] = identifier
        item["who"] = ("char", created[key])
    return ledger, len(created)


# ---------------------------------------------------------------------------
# Pass 3: targeted verification

SCENE_RADIUS = 30
SELF_CHECK_REASONS = frozenset({"absent_speaker", "self_address"})


def _proper_tokens(names):
    """Capitalized name words (3+ letters) that identify a character in running text."""
    return {word for name in names for word in re.findall(r"\b[A-Z][\w'-]{2,}", name)
            if word.split("'")[0] not in _NOT_NAMES}


def scene_checks(source, ledger, spans, labels, *, radius=SCENE_RADIUS):
    """Self-checks for errors that leave no local tag disagreement.

    * absent_speaker: a character is credited with a line although no name of
      theirs appears within ``radius`` paragraphs of the same chapter, while the
      text there names other speaking characters (the likely alternatives). For a
      generic speaker ("spaceport official") its name words count as its names.
    * self_address: a line calls out its own speaker's one-word name ("Killa,
      wait"; "..., Killashandra?"). Full-name introductions are not flagged.
    Returns {span_id: (reason, alternative character ids)}.
    """
    blocks = source["blocks"]
    position = {block["id"]: index for index, block in enumerate(blocks)}
    words = [set(re.findall(r"[\w'-]+", block["text"])) for block in blocks]
    words = [found | {word.casefold() for word in found} for found in words]
    speaking = {who[1] for who in (item["who"] for item in labels.values()) if who[0] == "char"}
    tokens, generic = {}, set()
    for row in ledger["characters"]:
        if row["id"] in speaking:
            tokens[row["id"]] = _proper_tokens([row["name"], *row["aliases"]])
            if not tokens[row["id"]]:
                # A generic speaker: its own descriptive words, matched in any case.
                tokens[row["id"]] = {word.casefold() for word in re.findall(r"[^\W\d_]{4,}", row["name"])}
                generic.add(row["id"])
    flagged = {}
    for span in spans:
        who = labels[span["id"]]["who"]
        if who[0] != "char" or not tokens.get(who[1]):
            continue
        label, own = who[1], tokens[who[1]]
        inner = span["text"].strip("\"“” ")
        one_word = {word for word in own if " " not in word} if label not in generic else set()
        vocative = any(re.match(rf"{re.escape(word)},\s+\S+\s+\S+", inner)
                       or re.search(rf",\s+{re.escape(word)}[.!?…]*$", inner) for word in one_word)
        index = position[span["block_id"]]
        chapter = blocks[index]["chapter_id"]
        nearby = set()
        for other in range(max(0, index - radius), min(len(blocks), index + radius + 1)):
            if blocks[other]["chapter_id"] == chapter:
                nearby |= words[other]
        named = [identifier for identifier, values in tokens.items()
                 if identifier != label and identifier not in generic and values & nearby]
        if vocative:
            flagged[span["id"]] = ("self_address", named[:4])
        elif not own & nearby and named:
            flagged[span["id"]] = ("absent_speaker", named[:4])
    return flagged


def cast_audit(cast):
    """Local cast warnings: a name that reads like a description or a copied
    field, and a name or alias shared by two characters. Advisory only."""
    warnings = []
    owners = {}
    for person in cast["characters"]:
        name = person["name"]
        if len(name.split()) > 6 or re.search(r"[|;/,]|\d", name) or name.casefold() in {"m", "f", "n", "?"}:
            warnings.append({"character_id": person["id"], "kind": "name_shape",
                             "reason": f"The character name {name[:80]!r} looks like a description or a copied field."})
        for value in {_norm(item) for item in [name, *person.get("aliases", [])]} - {""}:
            owners.setdefault(value, []).append(person)
    shared = {}
    for value, people in owners.items():
        if len({person["id"] for person in people}) > 1:
            key = tuple(dict.fromkeys(person["id"] for person in people))
            shared.setdefault(key, (people, []))[1].append(value)
    for people, values in shared.values():
        names = ", ".join(sorted({person["name"] for person in people}))
        shown = ", ".join(repr(value) for value in sorted(values))
        warnings.append({"character_id": people[0]["id"], "kind": "shared_name",
                         "reason": f"{names} share the name or alias {shown}; check that they are different people."})
    return warnings


def cast_audit_issues(warnings):
    """Analysis issues for ``cast_audit`` warnings, one per warning; a character
    with several warnings of one kind gets numbered IDs after the first."""
    issues, used = [], Counter()
    for warning in warnings:
        base = f"narrator_cast_{warning['kind']}_{warning['character_id']}"
        used[base] += 1
        issues.append({"id": base if used[base] == 1 else f"{base}_{used[base]}", "kind": "cast_audit",
                       "target": warning["character_id"], "reason": warning["reason"], "resolved": False})
    return issues


def self_check_report(verify_stats, duplicate_outcomes, warnings, unresolved, *, group_flags=()):
    """Numbers summarising what the narrator read checked and changed."""
    reasons, changed = Counter(verify_stats.get("reasons", {})), Counter(verify_stats.get("changed_by_reason", {}))
    followup = verify_stats.get("scene_followup") or {}
    reasons.update(followup.get("reasons", {}))
    changed.update(followup.get("changed_by_reason", {}))
    return {"lines_rechecked": dict(reasons), "lines_changed": dict(changed),
            "duplicate_checks": dict(Counter(outcome["verdict"] for outcome in duplicate_outcomes)),
            "cast_warnings": dict(Counter(warning["kind"] for warning in warnings)),
            **({"group_tags": dict(Counter(flag["kind"] for flag in group_flags))} if group_flags else {}),
            "unresolved_lines": unresolved}


def verification_items(source, ledger, spans, labels):
    """Lines worth a second look: unresolved; disagreeing with an explicit tag or an
    adjacent action beat; in a paragraph whose quotations got different speakers;
    or flagged by the scene self-checks (``scene_checks``)."""
    index = name_index(ledger)
    scene = scene_checks(source, ledger, spans, labels)
    by_block = {}
    for span in spans:
        by_block.setdefault(span["block_id"], []).append(span)
    mixed = {}
    for block_id, group in by_block.items():
        speakers = [labels[span["id"]]["who"][1] for span in group if labels[span["id"]]["who"][0] == "char"]
        if len(set(speakers)) > 1:
            for span in group:
                mixed[span["id"]] = list(dict.fromkeys(speakers))
    items = []
    for span in spans:
        who = labels[span["id"]]["who"]
        if who[0] == "multi":
            continue
        label = who[1] if who[0] == "char" else None
        tagged = tag_character(index, span["tag"]["name"]) if span["tag"] and span["tag"]["name"] else None
        beat = tag_character(index, span["beat"]) if span.get("beat") else None
        if who[0] == "unresolved":
            options = list(dict.fromkeys([*who[1], *(value for value in (tagged, beat) if value)]))
            items.append({"span": span, "reason": "unresolved", "options": options})
        elif tagged and label != tagged:
            items.append({"span": span, "reason": "tag_disagreement",
                          "options": list(dict.fromkeys([tagged, *([label] if label else [])]))})
        elif beat and label and label != beat:
            items.append({"span": span, "reason": "beat_disagreement", "options": [label, beat]})
        elif span["id"] in mixed and label:
            options = list(dict.fromkeys([label, *mixed[span["id"]], *([beat] if beat else [])]))
            items.append({"span": span, "reason": "mixed_paragraph", "options": options})
        elif span["id"] in scene and label:
            reason, alternatives = scene[span["id"]]
            items.append({"span": span, "reason": reason, "options": list(dict.fromkeys([label, *alternatives]))})
    return items


def scene_followups(source, spans, labels, corrections, checked, *, radius=15):
    """After a correction X -> Y, re-check other X lines in the same scene (same chapter,
    within ``radius`` paragraphs): one confusion usually affects a whole exchange."""
    positions = {block["id"]: position for position, block in enumerate(source["blocks"])}
    chapter_of = {block["id"]: block["chapter_id"] for block in source["blocks"]}
    items, queued = [], set()
    for span_id, before, after in corrections:
        anchor = next(span for span in spans if span["id"] == span_id)
        center = positions[anchor["block_id"]]
        for span in spans:
            if span["id"] in checked or span["id"] in queued:
                continue
            if (chapter_of[span["block_id"]] == chapter_of[anchor["block_id"]]
                    and abs(positions[span["block_id"]] - center) <= radius
                    and labels[span["id"]]["who"] == ("char", before)):
                items.append({"span": span, "reason": "scene_followup", "options": [before, after]})
                queued.add(span["id"])
    return items


def verify(source, requests, meter, ledger, spans, labels, *, workers=1, progress=lambda message: None):
    items = verification_items(source, ledger, spans, labels)
    labels, stats = _verify_items(source, requests, meter, ledger, spans, labels, items,
                                  workers=workers, progress=progress)
    corrections = stats.pop("corrections")
    # Lines the verifier was unsure about stay eligible for the scene follow-up.
    decided = {item["span"]["id"] for item in items if labels[item["span"]["id"]].get("decided")}
    followups = scene_followups(source, spans, labels, corrections, decided)
    if followups:
        labels, second = _verify_items(source, requests, meter, ledger, spans, labels, followups,
                                       workers=workers, progress=progress)
        second.pop("corrections")
        stats["scene_followup"] = second
    return labels, stats


def _verify_items(source, requests, meter, ledger, spans, labels, items, *, workers=1, progress=lambda message: None):
    if not items:
        return labels, {"items": 0, "resolved": 0, "changed": 0, "unresolved": 0, "tie_breaks": 0, "corrections": []}
    numbers = _numbers(source)
    positions = {block["id"]: position for position, block in enumerate(source["blocks"])}
    block_spans = spans_by_block(spans)
    progress(f"Narrator read: verifying {len(items)} uncertain or tag-disagreeing label(s)")
    chapter_of = {block["id"]: block["chapter_id"] for block in source["blocks"]}
    chapter_speakers = {}
    for span in spans:
        who = labels[span["id"]]["who"]
        if who[0] == "char":
            chapter_speakers.setdefault(chapter_of[span["block_id"]], Counter())[who[1]] += 1
    payload_items = []
    for number, item in enumerate(items, 1):
        span = item["span"]
        position = positions[span["block_id"]]
        span_chapter = chapter_of[span["block_id"]]
        context = [block for block in source["blocks"][max(0, position - 2):position + 3]
                   if block["chapter_id"] == span_chapter]
        local_spans = {block["id"]: block_spans.get(block["id"], []) for block in context}
        if not item["options"]:
            # No candidates offered: the chapter's most frequent speakers.
            item["options"] = [identifier for identifier, _ in
                               chapter_speakers.get(span_chapter, Counter()).most_common(8)]
        options = item["options"]
        entry = {"id": f"i{number}", "target": span["id"],
                 "text": _render_blocks(context, numbers, local_spans),
                 "options": options,
                 "cast": "\n".join(_cast_line(character(ledger, identifier)) for identifier in options)}
        named = [value for value in ((span["tag"] or {}).get("name"), span.get("beat")) if value]
        if not named:
            # One paragraph, one speaker: an untagged quotation in a paragraph whose
            # other quotations name a single speaker is shown that name.
            beside = {value for other in block_spans.get(span["block_id"], []) if other is not span
                      for value in ((other["tag"] or {}).get("name"), other.get("beat")) if value}
            if len(beside) == 1:
                named = list(beside)
        if named:
            # The name the text itself places beside the line (speech tag or action beat).
            entry["named_beside"] = list(dict.fromkeys(named))
        payload_items.append(entry)
        item["item_id"] = f"i{number}"
    batches = [payload_items[start:start + VERIFY_BATCH] for start in range(0, len(payload_items), VERIFY_BATCH)]
    known = {row["id"] for row in ledger["characters"]}

    def outcome(item, before, verdict):
        if verdict == "-":
            return ("narrator",), True
        if verdict in item["options"]:
            return ("char", verdict), True
        if item["reason"] in SELF_CHECK_REASONS and before[0] == "char":
            # A self-check only nominates a doubt; an unsure answer keeps the
            # markup label, which was made with the whole chapter in view.
            return before, False
        return ("unresolved", item["options"]), False

    def run(batch):
        payload = {"mode": "narrator_verify", "v": PROMPT_VERSION, "items": batch}
        expected = {item["id"] for item in batch}

        def validate(response):
            rows = _unwrap(response.get("r")) if isinstance(response, dict) else None
            if not isinstance(rows, list):
                raise ValueError('response must be {"r":[[item_id,who]]}')
            result = {}
            for row in rows:
                row = _item_row(row, "i")
                if isinstance(row, list) and len(row) >= 2 and _is(row[0], expected) and type(row[1]) in {str, int}:
                    value = str(row[1]).strip()
                    result[row[0]] = (value if value in {"-", "?"} else
                                      ledger_id(value) if ledger_id(value) in known else "?")
            missing = sorted(expected - set(result))
            if missing:
                raise ValueError(f"missing verdicts for items: {', '.join(missing[:20])}")
            return result

        return meter.run(requests, "verify", VERIFY, payload, validate)

    verdicts = {}
    for result in _parallel(run, batches, workers):
        verdicts.update(result)

    entries = {entry["id"]: entry for entry in payload_items}
    tie_items, tie_outcomes = [], {}
    for item in items:
        before = labels[item["span"]["id"]]["who"]
        proposed, _ = outcome(item, before, verdicts[item["item_id"]])
        if before[0] not in {"char", "narrator"} or proposed[0] not in {"char", "narrator"} or proposed == before:
            continue
        entry = entries[item["item_id"]]
        outcomes = {"a": before, "b": proposed}
        tie_outcomes[item["item_id"]] = outcomes
        tie_item = {"id": item["item_id"], "target": entry["target"], "text": entry["text"],
                    "choices": [{"id": option, "who": "-" if who[0] == "narrator" else who[1]}
                                for option, who in outcomes.items()],
                    "cast": "\n".join(_cast_line(character(ledger, identifier)) for identifier in
                                      dict.fromkeys(who[1] for who in outcomes.values() if who[0] == "char"))}
        if "named_beside" in entry:
            tie_item["named_beside"] = entry["named_beside"]
        tie_items.append(tie_item)

    def choose(batch):
        payload = {"mode": "narrator_verify_tiebreak", "v": PROMPT_VERSION, "items": batch}
        expected = {item["id"]: {choice["id"] for choice in item["choices"]} for item in batch}

        def validate(response):
            rows = _unwrap(response.get("r")) if isinstance(response, dict) else None
            if not isinstance(rows, list):
                raise ValueError('response must be {"r":[[item_id,choice_id]]}')
            result = {}
            for row in rows:
                row = _item_row(row, "i")
                if not (isinstance(row, list) and len(row) == 2 and _is(row[0], expected)
                        and isinstance(row[1], str) and row[1] in expected[row[0]]):
                    raise ValueError("tie-break rows must contain an expected item id and one of its two choice ids")
                if row[0] in result:
                    raise ValueError(f"duplicate tie-break choice for item: {row[0]}")
                result[row[0]] = row[1]
            missing = sorted(expected.keys() - set(result))
            if missing:
                raise ValueError(f"missing tie-break choices for items: {', '.join(missing[:20])}")
            return result

        return meter.run(requests, "verify", VERIFY_TIEBREAK, payload, validate)

    selections = {}
    tie_batches = [tie_items[start:start + VERIFY_BATCH] for start in range(0, len(tie_items), VERIFY_BATCH)]
    for result in _parallel(choose, tie_batches, workers):
        for item_id, choice in result.items():
            selections[item_id] = tie_outcomes[item_id][choice]

    labels = deepcopy(labels)
    stats = {"items": len(items), "resolved": 0, "changed": 0, "unresolved": 0, "kept": 0,
             "tie_breaks": len(tie_items), "reasons": dict(Counter(item["reason"] for item in items)),
             "changed_by_reason": {}, "corrections": []}
    for item in items:
        span, verdict = item["span"], verdicts[item["item_id"]]
        label = labels[span["id"]]
        before = label["who"]
        after, decided = outcome(item, before, verdict)
        if item["item_id"] in selections:
            after, decided = selections[item["item_id"]], True
        if after != before:
            stats["changed_by_reason"][item["reason"]] = stats["changed_by_reason"].get(item["reason"], 0) + 1
        label["who"] = after
        label["verified"] = item["reason"]
        label["decided"] = decided
        if after[0] == "unresolved":
            stats["unresolved"] += 1
        elif before[0] == "unresolved":
            stats["resolved"] += 1
        elif after != before:
            stats["changed"] += 1
            if before[0] == "char" and after[0] == "char":
                stats["corrections"].append((span["id"], before[1], after[1]))
        else:
            stats["kept"] += 1
    return labels, stats


# ---------------------------------------------------------------------------
# Cast, voices, and the analysis document

def _speaking_ids(labels, extras):
    ids = Counter()
    for item in [*labels.values(), *extras]:
        who = item["who"]
        if who[0] == "char":
            ids[who[1]] += 1
        elif who[0] == "multi":
            for identifier in who[1]:
                ids[identifier] += 1
        elif who[0] == "unresolved":
            for identifier in who[1]:
                ids[identifier] += 0
    return ids


def build_cast(source, ledger, speaking):
    from .pipeline import seed_cast
    cast = seed_cast()
    narration = ledger["narration"]
    # Every "I" that tells part of the book is a character, whether or not it speaks.
    tellers = {claim[2] for claim in narration.get("claims") or [] if claim[1] == "first" and claim[2] is not None}
    if narration["mode"] == "first" and narration["narrator"]:
        tellers.add(narration["narrator"])
    # A changed voice's entry is its character's role, added once the series is reconciled (attach_changed_voices).
    include = [row for row in ledger["characters"] if (row["id"] in speaking or row["id"] in tellers)
               and not row.get("voice_of")]
    for row in include:
        evidence = [dict(item) for item in row["voice"]][:4]
        record = {"id": f"char_{row['id']}", "name": row["name"], "aliases": list(row["aliases"]),
                  "description": row["note"] or "Character in the book.", "evidence": evidence,
                  "voice_id": f"voice_{row['id']}"}
        if row["series"] is not None:
            contextual = contextual_series_evidence(row)
            record["series_identity"] = (
                {"character_id": row["series"], "basis": "context", "review_required": False,
                 "reason": "Recognized as a returning character during the narrator read.", "evidence": contextual[:2]}
                if contextual else
                {"character_id": row["series"], "basis": "uncertain", "review_required": True,
                 "reason": "Possibly a returning character; no identifying quote was recorded.", "evidence": []})
        cast["characters"].append(record)
        cast["roles"].append({"id": f"role_{row['id']}", "kind": "dialogue", "character_id": record["id"],
                              "voice_id": record["voice_id"], "description": f"Dialogue role for {row['name']}."})
        cast["voices"].append({"id": record["voice_id"], "description": "Voice pending design.", "traits": []})
    if narration["mode"] == "first" and narration["narrator"] and any(row["id"] == narration["narrator"] for row in include):
        # The narration keeps its own voice, which the renderer links to the
        # narrating character's recording (voice_bindings.canonical_aliases).
        role = cast["roles"][0]
        role["character_id"] = f"char_{narration['narrator']}"
        role["description"] = "First-person narration by the narrating character."
    return cast


def _partners(source, labels, extras, spans):
    by_chapter = {}
    chapter_of = {block["id"]: block["chapter_id"] for block in source["blocks"]}
    span_block = {span["id"]: span["block_id"] for span in spans}
    for qid, label in labels.items():
        if label["who"][0] == "char":
            by_chapter.setdefault(chapter_of[span_block[qid]], Counter())[label["who"][1]] += 1
    for item in extras:
        if item["who"][0] == "char":
            by_chapter.setdefault(chapter_of[item["block_id"]], Counter())[item["who"][1]] += 1
    pairs = {}
    for counts in by_chapter.values():
        for left in counts:
            for right in counts:
                if left != right:
                    pairs.setdefault(left, Counter())[right] += min(counts[left], counts[right])
    return pairs


# A design without a gender gets men with women's voices and the reverse.
_GENDERED = re.compile(r"\b(?:male|female|man|woman|men|women|masculine|feminine|androgynous|non-binary|nonbinary"
                       r"|gender-?neutral)\b", re.I)
_SEX_WORD = {"m": "Male", "f": "Female", "n": "Androgynous"}


def gendered_description(description, sex):
    """``description`` stating the voice's gender, or None when neither it nor ``sex`` gives one."""
    if _GENDERED.search(description):
        return description
    word = _SEX_WORD.get(sex)
    if word is None:
        return None
    return f"{word} voice; {description[:1].lower()}{description[1:]}"


# Real-world words a voice designer understands, even when a book uses them as names.
_REAL_WORLD = frozenset("""
american british english scottish irish welsh australian canadian southern northern midwestern texan texas
cockney london received pronunciation rp yorkshire geordie scouse brummie lancashire west country cornish
boston bostonian brooklyn bronx york new zealand kiwi south african african nigerian kenyan jamaican caribbean
indian pakistani french german italian spanish portuguese russian polish dutch swedish norwegian danish finnish
greek turkish arabic persian chinese japanese korean mexican latin brazilian argentine appalachian cajun
california californian mid-atlantic transatlantic general standard neutral european asian scandinavian slavic
east west north south eastern western central midlands highland lowland gaelic hispanic
""".split())


def book_terms(source, ledger):
    """Proper nouns of the book a voice designer could not know: words capitalized
    mid-sentence at least twice and character name or alias words, minus ordinary
    words the book mostly writes in lowercase and real-world accent, language and
    place words."""
    counts, lower = Counter(), Counter()
    for block in source["blocks"]:
        for match in re.finditer(r"(?<=[a-z,;] )([A-Z][a-z]{2,}(?:[-'][A-Za-z]+)?)", block["text"]):
            counts[match.group(1).casefold()] += 1
        lower.update(re.findall(r"\b[a-z][a-z'-]{2,}\b", block["text"]))
    # A book's own term is capitalized more often than not (a place name); everyday
    # words capitalized in titles ("His Majesty") appear lowercase far more often.
    terms = {word for word, count in counts.items() if count >= 2 and lower[word] < count}
    for row in ledger["characters"]:
        for name in [row["name"], *row["aliases"]]:
            # "Ancient One", "Old Sour", "King Anheg": the everyday words are not the book's own.
            terms.update(word for word in (found.casefold() for found in re.findall(r"[A-Z][\w'-]{2,}", name))
                         if lower[word] <= counts[word])
    return terms - _REAL_WORLD


def design_voices(source, requests, meter, ledger, cast, partners, *, workers=1, progress=lambda message: None):
    """Fill descriptions/traits for voices that are not inherited series voices.

    A character with a lasting voice change is designed once per state in the
    same request (at the start of the book, and after each change), so the model
    contrasts them; ``add_voice_variants`` decides which state is the main voice.
    Returns (cast, designed count, {state key: profile}) with keys
    ``"start:<ledger id>"`` and change IDs.
    """
    # Series reconciliation renames IDs; series_origin keeps the local character ID.
    char_local = {f"char_{row['id']}": row for row in ledger["characters"]}
    owners = {}
    for item in cast["characters"]:
        local_id = item.get("series_origin", {}).get("local_character_id", item["id"])
        if local_id in char_local:
            owners.setdefault(item["voice_id"], char_local[local_id])
    narrator_role = next(role for role in cast["roles"] if role["id"] == "narrator_main")
    narrator_voice = narrator_role["voice_id"]
    # A narrating character's narration voice is linked to its own: it takes that description, not a design.
    narrating = next((item["voice_id"] for item in cast["characters"] if item["id"] == narrator_role.get("character_id")),
                     None)
    targets, inherited_changes = [], []
    for voice in cast["voices"]:
        row = owners.get(voice["id"])
        if "series_origin" in voice:
            # An inherited voice stays as it is; only its later states are designed.
            if row is not None and any(change["kind"] in IDENTITY_CHANGES for change in row.get("changes", [])):
                inherited_changes.append((voice, row))
            continue
        if row is None and (voice["id"] != narrator_voice or narrating is not None):
            continue
        targets.append((voice, row))
    if not targets and not inherited_changes:
        return _narrating_description(cast, narrator_voice, narrating), 0, {}
    narration = ledger["narration"]
    entries, changes_by_short = [], {}
    terms = book_terms(source, ledger)
    for number, (voice, row) in enumerate(targets, 1):
        if row is None:
            entries.append([f"v{number}", "Narrator", "?", f"Main narrator; narration mode {narration['mode'] or 'unknown'}.", "", ""])
            continue
        partner_names = [character(ledger, identifier)["name"] for identifier, _ in partners.get(row["id"], Counter()).most_common(3)
                         if character(ledger, identifier) is not None]
        # A condition's return (a disguise taken up again) is the same state: designed once.
        later = [change for change in row.get("changes", []) if change["kind"] in IDENTITY_CHANGES
                 and not change.get("same_as")]
        name = f"{row['name']} (at the start of the book, before any change)" if later else row["name"]
        entries.append([f"v{number}", name, row["sex"], row["note"],
                        " / ".join(item["quote"] for item in row["voice"][:4]), ", ".join(partner_names)])
        if later:
            changes_by_short[f"v{number}"] = f"start:{row['id']}"
        for change in later:
            # Designed beside the earlier voice, so the model contrasts the two.
            short = f"v{len(targets) + len(changes_by_short) + 1}"
            changes_by_short[short] = change["id"]
            entries.append([short, f"{row['name']} (later: {change['instruction']})", row["sex"],
                            f"The same person after a {change['kind']} change: {change['instruction']}. "
                            "Keep their manner; change only what this describes.",
                            "", ", ".join(partner_names)])
    for voice, row in inherited_changes:
        for change in (item for item in row["changes"] if item["kind"] in IDENTITY_CHANGES and not item.get("same_as")):
            short = f"v{len(targets) + len(changes_by_short) + 1}"
            changes_by_short[short] = change["id"]
            entries.append([short, f"{row['name']} (later: {change['instruction']})", row["sex"],
                            f"Their voice so far: {voice['description'][:300]} Now the same person after a "
                            f"{change['kind']} change: {change['instruction']}. Keep their manner.",
                            "", ""])
    by_short = {f"v{number}": voice for number, (voice, _row) in enumerate(targets, 1)
                if f"v{number}" not in changes_by_short}
    progress(f"Narrator read: designing {len(entries)} voice(s)")
    batches = [entries[start:start + VOICE_BATCH] for start in range(0, len(entries), VOICE_BATCH)]
    book = {"title": source["book"]["title"], "narration": narration["mode"] or "unknown"}

    def run(batch):
        payload = {"mode": "narrator_voices", "v": PROMPT_VERSION, "book": book, "voices": batch}
        expected = {entry[0] for entry in batch}
        sexes = {entry[0]: entry[2] for entry in batch}

        def validate(response):
            rows = _unwrap(response.get("v")) if isinstance(response, dict) else None
            if not isinstance(rows, list):
                raise ValueError('response must be {"v":[[id,description,speech_traits,traits]]}')
            result, errors = {}, []
            for row in rows:
                if not isinstance(row, list) or len(row) < 3:
                    continue
                row = _item_row(row, "v")
                if not _is(row[0], expected):
                    continue
                description = " ".join(str(row[1]).split())[:600] if isinstance(row[1], str) else ""
                try:
                    speech = validate_speech_traits(" ".join(str(row[2]).split())[:200])
                except ValueError as error:
                    errors.append(f"{row[0]}: {error}")
                    continue
                if not description:
                    errors.append(f"{row[0]}: description is empty")
                    continue
                gendered = gendered_description(description, sexes.get(row[0]))
                if gendered is None:
                    errors.append(f'{row[0]}: description must begin with "Male", "Female" or "Androgynous"')
                    continue
                description = gendered[:600]
                named = accent_words(f"{description} {row[2]}")
                if named:
                    # The accent tool chooses accents; the voice is designed with its choice.
                    errors.append(f"{row[0]}: description and speech traits {ACCENT_FREE.format(words=', '.join(named))}")
                    continue
                used = sorted({word for word in re.findall(r"[A-Za-z][\w'-]{2,}", f"{description} {row[2]}")
                               if word.casefold() in terms})
                if used:
                    # The designer never read the book: only real-world words describe a voice.
                    errors.append(f"{row[0]}: description and speech traits must use real-world terms only, "
                                  f"not words from the book ({', '.join(used[:6])})")
                    continue
                traits = []
                for pair in (row[3] if len(row) > 3 and isinstance(row[3], str) else "").split(";"):
                    name, _, value = pair.partition("=")
                    # "ReceivedPronunciation" -> "Received Pronunciation".
                    name, value = name.strip().lower()[:40], re.sub(r"(?<=[a-z])(?=[A-Z])", " ", value.strip())[:80]
                    if name and value and name != "accent":
                        traits.append({"name": name, "value": value, "basis": "casting", "evidence": []})
                result[row[0]] = {"description": description, "speechTraits": speech, "traits": traits}
            missing = sorted(expected - set(result))
            if missing:
                errors.append(f"missing voices: {', '.join(missing[:20])}")
            if errors:
                raise ValueError("; ".join(errors[:12]))
            return result

        return meter.run(requests, "voices", VOICE, payload, validate)

    cast = deepcopy(cast)
    voices = {voice["id"]: voice for voice in cast["voices"]}
    change_profiles = {}
    for result in _parallel(run, batches, workers):
        for short, profile in result.items():
            if short in changes_by_short:
                change_profiles[changes_by_short[short]] = profile
            else:
                voices[by_short[short]["id"]].update(profile)
    return _narrating_description(cast, narrator_voice, narrating), len(entries), change_profiles


def _narrating_description(cast, narrator_voice, narrating):
    if narrating is not None and narrator_voice != narrating:
        voices = {voice["id"]: voice for voice in cast["voices"]}
        if narrator_voice in voices and narrating in voices:
            cast = deepcopy(cast)
            voices = {voice["id"]: voice for voice in cast["voices"]}
            voices[narrator_voice]["description"] = voices[narrating]["description"]
    return cast


def _segment(block_id, start, text, *, role, kind, basis, reason, evidence=None, candidates=None,
             review_required=False, delivery=None):
    return {"id": f"{block_id}:{start}:{start + len(text)}", "block_id": block_id, "start": start,
            "end": start + len(text), "text": text, "kind": kind,
            "role_id": role["id"] if role else None, "voice_id": role["voice_id"] if role else None,
            "delivery": delivery or {"direction": "", "evidence": []},
            "attribution": {"basis": basis, "reason": reason, "evidence": evidence or [],
                            "candidates": candidates or [], "review_required": review_required}}


_WORD = re.compile(r"[^\W_](?:[\w'’-]*[^\W_])?")


def _anchor_event(note, row_text, block_text):
    """Anchor a sound or pause the speech tag names ("she laughed") on the quotation itself.

    Models cite the tag that says so, which lies outside the quotation. When that
    cited text is in the paragraph but not in the quotation, a "before" event sits
    on the quotation's first word and an "after" event on its last word.
    """
    raw = note["raw"]
    if raw.get("kind") not in ("vocalization", "pause") or raw["original"] in row_text:
        return
    if raw["original"] not in block_text:
        return
    words = list(_WORD.finditer(row_text))
    if not words:
        return
    word = words[0] if raw.get("position") == "before" else words[-1]
    # The rest of the quotation as context makes the anchor unique.
    raw.update(original=word.group(), left=row_text[:word.start()], right=row_text[word.end():])


def _italic_emphasis(rows, block):
    """Short italic runs inside spoken lines -> emphasis controls (the book's own stress).

    Whole-line or long italics (thoughts, letters, titles) are left alone.
    """
    found = {}
    for span in block.get("inline_spans", ()):
        if span.get("kind") != "emphasis":
            continue
        for row in rows:
            if row["kind"] != "dialogue" or row["role_id"] == "narrator_main":
                continue
            a, b = max(span["start"], row["start"]) - row["start"], min(span["end"], row["end"]) - row["start"]
            text = row["text"]
            words = list(_WORD.finditer(text, max(a, 0), max(b, 0))) if a < b else []
            if not words or len(words) > 3 or len(words) * 2 > len(_WORD.findall(text)) or len(text) > 2000:
                continue
            a, b = words[0].start(), words[-1].end()
            found.setdefault(id(row), []).append({"kind": "delivery", "tag": "emphasis", "original": text[a:b],
                                                  "left": text[:a], "right": text[b:], "reason": ITALIC_REASON})
    return found


def _shift_controls(row, shifts, stats):
    """Turn "from these words on" changes into style spans that run to the next change or the end."""
    text, controls = row["text"], []
    words = list(_WORD.finditer(text))
    points = sorted({start: direction for start, direction in shifts}.items())
    for index, (start, direction) in enumerate(points):
        if words and start <= words[0].start():
            # A change at the first word is the line's own delivery.
            if not row["delivery"]["direction"]:
                row["delivery"] = {"direction": direction, "evidence": []}
                stats["delivery"] += 1
            continue
        end = points[index + 1][0] if index + 1 < len(points) else len(text)
        if len(text) > 2000:
            continue
        controls.append({"kind": "delivery", "tag": "style", "original": text[start:end], "left": text[:start],
                         "right": text[end:], "direction": direction, "reason": SHIFT_REASON})
    return controls


def _cue_controls(rows, cues, notes, by_qid, stats):
    """What the narration says about a line's own delivery -> tone words and controls.

    Shouting, screaming, soft and hurried go into the line's direction; whispering
    and drawling become scoped tags over the line; a sound becomes a point event
    beside its first or last word to match the narration, unless the model already
    placed a sound on that line.
    Returns {id(row): (row, [("controls", raw), ...])}, listed before other notes so
    the book's own words win a conflict.
    """
    voiced = {id(by_qid[note["target"][1]]) for note in notes
              if note["target"][0] == "q" and note["target"][1] in by_qid
              and note["raw"].get("kind") == "vocalization"}
    pending = {}
    for row in rows:
        cue = cues.get(id(row))
        if not cue:
            continue
        text, items = row["text"], []
        tone = cue["tone"]
        if tone in SCOPED_TONES:
            items.append({"kind": "delivery", "tag": SCOPED_TONES[tone], "original": text, "left": "", "right": "",
                          "reason": CUE_REASON})
        elif tone:
            direction = _direction(tone_direction(row["delivery"]["direction"], tone), 120)
            if direction != row["delivery"]["direction"]:
                row["delivery"] = dict(row["delivery"], direction=direction)
                stats["cue_tones"] = stats.get("cue_tones", 0) + 1
        words = list(_WORD.finditer(text))
        if cue["sound"] and words and id(row) not in voiced and len(text) <= 2000:
            after = cue.get("side") == "after"
            word = words[-1] if after else words[0]
            items.append({"kind": "vocalization", "sound": cue["sound"], "position": "after" if after else "before",
                          "original": word.group(), "left": text[:word.start()], "right": text[word.end():],
                          "reason": CUE_REASON})
        if items:
            pending[id(row)] = (row, [("controls", raw) for raw in items])
    return pending


def _attach_notes(rows, notes, block, by_qid, stats, cues=None):
    """Turn terse notes into each row's private ``inline_proposals`` (reviewed later).

    Each note must locate a unique exact span in its target row. Invalid notes are
    dropped and counted. A note that cannot combine with the row's earlier notes is
    dropped alone. ``cues`` (``speech_cues.line_cues``) come first. The remove-only
    review decides every survivor except scene-read delivery changes, italics and
    cues (``prekept_direction``).
    """
    from .attribution_compact import parse_proposals
    block_text, block_id = block["text"], block["id"]
    pending, shifts = _cue_controls(rows, cues or {}, notes, by_qid, stats), {}
    for note in notes:
        kind, value = note["target"]
        if note["kind"] == "read":
            narration = [row for row in rows if row["kind"] == "narration" and not row["delivery"]["direction"]]
            for row in narration:
                row["delivery"] = {"direction": note["raw"]["direction"], "evidence": []}
            stats["narration_reads"] += bool(narration)
            stats["dropped"] += not narration
            continue
        if kind == "q":
            row = by_qid.get(value)
            candidates = [row] if row is not None else []
        else:
            candidates = rows
        if kind == "q" and candidates:
            _anchor_event(note, candidates[0]["text"], block_text)
        located = note["raw"].get("left", "") + note["raw"]["original"] + note["raw"].get("right", "")
        matches = [row for row in candidates if row["text"].count(located) == 1]
        if len(matches) != 1:
            stats["dropped"] += 1
            continue
        row = matches[0]
        if note["kind"] == "shift":
            shifts.setdefault(id(row), (row, []))[1].append((row["text"].index(located), note["raw"]["direction"]))
            continue
        pending.setdefault(id(row), (row, []))[1].append(("edits" if note["kind"] == "edit" else "controls", note["raw"]))
    for row, items in shifts.values():
        controls = _shift_controls(row, items, stats)
        stats["shifts"] += len(controls)
        pending.setdefault(id(row), (row, []))[1].extend(("controls", raw) for raw in controls)
    italics = _italic_emphasis(rows, block)
    for row in rows:
        if id(row) in italics:
            pending.setdefault(id(row), (row, []))[1].extend(("controls", raw) for raw in italics[id(row)])
    for row, items in pending.values():
        # Keep each note that still combines with the ones kept before it.
        payload, cleaned = {"edits": [], "controls": []}, None
        for key, raw in items:
            trial = {name: list(values) for name, values in payload.items()}
            trial[key].append(raw)
            try:
                result = parse_proposals(trial, row["text"], f"{block_id} notes", base_direction=row["delivery"]["direction"])
            except ValueError:
                if raw.get("reason") not in (ITALIC_REASON, CUE_REASON):
                    stats["dropped"] += 1
                if raw.get("reason") == SHIFT_REASON:
                    stats["shifts"] -= 1
                continue
            payload, cleaned = trial, result
            if raw.get("reason") == ITALIC_REASON:
                stats["italic_emphasis"] += 1
            elif raw.get("reason") == CUE_REASON:
                key = "cue_sounds" if raw["kind"] == "vocalization" else "cue_scoped"
                stats[key] = stats.get(key, 0) + 1
        if cleaned is not None:
            row["inline_proposals"] = cleaned
            stats["attached"] += sum(1 for _, raw in items if raw in payload["edits"] or raw in payload["controls"]
                                     if raw.get("reason") not in (SHIFT_REASON, ITALIC_REASON, CUE_REASON))


_JOINT = re.compile(r"\b(?:in unison|together|simultaneously|at the same time|at once|in chorus|both)\b", re.IGNORECASE)


def _joint_delivery_evidence(block_id, text, pieces):
    """Narration in the same paragraph that says the speakers speak together."""
    for piece in pieces:
        if piece["who"][0] != "narrator":
            continue
        narration = text[piece["start"]:piece["end"]]
        match = _JOINT.search(narration)
        if match:
            sentence_start = max(narration.rfind(".", 0, match.start()) + 1, 0)
            end = narration.find(".", match.end())
            quote = narration[sentence_start:end + 1 if end != -1 else len(narration)].strip()
            if quote and quote in text:
                return [{"block_id": block_id, "quote": quote[:240]}]
    return []


def change_spans(source, ledger):
    """Ledger voice changes as block-position ranges: {ledger_id: [(start, end, change)]}.

    An identity change ("age", "condition") lasts until its end, else to the end of
    the book; an equipment effect lasts until its end, else to the end of the chapter
    it starts in, so a forgotten "end" never runs past one chapter.
    """
    position = {block["id"]: index for index, block in enumerate(source["blocks"])}
    chapter_end = {}
    for index, block in enumerate(source["blocks"]):
        chapter_end[block["chapter_id"]] = index
    result = {}
    for row in ledger["characters"]:
        for change in row.get("changes", []):
            if change["start"] not in position:
                continue
            start = position[change["start"]]
            if change["kind"] in IDENTITY_CHANGES:
                limit = len(source["blocks"]) - 1
            else:
                limit = chapter_end[source["blocks"][start]["chapter_id"]]
            end = limit
            if change["end"] in position and position[change["end"]] > start:
                # The paragraph that ends the change is already back to normal.
                end = min(limit, position[change["end"]] - 1)
            result.setdefault(row["id"], []).append((start, end, change))
    return result


def _state_profile(profiles, key, fallback_voice, fallback_text):
    designed = (profiles or {}).get(key)
    if designed:
        return deepcopy(designed)
    return {"description": f"{fallback_voice['description']} {fallback_text}",
            "traits": [{"name": trait["name"], "value": trait["value"], "basis": "casting", "evidence": []}
                       for trait in fallback_voice.get("traits", [])],
            **({"speechTraits": fallback_voice["speechTraits"]} if "speechTraits" in fallback_voice else {})}


def add_voice_variants(cast, ledger, *, registry=None, source=None, profiles=None):
    """Voices for a character whose own voice changes during the book.

    The character's main voice is how they sound at the END of the book, which a
    later series book inherits (a child who grows up keeps the grown voice). Every
    other state, such as the young child before an age change, gets a dialogue
    role whose voice is ``derived_from`` that main voice; the renderer clones it
    from the main voice's reference with the change as its instruction. An
    inherited main voice cannot change, so a new book's later states become
    derived voices instead, and the last one carries into the next book
    (``through_end``).

    A condition that ends and returns (a disguise taken up again: the change
    names the earlier one, ``same_as``) is one state: every span of it uses one
    voice.

    Returns (cast, {change_id: role_id}, {ledger_id: role_id for lines outside
    any change}). A change whose state is the main voice maps to no role.
    """
    cast = deepcopy(cast)
    roles = {role["id"]: role for role in cast["roles"]}
    voices = {voice["id"]: voice for voice in cast["voices"]}
    character_ids = {character["id"] for character in cast["characters"]}
    variant_roles, default_roles = {}, {}

    def add(row, base_role, base_voice, key, profile, change, instruction, label, *, through_end):
        voice_id, role_id = f"{base_voice['id']}_{key}", f"role_{row['id']}_{key}"
        # The instruction is the short direction the renderer clones with.
        voice = {"id": voice_id, "description": profile["description"], "traits": deepcopy(profile["traits"]),
                 "derived_from": {"voice_id": base_voice["id"], "kind": change["kind"],
                                  "instruction": " ".join(instruction.split())[:240],
                                  "evidence": deepcopy(change["evidence"]), "through_end": through_end}}
        if "speechTraits" in profile:
            voice["speechTraits"] = profile["speechTraits"]
        cast["voices"].append(voice)
        cast["roles"].append({"id": role_id, "kind": "dialogue", "character_id": base_role["character_id"],
                              "voice_id": voice_id, "description": f"{base_role['description']} {label}"})
        return role_id

    for row in ledger["characters"]:
        base_role = roles.get(f"role_{row['id']}")
        if base_role is None or row.get("voice_of"):
            continue    # a changed voice's own entry is already a state of its character's voice
        base_voice = voices[base_role["voice_id"]]
        changes = sorted((change for change in row.get("changes", []) if change["kind"] in IDENTITY_CHANGES),
                         key=lambda change: change["number"] or 0)
        carried = row.get("carried_voice")
        if (carried and registry is not None and row["series"] in character_ids
                and base_role["character_id"] == row["series"]):
            # The changed voice this character still had when the earlier book ended.
            if carried not in voices:
                from .series import carried_voice
                voices[carried] = carried_voice(registry, source, carried)
                cast["voices"].append(voices[carried])
            role_id = f"role_{row['id']}_carried"
            cast["roles"].append({"id": role_id, "kind": "dialogue", "character_id": base_role["character_id"],
                                  "voice_id": carried,
                                  "description": f"{base_role['description']} Their changed voice from the earlier book."})
            default_roles[row["id"]] = role_id
        if not changes:
            continue
        # A condition can end and return (a disguise taken up again): every span of one state is one voice,
        # keyed by the state's first change.
        states = {}
        for change in changes:
            states.setdefault(change.get("same_as") or change["id"], []).append(change)

        def first(spans):
            return next(change for change in changes if change["id"] == (spans[0].get("same_as") or spans[0]["id"]))
        if "series_origin" in base_voice:
            # Inherited main voice: each later state is derived from it; the last
            # state still in effect at the end carries into the next book.
            for spans in states.values():
                change = first(spans)
                profile = _state_profile(profiles, change["id"], base_voice,
                                         f"Later ({change['kind']}): {change['instruction']}.")
                role_id = add(row, base_role, base_voice, change["id"], profile, change, change["instruction"],
                              f"Later in the book ({change['kind']}): {change['instruction']}.",
                              through_end=changes[-1]["end"] is None and changes[-1] in spans)
                for span in spans:
                    variant_roles[span["id"]] = role_id
            continue
        # A new character: the state at the end of the book is the main voice.
        final = changes[-1] if changes[-1]["end"] is None else None
        final_state = (final.get("same_as") or final["id"]) if final is not None else None
        start_profile = _state_profile(profiles, f"start:{row['id']}", base_voice, "")
        if final is not None:
            ending = first(states[final_state])
            base_voice.update(_state_profile(profiles, ending["id"], base_voice,
                                             f"Later ({ending['kind']}): {ending['instruction']}."))
            opening = changes[0]
            default_roles[row["id"]] = add(
                row, base_role, base_voice, "start", start_profile, opening,
                start_profile["description"] or f"before: {opening['instruction']}",
                f"Earlier in the book, before the {opening['kind']} change.", through_end=False)
        else:
            base_voice.update(start_profile)
        for key, spans in states.items():
            if key == final_state:
                continue    # its spans are the main voice
            change = first(spans)
            profile = _state_profile(profiles, change["id"], base_voice,
                                     f"Later ({change['kind']}): {change['instruction']}.")
            role_id = add(row, base_role, base_voice, change["id"], profile, change, change["instruction"],
                          f"At another point in the book ({change['kind']}): {change['instruction']}.",
                          through_end=False)
            for span in spans:
                variant_roles[span["id"]] = role_id
    return cast, variant_roles, default_roles


def build_segments(source, cast, spans, labels, extras, ledger, notes=(), stats=None, variant_roles=None,
                   default_roles=None):
    """Exact-coverage segments; returns rows and fills ``stats`` with note/delivery counts."""
    stats = stats if stats is not None else {}
    stats.update({"attached": 0, "dropped": 0, "delivery": 0, "delivery_cited": 0, "shifts": 0,
                  "narration_reads": 0, "italic_emphasis": 0, "cue_sounds": 0, "cue_scoped": 0, "cue_tones": 0,
                  "simultaneous": 0, "simultaneous_unproven": 0, "variant_lines": 0, "effect_lines": 0,
                  "voice_exceptions": 0})
    roles = {role["id"]: role for role in cast["roles"]}
    variant_roles, default_roles = variant_roles or {}, default_roles or {}
    ranges = change_spans(source, ledger)
    block_position = {block["id"]: index for index, block in enumerate(source["blocks"])}
    voice_as = {note["target"][1]: note["raw"]["as"] for note in notes if note["kind"] == "voice_as"}
    notes = [note for note in notes if note["kind"] != "voice_as"]

    def voice_state(identifier, block_id, qid):
        """(variant role id or None, effect change or None, effect preset or None) for one line."""
        at = block_position[block_id]
        active = [change for start, end, change in ranges.get(identifier, []) if start <= at <= end]
        identity = [change for change in active if change["kind"] in IDENTITY_CHANGES]
        effects = [change for change in active if change["kind"] in EFFECT_PRESETS]
        exception = voice_as.get(qid)
        # Outside any change: the start-of-book voice (or the voice carried from
        # the earlier book); inside one: that change's voice, or None when it is
        # the main voice.
        baseline = default_roles.get(identifier)
        if exception == "normal":
            return baseline, None, None
        variant = variant_roles.get(identity[-1]["id"]) if identity else baseline
        if exception in EFFECT_PRESETS:
            return variant, None, exception
        return variant, (effects[-1] if effects else None), (effects[-1]["kind"] if effects else None)
    narrator = roles["narrator_main"]
    index = name_index(ledger)
    people = speakers(cast)
    by_block = {}
    for span in spans:
        by_block.setdefault(span["block_id"], []).append(dict(labels[span["id"]], start=span["start"],
                                                              end=span["end"], tag=span["tag"], qid=span["id"]))
    for item in extras:
        by_block.setdefault(item["block_id"], []).append(dict(item, tag=None))
    notes_by_block = {}
    span_block = {span["id"]: span["block_id"] for span in spans}
    for note in notes:
        block_id = span_block.get(note["target"][1]) if note["target"][0] == "q" else note["target"][1]
        if block_id is not None:
            notes_by_block.setdefault(block_id, []).append(note)
    segments = []
    for block in source["blocks"]:
        text = block["text"]

        def quoted(value):
            return [{"block_id": block["id"], "quote": value}] if value and value.strip() and value in text else []

        def in_scene(value):
            """This paragraph, else the nearest of the scene's paragraphs just before or after it."""
            if not value or not value.strip():
                return []
            at = block_position[block["id"]]
            for offset in (0, -1, -2, -3, 1):
                if 0 <= at + offset < len(source["blocks"]):
                    near = source["blocks"][at + offset]
                    if near["chapter_id"] != block["chapter_id"]:
                        continue
                    # Models wrap a quote from the line in quotation marks, or shorten it.
                    bare = value.strip(" \"'\u201c\u201d\u2018\u2019")
                    found = (value if value in near["text"] else bare if bare and bare in near["text"]
                             else exact_quote(value, near["text"]))
                    if found:
                        return [{"block_id": near["id"], "quote": found}]
            return []

        narration_kind = "heading" if block["source"]["tag"] in HEADING_TAGS else "narration"
        pieces, cursor = [], 0
        for item in sorted(by_block.get(block["id"], []), key=lambda value: value["start"]):
            if item["start"] < cursor:
                continue
            if item["start"] > cursor:
                pieces.append({"start": cursor, "end": item["start"], "who": ("narrator",)})
            pieces.append(item)
            cursor = item["end"]
        if cursor < len(text):
            pieces.append({"start": cursor, "end": len(text), "who": ("narrator",)})
        rows, by_qid = [], {}
        for piece in pieces:
            who, piece_text = piece["who"], text[piece["start"]:piece["end"]]
            if who[0] == "narrator":
                row = _segment(block["id"], piece["start"], piece_text, role=narrator, kind=narration_kind,
                               basis="explicit", reason="Narration outside quotation marks.")
            else:
                kind = {"t": "thought", "l": "letter"}.get(piece.get("kind"), "dialogue")
                tag = piece.get("tag")
                tag_evidence = quoted(tag["quote"]) if tag else []
                label_evidence = quoted(piece.get("quote", ""))
                if who[0] == "multi" and not label_evidence:
                    label_evidence = _joint_delivery_evidence(block["id"], text, pieces)
                if who[0] == "multi" and not label_evidence:
                    # Joint delivery needs source evidence; otherwise the human chooses.
                    stats["simultaneous_unproven"] += 1
                    who = ("unresolved", who[1])
                delivery = {"direction": "", "evidence": []}
                if piece.get("delivery"):
                    # A direction is plain words; brackets are engine control syntax.
                    piece["delivery"] = " ".join(re.sub(r"[\[\]<>{}]", " ", piece["delivery"]).split())
                if piece.get("delivery"):
                    # A direction needs no citation when the line and its paragraph make the
                    # feeling clear. A quote the model gives (a feeling from earlier in the scene)
                    # is kept as evidence when it is found nearby, as is a tag that names it
                    # ("whispered" for "whisper"); one that is not found is simply not kept.
                    stem = re.sub(r"[^a-z]", "", piece["delivery"].split()[0].casefold())[:5]
                    tag_supports = bool(stem) and any(stem in item["quote"].casefold() for item in tag_evidence)
                    support = in_scene(piece.get("quote", "")) or (tag_evidence if tag_supports else [])
                    delivery = {"direction": piece["delivery"], "evidence": support}
                    stats["delivery"] += 1
                    stats["delivery_cited"] += bool(support)
                if who[0] == "unresolved":
                    candidates = [f"role_{identifier}" for identifier in who[1] if f"role_{identifier}" in roles]
                    row = _segment(block["id"], piece["start"], piece_text, role=None, kind=kind,
                                   basis="unresolved", reason="The narrator read could not settle the speaker.",
                                   candidates=candidates, review_required=True)
                elif who[0] == "multi":
                    row = _segment(block["id"], piece["start"], piece_text, role=None, kind=kind,
                                   basis="explicit", reason="The text says these characters speak together.",
                                   evidence=label_evidence, delivery=delivery)
                    row["simultaneous_speakers"] = [{"role_id": f"role_{identifier}",
                                                     "voice_id": roles[f"role_{identifier}"]["voice_id"]}
                                                    for identifier in who[1]]
                    stats["simultaneous"] += 1
                else:
                    role = roles[f"role_{who[1]}"]
                    variant, effect_change, preset = voice_state(who[1], block["id"], piece.get("qid"))
                    if piece.get("qid") in voice_as:
                        stats["voice_exceptions"] += 1
                    if variant is not None:
                        role = roles[variant]
                        stats["variant_lines"] += 1
                    explicit = bool(tag and tag["name"] and tag_character(index, tag["name"]) == who[1])
                    row = _segment(block["id"], piece["start"], piece_text, role=role, kind=kind,
                                   basis="explicit" if explicit else "context",
                                   reason=("Explicit speech tag." if explicit else
                                           "Verified against wider context." if piece.get("verified") else
                                           "Labeled by the narrator read from context."),
                                   evidence=tag_evidence if explicit else [], delivery=delivery)
                    if preset and kind == "dialogue":
                        # The change's own quotation, or this paragraph for a one-line exception.
                        evidence = deepcopy(effect_change["evidence"]) if effect_change else [
                            {"block_id": block["id"], "quote": piece_text}]
                        row["voice_effect"] = {"preset": preset, "evidence": evidence}
                        stats["effect_lines"] += 1
            previous = rows[-1] if rows else None
            if (previous is not None and previous["role_id"] == row["role_id"] and previous["kind"] == row["kind"]
                    and previous["attribution"]["basis"] == row["attribution"]["basis"] == "explicit"
                    and row["role_id"] == "narrator_main" and previous["end"] == row["start"]):
                previous["text"] += row["text"]
                previous["end"] = row["end"]
                previous["id"] = f"{block['id']}:{previous['start']}:{previous['end']}"
                continue
            rows.append(row)
            if piece.get("qid"):
                by_qid[piece["qid"]] = row
        cues = line_cues(rows, text, people)
        if block["id"] in notes_by_block or block.get("inline_spans") or cues:
            _attach_notes(rows, notes_by_block.get(block["id"], []), block, by_qid, stats, cues)
        segments.extend(rows)
    return segments


def changed_voice_speakers(ledger, speaking):
    """``speaking`` with the character of every speaking changed voice's entry (``voice_of``), so that
    character joins the cast (and the series check) even when only its changed voice speaks."""
    speaking = Counter(speaking)
    for row in ledger["characters"]:
        if row.get("voice_of") and row["id"] in speaking:
            speaking[row["voice_of"]["row"]] += 0
    return speaking


def attach_changed_voices(cast, ledger, speaking, *, registry, source, id_map):
    """Give each speaking changed voice's entry (``voice_of``) its role: the earlier book's changed voice
    of its character, taken in unchanged (``series.carried_voice``), with the names it has now.

    When the read did not keep its character as that earlier character (the series check said it is
    someone else), the entry is an ordinary new character of its own, as before voices had names.
    """
    from .changed_voices import add_names
    from .series import _hash as series_hash, carried_voice, stable_id
    cast = deepcopy(cast)
    characters = {row["id"]: row for row in cast["characters"]}
    voices = {row["id"]: row for row in cast["voices"]}
    for row in ledger["characters"]:
        link = row.get("voice_of")
        if not link or row["id"] not in speaking:
            continue
        base_id = id_map.get(f"char_{link['row']}", f"char_{link['row']}")
        base = characters.get(base_id)
        voice = None
        if base is not None and base_id == link["character"] and registry is not None:
            voice = voices.get(link["voice_id"]) or carried_voice(registry, source, link["voice_id"])
            if voice["derived_from"].get("voice_id") != base["voice_id"]:
                voice = None
        if voice is None:
            # Series IDs as reconciliation gives a new character (series.stable_id), else the read's own.
            local = (lambda kind: stable_id(registry, source, kind, f"{kind}_{row['id']}") if registry is not None
                     else f"{kind}_{row['id']}")
            record = {"id": local("char"), "name": row["name"], "aliases": list(row["aliases"]),
                      "description": row["note"] or "Character in the book.",
                      "evidence": [dict(item) for item in row["voice"]][:4], "voice_id": local("voice")}
            if registry is not None:
                # As reconciliation records a new character, so voice design finds its ledger entry.
                record["series_origin"] = {"series_id": registry["series_id"], "status": "new",
                                           "source_fingerprint": series_hash(source),
                                           "local_character_id": f"char_{row['id']}",
                                           "original_character_fingerprint": series_hash(dict(record))}
            cast["characters"].append(record)
            cast["roles"].append({"id": f"role_{row['id']}", "kind": "dialogue", "character_id": record["id"],
                                  "voice_id": record["voice_id"], "description": f"Dialogue role for {row['name']}."})
            cast["voices"].append({"id": record["voice_id"], "description": "Voice pending design.", "traits": []})
            continue
        if voice["id"] not in voices:
            cast["voices"].append(voice)
            voices[voice["id"]] = voice
        # Names this book gave the entry join the voice's.
        add_names(voice["derived_from"], [row["name"], *row["aliases"]])
        cast["roles"].append({"id": f"role_{row['id']}", "kind": "dialogue", "character_id": base_id,
                              "voice_id": voice["id"],
                              "description": f"Dialogue role for {voice['derived_from']['name']}, "
                                             f"{base['name']}'s changed voice."})
    return cast


def narrated_analyze(source, client, cache_dir, *, series_registry=None, policy=None, workers=1,
                     repair_attempts=1, max_request_chars=200000, prep_window_chars=PREP_WINDOW_CHARS,
                     markup_chars=MARKUP_CHARS, cast_notes="", attribution_notes="", character_notes=None,
                     series_notes=None, kept_apart=(), progress=lambda message: None,
                     meter_callback=lambda fraction, stage: None):
    """Run the experimental narrator read and return a validated analysis document.

    ``cast_notes`` and ``attribution_notes`` are optional operator notes (the
    configured review notes), sent as fallible "hints" to the ledger/identity
    requests and to markup/verification respectively. ``character_notes`` are a
    person's notes about earlier books' characters, by voice ID
    (``renderer/character_notes.series_character_notes``), shown with each one.
    ``series_notes`` are a person's series notes in effect for the book (``[(text, topics)]``,
    ``series_notes.for_read``), sent by topic as ``series_notes`` (``SERIES_NOTE_TOPICS``).
    ``kept_apart`` are the names of characters a person kept apart in the series
    (``cast_review.apart_names``): the identity checks never merge entries carrying them.
    """
    from .contracts import readiness
    from .narration_boundaries import repair_narration_boundaries
    from .performance import BRACKET_DIRECTION, apply_bracket_delivery
    from .pipeline import DEFAULT_POLICY, CachedRequests, base_document, check_cast, fingerprint
    from .prompts import PROMPT_VERSION as GLOBAL_PROMPT_VERSION
    from .series import add_series_issues, reconcile_series_cast, series_context

    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError("workers must be an integer from 1 to 8")
    if not source["blocks"]:
        raise ValueError("No text blocks were extracted")
    policy = policy or DEFAULT_POLICY
    requests = CachedRequests(client, cache_dir, repair_attempts=repair_attempts,
                              max_request_chars=max_request_chars, progress=progress)
    hints = hint_modes(cast_notes, attribution_notes)
    meter = Meter(client, hints, series_note_modes(series_notes))
    started_all = time.monotonic()
    try:
        prior = series_context(series_registry, source)["characters"] if series_registry is not None else []
        ledger = new_ledger(prior, character_notes)
        spans = quote_spans(source)

        def stage(name, fraction, function):
            meter_callback(fraction, f"Narrator read: {name}")
            started = time.monotonic()
            try:
                return function()
            finally:
                meter.timed(name, time.monotonic() - started)

        ledger, windows = stage("prep", 0.0, lambda: prep_read(source, requests, meter, ledger,
                                                                 window_chars=prep_window_chars, progress=progress))
        ledger, merge_outcomes = stage("identity_check", 0.35, lambda: check_merges(
            source, requests, meter, ledger, workers=workers, progress=progress, kept_apart=kept_apart))
        ledger, alias_outcomes = stage("identity_check", 0.37, lambda: check_aliases(
            source, requests, meter, ledger, workers=workers, progress=progress))
        if any(claim[1] == "first" for claim in ledger["narration"].get("claims") or []):
            # The "I" telling most of the book, not the last one the read named (another character's chapter).
            ledger["narration"].update(mode="first", narrator=main_narrator(ledger, source["blocks"]))
        labels, extras, notes, dropped_markup, groups = stage("markup", 0.4, lambda: markup(
            source, requests, meter, ledger, spans, policy=policy, workers=workers,
            group_chars=markup_chars, progress=progress))
        ledger, new_speakers = add_new_speakers(ledger, labels, extras)
        ledger, labels, extras, duplicate_outcomes = stage("identity_check", 0.65, lambda: check_duplicates(
            source, requests, meter, ledger, labels, extras, spans, workers=workers, progress=progress,
            kept_apart=kept_apart))
        ledger, series_outcomes = stage("identity_check", 0.7, lambda: check_series(
            source, requests, meter, ledger, labels, spans, workers=workers, progress=progress))
        labels, verify_stats = stage("verify", 0.75, lambda: verify(
            source, requests, meter, ledger, spans, labels, workers=workers, progress=progress))
        # An earlier book's character given lines only by verification (one of a line's candidates) was
        # never confirmed: check it now, or its lines would go to a new entry under the same name.
        speaking = changed_voice_speakers(ledger, _speaking_ids(labels, extras))
        checked = {outcome["id"] for outcome in series_outcomes}
        late = {row["id"] for row in ledger["characters"]
                if row["series"] is not None and row["id"] in speaking and row["id"] not in checked}
        if late:
            ledger = deepcopy(ledger)
            for row in ledger["characters"]:
                if row["id"] in late:
                    row["seen"] = True
            ledger, late_outcomes = stage("identity_check", 0.8, lambda: check_series(
                source, requests, meter, ledger, labels, spans, workers=workers, only=late, progress=progress))
            series_outcomes = [*series_outcomes, *late_outcomes]
        cast = build_cast(source, ledger, speaking)
        check_cast(source, cast)
        issues = []
        series_provenance = None
        if series_registry is not None:
            confirmed = {f"char_{row['id']}": row["series"] for row in ledger["characters"]
                         if row.get("series_confirmed") and row["series"] is not None}
            cast, additions, series_provenance = reconcile_series_cast(source, cast, series_registry,
                                                                       checked_matches=confirmed)
            add_series_issues(issues, additions, series_provenance)
        cast = attach_changed_voices(cast, ledger, speaking, registry=series_registry, source=source,
                                     id_map=(series_provenance or {}).get("character_id_map") or {})
        partners = _partners(source, labels, extras, spans)
        cast, designed, change_profiles = stage("voices", 0.85, lambda: design_voices(
            source, requests, meter, ledger, cast, partners, workers=workers, progress=progress))
        check_cast(source, cast)
        for question in ledger["questions"]:
            if question["answer"] is None:
                issues.append({"id": f"narrator_question_{question['id']}", "kind": "identity_question",
                               "target": question["block_id"], "reason": question["text"], "resolved": False})
        for outcome in merge_outcomes:
            if outcome["verdict"] not in ("y", "superseded"):
                issues.append({"id": f"narrator_merge_{outcome['from']}_{outcome['into']}", "kind": "identity_merge",
                               "target": f"char_{outcome['into']}",
                               "reason": f"A prep-read merge was not confirmed ({outcome['verdict']}); entries kept separate.",
                               "resolved": False})
        for outcome in duplicate_outcomes:
            if outcome["verdict"] == "?" and character(ledger, outcome["from"]) and character(ledger, outcome["into"]):
                issues.append({"id": f"narrator_duplicate_{outcome['from']}_{outcome['into']}", "kind": "identity_duplicate",
                               "target": f"char_{outcome['from']}",
                               "reason": f"Possibly the same person as {character(ledger, outcome['into'])['name']}; "
                                         "kept separate with separate voices. Review casting.",
                               "resolved": False})
        for outcome in series_outcomes:
            if outcome["verdict"] == "n":
                issues.append({"id": f"narrator_series_{outcome['id']}", "kind": "series_identity",
                               "target": outcome["series"],
                               "reason": "The series check judged a same-named character in this book to be a different "
                                         "person; it received a new voice. Review if this is the returning character.",
                               "resolved": False})
        warnings = cast_audit(cast)
        issues.extend(cast_audit_issues(warnings))
        cast, variant_roles, default_roles = add_voice_variants(cast, ledger, registry=series_registry, source=source,
                                                                profiles=change_profiles)
        check_cast(source, cast)
        for row in ledger["characters"]:
            for change in row.get("changes", []):
                if change["kind"] in EFFECT_PRESETS and change["end"] is None:
                    issues.append({"id": f"narrator_effect_{change['id']}", "kind": "voice_change",
                                   "target": change["start"],
                                   "reason": f"The {change['kind']} effect on {row['name']} has no end in the text; "
                                             "it was ended at the end of its chapter. Check where it stops.",
                                   "resolved": False})
        segment_stats = {}
        segments = build_segments(source, cast, spans, labels, extras, ledger, notes, segment_stats,
                                  variant_roles=variant_roles, default_roles=default_roles)
        # Groups the tags show (a chorus, a crowd, unnamed members) are proposed; the saved book's
        # checks then set them up as several voices (group_setup; COLLECTIVE_VOICES.md §5.2). A chorus in a
        # scene where cast characters speak waits: the joint-line check first asks whether they say it.
        from .ensembles import solo_in_earlier_books
        from .group_proposals import propose_groups
        # A character earlier books cast in one voice is never made several voices here.
        solo_earlier = solo_in_earlier_books((series_registry or {}).get("books"))
        solo = {f"char_{row['id']}" for row in ledger["characters"] if row.get("series") in solo_earlier}
        proposed, group_changes = propose_groups({"source": source, "cast": cast, "segments": segments},
                                                 solo=solo)
        cast, segments = proposed["cast"], proposed["segments"]
        # Plural speakers are guarded by their tags (flags only; COLLECTIVE_VOICES.md §6.1).
        from .group_cues import group_warnings
        group_flags = group_warnings({"source": source, "cast": cast, "segments": segments})
        for flag in group_flags:
            issues.append({"id": f"narrator_group_{flag['kind']}_{flag['segment_id']}", "kind": "group_tag",
                           "target": flag["segment_id"], "reason": flag["reason"], "resolved": False})
        metrics = meter.summary()
        metrics["wall_seconds"] = round(time.monotonic() - started_all, 3)
        metrics["cache_hits"] = requests.cache_hits
        provenance = {
            "analyzer_version": "0.1.0", "prompt_version": GLOBAL_PROMPT_VERSION,
            "source_fingerprint": fingerprint(source), "provider": client.identity,
            "performance_policy": policy, "attribution_workers": workers, "strategy": STRATEGY,
            "narrator_read": {
                "version": VERSION, "prompt_version": PROMPT_VERSION, "direction_policy": DIRECTION_POLICY,
                "prep_windows": windows, "markup_groups": groups, "quote_spans": len(spans),
                "extra_spans": len(extras), "dropped_extra_spans": dropped_markup["extras"],
                "dropped_notes": dropped_markup["notes"], "subdivided_markup_groups": dropped_markup["subdivided_groups"],
                "segments": segment_stats,
                "new_markup_speakers": new_speakers, "merges": merge_outcomes,
                "series_checks": series_outcomes, "duplicate_checks": duplicate_outcomes,
                "alias_checks": alias_outcomes,
                "group_proposals": sum(1 for change in group_changes if "character_id" in change),
                "verification": verify_stats, "voices_designed": designed,
                "self_check": self_check_report(verify_stats, duplicate_outcomes, warnings,
                                                sum(1 for row in segments if row["role_id"] is None),
                                                group_flags=group_flags),
                "dropped_ledger_claims": dict(ledger["dropped"]),
                "ledger": {key: deepcopy(ledger[key]) for key in ("characters", "narration", "questions")},
                "voice_changes": [{"character": row["id"], **{key: change[key] for key in ("id", "kind", "instruction", "start", "end")},
                                   "role_id": variant_roles.get(change["id"])}
                                  for row in ledger["characters"] for change in row.get("changes", [])],
                "hints": {kind: notes.strip() for kind, notes in (("cast", cast_notes), ("attribution", attribution_notes))
                          if notes.strip()},
                **({"series_notes": {"count": len(series_notes), "digest": fingerprint(
                    [[text, sorted(topics)] for text, topics in series_notes])}} if series_notes else {}),
                "metrics": metrics,
            },
            "corrections": [],
        }
        if series_provenance is not None:
            provenance["series"] = series_provenance
        # Who tells each stretch of a first-person book, as the read found it (narration_spans; the
        # saved book's narrator check applies it and checks it against the text's own signs).
        id_map = (series_provenance or {}).get("character_id_map") or {}
        cast_ids = {row["id"] for row in cast["characters"]}
        owners, evidence = narration_owners(
            ledger, source["blocks"],
            lambda ledger_id: (lambda found: found if found in cast_ids else None)(
                id_map.get(f"char_{ledger_id}", f"char_{ledger_id}")))
        if any(teller is not None for teller in owners.values()):
            from .narration_spans import spans_from_owners, text_hash
            from .narrator_review import SPANS_FORMAT
            provenance["narrator_review"] = {
                "version": SPANS_FORMAT, "kind": "first_person", "notes": "",
                "spans": spans_from_owners(source["blocks"], owners, evidence),
                "checked": {block["id"]: text_hash(block["text"]) for block in source["blocks"]}}
        document = base_document(source, cast, segments, issues, provenance)
        if any("inline_proposals" in row for row in document["segments"]):
            from .attribution_performance import review_inline_performance
            meter.default_stage = "performance"
            started = time.monotonic()
            try:
                document = review_inline_performance(document, requests, workers=min(5, workers), progress=progress,
                                                     prekept=prekept_direction)
            finally:
                meter.default_stage = None
                meter.timed("performance", time.monotonic() - started)
        else:
            for row in document["segments"]:
                row.pop("inline_proposals", None)
        # An entry first met by a description is called by the personal name the book gives it.
        from .name_review import apply_names
        document, named = stage("identity_check", 0.97, lambda: apply_names(
            document, lambda prompt, payload, validate: meter.run(requests, "identity_check", prompt, payload,
                                                                 validate),
            workers=min(5, workers), progress=progress))
        document["provenance"]["narrator_read"]["names"] = named
        metrics = meter.summary()
        metrics["wall_seconds"] = round(time.monotonic() - started_all, 3)
        metrics["cache_hits"] = requests.cache_hits
        document["provenance"]["narrator_read"]["metrics"] = metrics
        document = apply_bracket_delivery(document, policy.get("bracketed_text", BRACKET_DIRECTION))
        document = repair_narration_boundaries(document, progress=progress)
        # Where each voice the read made came from (its first line, its change, its group), recorded
        # last so no request of the read carries it.
        from .voice_origins import fill as fill_origins
        document = fill_origins(document, "narrator_read")
        state = readiness(document)
        if state["errors"]:
            raise ValueError("; ".join(state["errors"][:12]))
        document["readiness"] = state
        meter_callback(1.0, "Narrator read complete")
        total = metrics["total"]
        report = document["provenance"]["narrator_read"]["self_check"]
        progress("Narrator read self-check: rechecked "
                 + (", ".join(f"{count} {reason.replace('_', ' ')}" for reason, count in sorted(report["lines_rechecked"].items())) or "nothing")
                 + f"; changed {sum(report['lines_changed'].values())}; "
                 + f"{sum(report['cast_warnings'].values())} cast warning(s); {report['unresolved_lines']} line(s) left for speaker choice")
        progress(f"Narrator read: {total['provider_calls']} provider call(s), {total['logical_requests']} request(s); "
                 f"prompt {total['prompt_tokens']} / completion {total['completion_tokens']} tokens "
                 f"({total['reasoning_tokens']} reasoning); {metrics['wall_seconds']:.0f}s")
        return document
    finally:
        meter.close()
