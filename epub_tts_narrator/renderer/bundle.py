"""Validate an analyzer bundle and construct a lossless speech plan."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import re
import threading

from epub_tts_narrator.analysis_directory import settled
from epub_tts_narrator.contracts import validate_document, review_items
from epub_tts_narrator.chapter_partitions import script_partitions
from epub_tts_narrator.pipeline import fingerprint
from epub_tts_narrator.spoken_text import build_spoken, spoken_source_ranges
from .common import digest, file_hash, read_json, regular_file
from .quality import normalize_words


_SCENE_DIVIDER = re.compile(r"(?:\s*\*)+\s*")


def chunk_identity_fingerprint(manifest):
    """The source identity that chunk IDs and chapter contexts bind to.

    A book updated with appended chapters keeps the source fingerprint of its
    first publication here (``provenance.chunk_identity_source_fingerprint``),
    so every earlier chapter keeps its exact chunk IDs, checkpoints and audio.
    Books that were never updated use their current source fingerprint.
    """
    value = manifest.get("provenance", {}).get("chunk_identity_source_fingerprint")
    if value is None:
        return manifest["source_fingerprint"]
    if not isinstance(value, str) or len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
        raise ValueError("Invalid provenance.chunk_identity_source_fingerprint")
    return value


@settled
def load_bundle(directory):
    directory = Path(directory).resolve()
    from ..voice_profile_guard import require_valid_profiles
    require_valid_profiles(directory)
    manifest = read_json(regular_file(directory / "manifest.json"))
    if manifest.get("format") != "epub-audiobook-bundle" or manifest.get("version") != 2:
        raise ValueError("Renderer requires a version-2 chapter bundle; re-export older analyses")
    files = manifest.get("files", {})
    if {k: files.get(k) for k in ("source", "cast", "review")} != {
        "source": "source.json", "cast": "cast.json", "review": "review.json"
    } or set(files) != {"source", "cast", "review", "scripts"}:
        raise ValueError("Invalid bundle file inventory")
    scripts = files["scripts"]
    if not isinstance(scripts, list) or not scripts:
        raise ValueError("Missing chapter scripts")
    names = ["source.json", "cast.json", "review.json"]
    for number, entry in enumerate(scripts, 1):
        expected = f"scripts/chapter-{number:04d}.jsonl"
        if not isinstance(entry, dict) or entry.get("path") != expected:
            raise ValueError("Invalid chapter filename or order")
        names.append(expected)
    if set(manifest.get("sha256", {})) != set(names):
        raise ValueError("Bundle checksum inventory is incomplete")
    for name in names:
        path = directory / name
        if any(p.is_symlink() for p in path.parents if p != directory.parent):
            raise ValueError("Bundle paths must not use symlinks")
        if file_hash(regular_file(path)) != manifest["sha256"][name]:
            raise ValueError(f"Bundle checksum mismatch: {name}")
    source, cast, reviews = (read_json(directory / name) for name in names[:3])
    if not isinstance(reviews, list) or fingerprint(source) != manifest.get("source_fingerprint"):
        raise ValueError("Invalid review list or source fingerprint")
    if source["book"] != manifest.get("book") or source["chapters"] != manifest.get("chapters"):
        raise ValueError("Manifest source metadata mismatch")
    chapters, rows, cursor = [], [], 0
    for entry in scripts:
        chapter_rows = []
        with (directory / entry["path"]).open(encoding="utf-8") as stream:
            for line in stream:
                def reject(_):
                    raise ValueError("Non-finite JSON in script")
                row = json.loads(line, parse_constant=reject)
                if type(row.get("sequence")) is not int or row.get("sequence") != cursor or row.get("chapter_id") != entry.get("chapter_id"):
                    raise ValueError("Invalid chapter row order or membership")
                chapter_rows.append(row)
                rows.append(row)
                cursor += 1
        if (type(entry.get("segment_count")) is not int or
                entry["segment_count"] != len(chapter_rows) or
                type(entry.get("sequence_start")) is not int or
                type(entry.get("sequence_end")) is not int or
                entry["sequence_start"] != cursor - len(chapter_rows) or entry["sequence_end"] != cursor):
            raise ValueError("Invalid chapter sequence range")
        chapters.append({"entry": entry, "rows": chapter_rows})
    document = {"format": "epub-audiobook-analysis", "version": 1,
                "source": source, "cast": cast, "segments": rows, "issues": [],
                "provenance": manifest.get("provenance", {})}
    errors = validate_document(document)
    if errors:
        raise ValueError("Invalid source/cast/script: " + "; ".join(errors[:3]))
    blocks = {b["id"]: b for b in source["blocks"]}
    for row in rows:
        block = blocks[row["block_id"]]
        if row["chapter_id"] != block["chapter_id"]:
            raise ValueError("Script chapter differs from source block")
        if row.get("break_after") != ("paragraph" if row["end"] == len(block["text"]) else "none"):
            raise ValueError("Script paragraph break differs from source")
        if row.get("break_before") != (block.get("break_before") if row["start"] == 0 else None):
            raise ValueError("Script preceding break differs from source")
    partitions = script_partitions(document)
    if len(partitions) != len(chapters):
        raise ValueError("Script partitions differ from source chapter headings")
    legacy_partitions = None
    for index, (expected, chapter) in enumerate(zip(partitions, chapters)):
        entry = chapter["entry"]
        if any(entry.get(key) != expected[key] for key in ("chapter_id", "title", "heading_block_id")):
            if legacy_partitions is None:
                legacy_partitions = script_partitions(document, prefer_source_titles=False)
            if any(entry.get(key) != legacy_partitions[index][key]
                   for key in ("chapter_id", "title", "heading_block_id")):
                raise ValueError("Script chapter title or heading differs from source")
        block_ids = list(dict.fromkeys(row["block_id"] for row in chapter["rows"]))
        if block_ids != expected["block_ids"]:
            raise ValueError("Script partition does not match source chapter boundaries")
    return {"directory": str(directory), "manifest": manifest, "source": source,
            "cast": cast, "reviews": reviews, "chapters": chapters,
            "implied_reviews": review_items(document),
            "bundle_hash": digest(manifest)}


_EARLIER = {}  # resolved directory -> (file stat keys, bundle), this process only
_EARLIER_LOCK = threading.Lock()


def _bundle_keys(directory, manifest):
    from .file_snapshot import stat_key
    names = ["manifest.json", "scripts", "source.json", "cast.json", "review.json",
             *(entry.get("path", "") for entry in manifest["files"]["scripts"])]
    return [stat_key(directory / name) for name in names]


def load_earlier_bundle(directory):
    """``load_bundle`` of an earlier series book, for reading only; loaded once while its files are unchanged.

    Opening a later book reaches every earlier book's bundle several times (the
    voice store, accent assignment, a person's notes), and each load hashes and
    validates the whole book. The bundle is remembered with the stat of every
    file it was built from and reused while they are all unchanged; voice
    profile readiness is still checked on every call. The same object is
    returned each time, so callers must not modify it.
    """
    directory = Path(directory).resolve()
    with _EARLIER_LOCK:
        saved = _EARLIER.get(directory)
    if saved is not None:
        from ..voice_profile_guard import require_valid_profiles
        require_valid_profiles(directory)
        if _bundle_keys(directory, saved[1]["manifest"]) == saved[0]:
            return saved[1]
    try:
        before = _bundle_keys(directory, read_json(regular_file(directory / "manifest.json")))
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        before = None  # load_bundle reports it
    bundle = load_bundle(directory)
    if before is not None and _bundle_keys(directory, bundle["manifest"]) == before:
        with _EARLIER_LOCK:
            _EARLIER[directory] = (before, bundle)
    return bundle


def ignored_block_ids(bundle, ignored):
    """Source block IDs of ignored partitions, for readiness scans only."""
    if not ignored:
        return frozenset()
    from ..chapter_ignores import bundle_document
    from ..chapter_partitions import script_partitions
    return frozenset(block_id for index, partition in enumerate(script_partitions(bundle_document(bundle)))
                     if index in ignored for block_id in partition["block_ids"])


def spoken_mapping(row):
    """Legacy character mapping for unchanged speech and bracket deletion.

    Approved spelling edits use spoken_source_ranges instead: replacements
    cannot truthfully be mapped character by character.
    """
    text = row["text"]
    spoken = row.get("spoken_text", text)
    if spoken == text:
        return spoken, list(range(row["start"], row["end"]))
    # Analyzer's sole text transformation removes bracket delimiters (square,
    # and from bracket delivery version 2 angle brackets).
    for omitted in ("[]<>", "[]"):
        indices = [i for i, char in enumerate(text) if char not in omitted]
        if "".join(text[i] for i in indices) == spoken:
            return spoken, [row["start"] + i for i in indices]
    raise ValueError("Unsupported spoken_text transformation; explicit source mapping is required")


# Where a too-long passage is cut, best first: after a sentence (anywhere in
# the piece: paragraph grouping joins short pieces again), else after a
# clause at a semicolon or colon, else after a comma or dash, else between
# words. Closing quotes and brackets stay with what they close.
_CLOSERS = "[\"'\u201d\u2019\u00bb)\\]]*"
_SENTENCE_CUT = re.compile(rf"[.!?\u2026]{_CLOSERS}\s+")
_CLAUSE_CUT = re.compile(rf"[;:]{_CLOSERS}\s+")
_PHRASE_CUT = re.compile(rf",{_CLOSERS}\s+|[\u2014\u2013]\s*|\s--\s*")


# A period after an initial or a capital with at most two lowercase consonants
# ("J.", "Mr.", "Mrs.", "Dr.", "St.") abbreviates: an English word has a vowel.
# Short words ("No.", "Oh.") still end their sentences.
_ABBREVIATION = re.compile(r"(?:^|\s)[A-Z][b-df-hj-np-tv-z]{0,2}\.$")


def _cut(piece, maximum):
    """Where to end ``piece`` (a full-length slice), or 0 when it has no break at all."""
    sentences = [match.end() for match in _SENTENCE_CUT.finditer(piece)
                 if not _ABBREVIATION.search(piece[:match.start() + 1])]
    if sentences:
        return sentences[-1]
    for pattern in (_CLAUSE_CUT, _PHRASE_CUT):
        breaks = [match.end() for match in pattern.finditer(piece) if match.end() >= maximum // 4]
        if breaks:
            return breaks[-1]
    return piece.rfind(" ") + 1


def split_text(text, maximum):
    """Contiguous, exact slices of at most ``maximum`` characters, cut at the best break (``_cut``)."""
    start = 0
    while start < len(text):
        end = min(start + maximum, len(text))
        if end < len(text):
            cut = _cut(text[start:end], maximum)
            if cut > 0:
                end = start + cut
        yield start, end
        start = end


def ranges(indices):
    result = []
    for index in indices:
        if result and result[-1]["end"] == index:
            result[-1]["end"] += 1
        else:
            result.append({"start": index, "end": index + 1})
    return result


SPLIT_LONG_WORDS = 10   # a crowd's sentence longer than this is shared out at its clauses
SPLIT_MIN_WORDS = 3     # neither side of a clause cut is shorter than this


def _words(text):
    return len(re.findall(r"[^\W_][\w'’-]*", text))


def split_pieces(text, maximum, *, keeps=lambda start, end: True):
    """Contiguous spans of a crowd's line for its voices to share (ensemble mode ``split``).

    Cut after each sentence; a sentence longer than ``SPLIT_LONG_WORDS`` words is also cut at its
    clauses (; : , and dashes) when both sides keep ``SPLIT_MIN_WORDS`` words. ``keeps(start, end)``
    refuses a cut that would split something (a pronunciation or a scoped control), and a piece longer
    than ``maximum`` characters is cut further as any chunk is (``split_text``)."""
    cuts = {match.end() for match in _SENTENCE_CUT.finditer(text)
            if match.end() < len(text) and not _ABBREVIATION.search(text[:match.start() + 1])}
    sentences = sorted({0, *cuts, len(text)})
    for start, end in zip(sentences, sentences[1:]):
        if _words(text[start:end]) <= SPLIT_LONG_WORDS:
            continue
        for pattern in (_CLAUSE_CUT, _PHRASE_CUT):
            for match in pattern.finditer(text, start, end):
                point = match.end()
                before = max([start, *(cut for cut in cuts if cut < point)])
                after = min([end, *(cut for cut in cuts if cut > point)])
                if point < end and min(_words(text[before:point]), _words(text[point:after])) >= SPLIT_MIN_WORDS:
                    cuts.add(point)
    edges = [0, *sorted(cut for cut in cuts if keeps(0, cut) and _words(text[cut:]) and _words(text[:cut])),
             len(text)]
    spans = []
    for start, end in zip(edges, edges[1:]):
        spans.extend((start + low, start + high) for low, high in split_text(text[start:end], maximum))
    return spans or [(0, len(text))]


def is_silent_control(text: str) -> bool:
    """Return whether exact chunk text is a deliberate no-speech control.

    A standalone run of asterisks (one or more) is a typographic scene divider:
    a lone asterisk is a divider in this layout too, and asterisk-only text has
    no speakable words in any case. Asterisks mixed with any other content
    retain their ordinary speech policy.
    """
    return not normalize_words(text) or _SCENE_DIVIDER.fullmatch(text) is not None


def chunk_speakers(chunk):
    """Return performers in order; simultaneous entries are never alternatives."""
    if "paragraph_turns" in chunk:
        speakers = []
        for turn in chunk["paragraph_turns"]:
            for speaker in chunk_speakers(turn):
                if speaker not in speakers:
                    speakers.append(speaker)
        return speakers
    row = chunk["segment"]
    if "ensemble" in chunk:
        # A collective voice's line, resolved by the plan (``ensemble_plan``).
        from .ensemble_plan import validate_resolution
        return validate_resolution(chunk)
    if "simultaneous_speakers" in row:
        speakers = row["simultaneous_speakers"]
        if (not isinstance(speakers, list) or len(speakers) < 2
                or row.get("role_id") is not None or row.get("voice_id") is not None
                or any(not isinstance(speaker, dict)
                       or set(speaker) != {"role_id", "voice_id"}
                       or not all(isinstance(speaker[key], str) and speaker[key]
                                  for key in ("role_id", "voice_id")) for speaker in speakers)
                or len({speaker["role_id"] for speaker in speakers}) != len(speakers)
                or len({speaker["voice_id"] for speaker in speakers}) != len(speakers)):
            raise ValueError(f"Invalid simultaneous speakers for segment {row['id']}")
        return [dict(speaker) for speaker in speakers]
    if row.get("role_id") is None or row.get("voice_id") is None:
        return []
    return [{"role_id": row["role_id"], "voice_id": row["voice_id"]}]


def collective_summary(bundle, chapters):
    """Groups in the planned chapters: the ones a person cast, and proposals nobody has yet.

    A proposal never blocks a render: its lines are spoken by the group's own
    voice, as before, until a person casts its ensemble in the cast screen.
    """
    from ..ensembles import ensemble, voice_count
    voices = {voice["id"]: voice for voice in bundle["cast"].get("voices", [])}
    speaking = {chunk["segment"].get("voice_id") for chapter in chapters for chunk in chapter["chunks"]}
    lanes = sum(len(chunk["ensemble"]["performers"]) for chapter in chapters for chunk in chapter["chunks"]
                if chunk.get("ensemble") and chunk["ensemble"].get("recipe"))
    proposed, cast = [], []
    for character in bundle["cast"].get("characters", []):
        voice_id = character.get("voice_id")
        if voice_id not in speaking:
            continue
        chosen = ensemble(voices.get(voice_id))
        if chosen is not None:
            cast.append({"name": character["name"], "mode": chosen["mode"], "voices": voice_count(voices.get(voice_id))})
        elif isinstance(character.get("group"), dict):
            proposed.append({"name": character["name"], "proposed_voices": character["group"].get("proposed_voices"),
                             "proposed_mode": character["group"].get("proposed_mode")})
    murmurs = sum(len(chapter.get("murmur_spans", [])) for chapter in chapters)
    waiting = sorted({item["group"] for chapter in chapters for item in chapter.get("murmur_skipped", [])})
    return {"cast": cast, "proposed": proposed, "lane_takes": lanes,
            **({"murmurs": murmurs} if murmurs else {}), **({"murmurs_waiting": waiting} if waiting else {})}


def _keeps(performance, spoken):
    """``keeps(start, end)`` for ``split_pieces``: a cut must leave every scoped control whole."""
    if not performance or not performance.get("controls"):
        return lambda start, end: True
    from ..performance_plan import slice_performance

    def keeps(start, end):
        try:
            slice_performance(performance, spoken, 0, end)
            slice_performance(performance, spoken, end, len(spoken))
        except ValueError:
            return False
        return True
    return keeps


def make_plan(bundle, config):
    from .book_context import resolve_book_config
    config = resolve_book_config(bundle, config)
    settings = config["render"]
    selected = settings["chapter_numbers"] or list(range(1, len(bundle["chapters"]) + 1))
    if any(n > len(bundle["chapters"]) for n in selected):
        raise ValueError("Configured chapter number is outside the bundle")
    selected = set(selected)
    # Ignored chapters are frozen per invocation (chapter_ignores.freeze);
    # standalone planning still reads live choices on every invocation.
    from ..chapter_ignores import SNAPSHOT_KEY, bundle_document, ignored_indices
    ignored = config.get(SNAPSHOT_KEY)
    if ignored is None:
        ignored = ignored_indices(bundle["directory"], bundle_document(bundle))
    # Ignored lines (line_ignores): planned as if the book did not hold them.
    from ..line_ignores import anchor_murmurs, kept_rows, planned as planned_line_ignores, whole_blocks
    ignored_lines = planned_line_ignores(bundle, config)
    # A chapter whose every passage is ignored is planned like an ignored chapter.
    ignored = frozenset(ignored) | {index for index, item in enumerate(bundle["chapters"])
                                    if item["rows"] and not kept_rows(item["rows"], ignored_lines)}
    from .performance_runtime import (load_render_performance, row_performance,
                                      protected_spans, bind_chunk_performance)
    # Ignored chapters make no synthesis demand: only the chapters the plan
    # still renders require a prepared performance plan.
    included = {number for number in selected if number - 1 not in ignored}
    performances = load_render_performance(bundle, settings, included) if included else None
    from .pronunciation_runtime import confirmed_pronunciations, merge_row_pronunciations
    # A render invocation freezes this policy for paragraph recovery, which can
    # rebuild the plan after a human edits this book or a continuation ancestor.
    # Standalone planning still reads live decisions on every invocation.
    pronunciations = config.get("_pronunciation_snapshot")
    if pronunciations is None:
        pronunciations = confirmed_pronunciations(bundle["directory"])
    from .name_pronunciation_runtime import name_pronunciation_snapshot, row_matches
    scoped = (config["_name_pronunciation_snapshot"] if "_name_pronunciation_snapshot" in config else
              name_pronunciation_snapshot(bundle, pronunciations,
                                          ignored_blocks=ignored_block_ids(bundle, ignored)
                                          | whole_blocks(bundle, ignored_lines)))
    from .name_pronunciation_tags import named_pronunciation_snapshot, with_tagged_names
    named = (config["_tagged_name_snapshot"] if "_tagged_name_snapshot" in config else
             named_pronunciation_snapshot(bundle, ignored=ignored, lines=ignored_lines))
    from ..character_merge import revoiced_segment_ids
    # A character merge moved these lines to another voice: their speakers are
    # part of their chunk identity, so they render again under new chunk IDs.
    revoiced = revoiced_segment_ids(bundle["manifest"].get("provenance", {}))
    chapters, errors, used = [], [], set()
    cast_voices = {voice["id"]: voice for voice in bundle["cast"].get("voices", [])}
    established_series = bundle["manifest"].get("provenance", {}).get("series", {}).get("series_id")
    if established_series and config["voices"]["series_id"] != established_series:
        errors.append("Configured voices.series_id differs from the analyzer series ID; reuse the exact series ID")
    # Review flags are advisory, including the ready=false value in older
    # bundles. load_bundle validates fidelity and cast links; the plan checks
    # that every selected spoken passage has an actual performer below.
    for number, item in enumerate(bundle["chapters"], 1):
        if number not in selected:
            continue
        if number - 1 in ignored:
            # An ignored chapter keeps its identity and display metadata but
            # contributes no chunks, so it joins neither missing-speaker
            # errors, voice_ids, nor any readiness scan.
            chapters.append({"number": number, "id": f"chapter-{number:04d}",
                             "title": item["entry"]["title"], "script_path": item["entry"]["path"],
                             "chunks": [], "ignored": True})
            continue
        chunks = []
        split_last = {}  # group voice -> the voice of its last split piece in this chapter
        from .ensemble_plan import resolve_chapter
        rows = kept_rows(item["rows"], ignored_lines)
        # A line's space (``voice_space``, from the text) is added while the chapter is put together
        # (voice_sound): it lives on the chapter, so the line's chunk, request and grouping never change.
        # A person's "none" keeps the voice's own sound.
        line_spaces = {row["id"]: row["voice_space"]["space"] for row in rows
                       if (row.get("voice_space") or {}).get("space") in {"small_room", "hall", "vast"}}
        # A line said over the one before it (``overlap``, line_overlaps) is mixed over it the same way.
        line_overlaps = {row["id"]: row["overlap"]["mode"] for row in rows
                         if (row.get("overlap") or {}).get("mode") in {"together", "interrupt"}}
        # Who chose a field (``person_choices``) is no part of what is heard.
        rows = [{key: value for key, value in row.items() if key not in {"voice_space", "overlap", "person_choices"}}
                if "voice_space" in row or "overlap" in row or "person_choices" in row else row for row in rows]
        ensembles = resolve_chapter(rows, cast_voices, f"chapter-{number:04d}")
        for row in rows:
            spoken, _ = build_spoken(row)
            resolution = ensembles.get(row["id"])
            from .ensemble_plan import split_line
            # A line to split is resolved piece by piece below; until then its speakers are all its voices.
            speakers = (deepcopy(resolution["performers"]) if split_line(resolution) else
                        chunk_speakers({"segment": row, **({"ensemble": resolution} if resolution else {})}))
            if not is_silent_control(spoken) and not speakers:
                errors.append(f"Missing voice for segment {row['id']}; resolve attribution before synthesis")
            spans = list(split_text(spoken, settings["max_chunk_chars"])) or [(0, 0)]
            performance = row_performance(row, performances, normalization=False)
            matches = row_matches(row, pronunciations, scoped) if scoped is not None else None
            performance = merge_row_pronunciations(row, performance, pronunciations,
                matches=with_tagged_names(row, pronunciations, matches, named))
            spans = protected_spans(spoken, spans, performance, settings["max_chunk_chars"])
            from .ensemble_plan import fallback_resolution, piece_resolution, split_line
            pieces = None
            if split_line(resolution):
                # A crowd talking: its voices share the line, piece by piece (ensemble mode ``split``).
                spans = protected_spans(spoken, split_pieces(spoken, settings["max_chunk_chars"],
                                                             keeps=_keeps(performance, spoken)),
                                        performance, settings["max_chunk_chars"])
                if len(spans) < 2 or len(resolution["performers"]) < 2:
                    resolution = fallback_resolution(resolution)
                else:
                    order = resolution["performers"]
                    if split_last.get(row["voice_id"]) == order[0]["voice_id"]:
                        order = order[1:] + order[:1]  # the last line's last voice does not open this one
                    resolution = dict(resolution, performers=order)
                    pieces = len(spans)
                speakers = chunk_speakers({"segment": row, "ensemble": resolution}) if pieces is None else speakers
            for piece_index, (start, end) in enumerate(spans):
                speech = spoken[start:end]
                chunk = {
                    "segment": row, "spoken_text": speech, "spoken_start": start, "spoken_end": end,
                    "source_ranges": spoken_source_ranges(row, start, end),
                    "silent_control": is_silent_control(speech),
                }
                identity = {"source": chunk_identity_fingerprint(bundle["manifest"]),
                            "segment": row["id"], "start": start, "end": end, "spoken_text": speech}
                piece = None
                if pieces is not None:
                    piece = piece_resolution(resolution, piece_index, pieces,
                                             digest(dict(identity, piece=piece_index)))
                    split_last[row["voice_id"]] = piece["performers"][0]["voice_id"]
                if row["id"] in revoiced or resolution is not None:
                    # A collective voice's performers are part of its line's identity, so
                    # take marks and choices never move to another member.
                    identity["speakers"] = sorted(speaker["voice_id"] for speaker in
                                                  (piece["performers"] if piece else speakers))
                if piece is not None:
                    identity["piece"] = [piece_index, pieces]
                if resolution is not None:
                    chunk["ensemble"] = deepcopy(piece or resolution)
                chunk["chunk_id"] = digest(identity)[:32]
                bind_chunk_performance(chunk, performance, sparse=performances is None)
                if not chunk["silent_control"]:
                    used.update(speaker["voice_id"] for speaker in speakers)
                chunks.append(chunk)
        from .murmur import plan_spans
        murmur_spans, murmur_skipped = plan_spans(item["rows"], bundle["cast"])
        murmur_spans = anchor_murmurs(murmur_spans, item["rows"], ignored_lines)
        chapters.append({"number": number, "id": f"chapter-{number:04d}", "title": item["entry"]["title"],
                         "script_path": item["entry"]["path"], "chunks": chunks,
                         **({"murmur_spans": murmur_spans} if murmur_spans else {}),
                         **({"line_spaces": line_spaces} if line_spaces else {}),
                         **({"line_overlaps": line_overlaps} if line_overlaps else {}),
                         **({"murmur_skipped": murmur_skipped} if murmur_skipped else {})})
    return {"format": "audiobook-render-plan", "version": 1,
            "bundle_hash": bundle["bundle_hash"], "source_fingerprint": bundle["manifest"]["source_fingerprint"],
            "book": bundle["source"]["book"], "series_id": config["voices"]["series_id"],
            "voice_ids": sorted(used), "chapters": chapters, "errors": errors,
            "collective_voices": collective_summary(bundle, chapters),
            "review_items": max(len(bundle["reviews"]), len(bundle.get("implied_reviews", []))),
            "partial_book": len(selected) != len(bundle["chapters"])}
