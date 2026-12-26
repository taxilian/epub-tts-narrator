"""What a book's saved render work holds while no render runs: every chapter's state, failures, the audiobook.

Read only, no model and no engine: the plan the next render would make (``workflow._preflight``, grouped as
``plan`` and ``cache-report`` do), each chapter's checkpoint compared with it by the renderer's own rules
(``workflow._chapter_audio_differences``), the failures the last render recorded and the published audiobook.
``run_saved`` words it for the front ends.

A chapter is ``saved`` (rendered, nothing that can be told without the engine changed), ``changed`` (``why``
says what), ``not rendered`` or ``failed``/``blocked``. The speech model, its settings and the saved clips
themselves are checked only when a render reaches the chapter.
"""

from __future__ import annotations

from pathlib import Path

from .common import digest


def _quiet(*_values, **_named):
    return None


def _voices(plan, store):
    """``(recorded voices, voice IDs with none yet)`` of the plan."""
    voices = {voice_id: store.load(store.canonical_id(voice_id)) for voice_id in plan["voice_ids"]}
    return ({voice_id: voice for voice_id, voice in voices.items() if voice is not None},
            [voice_id for voice_id, voice in voices.items() if voice is None])


def _chapter_state(bundle, plan_chapter, work, voices):
    """``(state, why)`` of one planned chapter from its checkpoint."""
    from .bundle import chunk_identity_fingerprint, chunk_speakers
    from .chapter_changes import why_rendered
    from .workflow import (_chapter_audio_differences, _chapter_audio_plan, _display_restore_context, _read_checkpoint,
                           voice_owner)
    from .chapter_records import checkpoint_path
    if not checkpoint_path(work, plan_chapter).is_file():
        return "not rendered", None
    try:
        saved = _read_checkpoint(work, plan_chapter)
    except (ValueError, OSError, RuntimeError):
        return "changed", "its saved record cannot be read"
    context = (saved or {}).get("context")
    if not isinstance(context, dict):
        return "saved", None
    used = {speaker["voice_id"] for chunk in plan_chapter["chunks"] if not chunk["silent_control"]
            for speaker in chunk_speakers(chunk)}
    current = dict(context, chapter_hash=digest(plan_chapter), source_fingerprint=chunk_identity_fingerprint(bundle["manifest"]),
                   total_chapters=len(bundle["chapters"]),
                   voice_assets={voice_id: voices[voice_id]["asset_hash"] if voice_id in voices else None
                                 for voice_id in sorted(used)})
    if "plan_audio_hash" in context:
        current["plan_audio_hash"] = digest(_chapter_audio_plan(plan_chapter))
    restore = _display_restore_context(saved, current, plan_chapter)
    differences = _chapter_audio_differences(context, restore)
    if not differences:
        return "saved", None
    return "changed", why_rendered(context, restore, differences, owner=lambda voice_id: voice_owner(bundle, voice_id, with_id=False))


def _outline(directory, work):
    """The chapters by the manifest and their checkpoints alone, when no plan can be made."""
    from .chapter_records import checkpoint_path
    from .render_queue import _chapter_outline
    return [{**entry, "state": "saved" if checkpoint_path(work, entry["number"]).is_file() else "not rendered",
             "why": None} for entry in _chapter_outline(directory) or []]


def _failures(work, plan, bundle):
    """The chapters the last render reported failed, each with where its passage sits and its text."""
    from ..review_tui_render import load_failed_chapters
    from .workflow import _failure_passage, _failure_text
    planned = {chapter["number"]: chapter for chapter in (plan or {}).get("chapters", [])}
    found = []
    for number, failure in sorted(load_failed_chapters(work).items()):
        record, text = {key: value for key, value in failure.items() if value != []}, None
        if number in planned:
            linkage = {key: failure[key] for key in ("segment_ids", "chunk_id", "request_hash") if failure.get(key)}
            record.update(_failure_passage(bundle, planned[number], linkage))
            text = _failure_text(planned[number], linkage)
        found.append({"record": record, "passage": text})
    return found


def audiobook(output):
    """The published audiobook in ``output`` as its own record says: file, length and when made; or None."""
    from .common import read_json
    output = Path(output)
    try:
        record = read_json(output / "audio-manifest.json")
        name = record["audiobook"]["path"]
        file = output / name
        if Path(name).name != name or file.is_symlink():
            return None
        found = file.stat()
    except (OSError, ValueError, KeyError, TypeError):
        return None
    seconds = record.get("duration_seconds")
    return {"path": file, "name": name, "bytes": found.st_size, "made": found.st_mtime,
            "seconds": seconds if isinstance(seconds, (int, float)) else None}


def saved_render(directory, config):
    """``{"work", "output", "chapters", "failures", "error", "problem", "unlabelled", "unmade", "audiobook"}``
    of a book.

    ``error`` is what stopped the last render as a whole, ``problem`` why the next one cannot start as things
    are, ``unlabelled`` the chosen words whose uses must be labelled first, ``unmade`` the names of voices with no recording yet (made in cast)."""
    from .book_context import resolve_book_config
    from .bundle import load_bundle
    from .common import read_json
    from .pool import planned_capabilities
    from .workflow import RenderBlocked, _attach_murmurs, _preflight, voice_owner
    from copy import deepcopy
    bundle = load_bundle(directory)
    resolved = resolve_book_config(bundle, deepcopy(config))
    work = Path(resolved["render"]["work_dir"])
    plan, chapters, problem, unmade, unlabelled = None, None, None, [], []
    try:
        settled, plan, store = _preflight(bundle, resolved, chapters_only=True, read_only=True,
                                          capabilities=planned_capabilities(resolved))
        voices, missing = _voices(plan, store)
        unmade = [voice_owner(bundle, voice_id, with_id=False) for voice_id in missing]
        _attach_murmurs(plan, voices, settled, work, notify=_quiet)
        from .spoken_ending import is_opening
        chapters = []
        for chapter in plan["chapters"]:
            if chapter.get("ignored") or not chapter["chunks"]:
                continue
            state, why = _chapter_state(bundle, chapter, work, voices)
            chapters.append({"number": chapter["number"], "title": chapter["title"], "blocks": len(chapter["chunks"]),
                             "first": is_opening(chapter), "state": state, "why": why})
    except (RenderBlocked, ValueError, OSError) as error:
        plan, unlabelled = None, list(getattr(error, "words", None) or getattr(error.__cause__, "words", []))
        problem = None if unlabelled else str(error)
        chapters = _outline(directory, work)
    status = {}
    try:
        status = read_json(work / "status.json")
    except (OSError, ValueError):
        pass
    failures = _failures(work, plan, bundle)
    stopped = status.get("status") == "blocked" and status.get("error_type") != "ChaptersRenderFailed"
    return {"work": work, "output": Path(resolved["render"]["output_dir"]), "chapters": chapters, "failures": failures,
            "error": {"error": str(status.get("error") or ""), "error_type": str(status.get("error_type") or "")}
            if stopped else None,
            "problem": problem, "unlabelled": unlabelled, "unmade": unmade, "audiobook": audiobook(resolved["render"]["output_dir"])}
