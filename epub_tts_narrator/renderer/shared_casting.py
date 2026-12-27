"""The cast opened on the shared voices (``shared_voices``) instead of a book: ``cast shared-voices``.

Casting works on a cast, a voice store and drafts, so the shared voices get
their own, in ``<shared voices>/.casting``: one entry per shared voice, with no
chapters. Its takes, drafts, accents and traits are kept there exactly as a
book's are, by the same code (``CastingSession``). The shared voice itself
stays the record books import from. ``SharedCastingSession.reconcile`` keeps
the two alike after every change:

- a shared voice this workspace has not seen (published from a book) is copied in;
- one renamed, described or removed elsewhere is changed here too;
- one whose accepted take, words, accent, traits or description changed here is
  updated in place, under the same ID (``SharedVoices.update``);
- one made here becomes a shared voice once it has an accepted take.

Every take made here is a try (``CastingSession.tries``): it joins the voice's takes, and the shared voice changes
only when a person keeps one. The rest can be discarded (``discard_takes``).

No book changes: a book keeps its own copy until the voice is imported again.
A voice made from another (``add_changed``) is a person's clone (``voice_clones``) of
it, so every way cast changes a voice works; any shared voice can be the start,
one itself made from another included. A removed voice stays in the workspace's
cast without being offered, because the sidecars may still name its ID.

One program at a time opens the workspace (``Workspace.opened``).
"""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import re
import shutil
import threading
import uuid

from epub_tts_narrator.tui_jobs import described
from epub_tts_narrator.ui_flows import act

from .cast_tui_model import ASK_LANE, PLAYBACK_LANE, SAVE_LANE, CastController, EffectsDraft, display, label
from .casting import CastingSession, MAX_REFERENCE_CHARACTERS, _validate_text
from .common import digest, read_json, write_json
from .reference_parts import clip_count, recording_sha256
from .reference_parts import scripts as voice_scripts
from .shared_voices import (SharedVoices, as_binding, check_description, check_name, clips_words, original_scripts,
                            source_words)

NAME = "shared-voices"             # what ``cast`` takes in place of a book, wherever the folder is
TITLE = "Shared voices"
DIRECTORY = ".casting"
STATE = "shared-casting.json"
FORMAT = "audiobook-shared-casting"
BOOK_ID = "shared-voices"
IN_USE = "The shared voices are open in cast in another window or program: close them there first"
# What cast can do to them without its screen.
ACTIONS = {"interactive", "list"}


def library_directory(config):
    """The configured folder of the shared voices, or None."""
    value = (config.get("voices") or {}).get("shared_directory")
    return Path(value) if value else None


def names_library(path, config):
    """Whether ``cast PATH`` means the shared voices: their folder, or ``shared-voices`` where nothing has that name."""
    root = library_directory(config)
    if root is None:
        return False
    path = Path(path).expanduser()
    return path.resolve() == root.resolve() or str(path) == NAME and not path.exists()


def workspace_config(config):
    """``config`` without a book's own locations, so the workspace's are used."""
    result = deepcopy(config)
    for key in ("_book_directory", "_voice_parents", "_book_local_voices"):
        result.pop(key, None)
    result["voices"]["directory"] = result["voices"]["series_id"] = None
    for key in ("work_dir", "output_dir", "epub"):
        result["render"][key] = None
    return result


def cast_id(shared_id):
    return "shared_" + shared_id


def shared_id(voice_id):
    return voice_id.removeprefix("shared_")


class Workspace:
    """``<shared voices>/.casting``: the cast of the shared voices, and what it last saw of each."""

    def __init__(self, config):
        from .shared_voices import library_for
        self.library = library_for(workspace_config(config))
        self.directory = self.library.directory / DIRECTORY
        self.voices = {}

    @contextmanager
    def opened(self):
        """Hold the workspace for one open cast; ``ValueError`` when another program has it."""
        from .run_locks import holding
        if self.directory.is_symlink():
            raise ValueError("The shared voices' .casting folder must not be a symlink")
        self.directory.mkdir(parents=True, exist_ok=True)
        with holding(self.directory / ".open.lock", busy=IN_USE):
            self.voices = self._read()
            # What the code shared with books reads of a book: no analysis, no earlier books, no text.
            write_json(self.directory / "manifest.json", self.manifest())
            write_json(self.directory / "source.json", self.source())
            yield self

    def in_use(self):
        """Why the workspace cannot be opened now, or None."""
        from .run_locks import directory_lock_status
        lock = self.directory / ".open.lock"
        return IN_USE if lock.exists() and directory_lock_status(lock) else None

    @staticmethod
    def manifest():
        return {"format": FORMAT, "version": 1, "source_fingerprint": digest(FORMAT)}

    @staticmethod
    def source():
        return {"book": {"id": BOOK_ID, "title": TITLE, "authors": []}, "blocks": [], "chapters": []}

    def _read(self):
        path = self.directory / STATE
        if not path.exists() and not path.is_symlink():
            return {}
        record = None if path.is_symlink() else read_json(path)
        fields = {"name", "description", "designed_as", "source", "published", "synced", "removed", "descriptions"}
        if (not isinstance(record, dict) or record.get("format") != FORMAT or record.get("version") != 1
                or not isinstance(record.get("voices"), dict)
                or not all(re.fullmatch(r"shared_[0-9a-f]{32}", key) and isinstance(item, dict) and set(item) == fields
                           for key, item in record["voices"].items())):
            raise ValueError(f"The shared voices' casting record cannot be read: {path}")
        return record["voices"]

    def save(self):
        write_json(self.directory / STATE, {"format": FORMAT, "version": 1, "voices": self.voices})

    def cast(self):
        """The cast: one character, voice and role per shared voice, removed ones' voices only."""
        listed = sorted(self.voices.items(), key=lambda item: (item[1]["name"].casefold(), item[0]))
        kept = [(voice_id, item) for voice_id, item in listed if not item["removed"]]
        return {"characters": [{"id": f"character_{voice_id}", "name": item["name"], "aliases": [],
                                "voice_id": voice_id} for voice_id, item in kept],
                # The description the entry began with: takes that failed are found again by it (``rejected_takes``).
                "voices": [{"id": voice_id, "description": item["designed_as"]} for voice_id, item in listed],
                "roles": [{"id": f"role_{voice_id}", "kind": "dialogue", "character_id": f"character_{voice_id}",
                           "voice_id": voice_id, "description": item["name"]} for voice_id, item in kept]}

    def bundle(self):
        return {"directory": str(self.directory), "manifest": self.manifest(), "cast": self.cast(), "chapters": [],
                "source": self.source()}


class SharedCastingSession(CastingSession):
    """``CastingSession`` over the shared voices. ``workspace`` is held open (``Workspace.opened``) while it lives."""

    tries = True

    def __init__(self, workspace, config, **options):
        self.workspace, self.library = workspace, workspace.library
        self.damaged = []           # shared voices that cannot be used, left out of the cast
        self._library_guard = threading.RLock()
        self._workers = []          # open generation slots' sessions, told about voices added meanwhile
        from .recorded_voices import Recordings
        self.recordings = Recordings(workspace.directory / "recordings")   # a person's voices not saved yet
        super().__init__(workspace.bundle(), workspace_config(config), **options)
        self._apply_cast()

    @contextmanager
    def _changing(self):
        """Hold what every change of the voices themselves needs, always in this order."""
        with self._library_guard, self._locked():
            yield

    # The cast --------------------------------------------------------------------

    def _apply_cast(self):
        """Show the workspace's voices as they are now, also in the generation slots already open."""
        from .voice_clones import cast_voices
        with self._library_guard:
            cast = self.workspace.cast()
            damaged = {cast_id(voice["id"]) for voice in self.damaged}
            offered = [voice_id for voice_id, item in sorted(
                self.workspace.voices.items(), key=lambda item: (item[1]["name"].casefold(), item[0]))
                if not item["removed"] and voice_id not in damaged]
            for session in (self, *self._workers):
                session.bundle = {**session.bundle, "cast": deepcopy(cast)}
                session._profiles = {voice["id"]: deepcopy(voice) for voice in cast_voices(session.bundle, self.config)}
                session._cast_ids = list(offered)

    def _batch_worker(self, lease, resources, designer=None):
        with self._library_guard:
            worker = super()._batch_worker(lease, resources, designer)
            self._workers.append(worker)
            worker._cast_ids = list(self._cast_ids)
        return worker

    def write_missing_script(self, voice_id, *, config_path=None):
        written = super().write_missing_script(voice_id, config_path=config_path)
        if written:
            self._apply_cast()  # a voice added while the model wrote it
        return written

    def shared_voices(self):
        return self.library

    def unused_rows(self):
        return []

    def rows(self):
        rows = super().rows()
        for row in rows:
            item = self.workspace.voices[row["voice_id"]]
            # The last try's settings may differ from the kept take's: that is what trying is, not an outdated voice.
            row.update(description=item["description"], published=item["published"], notes={}, pronunciations={},
                       origin=source_words(item), tries=True, pitch_stale=False)
        return rows

    def _accept_locked(self, voice_id, candidate_id):
        """Put a take in use; a changed voice's next one then starts from the settings this one was made with."""
        selected = super()._accept_locked(voice_id, candidate_id)
        made = (selected.get("creation") or {}).get("derived_from")
        if self._profile(voice_id).get("derived_from") and isinstance(made, dict) and made.get("instruction"):
            draft = {**self._draft(voice_id, selected), "prompt": made["instruction"], "pitch": made.get("pitch") or 0}
            draft.pop("tuning", None)
            if made.get("tuning"):
                draft["tuning"] = deepcopy(made["tuning"])
            self._save_draft(voice_id, draft)
        return selected

    def item(self, voice_id):
        """The workspace's record of one voice it offers."""
        item = self.workspace.voices.get(voice_id)
        if item is None or item["removed"]:
            raise ValueError("That shared voice is no longer there")
        return item

    # New voices --------------------------------------------------------------------

    def check_new_name(self, value, *, besides=None):
        """The name as it is kept, or ``ValueError``: no other shared voice, made here or damaged, has it."""
        name = check_name(value)
        others = [item["name"] for voice_id, item in self.workspace.voices.items()
                  if not item["removed"] and voice_id != besides]
        others += [voice["name"] for voice in self.damaged if cast_id(voice["id"]) != besides]
        taken = next((other for other in others if other.casefold() == name.casefold()), None)
        if taken is not None:
            raise ValueError(f"There is already a shared voice named “{taken}”; choose another name")
        return name

    def _add(self, name, description, source):
        """A new entry with no recording yet, kept here until it has an accepted take."""
        voice_id = cast_id(uuid.uuid4().hex)
        name, description = self.check_new_name(name), check_description(description)
        self.workspace.voices[voice_id] = {
            "name": name, "description": description, "designed_as": description, "source": source,
            "published": False, "synced": None, "removed": False, "descriptions": {}}
        self.workspace.save()
        self._apply_cast()
        return voice_id

    def add_voice(self, *, name, description, accent="", speech_traits="", scripts=()):
        """A new voice to design from ``description``; returns its voice ID. Nothing is generated.

        ``scripts``: what its clips read, one each (that many clips are then
        recorded); none leaves them to the text model when it is generated.
        """
        from .speech_traits import save_accent, save_speech_traits, validate_accent
        from ..speech_traits import validate_speech_traits
        scripts = [_validate_text(" ".join(text.split()), "Sample text", MAX_REFERENCE_CHARACTERS) for text in scripts]
        if accent:
            validate_accent(accent)
        if speech_traits:
            validate_speech_traits(speech_traits)
        with self._changing():
            voice_id = self._add(name, description, {"kind": "made"})
            save_accent(self.bundle, self.config, voice_id, accent)
            if speech_traits:
                save_speech_traits(self.bundle, self.config, voice_id, speech_traits)
            if scripts:
                self.set_reference_clips(voice_id, len(scripts))
                self._save_draft(voice_id, {"prompt": description, "reference_text": scripts[0],
                                            "sample_source": {"kind": "user"},
                                            **({"extra_scripts": scripts[1:]} if scripts[1:] else {})})
        return voice_id

    def add_changed(self, base_id, *, name, description, direction, accent="", speech_traits=None):
        """A new voice to make from ``base_id``'s recording (a person's clone); returns its voice ID.

        How it is made (Drama 3's pitch, a ZONOS3 model's settings) is chosen
        with ``update_prompt``, as for any changed voice. ``speech_traits``
        None keeps the base voice's.
        """
        from .speech_traits import effective_speech_traits, save_accent, save_speech_traits, validate_accent
        from .voice_clones import save_clone
        base = self.item(base_id)
        if self.store.load(base_id) is None:
            raise ValueError(f"“{base['name']}” has no accepted take to start from")
        if accent:
            validate_accent(accent)
        traits = (effective_speech_traits(self.bundle, self.config, self._profiles.values())[base_id]
                  if speech_traits is None else speech_traits)
        with self._changing():
            voice_id = self._add(name, description, {"kind": "changed", "voice": base["name"]})
            save_clone(self.bundle, self.config, voice_id, base_id, direction, chains=True)
            self._apply_cast()
            save_accent(self.bundle, self.config, voice_id, accent)
            if traits:
                save_speech_traits(self.bundle, self.config, voice_id, traits)
        return voice_id

    def add_recorded(self, recording):
        """Make a shared voice of a person's recordings (``recorded_voices.Recording``); ``reconcile`` lists it here.

        Its clips stay where they are when it cannot be saved. No model is loaded.
        """
        with self._changing():
            self.check_new_name(recording.name)
            voice = recording.publish(self.library)
        self.notify(f"“{voice['name']}” is a shared voice now, with {clips_words(clip_count(voice))}: any book can import it")
        return cast_id(voice["id"])

    def check_recorded_words(self, recording):
        """Ask the recognizer what it hears in each clip and keep that beside the words given, which stay."""
        from .recorded_voices import heard_words
        verifier, differ = self._get_verifier(), []
        for take in recording.takes():
            heard = heard_words(take, take["text"], verifier)
            position = next((place for place, clip in enumerate(recording.clips)
                             if clip["take"] and clip["take"]["sha256"] == take["sha256"]), None)
            if position is None:
                continue   # recorded again meanwhile
            recording.set_heard(position, take["sha256"], heard)
            if not heard["same"]:
                differ.append(f"clip {position + 1}")
        self.notify(f"“{recording.name}”: the recognizer heard other words in {' and '.join(differ)}. The words given are "
                    "kept: listen, and correct whichever is wrong" if differ else
                    f"“{recording.name}”: the recognizer heard the words given")

    # A shared voice's own words, and its end --------------------------------------------

    def describe_voice(self, voice_id, *, name=None, description=None):
        """Change what people read when they choose this voice; its recording and next take stay as they are."""
        with self._changing():
            item = self.item(voice_id)
            name = item["name"] if name is None else self.check_new_name(name, besides=voice_id)
            description = item["description"] if description is None else check_description(description)
            if item["published"]:
                item["synced"] = self.library.edit(shared_id(voice_id), name=name, description=description,
                                                   expected=item["synced"])["sha256"]
            item.update(name=name, description=description)
            selected = self.store.load(voice_id)
            if selected is not None:
                item["descriptions"][recording_sha256(selected)] = description
            self.workspace.save()
            self._apply_cast()

    def made_from(self, voice_id):
        """The names of the voices here made from ``voice_id``."""
        return [self.workspace.voices[other]["name"] for other in self._cast_ids
                if (self._profiles[other].get("derived_from") or {}).get("voice_id") == voice_id]

    def remove_voice(self, voice_id):
        """Delete a shared voice with every take of it here. Voices made from it keep their recordings."""
        with self._changing():
            if self.item(voice_id)["published"]:
                self.library.remove(shared_id(voice_id))
            self._drop(voice_id)
            self.workspace.save()
            self._apply_cast()

    def _drop(self, voice_id):
        for other, profile in list(self._profiles.items()):
            if (profile.get("derived_from") or {}).get("voice_id") == voice_id:
                from .samples import MissingSampleScript
                try:
                    self.stop_cloning(other)
                    draft = self._draft(other, self.store.load(other))
                    self._save_draft(other, {**draft, "prompt": self.workspace.voices[other]["description"]})
                except MissingSampleScript:
                    pass  # stopped; its script is written when it is generated
        self.workspace.voices[voice_id]["removed"] = True
        folder = self.store.folder(voice_id)
        for path in (self.store._selection_path(voice_id), self._draft_path(voice_id)):
            if path.is_file() and not path.is_symlink():
                path.unlink()
        if folder.is_dir() and not folder.is_symlink():
            shutil.rmtree(folder)
        for path, _record in self._attempts_by_voice().get(voice_id, []):
            shutil.rmtree(path.parent, ignore_errors=True)

    # Keeping the shared voices and this cast alike ---------------------------------------

    def reconcile(self, *, check_audio=False):
        """Copy changes both ways (see the module); returns the names of the shared voices that changed.

        A voice that cannot be copied is said and tried again next time; the
        rest go on. ``check_audio`` also reads every shared clip.
        """
        from .speech_traits import accent_cues, effective_speech_traits
        changed, failed = [], set()

        def tried(voice_id, name, work):
            try:
                return work()
            except (ValueError, RuntimeError, OSError) as error:
                failed.add(voice_id)
                self.notify(f"“{name}” is not up to date in the shared voices: {error}")
                return None
        with self._changing():
            found = {cast_id(voice["id"]): voice for voice in self.library.voices(check_audio=check_audio)}
            self._leave_out_damaged(found)
            left_out = {cast_id(voice["id"]) for voice in self.damaged}
            for voice_id in dict.fromkeys([*self.workspace.voices, *found]):
                item, voice = self.workspace.voices.get(voice_id), found.get(voice_id)
                if voice_id in left_out or voice is None and (item["removed"] or not item["published"]):
                    continue
                if voice is None:
                    tried(voice_id, item["name"], lambda voice_id=voice_id: self._drop(voice_id))
                    self.notify(f"“{item['name']}” was removed from the shared voices, so it is removed here")
                elif item is None or item["removed"] or voice["sha256"] != item["synced"]:
                    tried(voice_id, voice["name"], lambda voice_id=voice_id, item=item: self._copy_in(voice_id, item))
                self.workspace.save()
            self._apply_cast()
            cues = accent_cues(self.bundle, self.config, store=self.store)
            traits = effective_speech_traits(self.bundle, self.config, self._profiles.values())
            for voice_id in self._cast_ids:
                if voice_id in failed:
                    continue
                item = self.workspace.voices[voice_id]
                if tried(voice_id, item["name"], lambda voice_id=voice_id, item=item: self._copy_out(
                        voice_id, item, found.get(voice_id), cues.get(voice_id) or "", traits[voice_id] or "")):
                    changed.append(item["name"])
                self.workspace.save()
            self._apply_cast()
        return changed

    def _leave_out_damaged(self, found):
        """Offer no voice whose record or clips cannot be used, said once; it is left exactly as it is."""
        known = {voice["id"]: voice for voice in self.damaged}
        self.damaged = [voice if voice["problem"] else known[voice["id"]] for voice in found.values()
                        if voice["problem"] or voice["id"] in known]
        for voice in self.damaged:
            if voice["id"] not in known:
                self.notify(f"The shared voice “{voice['name']}” cannot be used and is left out: {voice['problem']}")

    def _copy_in(self, voice_id, item):
        """The shared voice as it is now, here: its recording as the accepted take when it is another one."""
        from .speech_traits import save_accent, save_speech_traits
        voice = self.library.load(shared_id(voice_id))
        if item is None or item["removed"]:
            item = self.workspace.voices[voice_id] = {
                "name": voice["name"], "description": voice["description"], "designed_as": voice["description"],
                "source": deepcopy(voice["source"]), "published": True, "synced": None, "removed": False,
                "descriptions": {}}
        item.update(name=voice["name"], description=voice["description"], source=deepcopy(voice["source"]),
                    published=True)
        self._apply_cast()
        selected = self.store.load(voice_id)
        if (selected is None or recording_sha256(selected) != recording_sha256(voice)
                or voice_scripts(selected) != voice_scripts(voice)):
            binding = as_binding(voice, range(clip_count(voice)))
            # Its verification came with it, so no model is loaded to look at the shared voices.
            candidate = self._copy_recording(voice_id, self._profile(voice_id), binding, binding["creation"])
            self.store.select_candidate(voice_id, candidate["candidate_id"])
            first, *more = voice_scripts(voice)
            self._save_draft(voice_id, {"prompt": voice["description"], "reference_text": first,
                                        "sample_source": {"kind": "user"},
                                        **({"extra_scripts": more} if more else {})})
        save_accent(self.bundle, self.config, voice_id, voice["accent"])
        save_speech_traits(self.bundle, self.config, voice_id, voice["speech_traits"])
        self._samples.clear()
        item["descriptions"][recording_sha256(voice)] = voice["description"]
        item["synced"] = voice["sha256"]

    def _description(self, voice_id, item, selected, voice):
        """What people read about the voice as it sounds now: the words its take was made from, or the ones given to it."""
        known = item["descriptions"].get(recording_sha256(selected))
        if known is not None:
            return known
        made = (selected.get("creation") or {}).get("requested_description")
        before = (voice or {}).get("creation", {}).get("requested_description")
        if voice is None or self._profile(voice_id).get("derived_from") or not made or made == before:
            return item["description"]  # its first take, a changed voice, or the same take shifted or corrected
        # The words it was asked for, without the accent added to them for the designer.
        asked = self._draft(voice_id, selected)["prompt"]
        from .voice_prompts import voice_prompt_description
        return check_description(asked if asked in made else voice_prompt_description(made))

    def _copy_out(self, voice_id, item, voice, accent, speech_traits):
        """Bring the shared voice up to date with the accepted take here; whether anything changed."""
        selected = self.store.load(voice_id)
        if selected is None:
            return False  # its shared recording, if any, stays until a new take is accepted
        now = {"description": self._description(voice_id, item, selected, voice),
               "accent": accent, "speech_traits": speech_traits}
        recording = None
        if (voice is None or recording_sha256(selected) != recording_sha256(voice)
                or voice_scripts(selected) != voice_scripts(voice)):
            recording = original_scripts(self.bundle, self.config, selected, name=item["name"])
            if (voice is not None and recording_sha256(selected) == recording_sha256(voice)
                    and [clip["text"] for clip in recording] == voice_scripts(voice)):
                recording = None
        if recording is None and all(voice[key] == value for key, value in now.items()):
            return False
        if recording is None:
            recording = original_scripts(self.bundle, self.config, selected, name=item["name"])
        made = {"created_with": selected["created_with"], "verification": selected["verification"],
                "creation": selected.get("creation") or {}}
        if voice is None:
            saved = self.library.publish(recording, name=item["name"], source=item["source"],
                                         voice_id=shared_id(voice_id), **now, **made)
            self.notify(f"“{saved['name']}” is a shared voice now: any book can import it")
        else:
            saved = self.library.update(shared_id(voice_id), recording, expected=item["synced"], **now, **made)
            self.notify(f"Updated the shared voice “{saved['name']}”; books that use it keep their own copy")
        item.update(published=True, synced=saved["sha256"], description=saved["description"],
                    source=deepcopy(saved["source"]))
        item["descriptions"][recording_sha256(selected)] = saved["description"]
        return True


# The screen --------------------------------------------------------------------------------------------

EMPTY = "There are no shared voices yet: {n} makes one, and Publish, on a voice of any book, copies one here."
# What a book's cast says about a voice that means nothing here.
_BOOK_DETAILS = {"Voice ID", "Characters", "Passages", "Created from", "Your notes", "Pronunciations", "Sharing", "Shared",
                 "Several voices", "Crowd murmur", "Effects", "Recording from"}
START_DIRECTION = "speaking naturally"   # Drama 3 is always told something; this changes nothing


class PitchDraft(EffectsDraft):
    """The effects dialog with pitch alone: an effect or a space belongs to a voice in a book."""

    FIELDS = ("pitch",)


class SharedCastController(CastController):
    """``CastController`` over the shared voices: every finished job brings them up to date (``reconcile``)."""

    in_book = False
    tries = True

    def __init__(self, session, player, *, book=None, **options):
        super().__init__(session, player, **options)
        self.book = book          # the title of the book whose cast it was opened from, to go back to
        self._planned = None      # a voice being described that is not added yet, for the dialogs about it
        submit = self.jobs.submit

        def submit_reconciled(label, run, *, lane=None, **values):
            """Before a job counts as done, what it changed is in the shared voices."""
            if lane in (PLAYBACK_LANE, ASK_LANE):
                return submit(label, run, lane=lane, **values)

            def finished():
                try:
                    return run()
                finally:
                    self._reconcile()
            return submit(label, finished, lane=lane, **values)
        self.jobs.submit = submit_reconciled

    @property
    def flows(self):
        from .shared_cast_flows import FLOWS, WITHOUT_BOOK
        return FLOWS if self.book is not None else WITHOUT_BOOK

    def _reconcile(self, **options):
        try:
            self.session.reconcile(**options)
        except (ValueError, RuntimeError, OSError) as error:
            self.log(f"The shared voices are not up to date: {described(error)}", "error")

    def watched_files(self):
        """What changes when another program changes a shared voice (the web page looks while it is open)."""
        from .shared_voices import RECORD
        return sorted(self.session.library.directory.glob("*/" + RECORD))

    def changed_elsewhere(self):
        self._reconcile()

    def startup(self, *, playback_copies=True):
        self._reconcile(check_audio=True)
        self.jobs.submit("Save default voice drafts", self.session.prepare_samples)
        self.refresh()
        missing = sum(row.get("selected") is None for row in self._rows)
        if missing:
            self.log(f"{missing} voice(s) made here have no take in use yet, so no book can use them: "
                     f"{act('g')} makes one, {act('a')} uses it.")
        if playback_copies:
            self.prepare_playback()

    def row(self, voice_id):
        planned = self._planned
        return super().row(voice_id) or (planned if planned and planned["voice_id"] == voice_id else None)

    def toggle_all(self):
        return False  # every shared voice is listed

    def empty_words(self):
        return super().empty_words() if self.hidden() else EMPTY.format(n=act("n"))

    def details(self, row):
        shared = ("Any book can import it" if row["published"] else
                  "Not yet: it becomes a shared voice once you use one of its takes")
        found = []
        for title, text, key in super().details(row):
            if title == "Analysis description":
                title, key = "Description people read", "D"
            elif title == "Derived from":
                text, key = self.base_label(row), ""
            if title not in _BOOK_DETAILS:
                found.append((title, text, key))
        return [found[0], ("Shared", shared, ""),
                *([("Where it comes from", row["origin"], "")] if row.get("origin") else []), *found[1:]]

    def effects_draft(self, row):
        return PitchDraft(row)

    # New voices ----------------------------------------------------------------

    def bases(self, first=None):
        """The voices a new one can be made from: those with an accepted take, ``first`` (a voice ID) before the others."""
        return sorted((row for row in self._rows if row.get("selected") is not None),
                      key=lambda row: row["voice_id"] != first)

    def planned_row(self, base, name, accent):
        """A changed voice of ``base`` as the dialogs asking how to make it read one, before it is added."""
        from .zonos_voice import SMALL
        instruction = f"The same person, speaking with a {accent}." if accent and accent != base.get("accent") else ""
        self._planned = {
            "voice_id": "new:" + base["voice_id"], "characters": [name], "prompt": START_DIRECTION, "pitch": 0,
            "derived_from": {"voice_id": base["voice_id"], "instruction": START_DIRECTION, "basis": "user"},
            "derived_label": label(base), "base_clips": clip_count(base["selected"]), "tuning": None,
            "last_tunings": {SMALL: {"values": {"instruction": instruction}}} if instruction else {}}
        return self._planned

    def add_voice(self, *, designer=None, **voice):
        """Add a voice to design (``SharedCastingSession.add_voice``), and generate it with ``designer`` when given."""
        return self._add(voice["name"], lambda: self.session.add_voice(**voice),
                         designer and (lambda row: self.regenerate(row, designer)))

    def add_changed(self, base, *, name, description, accent, direction=None, pitch=None, tuning=None):
        """Add a voice made from ``base``'s recording and make it as the person chose (``change_settings``)."""
        return self._add(name, lambda: self.session.add_changed(
            base["voice_id"], name=name, description=description, accent=accent,
            direction=direction or START_DIRECTION),
            lambda row: self.regenerate(row, "local", pitch=pitch, tuning=tuning or None))

    def _add(self, name, add, make):
        def run():
            voice_id = add()
            self.refresh()
            if make:
                make(self.row(voice_id))
        return self.jobs.submit(f"Add {display(name)}", run, lane=SAVE_LANE)

    def add_recorded(self, recording):
        """Save a person's recordings as a shared voice; a failure keeps every clip."""
        def run():
            try:
                self.session.add_recorded(recording)
            except Exception:
                self.log(f"“{recording.name}” was not saved. Its recordings are kept: {act('n')} opens them again.", "error")
                raise
        return self.jobs.submit(f"Save {display(recording.name)}", run, lane=SAVE_LANE)

    def put_recording(self, recording, position, path):
        """Take the audio file at ``path`` as one clip of ``recording``; ``ValueError`` says why it cannot be."""
        recording.put(position, path, config=self.session.config)

    def check_recorded_words(self, recording):
        return self.jobs.submit(f"Listen to {display(recording.name)}'s words",
                                lambda: self.session.check_recorded_words(recording))

    # A shared voice's words, and its end -----------------------------------------------

    def describe_voice(self, row, *, name=None, description=None):
        what = "Rename" if name is not None else "Describe"
        return self._submit_save(f"{what} {label(row)}", lambda: self.session.describe_voice(
            row["voice_id"], name=name, description=description), row)

    def remove_voice(self, row):
        return self._submit(f"Remove {label(row)}", lambda: self.session.remove_voice(row["voice_id"]), row)


# ``cast shared-voices`` ---------------------------------------------------------------------------------


def command(args, config, *, book=None):
    """Open the shared voices in cast (``audiobook-render cast shared-voices``), or list them.

    ``book``: the title of the book whose cast it was opened from. Returns
    ``(exit code, what to open next)``: ``"book"`` when a person goes back to it.
    """
    import json
    import sys
    from epub_tts_narrator.tui_support import active_surface_host, wants_tui
    from .audition import AudioPlayer, playback_normalizer
    from .model_setup import ModelSetup
    action = args.action if book is None else "interactive"
    if action not in ACTIONS:
        raise ValueError(f"--action {action} works on a book; the shared voices take --action "
                         f"{', '.join(sorted(ACTIONS))}")
    if book is None and any(getattr(args, name, None) is not None for name in ("output", "work_dir", "epub")):
        raise ValueError("--output, --work-dir and --epub belong to a book; the shared voices keep their takes beside "
                         "themselves")
    host = active_surface_host() if action == "interactive" and not getattr(args, "plain", False) else None
    if action == "interactive" and host is None and not wants_tui(args):
        raise ValueError("The shared voices open in cast's full screen only: use a terminal without --plain, or the web "
                         "page")
    workspace = Workspace(config)
    with workspace.opened():
        session = SharedCastingSession(workspace, config, model_setup_factory=ModelSetup,
                                       notify=lambda message: print(message, file=sys.stderr))
        settings = config.get("casting", {})
        player = AudioPlayer(settings.get("player", ["/usr/bin/afplay"]),
                             normalizer=playback_normalizer(session.bundle, session.config))
        controller = None
        try:
            if action == "interactive":
                controller = SharedCastController(session, player, config_path=getattr(args, "config", None), book=book)
                if host is not None:
                    host("cast", controller, title=TITLE)
                else:
                    from .cast_tui import run_cast_tui
                    run_cast_tui(controller, title=TITLE)
                return 0, controller.open_next
            session.reconcile(check_audio=True)
            print(json.dumps(session.rows(), ensure_ascii=False, indent=2))
            return 0, None
        finally:
            player.stop()
            if controller is not None:
                controller.close()
            session.close()


__all__ = ["ACTIONS", "NAME", "SharedCastController", "SharedCastingSession", "TITLE", "Workspace", "command", "names_library"]
