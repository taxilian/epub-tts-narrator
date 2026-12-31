"""Immutable local voice assets with read-only inheritance from earlier books."""

from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path
import re
import shutil
import tempfile
import uuid

from .audio_naming import descriptive_audio_filename, validate_audio_filename
from .common import digest, file_hash, read_json, write_json
from .run_locks import JUNK


class VoiceStore:
    """Immutable voice references and explicit, reversible active selections.

    Callers must hold ``lock()`` while publishing or selecting voices. Revisions
    never overwrite a reference; only the small selection pointer is replaced.
    Original v1 assets remain in their original folders with unchanged hashes.

    ``parents`` are earlier books' stores, nearest first. Active lookup is live:
    a reference created in an earlier book after this store was opened is still
    available. All writes, candidate operations, and locks belong to this store.
    Inherited references are never copied just to reuse them. Returned bindings
    include ``inherited`` and ``voice_directory`` as unhashed lookup metadata.

    Bulk recasting replaces the active selection with a pending/failed marker.
    That marker stops local legacy and ancestor fallback until an explicit
    candidate selection succeeds; immutable references remain available as
    history. Descendants observe the nearest marker just like an active voice.

    ``alias_loader`` reads this book's editable explicit links on every lookup.
    In that mode saved alias metadata is an integrity-checked cache only; the
    current cast and local policy remain authoritative. Parent policy is never
    copied into the child's cache.
    """

    LEGACY_CANDIDATE = "legacy"

    def __init__(self, directory, series_id, *, aliases=None, cast=None, explicit_aliases=None,
                 parents=(), alias_loader=None, automatic_alias_loader=None, own_voice_loader=None):
        from .voice_bindings import canonical_aliases, cast_voice_owners, validate_aliases
        self.series_id = series_id
        self.directory = Path(directory) / digest(series_id)[:24]
        self.parents = self._parent_stores(parents)
        if alias_loader is not None and not callable(alias_loader):
            raise ValueError("A book voice alias loader must be callable")
        if alias_loader is not None and explicit_aliases:
            raise ValueError("Book voice aliases must come from the book alias file")
        if automatic_alias_loader is not None and not callable(automatic_alias_loader):
            raise ValueError("An automatic voice alias loader must be callable")
        self._alias_loader = alias_loader
        self._automatic_alias_loader = automatic_alias_loader
        if own_voice_loader is not None and not callable(own_voice_loader):
            raise ValueError("A book own-voice loader must be callable")
        self._own_voice_loader = own_voice_loader
        self._explicit_aliases = validate_aliases(explicit_aliases or {})
        self._aliases = validate_aliases({
            **(aliases or {}),
            **(canonical_aliases(cast, self._explicit_aliases) if cast is not None
               else self._explicit_aliases),
        })
        self._owners = cast_voice_owners(cast) if cast is not None else {}
        if (cast is not None or self.parents or alias_loader is not None or automatic_alias_loader is not None
                or own_voice_loader is not None):
            self._alias_state()

    @property
    def alias_loader(self):
        """The live local policy reader, when this store belongs to a book."""
        return self._alias_loader

    def _parent_stores(self, parents):
        """Flatten recursive ancestors in lookup order without changing ownership."""
        result, visited = [], {self.directory.resolve()}
        for parent in parents:
            if not isinstance(parent, VoiceStore) or parent.series_id != self.series_id:
                raise ValueError("Inherited voice stores must belong to the same series")
            for ancestor in (parent, *parent.parents):
                path = ancestor.directory.resolve()
                if path == self.directory.resolve():
                    raise ValueError("A voice store cannot inherit from itself")
                if path not in visited:
                    visited.add(path)
                    result.append(ancestor)
        return tuple(result)

    def _alias_files_key(self):
        """The stat of everything ``_local_alias_state`` reads, or None when its alias loader is not a known file reader."""
        from functools import partial
        from .book_aliases import read_book_aliases
        from .file_snapshot import stat_key
        loader = self._alias_loader
        files = [self.directory.parent, self.directory, self.directory / "voice-aliases.json"]
        if isinstance(loader, partial) and loader.func is read_book_aliases and not loader.keywords:
            files.append(Path(loader.args[0]))
        elif loader is not None and not getattr(loader, "constant_aliases", False):
            return None
        return [stat_key(path) for path in files]

    def _local_alias_state(self):
        """This store's checked alias policy, read again only when one of its files changes.

        Every voice lookup (``canonical_id``) needs it, and opening the cast
        looks up tens of thousands of voices; rereading and checking the same
        unchanged alias files each time took most of the cast screen's opening.
        """
        return self._local_state()[:3]

    def _local_state(self):
        """``_local_alias_state`` and this book's own voices (``own_voices``), read together."""
        key = self._alias_files_key()
        saved = getattr(self, "_saved_alias_state", None)
        if key is not None and saved is not None and saved[0] == key:
            return saved[1]
        own = frozenset(self._own_voice_loader()) if self._own_voice_loader is not None else frozenset()
        state = (*self._read_local_alias_state(), own)
        if key is not None and self._alias_files_key() == key:
            self._saved_alias_state = (key, state)
        return state

    def own_voices(self, *, local=False):
        """The voices a person gave their own recording although something tied them to another voice.

        ``local``: only this book's choices; otherwise the chain's, a later
        book's link (``d``) undoing an earlier book's choice for that voice.
        """
        if local:
            return self._local_state()[3]
        return self._chain_own()

    def _chain_own(self):
        own = set()
        for store in (*reversed(self.parents), self):
            _, explicit, _, local_own = store._local_state()
            own -= set(explicit)
            own |= local_own
        return frozenset(own)

    def _read_local_alias_state(self):
        from .voice_bindings import validate_aliases, validate_alias_ownership
        path = self.directory / "voice-aliases.json"
        saved, explicit, owners = {}, {}, {}
        if path.exists() or path.is_symlink():
            self._check_directory(self.directory, required=True)
            self._regular_file(path)
            record = read_json(path)
            fields = {"format", "version", "series_id", "aliases", "sha256"}
            if isinstance(record, dict) and record.get("version") == 2:
                fields |= {"explicit_aliases", "voice_owners"}
            if (not isinstance(record, dict) or set(record) != fields
                    or record["format"] != "audiobook-voice-aliases"
                    or type(record["version"]) is not int or record["version"] not in (1, 2)
                    or record["series_id"] != self.series_id
                    or record["sha256"] != digest({k: v for k, v in record.items() if k != "sha256"})):
                raise ValueError("Invalid series voice aliases or checksum")
            saved = validate_aliases(record["aliases"])
            if record["version"] == 2:
                explicit = validate_aliases(record["explicit_aliases"])
                owners = record["voice_owners"]
                if (not isinstance(owners, dict) or any(
                    not isinstance(key, str) or not key.strip()
                    or not isinstance(value, str) or not value.strip()
                    for key, value in owners.items()
                )):
                    raise ValueError("Invalid persisted voice character ownership")
                if any(saved.get(key) != value for key, value in explicit.items()):
                    raise ValueError("Explicit alias provenance does not match saved aliases")
        if self._alias_loader is not None:
            # This file is a checked cache, not editable book policy. Older
            # versions copied inherited policy into it, so its edges must not
            # freeze a parent's later edits or resurrect a deleted local edge.
            explicit = validate_aliases(self._alias_loader())
            aliases = validate_aliases({**self._aliases, **explicit})
        else:
            for key, value in self._aliases.items():
                if key in saved and saved[key] != value:
                    raise ValueError("A persisted voice alias has a different canonical identity")
            aliases = validate_aliases({**saved, **self._aliases})
            explicit = validate_aliases({**explicit, **self._explicit_aliases})
        if any(aliases.get(key) != value for key, value in explicit.items()):
            raise ValueError("Explicit alias provenance does not match effective aliases")
        for voice_id, character_id in self._owners.items():
            if (voice_id in owners and owners[voice_id] != character_id
                    and voice_id not in explicit):
                raise ValueError("A persisted voice ID now belongs to a different character")
        owners = {**owners, **self._owners}
        validate_alias_ownership(aliases, explicit, owners)
        return aliases, explicit, owners

    def _alias_state(self):
        """Combine identity evidence, never infer links from character names.

        The nearest explicit policy wins for its source voice, including over
        automatic cast relationships in later books. Without an explicit
        decision, conflicting automatic aliases fail closed. Ownership remains
        exact; names never establish identity.
        """
        from .voice_bindings import validate_aliases, validate_alias_ownership
        states = [store._local_alias_state() for store in (*reversed(self.parents), self)]
        aliases, explicit, owners = {}, {}, {}
        for _, local_explicit, _ in states:
            explicit.update(local_explicit)
        # A person's own-recording choice (cast D) unties a voice from whatever tied it: the cast, an
        # earlier book's link, an older author voice. The nearest book's choice wins (_chain_own).
        own = self._chain_own()
        for voice_id in own:
            explicit.pop(voice_id, None)
        for local_aliases, local_explicit, local_owners in states:
            for key, value in local_aliases.items():
                if key not in explicit and key not in own and key in aliases and aliases[key] != value:
                    raise ValueError("An inherited voice alias has a different canonical identity")
            for voice_id, character_id in local_owners.items():
                if (voice_id in owners and owners[voice_id] != character_id
                        and voice_id not in local_explicit):
                    raise ValueError("An inherited voice ID now belongs to a different character")
            aliases.update(local_aliases)
            owners.update(local_owners)
        aliases.update(explicit)
        aliases = validate_aliases(aliases)
        explicit = validate_aliases(explicit)
        if self._automatic_alias_loader is not None:
            # The active book may derive backwards-compatible identity links
            # from the whole chain. Re-evaluate after reading live explicit
            # policy, so inference never freezes or overrides a user's choice.
            derived = validate_aliases(self._automatic_alias_loader(dict(aliases)))
            aliases = validate_aliases({**derived, **aliases})
        for voice_id in own:
            aliases.pop(voice_id, None)
        validate_alias_ownership(aliases, explicit, owners)
        return aliases, explicit, owners

    def _alias_mapping(self):
        return self._alias_state()[0]

    def canonical_id(self, voice_id):
        aliases = self._alias_mapping()
        while voice_id in aliases:
            voice_id = aliases[voice_id]
        return voice_id

    def persist_aliases(self):
        """Save checked local metadata while the caller holds this store's lock."""
        # Validate the full chain, but never turn inherited policy into local
        # policy. Managed books keep editable decisions in their own root file.
        aliases, explicit, owners = self._alias_state()
        if self._alias_loader is not None:
            aliases, explicit, _ = self._local_alias_state()
            owners = dict(self._owners)
        path = self.directory / "voice-aliases.json"
        if not aliases and not owners and not (self._alias_loader is not None and path.exists()):
            return
        payload = {"format": "audiobook-voice-aliases", "version": 2,
                   "series_id": self.series_id, "aliases": aliases,
                   "explicit_aliases": explicit, "voice_owners": owners}
        self._prepare_directory(self.directory)
        write_json(path, {**payload, "sha256": digest(payload)})

    def folder(self, voice_id):
        return self.directory / digest(voice_id)[:24]

    @staticmethod
    def _validate_candidate_id(candidate_id, *, legacy=True):
        if (legacy and candidate_id == VoiceStore.LEGACY_CANDIDATE):
            return candidate_id
        if not isinstance(candidate_id, str) or not re.fullmatch(r"[0-9a-f]{32}", candidate_id):
            raise ValueError("Candidate ID must be a lowercase UUID hex string")
        return candidate_id

    def _candidate_folder(self, voice_id, candidate_id):
        self._validate_candidate_id(candidate_id)
        if candidate_id == self.LEGACY_CANDIDATE:
            return self.folder(voice_id)
        return self.directory / "candidates" / digest(voice_id)[:24] / candidate_id

    def _selection_path(self, voice_id):
        return self.directory / "selections" / (digest(voice_id)[:24] + ".json")

    def _check_directory(self, path, *, required=False):
        """Reject symlinks in every renderer-owned component, even dangling ones."""
        path = Path(path)
        relative = path.relative_to(self.directory)
        current = self.directory.parent
        for part in (None, self.directory.name, *relative.parts):
            if part is not None:
                current = current / part
            if current.is_symlink() or (current.exists() and not current.is_dir()):
                raise ValueError("Voice storage directories must not be symlinks or files")
        if required and not path.is_dir():
            raise ValueError("Voice candidate does not exist")

    def _prepare_directory(self, path):
        self._check_directory(path)
        path.mkdir(parents=True, exist_ok=True)
        self._check_directory(path, required=True)

    @staticmethod
    def _unfinished(folder):
        """Whether ``folder`` is a voice whose saving was stopped partway: its record is always written last.

        It counts as no voice at all, and the next save moves it to ``set-aside`` and takes its place."""
        return (folder.is_dir() and not folder.is_symlink() and not os.path.lexists(folder / "voice.json")
                and all(path.is_file() and path.suffix in (".wav", ".flac", ".sha256")
                        for path in folder.iterdir()))

    @staticmethod
    def _regular_file(path):
        if path.is_symlink() or not path.is_file():
            raise ValueError("Voice asset must be a regular, nonsymlink file")
        return path

    def _read_binding(self, voice_id, candidate_id):
        folder = self._candidate_folder(voice_id, candidate_id)
        self._check_directory(folder, required=True)
        self._regular_file(folder / "voice.json")
        self._regular_file(folder / "voice.sha256")
        record = read_json(folder / "voice.json")
        if (folder / "voice.sha256").read_text().strip() != file_hash(folder / "voice.json"):
            raise ValueError("Persisted voice metadata changed")
        if (not isinstance(record, dict) or
                record.get("format") != "audiobook-voice" or
                type(record.get("version")) is not int or record.get("version") != 1 or
                record.get("series_id") != self.series_id or record.get("voice_id") != voice_id):
            raise ValueError("Invalid voice registry binding")
        expected_id = None if candidate_id == self.LEGACY_CANDIDATE else candidate_id
        if record.get("candidate_id") != expected_id:
            raise ValueError("Invalid voice candidate binding")
        # A discriminated binding allows future engines with preset voice IDs.
        if record.get("kind") != "reference":
            raise ValueError("This engine requires a reference voice; preset bindings need a compatible backend")
        if (not isinstance(record.get("verification"), dict)
                or record.get("verification", {}).get("passed") is not True):
            raise ValueError("Persisted reference voice has no verified transcript")
        from .stored_audio import audio_hash, locate
        # Every recording is kept as its exact FLAC (``stored_audio``); older stores hold the WAV.
        # ``reference_audio`` names the WAV either way: engines read it through ``stored_audio``.
        loaded = dict(record, candidate_id=candidate_id, asset_hash=digest(record), inherited=False,
                      voice_directory=str(self.directory.resolve()))
        if "clips" in record:
            # A voice recorded as several clips keeps each clip as its own file, with the script it read.
            clips = record["clips"]
            if (not isinstance(clips, list) or len(clips) < 2 or any(key in record for key in
                                                                     ("reference_file", "reference_sha256", "reference_text"))):
                raise ValueError("Invalid voice clips: a voice of several clips names each clip and nothing else")
            loaded["clips"] = []
            for clip in clips:
                if (not isinstance(clip, dict) or not isinstance(clip.get("text"), str) or not clip["text"].strip()
                        or not isinstance(clip.get("sha256"), str)):
                    raise ValueError("Persisted reference clip has no script or checksum")
                path = folder.resolve() / validate_audio_filename(clip.get("file"), suffix=".wav")
                self._regular_file(locate(path))
                if audio_hash(path) != clip["sha256"]:
                    raise ValueError("Persisted voice reference changed; refusing to regenerate or replace it")
                loaded["clips"].append({"reference_audio": str(path), "reference_file": path.name,
                                        "reference_sha256": clip["sha256"], "reference_text": clip["text"]})
            return loaded
        if not isinstance(record.get("reference_text"), str) or not record["reference_text"].strip():
            raise ValueError("Persisted reference voice has no verified transcript")
        filename = validate_audio_filename(record.get("reference_file", "reference.wav"), suffix=".wav")
        path = folder.resolve() / filename
        self._regular_file(locate(path))
        if audio_hash(path) != record.get("reference_sha256"):
            raise ValueError("Persisted voice reference changed; refusing to regenerate or replace it")
        loaded["reference_audio"] = str(path)
        return loaded

    def _read_selection(self, voice_id):
        path = self._selection_path(voice_id)
        self._check_directory(path.parent)
        if not path.exists() and not path.is_symlink():
            return None
        self._regular_file(path)
        pointer = read_json(path)
        fields = {"format", "version", "series_id", "voice_id", "selection_sha256"}
        if (not isinstance(pointer, dict) or
                pointer.get("format") != "audiobook-voice-selection" or
                type(pointer.get("version")) is not int or pointer.get("version") not in (1, 2) or
                pointer.get("series_id") != self.series_id or pointer.get("voice_id") != voice_id):
            raise ValueError("Invalid active voice selection")
        state = pointer.get("state", "selected")
        if pointer["version"] == 2:
            fields.add("state")
        if state == "selected":
            fields |= {"candidate_id", "asset_hash"}
        elif pointer["version"] == 2 and state in ("pending", "failed"):
            fields |= {"error", "excluded_candidate_ids"}
        else:
            raise ValueError("Invalid active voice selection")
        if set(pointer) != fields:
            raise ValueError("Invalid active voice selection")
        if pointer["selection_sha256"] != digest({
                    key: value for key, value in pointer.items() if key != "selection_sha256"
                }):
            raise ValueError("Active voice selection changed")
        if state == "selected":
            self._validate_candidate_id(pointer["candidate_id"])
            if (not isinstance(pointer["asset_hash"], str) or
                    not re.fullmatch(r"[0-9a-f]{64}", pointer["asset_hash"])):
                raise ValueError("Active voice selection changed")
        else:
            excluded = pointer["excluded_candidate_ids"]
            if (not isinstance(excluded, list) or
                    any(not isinstance(item, str) for item in excluded) or
                    len(excluded) != len(set(excluded)) or
                    (state == "pending" and pointer["error"] is not None) or
                    (state == "failed" and (not isinstance(pointer["error"], str)
                                           or not pointer["error"].strip()))):
                raise ValueError("Invalid voice regeneration state")
            for candidate_id in excluded:
                self._validate_candidate_id(candidate_id)
        return pointer

    def _write_selection(self, voice_id, payload):
        path = self._selection_path(voice_id)
        self._prepare_directory(path.parent)
        if path.is_symlink():
            raise ValueError("Active voice selection must not be a symlink")
        write_json(path, {**payload, "selection_sha256": digest(payload)})

    def load(self, voice_id):
        """Resolve the nearest active reference without writing or copying it."""
        voice_id = self.canonical_id(voice_id)
        for store in (self, *self.parents):
            binding, regeneration = store._resolve_local(voice_id)
            if regeneration is not None:
                return None
            if binding is not None:
                return dict(binding, inherited=store is not self)
        return None

    def _load_local(self, voice_id):
        """Read a canonical ID locally; invalid overrides never fall through."""
        return self._resolve_local(voice_id)[0]

    def _resolve_local(self, voice_id):
        """Return (binding, regeneration marker), distinguishing missing from reset."""
        pointer = self._read_selection(voice_id)
        if pointer is not None:
            if pointer.get("state") in ("pending", "failed"):
                return None, pointer
            binding = self._read_binding(voice_id, pointer["candidate_id"])
            if binding["asset_hash"] != pointer["asset_hash"]:
                raise ValueError("Active voice candidate changed")
            return binding, None
        folder = self.folder(voice_id)
        self._check_directory(folder)
        if not folder.exists() or self._unfinished(folder):
            return None, None
        return self._read_binding(voice_id, self.LEGACY_CANDIDATE), None

    def regeneration_status(self, voice_id):
        """Resolve pending/failed recasting state with its owning book directory.

        An active nearer voice shadows an older marker. A nearer marker blocks
        all older references, including for descendants of the recasting book.
        """
        voice_id = self.canonical_id(voice_id)
        for store in (self, *self.parents):
            binding, marker = store._resolve_local(voice_id)
            if marker is not None:
                return {"voice_id": voice_id, "series_id": self.series_id,
                        "state": marker["state"], "error": marker["error"],
                        "excluded_candidate_ids": list(marker["excluded_candidate_ids"]),
                        "inherited": store is not self,
                        "voice_directory": str(store.directory.resolve())}
            if binding is not None:
                return None
        return None

    def invalidate(self, voice_id):
        """Clear a local active choice before bulk recasting under the caller's lock.

        No immutable asset is removed, and no ancestor store is changed. Old
        candidate IDs are retained so callers cannot automatically reuse them.
        """
        voice_id = self.canonical_id(voice_id)
        excluded = [item["candidate_id"] for item in self.list_candidates(voice_id)]
        self._write_selection(voice_id, {
            "format": "audiobook-voice-selection", "version": 2,
            "series_id": self.series_id, "voice_id": voice_id,
            "state": "pending", "error": None, "excluded_candidate_ids": excluded,
        })
        return self.regeneration_status(voice_id)

    def mark_regeneration_failed(self, voice_id, error):
        """Persist a caller-sanitized failure reason without restoring old voices."""
        voice_id = self.canonical_id(voice_id)
        if not isinstance(error, str) or not error.strip():
            raise ValueError("A voice regeneration failure requires an error message")
        pointer = self._read_selection(voice_id)
        if pointer is None or pointer.get("state") not in ("pending", "failed"):
            raise ValueError("Voice must be invalidated locally before recording regeneration failure")
        payload = {key: value for key, value in pointer.items() if key != "selection_sha256"}
        self._write_selection(voice_id, {**payload, "state": "failed", "error": error})
        return self.regeneration_status(voice_id)

    def load_candidate(self, voice_id, candidate_id):
        """Read a local revision; ancestor candidates cannot be selected here."""
        voice_id = self.canonical_id(voice_id)
        return self._read_binding(voice_id, candidate_id)

    def list_candidates(self, voice_id):
        """List local revisions only, with their effective selection state.

        The effective inherited reference is available through ``load()``. It
        is not a local candidate and must never be passed to local selection.
        """
        voice_id = self.canonical_id(voice_id)
        active = self.load(voice_id)  # Invalid or dangling pointers must fail closed.
        candidates = []
        legacy = self.folder(voice_id)
        self._check_directory(legacy)
        if legacy.exists() and not self._unfinished(legacy):
            candidates.append(self.load_candidate(voice_id, self.LEGACY_CANDIDATE))
        revisions = self.directory / "candidates" / digest(voice_id)[:24]
        self._check_directory(revisions)
        if revisions.exists():
            alternatives = []
            for path in sorted(revisions.iterdir()):
                if path.name in JUNK or self._unfinished(path):
                    continue
                self._validate_candidate_id(path.name, legacy=False)
                candidate = self.load_candidate(voice_id, path.name)
                created_ns = (path / "voice.json").stat().st_mtime_ns
                created_at = candidate.get("creation", {}).get("created_at")
                if isinstance(created_at, str):
                    try:
                        timestamp = datetime.fromisoformat(created_at)
                        if timestamp.tzinfo is not None:
                            created_ns = int(timestamp.timestamp() * 1_000_000_000)
                    except (ValueError, OverflowError):
                        pass  # Older integrations may not supply an ISO timestamp.
                alternatives.append((created_ns, path.name, candidate))
            candidates.extend(candidate for _, _, candidate in sorted(alternatives))
        return [
            dict(candidate, selected=active is not None and not active["inherited"] and
                 candidate["candidate_id"] == active["candidate_id"] and
                 candidate["asset_hash"] == active["asset_hash"])
            for candidate in candidates
        ]

    def select_candidate(self, voice_id, candidate_id, expected_asset_hash=None):
        """Activate a revision under the caller's series lock.

        ``expected_asset_hash``, when supplied, must match the CURRENT active
        binding, so an outdated audition cannot silently replace a newer choice.
        """
        voice_id = self.canonical_id(voice_id)
        active = self.load(voice_id)
        if expected_asset_hash is not None and (
                active is None or active["asset_hash"] != expected_asset_hash):
            raise ValueError("Active voice changed; reload before selecting a candidate")
        candidate = self.load_candidate(voice_id, candidate_id)
        pointer = {
            "format": "audiobook-voice-selection", "version": 2, "state": "selected",
            "series_id": self.series_id, "voice_id": voice_id,
            "candidate_id": candidate_id, "asset_hash": candidate["asset_hash"],
        }
        self._write_selection(voice_id, pointer)
        return self.load(voice_id)

    def discard_candidate(self, voice_id, candidate_id):
        """Delete one local take a person no longer wants, never the active one, under the caller's lock."""
        voice_id = self.canonical_id(voice_id)
        self.load_candidate(voice_id, candidate_id)       # this voice's own, and intact enough to name
        pointer = self._read_selection(voice_id)
        active = self.load(voice_id)
        if (pointer or {}).get("candidate_id") == candidate_id or (
                active is not None and not active["inherited"] and active["candidate_id"] == candidate_id):
            raise ValueError("This take is the voice in use")
        # Moved away whole first: a take half deleted would make the voice unreadable.
        with tempfile.TemporaryDirectory(prefix=".discarded-", dir=self.directory) as gone:
            self._candidate_folder(voice_id, candidate_id).rename(Path(gone) / "take")

    def withdraw(self, voice_id, expected_asset_hash, *, recording_sha256=None):
        """Give up this book's own choice so the nearest earlier book's applies again, under the caller's lock.

        Only a selected candidate's pointer is removed (``expected_asset_hash`` must be the one
        selected); every candidate stays, so selecting one brings it back. A voice an earlier
        book must answer for has to resolve there with the same recording (cast F moves a
        later book's recording into an earlier book, which the later one then inherits), or
        with ``recording_sha256`` when given (a pitch shift going back to the earlier
        book's unshifted recording it was made from).
        """
        voice_id = self.canonical_id(voice_id)
        pointer = self._read_selection(voice_id)
        if (pointer is None or pointer.get("state", "selected") != "selected"
                or pointer["asset_hash"] != expected_asset_hash):
            raise ValueError("Active voice changed; reload before giving up this book's choice")
        local = self._read_binding(voice_id, pointer["candidate_id"])
        inherited = None
        for store in self.parents:
            binding, marker = store._resolve_local(voice_id)
            if marker is not None or binding is not None:
                inherited = binding
                break
        from .reference_parts import recording_sha256 as recording_of
        expected = recording_of(local) if recording_sha256 is None else recording_sha256
        if inherited is None or recording_of(inherited) != expected:
            raise ValueError("No earlier book has this recording; this book keeps its own choice")
        self._selection_path(voice_id).unlink()
        return self.load(voice_id)

    def _publish(self, voice_id, profile, wav_path, reference_text, engine_identity,
                 report, metadata, *, candidate_id, level=False):
        """``wav_path``: one recording read with ``reference_text``, or a list of clips
        ``[{"audio": path, "text": script}]``, each kept as its own file (``reference_text`` None).
        ``level``: keep it at every voice's loudness (``reference_levels.level_recording``); for a new
        recording, never for a copy that must stay the one it was."""
        clips = None
        if isinstance(wav_path, (list, tuple)):
            clips = [dict(clip) for clip in wav_path]
            if reference_text is not None or not clips or any(
                    not isinstance(clip.get("text"), str) or not clip["text"].strip() for clip in clips):
                raise ValueError("Every reference clip is saved with the script it read")
            if len(clips) == 1:
                wav_path, reference_text, clips = clips[0]["audio"], clips[0]["text"], None
        if (not isinstance(report, dict) or report.get("passed") is not True or
                (clips is None and (not isinstance(reference_text, str) or not reference_text.strip()))):
            raise ValueError("Only a verified reference with an exact transcript can be saved")
        from .stored_audio import locate, materialize
        # A take kept as its exact FLAC (``stored_audio``) is saved as its WAV: engines read it by path.
        for path in ([clip["audio"] for clip in clips] if clips else [wav_path]):
            self._regular_file(locate(Path(path)))
        destination = self._candidate_folder(voice_id, candidate_id)
        self._check_directory(destination)
        if self._unfinished(destination):
            aside = self.directory / "set-aside" / f"{destination.name}-{uuid.uuid4().hex[:12]}"
            self._prepare_directory(aside.parent)
            destination.rename(aside)
        if destination.exists():
            raise ValueError("Voice candidate already exists; references are never replaced")
        self._prepare_directory(destination.parent)
        with tempfile.TemporaryDirectory(prefix=".voice-", dir=self.directory) as temp:
            stage = Path(temp)
            display_name = None
            if isinstance(profile, dict):
                for key in ("name", "display_name"):
                    if isinstance(profile.get(key), str):
                        display_name = profile[key]
                        break
            context = (voice_id, display_name) if display_name else (voice_id,)
            if level:
                from .reference_levels import level_recording, levelled_creation
                levelled, change = level_recording(
                    clips if clips is not None else [{"audio": wav_path, "text": reference_text}], stage, *context)
                if change is not None:
                    metadata = levelled_creation(metadata, change)
                    if clips is None:
                        wav_path = levelled[0]["audio"]
                    else:
                        clips = levelled
            record = {
                "format": "audiobook-voice", "version": 1, "kind": "reference",
                "series_id": self.series_id, "voice_id": voice_id, "profile": profile,
            }
            if clips is None:
                filename = descriptive_audio_filename("reference", *context, suffix=".wav")
                with materialize(wav_path, directory=stage) as source:
                    shutil.copyfile(source, stage / filename)
                record.update(reference_text=reference_text, reference_file=filename,
                              reference_sha256=file_hash(stage / filename))
                files = [(filename, record["reference_sha256"])]
            else:
                record["clips"], files = [], []
                for number, clip in enumerate(clips, 1):
                    filename = descriptive_audio_filename(f"reference-clip-{number}-of-{len(clips)}", *context,
                                                          suffix=".wav")
                    with materialize(clip["audio"], directory=stage) as source:
                        shutil.copyfile(source, stage / filename)
                    checksum = file_hash(stage / filename)
                    record["clips"].append({"file": filename, "sha256": checksum,
                                            "text": " ".join(clip["text"].split())})
                    files.append((filename, checksum))
            record.update({
                "created_with": engine_identity, "creation": metadata, "verification": report,
                "description_applied": metadata.get("description_applied", False),
            })
            if candidate_id != self.LEGACY_CANDIDATE:
                record["candidate_id"] = candidate_id
            write_json(stage / "voice.json", record)
            (stage / "voice.sha256").write_text(file_hash(stage / "voice.json") + "\n")
            from .stored_audio import locate, store_quietly
            # Kept as exact FLAC: the record still names the WAV and binds the WAV's checksum
            # (a WAV FLAC cannot hold exactly stays as it is).
            recordings = []
            for filename, checksum in files:
                store_quietly(stage / filename, expected_sha256=checksum)
                recordings.append(locate(stage / filename))
            # Reserve first, then publish manifest last, without overwriting.
            destination.mkdir()
            try:
                for recording in recordings:
                    os.link(recording, destination / recording.name)
                os.link(stage / "voice.sha256", destination / "voice.sha256")
                os.link(stage / "voice.json", destination / "voice.json")
            except BaseException:
                # All files in this just-reserved directory belong to this operation.
                shutil.rmtree(destination)
                raise
        return self.load_candidate(voice_id, candidate_id)

    def publish(self, voice_id, profile, wav_path, reference_text, engine_identity, report, metadata, *, level=False):
        voice_id = self.canonical_id(voice_id)
        destination = self.folder(voice_id)
        self._check_directory(destination)
        if (destination.exists() and not self._unfinished(destination)) or self._load_local(voice_id) is not None:
            raise ValueError("Voice already exists; reference voices are never implicitly replaced")
        if self.regeneration_status(voice_id) is not None:
            raise ValueError("Voice regeneration is pending or failed; explicitly recast and select a candidate")
        self._publish(voice_id, profile, wav_path, reference_text, engine_identity,
                      report, metadata, candidate_id=self.LEGACY_CANDIDATE, level=level)
        return self.load(voice_id)

    def publish_candidate(self, voice_id, profile, wav_path, reference_text, engine_identity,
                          report, metadata, *, candidate_id, level=False):
        """Save a verified alternative without selecting it or changing old assets."""
        voice_id = self.canonical_id(voice_id)
        self._validate_candidate_id(candidate_id, legacy=False)
        self.load(voice_id)  # Do not add revisions to an invalid active binding.
        return self._publish(voice_id, profile, wav_path, reference_text, engine_identity,
                             report, metadata, candidate_id=candidate_id, level=level)

    def lock(self):
        from .run_locks import acquire_briefly
        self._prepare_directory(self.directory)
        return acquire_briefly(self.directory / ".lock")
