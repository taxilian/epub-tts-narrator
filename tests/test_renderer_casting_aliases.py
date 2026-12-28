"""Casting duplicate choices reuse audio immediately without merging characters."""

from copy import deepcopy
from pathlib import Path
import unittest

from epub_tts_narrator.analysis_directory import continuation_registry, fresh_registry, publish_directory
from epub_tts_narrator.cli import export_bundle
from epub_tts_narrator.renderer.bundle import load_bundle
from epub_tts_narrator.renderer.common import read_json
from epub_tts_narrator.series import link_analysis
import test_book_voice_workflow as book_fixtures
from test_series import fixture, propose


class CastingAliasesTests(book_fixtures.BookFixture):
    def publish(self, number, parent=None, *, same_character=True, narrator_character=False):
        directory = self.root / f"book-{number:02}"
        document = fixture(sequel=parent is not None, narrator_character=narrator_character)
        document["source"]["book"].update(id=f"book-{number}", title=f"Journey {number}")
        document["cast"]["voices"].append({
            "id": "alternate-voice", "description": "An independent alternate narrator.", "traits": [],
        })
        document["cast"]["roles"].append({
            "id": "alternate-narrator", "kind": "narration", "character_id": None,
            "voice_id": "alternate-voice", "description": "The alternate narrator.",
        })
        if parent is None:
            registry = fresh_registry(directory)
        else:
            registry = continuation_registry(parent["directory"], document["source"])
            if same_character:
                propose(document, parent["cast"]["characters"][0]["id"])
        document = link_analysis(document, registry)
        publish_directory(document, registry, directory, export_bundle,
                          continue_from=parent["directory"] if parent else None)
        return load_bundle(directory)

    @staticmethod
    def ids(bundle):
        roles = bundle["cast"]["roles"]
        narrator = next(role["voice_id"] for role in roles if role["id"] == "narrator_main")
        alternate = next(role["voice_id"] for role in roles if role["description"] == "The alternate narrator.")
        return narrator, bundle["cast"]["characters"][0]["voice_id"], alternate

    def open_session(self, bundle):
        session = self.session(bundle, models=False)
        self.addCleanup(session.close)
        return session

    def save_reference(self, session, voice_id):
        audio = self.root / (voice_id + ".wav")
        audio.write_bytes(("verified-reference-" + voice_id).encode())
        with session._locked():
            return session.store.publish(
                voice_id, session._profile(voice_id), audio,
                "An established reference for this character.", {"engine": "fixture"},
                {"passed": True}, {"description_applied": True})

    def test_share_reuses_saved_target_immediately_and_on_reopen_without_changing_source_assets(self):
        book = self.publish(1)
        narrator, character, _ = self.ids(book)
        session = self.open_session(book)
        source = self.save_reference(session, narrator)
        target = self.save_reference(session, character)
        cast_before = deepcopy(session.bundle["cast"])
        saved_before = self.snapshot(session.store.directory)
        session._sample_default(narrator)
        self.assertTrue(session._samples)

        result = session.share_voice(narrator, character)

        self.assertEqual(result["local"], {narrator: character})
        self.assertEqual(result["affected_voice_ids"], [narrator])
        self.assertEqual(session._samples, {})
        rows = {row["voice_id"]: row for row in session.rows()}
        self.assertEqual(rows[narrator]["canonical_voice_id"], character)
        self.assertEqual(rows[narrator]["canonical_label"], session.voice_label(character),
                         "the cast list names the voice it uses, never by its ID")
        self.assertNotEqual(rows[narrator]["canonical_label"], character)
        self.assertEqual(rows[narrator]["selected"]["asset_hash"], target["asset_hash"])
        self.assertEqual(session.bundle["cast"], cast_before)
        after = self.snapshot(session.store.directory)
        self.assertTrue(all(after[path] == content for path, content in saved_before.items()
                            if path != ".lock.lease"))
        self.assertTrue(Path(source["reference_audio"]).is_file())
        reopened = self.open_session(load_bundle(book["directory"]))
        self.assertEqual(reopened.store.load(narrator)["asset_hash"], target["asset_hash"])
        self.assertEqual(self.engine.calls, [])

    def test_a_voice_is_shared_and_unshared_while_another_is_being_made(self):
        book = self.publish(1)
        narrator, character, _ = self.ids(book)
        session = self.open_session(book)
        self.save_reference(session, narrator)
        target = self.save_reference(session, character)
        with session._locked():   # what a generation holds from start to end
            session.share_voice(narrator, character)
            self.assertEqual(session.store.load(narrator)["asset_hash"], target["asset_hash"])
            session.stop_sharing(narrator)
            self.assertNotEqual(session.store.load(narrator)["asset_hash"], target["asset_hash"])
        with self.open_session(load_bundle(book["directory"]))._locked():
            with self.assertRaises(FileExistsError):
                session.share_voice(narrator, character)   # another program's hold still refuses it

    def test_a_generation_never_writes_its_settings_over_ones_saved_meanwhile(self):
        book = self.publish(1)
        narrator, _, _ = self.ids(book)
        session = self.open_session(book)
        read = session._draft(narrator, None)
        session.update_prompt(narrator, prompt="A warmer voice.")
        session._keep_draft(narrator, read)
        self.assertEqual(session._draft(narrator, None)["prompt"], "A warmer voice.")

    def test_repointing_an_alias_leaves_its_former_target_and_recordings_unchanged(self):
        book = self.publish(1)
        narrator, character, alternate = self.ids(book)
        session = self.open_session(book)
        character_reference = self.save_reference(session, character)
        alternate_reference = self.save_reference(session, alternate)
        session.share_voice(narrator, character)

        result = session.share_voice(narrator, alternate)

        self.assertEqual(result["affected_voice_ids"], [narrator])
        self.assertEqual(result["local"], {narrator: alternate})
        self.assertEqual(session.store.load(character)["asset_hash"], character_reference["asset_hash"])
        self.assertEqual(session.store.load(narrator)["asset_hash"], alternate_reference["asset_hash"])
        self.assertEqual(session.store.canonical_id(character), character)

    def test_existing_dependents_follow_a_canonical_source_and_target_links_stay_live(self):
        book = self.publish(1)
        narrator, character, alternate = self.ids(book)
        session = self.open_session(book)
        session.share_voice(narrator, character)
        result = session.share_voice(character, alternate)
        self.assertEqual(set(result["affected_voice_ids"]), {narrator, character})
        self.assertEqual(result["local"], {narrator: character, character: alternate})
        self.assertEqual(session.store.canonical_id(narrator), alternate)

    def test_duplicate_voice_choice_keeps_distinct_character_records_and_role_assignments(self):
        book = self.publish(1)
        _, character, alternate = self.ids(book)
        other = deepcopy(book["cast"]["characters"][0])
        other.update(id="another-character", name="Another person", voice_id=alternate)
        book["cast"]["characters"].append(other)
        before = deepcopy(book["cast"])
        session = self.open_session(book)

        session.share_voice(character, alternate)

        self.assertEqual(session.bundle["cast"], before)
        self.assertEqual(session.store.canonical_id(character), alternate)
        self.assertNotEqual(session.bundle["cast"]["characters"][0]["id"], other["id"])
        self.assertEqual(book["cast"], before)

    def test_invalid_ids_self_links_and_alias_reversal_do_not_change_policy(self):
        book = self.publish(1)
        narrator, character, _ = self.ids(book)
        session = self.open_session(book)
        session.share_voice(narrator, character)
        path = Path(book["directory"]) / "voice-aliases.json"
        before = path.read_bytes()
        for source, target in ((narrator, narrator), ("missing", narrator),
                               (narrator, "missing"), (None, narrator),
                               (character, narrator), (narrator, character)):
            with self.subTest(source=source, target=target), self.assertRaises(ValueError):
                session.share_voice(source, target)
            self.assertEqual(path.read_bytes(), before)
        self.assertEqual(session.store.canonical_id(narrator), character)

    def test_local_override_is_live_in_descendants_and_never_changes_ancestors_or_siblings(self):
        first, second, third, sibling = self.lineage()
        narrator, character, _ = self.ids(first)
        _, _, alternate = self.ids(second)
        parent = self.open_session(first)
        child = self.open_session(second)
        later = self.open_session(third)
        other_branch = self.open_session(sibling)
        target = self.save_reference(parent, character)
        replacement = self.save_reference(child, alternate)
        parent.share_voice(narrator, character)
        self.assertEqual(later.store.load(narrator)["asset_hash"], target["asset_hash"])
        parent_before = self.snapshot(Path(first["directory"]))
        sibling_before = self.snapshot(Path(sibling["directory"]))

        child.share_voice(narrator, alternate)

        self.assertEqual(child.store.load(narrator)["asset_hash"], replacement["asset_hash"])
        self.assertEqual(later.store.load(narrator)["asset_hash"], replacement["asset_hash"])
        self.assertEqual(other_branch.store.load(narrator)["asset_hash"], target["asset_hash"])
        self.assertEqual(parent.store.load(narrator)["asset_hash"], target["asset_hash"])
        self.assertEqual(self.snapshot(Path(first["directory"])), parent_before)
        self.assertEqual(self.snapshot(Path(sibling["directory"])), sibling_before)
        self.assertEqual(read_json(Path(second["directory"]) / "voice-aliases.json")["aliases"],
                         {narrator: alternate})
        self.assertFalse((Path(third["directory"]) / "voice-aliases.json").exists())

    def test_a_voice_only_another_book_has_is_named_by_its_character_and_that_book(self):
        first = self.publish(1)
        second = self.publish(2, first, same_character=False)   # its Mara Vale is not the first book's Mara
        child = self.open_session(second)
        _, earlier, _ = self.ids(first)
        self.assertNotIn(earlier, {voice["id"] for voice in second["cast"]["voices"]})
        self.assertEqual(child.any_voice_label(earlier), "Mara (from Journey 1)")
        _, character, _ = self.ids(second)
        self.assertEqual(child.any_voice_label(character), "Mara Vale", "this book's own voice, as the list names it")
        self.assertEqual(child.any_voice_label("voice-no-book-has"), "voice-no-book-has")

    def test_a_voice_the_cast_ties_to_its_characters_voice_can_be_given_its_own_recording_and_tied_again(self):
        # Mara narrates: her narration voice uses her own voice's recording, a tie the cast makes, not a link.
        book = self.publish(1, narrator_character=True)
        narrator, character, _ = self.ids(book)
        session = self.open_session(book)
        target = self.save_reference(session, character)
        self.assertEqual(session.store.canonical_id(narrator), character)
        row = {row["voice_id"]: row for row in session.rows()}[narrator]
        self.assertTrue(row["cast_link"])
        self.assertFalse(row["own_link"])
        from epub_tts_narrator.renderer.speech_traits import accent_cues, save_accent
        save_accent(session.bundle, session.config, character, "Soft Cornish accent")

        result = session.stop_sharing(narrator)

        self.assertTrue(result["own"])
        self.assertEqual(result["affected_voice_ids"], [narrator])
        self.assertEqual(session.store.canonical_id(narrator), narrator)
        self.assertIsNone(session.store.load(narrator), "it now needs a recording of its own")
        self.assertEqual(session.store.load(character)["asset_hash"], target["asset_hash"])
        saved = read_json(Path(book["directory"]) / "voice-aliases.json")
        self.assertEqual((saved["version"], saved["aliases"], saved["own_voices"]), (2, {}, [narrator]))
        self.assertEqual(accent_cues(session.bundle, session.config, store=session.store)[narrator],
                         "Soft Cornish accent", "it keeps the accent it had, now its own choice")
        row = {row["voice_id"]: row for row in session.rows()}[narrator]
        self.assertTrue(row["own_choice"])
        self.assertEqual(row["canonical_voice_id"], narrator)
        reopened = self.open_session(load_bundle(book["directory"]))
        self.assertEqual(reopened.store.canonical_id(narrator), narrator, "the choice is saved")
        with self.assertRaisesRegex(ValueError, "already has its own recording"):
            session.stop_sharing(narrator)

        session.share_voice(narrator, character)

        self.assertEqual(session.store.canonical_id(narrator), character)
        saved = read_json(Path(book["directory"]) / "voice-aliases.json")
        self.assertEqual((saved["version"], saved["aliases"]), (1, {narrator: character}))
        self.assertNotIn("own_voices", saved)

    def test_a_voice_both_shared_and_given_its_own_recording_is_refused(self):
        from epub_tts_narrator.renderer.book_aliases import alias_record, read_book_own_voices
        from epub_tts_narrator.renderer.common import write_json
        book = self.publish(1, narrator_character=True)
        narrator, character, alternate = self.ids(book)
        session = self.open_session(book)
        path = Path(book["directory"]) / "voice-aliases.json"
        record = alias_record(book, session.config, {narrator: alternate})
        write_json(path, {**record, "version": 2, "own_voices": [narrator]})
        ids = (session.config["voices"]["series_id"], book["source"]["book"]["id"], {narrator, character, alternate})
        with self.assertRaisesRegex(ValueError, "own_voices must list distinct voice IDs that share no recording"):
            read_book_own_voices(path, *ids)
        write_json(path, {**record, "aliases": {}, "version": 2, "own_voices": []})
        with self.assertRaisesRegex(ValueError, "own_voices"):
            read_book_own_voices(path, *ids)

    def test_a_later_book_inherits_the_own_recording_choice_and_may_tie_the_voice_again(self):
        first = self.publish(1, narrator_character=True)
        second = self.publish(2, first, narrator_character=True)
        narrator, character, _ = self.ids(first)
        self.assertEqual(self.ids(second)[:2], (narrator, character), "the same narrating character and voices")
        parent = self.open_session(first)
        parent.stop_sharing(narrator)
        child = self.open_session(second)
        self.assertEqual(child.store.canonical_id(narrator), narrator)
        self.assertIn(narrator, child.store.own_voices())
        self.assertFalse((Path(second["directory"]) / "voice-aliases.json").exists())
        child.share_voice(narrator, character)
        self.assertEqual(child.store.canonical_id(narrator), character)
        self.assertNotIn(narrator, child.store.own_voices(), "the nearest book's choice wins")
        self.assertEqual(parent.store.canonical_id(narrator), narrator, "the earlier book keeps its choice")

    def test_inherited_reverse_edge_is_rejected_before_writing_local_policy(self):
        first = self.publish(1)
        second = self.publish(2, first)
        narrator, character, _ = self.ids(first)
        parent = self.open_session(first)
        child = self.open_session(second)
        parent.share_voice(narrator, character)
        with self.assertRaisesRegex(ValueError, "cycle"):
            child.share_voice(character, narrator)
        self.assertFalse((Path(second["directory"]) / "voice-aliases.json").exists())
        self.assertEqual(child.store.canonical_id(narrator), character)


if __name__ == "__main__":
    unittest.main()
