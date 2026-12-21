"""Rerunning analyze asks the model about characters the speaker tags leave unclear."""

from copy import deepcopy
import contextlib
import io
from pathlib import Path
import tempfile
from threading import Lock
import unittest

from epub_tts_narrator.analysis_directory import _completed_directory, fresh_registry, publish_directory
from epub_tts_narrator.cli import export_bundle
from epub_tts_narrator.config import DEFAULTS
from epub_tts_narrator.group_check import review_group_tags, unclear
from epub_tts_narrator.pipeline import fingerprint
from epub_tts_narrator.series import link_analysis
from test_character_merge import AUDITION, build


class GroupClient:
    """Answers "y" with an exact quote for the names in ``groups``, else "n"."""

    def __init__(self, groups, *, bad_quote=False):
        self.model, self.base_url = "test-model", "https://example.invalid"
        self.identity = {"model": self.model, "base_url": self.base_url}
        self.groups, self.bad_quote, self.calls, self.lock = groups, bad_quote, [], Lock()

    def complete(self, system, payload):
        with self.lock:
            self.calls.append(deepcopy(payload))
        assert payload["mode"] == "group_review", payload["mode"]
        answers = []
        for item in payload["items"]:
            if item["who"].split("|")[0] in self.groups:
                number, text = item["text"].splitlines()[0].split("|", 1)
                quote = "words nowhere in it" if self.bad_quote else text.split("“")[-1].split("”")[-1].strip()
                answers.append([item["id"], "y", int(number), quote])
            else:
                answers.append([item["id"], "n"])
        return {"r": answers}


class GroupCheckTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name).resolve() / "book"
        document = build("nobles", "Nobles", [("nobles", "Arendish noble", ()), ("mara", "Mara", ())], [
            [("“Who now shall rule us?” ", "nobles"), ("the nobles asked.", None)],
            [("“Hello,” ", "mara"), ("she said.", None)]])
        linked = link_analysis(document, fresh_registry(self.path))
        linked["provenance"]["voice_samples"] = {
            "version": 1, "source_fingerprint": fingerprint(linked["source"]),
            "cast_fingerprint": fingerprint(linked["cast"]),
            "scripts": {voice["id"]: deepcopy(AUDITION) for voice in linked["cast"]["voices"]}, "samples": {}}
        publish_directory(linked, fresh_registry(self.path), self.path, export_bundle)

    def run_check(self, client):
        config = {"analysis": deepcopy(DEFAULTS["analysis"]),
                  "provider": {"model": "test-model", "base_url": "https://example.invalid"}}
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
            changed = review_group_tags(self.path, config, lambda settings: client, lambda message: None)
        return changed, output.getvalue()

    def nobles(self):
        return next(row for row in _completed_directory(self.path)[0]["cast"]["characters"]
                    if row["name"] == "Arendish noble")

    def test_only_unclear_non_personal_names_are_asked_about(self):
        document = _completed_directory(self.path)[0]
        self.assertEqual([character["name"] for character, _ in unclear(document)], ["Arendish noble"])

    def test_a_confirmed_group_is_proposed_with_the_models_exact_quote(self):
        changed, output = self.run_check(GroupClient({"Arendish noble"}))
        self.assertTrue(changed, output)
        group = self.nobles()["group"]
        self.assertEqual((group["basis"], group["evidence"][0]["quote"]), ("analysis", "the nobles asked."))
        self.assertIn("cast screen (C)", output)
        changed, _ = self.run_check(GroupClient({"Arendish noble"}))
        self.assertFalse(changed, "a proposed group is not asked about again")

    def test_one_person_changes_nothing(self):
        changed, _ = self.run_check(GroupClient(set()))
        self.assertFalse(changed)
        self.assertNotIn("group", self.nobles())

    def test_a_quote_that_is_not_in_the_paragraph_is_refused(self):
        client = GroupClient({"Arendish noble"}, bad_quote=True)
        with self.assertRaisesRegex(Exception, "exact text"):
            self.run_check(client)
        self.assertNotIn("group", self.nobles())
        self.assertGreater(len(client.calls), 1, "the model was asked to repair its answer")

    def test_a_group_named_speaker_without_a_usable_tag_is_asked_about_and_how_it_speaks_is_kept(self):
        document = build("onlookers", "Onlookers", [("onlookers", "Onlookers", ()), ("wes", "Wes", ())], [
            [("Wes spoke. ", None), ("“Brace yourselves,” ", "wes"), ("Wes said.", None)],
            [("My comment was greeted with over a dozen people blinking and asking ", None),
             ("“what?”", "onlookers"), (" before the ground shifted.", None)]])
        self.assertEqual([(character["name"], blocks) for character, blocks in unclear(document)],
                         [("Onlookers", ["b2"])], "no tag says one person, so the model is asked")

        class How(GroupClient):
            def complete(self, system, payload):
                self.calls.append(deepcopy(payload))
                return {"r": [[item["id"], "y", int(item["text"].splitlines()[0].split("|")[0]),
                               "over a dozen people blinking and asking", "staggered"] for item in payload["items"]]}
        from epub_tts_narrator.group_check import check_groups
        from epub_tts_narrator.pipeline import CachedRequests
        with tempfile.TemporaryDirectory() as cache:
            client = How(set())
            found = check_groups(document, CachedRequests(client, Path(cache)), unclear(document))
        [(number, quote, block, how)] = found.values()
        self.assertEqual((quote, how), ("over a dozen people blinking and asking", "staggered"))
        from epub_tts_narrator.rerun_review_prompts import GROUP_CHECK
        self.assertIn('"staggered"', GROUP_CHECK)
        self.assertIn('"alternate"', GROUP_CHECK, "members taking turns is an answer, not only unison")
        from epub_tts_narrator.group_check import HOW
        self.assertIn("alternate", HOW)

    def test_a_role_name_with_one_unnamed_members_tag_is_asked_about_with_its_other_lines(self):
        waiter = [("waiter", "Waiter", ())]
        document = build("waiters", "Waiters", waiter, [
            [("“Are we paid?” ", "waiter"), ("one of the waiters asked.", None)],
            [("“Soup?” ", "waiter"), ("the waiter said.", None)]])
        self.assertEqual([(character["name"], blocks) for character, blocks in unclear(document)],
                         [("Waiter", ["b1", "b2"])], "its other lines may be other waiters'")
        one = build("waiter", "Waiter", waiter, [
            [("“Nothing is cooked,” ", "waiter"), ("one of the waiters said. ", None),
             ("“We have only wine.”", "waiter")]])
        self.assertEqual(unclear(one), [], "lines in one paragraph are one occasion: never several waiters")
        janitor = build("janitor", "Janitor", [("janitor", "Janitor", ())], [
            [("“Stop there,” ", "janitor"), ("a voice called.", None)],
            [("“Not that door,” ", "janitor"), ("he said.", None)],
            [("“Never that door,” ", "janitor"), ("he said.", None)]])
        self.assertEqual(unclear(janitor), [], "a voice, then he: one man")

    def test_a_confirmed_pool_gets_its_lines_individuals(self):
        path = self.path.parent / "waiters"
        document = build("waiters", "Waiters", [("waiter", "Waiter", ()), ("mara", "Mara", ())], [
            [("“Are we paid?” ", "waiter"), ("one of the waiters asked.", None)],
            [("“Of course,” ", "mara"), ("Mara said.", None)],
            [("“Soup?” ", "waiter"), ("the waiter said. ", None), ("“Hot soup?”", "waiter")]])
        linked = link_analysis(document, fresh_registry(path))
        linked["provenance"]["voice_samples"] = {
            "version": 1, "source_fingerprint": fingerprint(linked["source"]),
            "cast_fingerprint": fingerprint(linked["cast"]),
            "scripts": {voice["id"]: deepcopy(AUDITION) for voice in linked["cast"]["voices"]}, "samples": {}}
        publish_directory(linked, fresh_registry(path), path, export_bundle)

        class Pool(GroupClient):
            def complete(self, system, payload):
                self.calls.append(deepcopy(payload))
                return {"r": [[item["id"], "y", int(item["text"].splitlines()[0].split("|")[0]),
                               "one of the waiters asked", "pool"] for item in payload["items"]]}
        self.path = path
        changed, output = self.run_check(Pool(set()))
        self.assertTrue(changed, output)
        saved = _completed_directory(path)[0]
        waiter = next(row for row in saved["cast"]["characters"] if row["name"] == "Waiter")
        self.assertEqual(waiter["group"]["proposed_mode"], "pool")
        slots = {row["id"]: row["ensemble"].get("slot") for row in saved["segments"] if "ensemble" in row}
        self.assertEqual(slots.get("b1:0"), 1, "one of the waiters opens an individual")
        self.assertEqual((slots.get("b3:0"), slots.get("b3:2")), (1, 1),
                         "the waiter goes on speaking, and one tag over two quotations is one individual")

    def test_a_chorus_of_the_scenes_cast_characters_waits_for_the_joint_line_check(self):
        from test_group_proposals import COMPANION_SCENE, COMPANIONS
        document = build("companions", "Companions", COMPANIONS, COMPANION_SCENE)
        self.assertEqual(unclear(document), [], "never asked whether \"Companions\" is a group while open")
        self.assertEqual([character["name"] for character, _ in unclear(document, settled={"b4:0"})],
                         ["Companions"])

    def test_nothing_is_asked_when_no_character_is_unclear(self):
        document = build("plain", "Plain", [("mara", "Mara", ())], [[("“Hello,” ", "mara"), ("she said.", None)]])
        self.assertEqual(unclear(document), [])


if __name__ == "__main__":
    unittest.main()
