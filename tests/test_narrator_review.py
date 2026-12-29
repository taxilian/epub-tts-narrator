"""Each part of a book's narration is read by its teller, by the narration rules every read shares (``voice_rules``)."""

from copy import deepcopy
import contextlib
import hashlib
import io
import json
from threading import Lock
import unittest
from unittest.mock import patch

from epub_tts_narrator import narrator_review
from epub_tts_narrator.cli import main
from epub_tts_narrator.config import DEFAULTS
from epub_tts_narrator.narrator_read import _narrating_description, build_cast
from epub_tts_narrator.renderer.speech_traits import accent_cues
from epub_tts_narrator.renderer.voice_bindings import linked_voices
from epub_tts_narrator.analysis_revision import revise_directories
from epub_tts_narrator.pipeline import fingerprint, write_json
from epub_tts_narrator.tui_support import screen_host
from shared_fixtures import ScreenHost, skip_rerun_reviews
from test_attribution_verification_cli import AttributionCLIHarness

NOTES = "The point of view changes between scenes; each scene's narration follows one character."


def tellers(payload, lookup, *, unsure=()):
    """Rows for a narration-stretches request: a paragraph naming Tom or Mara starts their stretch; "#" or one
    starting "Meanwhile" is the book's narrator's."""
    rows, current = [], object()
    for line in payload["text"].splitlines():
        number, text = line.split("|", 1)
        name = next((name for name in ("Tom", "Mara") if name in text), None)
        if text.strip() == "#" or text.startswith("Meanwhile"):
            who = ["-"]
        elif name in unsure:
            who = ["?"]
        elif name:
            who = [lookup(name), int(number), name]
        else:
            continue
        if who[0] != current:
            rows.append([int(number), *who])
            current = who[0]
    first = int(payload["text"].splitlines()[0].split("|", 1)[0])
    if not rows or rows[0][0] != first:
        rows.insert(0, [first, "?"])
    return {"r": rows}


class PointOfViewClient:
    """Names Mara for a paragraph that mentions her and Tom for one that mentions him."""

    def __init__(self, asks="y"):
        self.model, self.base_url = "test-model", "https://example.invalid"
        self.identity = {"model": self.model, "base_url": self.base_url}
        self.calls, self.lock, self.asks = [], Lock(), asks

    def sections_checked(self):
        return [call for call in self.calls if call["mode"].startswith("narration_spans")]

    def complete(self, system, payload):
        with self.lock:
            self.calls.append(deepcopy(payload))
        assert payload["mode"] == "narration_spans", payload["mode"]
        ids = {line.split("|")[1]: line.split("|")[0] for line in payload["cast"]}
        return tellers(payload, ids.get)


def two_scenes(document):
    """Mara's scene (b1, b2), a scene break (b3) and Tom's scene (b4), all narration outside Mara's line.

    Each scene speaks as "I" ("So I left.", "Tom: I watched…"): only an "I", "we" or "you" makes a character
    the narration's teller (the narration rules' rule 1), so a client naming them tells it in first person."""
    blocks = document["source"]["blocks"]
    blocks[1]["text"] = "So I left."
    for block_id, text in (("b3", "#"), ("b4", "Tom: I watched the door, wondered.")):
        blocks.append({**deepcopy(blocks[1]), "id": block_id, "text": text})
        document["source"]["chapters"][0]["block_ids"].append(block_id)
    segments = document["segments"]
    segments[2].update(kind="narration", role_id="narrator_main", voice_id="vn", text="So I left.")
    for block_id, text in (("b3", "#"), ("b4", "Tom: I watched the door, wondered.")):
        segments.append({**deepcopy(segments[2]), "id": f"{block_id}:0:{len(text)}", "block_id": block_id,
                         "start": 0, "end": len(text), "text": text})


def with_omniscient(document):
    """``two_scenes`` and then a paragraph no character tells (b5), read by the book's narrator."""
    two_scenes(document)
    blocks, segments = document["source"]["blocks"], document["segments"]
    text = "Meanwhile the city slept."
    blocks.append({**deepcopy(blocks[1]), "id": "b5", "text": text})
    document["source"]["chapters"][0]["block_ids"].append("b5")
    segments.append({**deepcopy(segments[2]), "id": f"b5:0:{len(text)}", "block_id": "b5", "start": 0,
                     "end": len(text), "text": text})


class FirstPersonClient:
    """The "I" of a paragraph is Mara when it mentions her and Tom when it mentions him; ``unsure`` names give "?"."""

    def __init__(self, unsure=(), fix=None):
        self.model, self.base_url = "test-model", "https://example.invalid"
        self.identity = {"model": self.model, "base_url": self.base_url}
        self.calls, self.lock, self.unsure, self.fix = [], Lock(), set(unsure), fix

    def complete(self, system, payload):
        with self.lock:
            self.calls.append(deepcopy(payload))
        assert payload["mode"] == "narration_spans", payload["mode"]
        ids = {line.split("|")[1]: line.split("|")[0] for line in payload["cast"]}
        if self.fix is not None and "clue" in payload:
            return self.fix(payload, ids)
        return tellers(payload, ids.get, unsure=self.unsure)


class AuthorNoteClient:
    """Tom is the "I" of a paragraph naming him (his note); no character tells the rest; designs the narrator's voice."""

    def __init__(self):
        self.model, self.base_url = "test-model", "https://example.invalid"
        self.identity = {"model": self.model, "base_url": self.base_url}
        self.calls, self.lock = [], Lock()

    def complete(self, system, payload):
        with self.lock:
            self.calls.append(deepcopy(payload))
        if payload["mode"] == "narrator_voices":
            return {"v": [[row[0], "Male, sounds about sixty, calm low storyteller's voice.", "measured pace", ""]
                          for row in payload["voices"]]}
        assert payload["mode"] == "narration_spans", payload["mode"]
        ids = {line.split("|")[1]: line.split("|")[0] for line in payload["cast"]}
        rows, current = [], None
        for line in payload["text"].splitlines():
            number, text = line.split("|", 1)
            who = [ids["Tom"], int(number), "Tom"] if "Tom" in text else ["-"]
            if who[0] != current:
                rows.append([int(number), *who])
                current = who[0]
        return {"r": rows}


def told_by_tom(document):
    """A first-person book whose main narration was wrongly given to Tom, who tells only the last scene."""
    two_scenes(document)
    next(role for role in document["cast"]["roles"] if role["id"] == "narrator_main")["character_id"] = "c2"


class ViewpointClient:
    """Third person throughout: a paragraph naming Mara or Tom follows that character; designs narrator voices."""

    def __init__(self):
        self.model, self.base_url = "test-model", "https://example.invalid"
        self.identity = {"model": self.model, "base_url": self.base_url}
        self.calls, self.lock = [], Lock()

    def complete(self, system, payload):
        with self.lock:
            self.calls.append(deepcopy(payload))
        if payload["mode"] == "narrator_voices":
            words = {"f": "Female", "m": "Male"}
            return {"v": [[row[0], f"{words[row[2]]}, a warm, even storyteller's voice.", "measured pace", ""]
                          for row in payload["voices"]]}
        assert payload["mode"] == "narration_spans", payload["mode"]
        ids = {line.split("|")[1]: line.split("|")[0] for line in payload["cast"]}
        rows = []
        for line in payload["text"].splitlines():
            number, text = line.split("|", 1)
            name = next((name for name in ("Tom", "Mara") if name in text), None)
            if name:
                rows.append([int(number), "-", ids[name]])
        first = int(payload["text"].splitlines()[0].split("|", 1)[0])
        if not rows or rows[0][0] != first:
            rows.insert(0, [first, "?"])
        return {"r": rows}


def gendered(document):
    """``two_scenes`` with Mara's voice a woman's and Tom's a man's."""
    two_scenes(document)
    voices = {voice["id"]: voice for voice in document["cast"]["voices"]}
    for row in document["cast"]["characters"]:
        voices[row["voice_id"]]["description"] = ("Female, bright and quick." if row["name"] == "Mara"
                                                  else "Male, low and slow.")


class NarratorReviewTests(AttributionCLIHarness):
    def review(self, client, *, instructions=NOTES, interactive=True, answer="a\n"):
        config = {"analysis": deepcopy(DEFAULTS["analysis"]),
                  "provider": {"model": "test-model", "base_url": "https://example.invalid"}}
        output = io.StringIO()
        with (patch("sys.stdin", io.StringIO(answer)),
              contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO())):
            changed = narrator_review.review_narrators(self.book, config, lambda settings: client,
                                                       lambda message: None, instructions=instructions,
                                                       interactive=interactive)
        return changed, output.getvalue()

    def analysis(self):
        return json.loads((self.book / "analysis.json").read_text(encoding="utf-8"))

    def readers(self):
        return {row["id"]: row["role_id"] for row in self.analysis()["segments"]}

    def test_each_part_is_read_in_its_first_person_tellers_voice(self):
        self.make_book(risk=False, prepare=with_omniscient)
        changed, output = self.review(PointOfViewClient())
        self.assertTrue(changed, output)
        analysis = self.analysis()
        cast = {row["name"]: row for row in analysis["cast"]["characters"]}
        mara, tom = (f"narrator_{cast[name]['id']}" for name in ("Mara", "Tom"))
        roles = {role["id"]: role for role in analysis["cast"]["roles"]}
        self.assertEqual({key: roles[mara][key] for key in ("kind", "character_id", "description")}, {
            "kind": "narration", "character_id": cast["Mara"]["id"],
            "description": "Narration of the sections told from Mara's point of view."})
        # The narration has a voice of its own, linked to the character's recording and accent.
        links = linked_voices(analysis["cast"])
        self.assertEqual((links[roles[mara]["voice_id"]], links[roles[tom]["voice_id"]]),
                         (cast["Mara"]["voice_id"], cast["Tom"]["voice_id"]))
        self.assertNotIn(roles[mara]["voice_id"], {cast["Mara"]["voice_id"], cast["Tom"]["voice_id"]})
        bundle = {"cast": analysis["cast"], "source": analysis["source"], "directory": str(self.book)}
        with (patch("epub_tts_narrator.renderer.speech_traits.accent_overrides", return_value={}),
              patch("epub_tts_narrator.renderer.speech_traits.speech_trait_overrides", return_value={}),
              patch("epub_tts_narrator.renderer.accent_assignment.assigned_accents",
                    return_value={cast["Mara"]["voice_id"]: "Scottish"})):
            cues = accent_cues(bundle, {})
        self.assertEqual(cues[roles[mara]["voice_id"]], "Scottish")
        readers = self.readers()
        # The scene break tells nothing (Mara's stretch runs through it); the untold paragraph is the narrator's.
        self.assertEqual(readers, {**readers, "b1:0:18": mara, "b2:0:10": mara, "b3:0:1": mara,
                                   "b4:0:34": tom, "b5:0:25": "narrator_main"})
        self.assertNotIn(readers["b1:18:26"], {mara, tom})
        voices = {row["id"]: row["voice_id"] for row in analysis["segments"]}
        self.assertEqual((voices["b2:0:10"], voices["b4:0:34"]), (roles[mara]["voice_id"], roles[tom]["voice_id"]))
        self.assertEqual(analysis["provenance"]["narrator_review"]["notes"], NOTES)
        self.assertIn("Tom", output)

    def test_no_other_change_can_give_narration_another_reader_than_its_tellers(self):
        # Who reads narration is the narration rules' decision alone: a speaker check, split re-read or any
        # other save that moves a paragraph's narration elsewhere is held to the reader its spans give.
        self.make_book(risk=False, prepare=with_omniscient)
        self.review(PointOfViewClient())
        document = self.analysis()
        cast = {row["name"]: row["id"] for row in document["cast"]["characters"]}
        tom, mara = f"narrator_{cast['Tom']}", f"narrator_{cast['Mara']}"
        roles = {role["id"]: role for role in document["cast"]["roles"]}
        changed = deepcopy(document)
        for segment in changed["segments"]:
            if segment["id"] in ("b4:0:34", "b5:0:25"):   # a speaker check giving narration to Mara's narrator
                segment.update(role_id=mara, voice_id=roles[mara]["voice_id"])
            if segment["id"] == "b2:0:10":   # a person's own choice of reader stays theirs
                segment.update(role_id="narrator_main", voice_id=roles["narrator_main"]["voice_id"])
                segment["attribution"]["basis"] = "user"
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            revise_directories({self.book: changed}, progress=print)
        readers = self.readers()
        self.assertEqual((readers["b4:0:34"], readers["b5:0:25"], readers["b2:0:10"]), (tom, "narrator_main", "narrator_main"))
        self.assertIn("2 narration passage(s) this change gave another reader keep the reader", output.getvalue())

    def test_a_label_above_third_person_never_makes_its_character_the_teller(self):
        # The model calls Tom the teller of his scene from the label naming him; the scene is third person,
        # so the book's narrator reads it, and the saved spans say so (rule 1 of the narration rules).
        def third_person(document):
            two_scenes(document)
            for block in document["source"]["blocks"]:
                if block["id"] == "b4":
                    block["text"] = "Tom: he watched the door, waiting."
            for segment in document["segments"]:
                if segment["block_id"] == "b4":
                    segment["text"] = "Tom: he watched the door, waiting."
        self.make_book(risk=False, prepare=third_person)
        changed, output = self.review(PointOfViewClient())
        self.assertIn("only an \"I\", \"we\" or \"you\" makes a character the teller", output)
        analysis = self.analysis()
        cast = {row["name"]: row["id"] for row in analysis["cast"]["characters"]}
        spans = analysis["provenance"]["narrator_review"]["spans"]
        tom_span = next(span for span in spans if span["start"] == "b4")
        self.assertEqual((tom_span["narrator"], tom_span.get("view")), (None, cast["Tom"]))
        self.assertEqual(self.readers()["b4:0:34"], "narrator_main")
        self.assertFalse(any(role.get("character_id") == cast["Tom"] for role in analysis["cast"]["roles"]
                             if role["kind"] == "narration"))

    def test_a_first_person_thought_never_makes_its_thinker_the_teller_of_third_person(self):
        # Third person with the characters' thoughts in the first person ("*I should watch the door.*"):
        # the read calls Tom the teller from the thought's "I"; the thought is Tom's (rule 3), the
        # narration around it the book's narrator's (rule 1), also on saved spans that say otherwise.
        def thought(document):
            two_scenes(document)
            cast = {row["name"]: row["id"] for row in document["cast"]["characters"]}
            tom_role = next(role for role in document["cast"]["roles"]
                            if role.get("character_id") == cast["Tom"] and role["kind"] == "dialogue")
            text = "I should watch the door. Tom waited."
            block = next(block for block in document["source"]["blocks"] if block["id"] == "b4")
            block["text"] = text
            block["inline_spans"] = [{"start": 0, "end": 24, "style": "emphasis"}]
            segments = document["segments"]
            index = next(position for position, segment in enumerate(segments) if segment["block_id"] == "b4")
            narration = segments[index]
            segments[index:index + 1] = [
                {**deepcopy(narration), "id": "b4:0:24", "kind": "thought", "role_id": tom_role["id"],
                 "voice_id": tom_role["voice_id"], "start": 0, "end": 24, "text": text[:24]},
                {**deepcopy(narration), "id": "b4:24:36", "start": 24, "end": 36, "text": text[24:]}]
        self.make_book(risk=False, prepare=thought)
        changed, output = self.review(PointOfViewClient())
        analysis = self.analysis()
        cast = {row["name"]: row["id"] for row in analysis["cast"]["characters"]}
        tom_span = next(span for span in analysis["provenance"]["narrator_review"]["spans"] if span["start"] == "b4")
        self.assertEqual((tom_span["narrator"], tom_span.get("view")), (None, cast["Tom"]), output)
        readers = self.readers()
        self.assertEqual(readers["b4:24:36"], "narrator_main")
        self.assertNotEqual(readers["b4:0:24"], "narrator_main")   # the thought stays Tom's own
        # A book saved with the wrong teller is put right on the next check, without asking.
        wrong = deepcopy(analysis)
        for span in wrong["provenance"]["narrator_review"]["spans"]:
            if span["start"] == "b4":
                span.update(narrator=cast["Tom"])
                span.pop("view", None)
        from epub_tts_narrator.narration_spans import by_the_rules, owners_from_spans, views_from_spans
        blocks = wrong["source"]["blocks"]
        owners = owners_from_spans(blocks, wrong["provenance"]["narrator_review"]["spans"])
        views = views_from_spans(blocks, wrong["provenance"]["narrator_review"]["spans"])
        self.assertEqual(by_the_rules(blocks, owners, views)[0]["b4"], cast["Tom"])   # the text alone has an "I"
        self.assertIsNone(by_the_rules(blocks, owners, views, segments=wrong["segments"])[0]["b4"])

    def test_a_later_rerun_uses_the_saved_notes_and_asks_nothing(self):
        self.make_book(risk=False, prepare=two_scenes)
        self.review(PointOfViewClient())
        manifest = (self.book / "manifest.json").read_bytes()
        client = PointOfViewClient()
        changed, output = self.review(client, instructions=None)
        self.assertFalse(changed, output)
        self.assertEqual(client.calls, [])
        self.assertEqual((self.book / "manifest.json").read_bytes(), manifest)

    def test_without_notes_the_narration_is_read_by_the_same_rules(self):
        # Point of view needs no notes: every book's narration is read by its teller.
        self.make_book(risk=False, prepare=with_omniscient)
        client = PointOfViewClient()
        changed, output = self.review(client, instructions=None)
        self.assertTrue(changed, output)
        self.assertEqual({call["notes"] for call in client.sections_checked()}, {""})
        cast = {row["name"]: row["id"] for row in self.analysis()["cast"]["characters"]}
        self.assertEqual(self.readers()["b4:0:34"], f"narrator_{cast['Tom']}")

    def test_when_every_part_is_told_by_a_character_the_one_who_tells_most_is_the_main_narrator(self):
        # Two point-of-view characters and no narration of the book's narrator: the main narration is a character's,
        # on a voice of its own for that character, never the narrator voice it had.
        self.make_book(risk=False, prepare=two_scenes)
        before = next(role["voice_id"] for role in self.analysis()["cast"]["roles"] if role["id"] == "narrator_main")
        changed, output = self.review(PointOfViewClient(), instructions=None)
        self.assertTrue(changed, output)
        analysis = self.analysis()
        cast = {row["name"]: row for row in analysis["cast"]["characters"]}
        main = next(role for role in analysis["cast"]["roles"] if role["id"] == "narrator_main")
        self.assertEqual(main["character_id"], cast["Mara"]["id"])
        self.assertNotEqual(main["voice_id"], before)
        self.assertEqual(linked_voices(analysis["cast"])[main["voice_id"]], cast["Mara"]["voice_id"])
        self.assertEqual(self.readers()["b4:0:34"], f"narrator_{cast['Tom']['id']}")

    def test_new_notes_are_leads_and_the_narration_is_read_again_with_them(self):
        self.make_book(risk=False, prepare=with_omniscient)
        self.review(PointOfViewClient())
        readers = self.readers()
        client = PointOfViewClient()
        self.review(client, instructions="Tom and Mara are different people.")
        self.assertEqual({call["notes"] for call in client.sections_checked()}, {"Tom and Mara are different people."})
        self.assertEqual(self.readers(), readers)

    def test_without_a_terminal_the_narrators_are_only_listed(self):
        self.make_book(risk=False, prepare=two_scenes)
        manifest = (self.book / "manifest.json").read_bytes()
        changed, output = self.review(PointOfViewClient(), interactive=False)
        self.assertFalse(changed)
        self.assertIn("this run's answers were not saved", output)
        self.assertEqual((self.book / "manifest.json").read_bytes(), manifest)

    def test_leaving_the_narration_saves_nothing(self):
        self.make_book(risk=False, prepare=two_scenes)
        manifest = (self.book / "manifest.json").read_bytes()
        changed, _ = self.review(PointOfViewClient(), answer="l\n")
        self.assertFalse(changed)
        self.assertEqual((self.book / "manifest.json").read_bytes(), manifest)
        # Remembered: the next rerun proposes the same narrators and does not ask again.
        changed, output = self.review(PointOfViewClient(), answer="a\n")
        self.assertFalse(changed, output)
        self.assertIn("you left these narrators as they are before", output)
        self.assertNotIn("[A] use the new voices", output)
        self.assertEqual((self.book / "manifest.json").read_bytes(), manifest)

    def test_a_book_a_person_keeps_to_one_narrator_keeps_it(self):
        # An Eddings-style book a person wants read by one storyteller: [K] is remembered, nothing asked again.
        self.make_book(risk=False, prepare=with_omniscient)
        manifest = (self.book / "manifest.json").read_bytes()
        changed, output = self.review(PointOfViewClient(), instructions=None, answer="k\n")
        self.assertFalse(changed, output)
        self.assertIn("[K] keep the old voices and stop checking this book", output)
        self.assertTrue(narrator_review.kept_one_narrator(self.book))
        self.assertEqual((self.book / "manifest.json").read_bytes(), manifest)
        client = PointOfViewClient()
        changed, output = self.review(client, instructions=None)
        self.assertFalse(changed, output)
        self.assertEqual(client.calls, [])
        self.assertIn("chose one narrator", output)
        self.assertEqual((self.book / "manifest.json").read_bytes(), manifest)

    def test_in_the_run_shell_the_sections_and_readers_have_their_own_screen(self):
        self.make_book(risk=False, prepare=with_omniscient)
        manifest = (self.book / "manifest.json").read_bytes()
        host = ScreenHost("l")
        with screen_host(host):
            changed, output = self.review(PointOfViewClient(), answer="")
        self.assertFalse(changed)
        self.assertNotIn("[A] use the new voices", output)
        self.assertEqual((self.book / "manifest.json").read_bytes(), manifest)
        [screen] = host.screens
        self.assertEqual(type(screen).__name__, "NarratorScreen")
        view = screen.view
        self.assertEqual(view["notes"], NOTES)
        # Each change of voice names the old and the new one, how each sounds, where it is and the quote behind it.
        narrator = "The book's narrator (none of the characters)"
        self.assertEqual({(move["old"]["name"], move["new"]["name"]) for move in view["moves"]},
                         {(narrator, "Mara"), (narrator, "Tom")})
        self.assertEqual(view["moved"], sum(move["count"] for move in view["moves"]))
        self.assertGreater(view["moved"], 0)
        for move in view["moves"]:
            self.assertEqual(sum(count for _, count in move["places"]), move["count"])
            self.assertTrue(move["quote"] and move["example"])
            self.assertTrue(move["old"]["description"] and move["new"]["description"])
        self.assertEqual(view["kept"], 1)
        # Left as it is, so asked again only once the person deletes the kept answer.
        (self.book / narrator_review.LEFT_FILENAME).unlink()
        with screen_host(ScreenHost("a")):
            changed, output = self.review(PointOfViewClient(), answer="")
        self.assertTrue(changed, output)

    def test_the_narrators_scope_refuses_anything_but_moving_narration(self):
        self.make_book(risk=False, prepare=two_scenes)
        document = self.analysis()
        mara = next(row for row in document["cast"]["characters"] if row["name"] == "Mara")
        tom = next(row for row in document["cast"]["characters"] if row["name"] == "Tom")
        chosen = {section["key"]: mara["id"] for section in narrator_review.sections(document)}
        revised = narrator_review.apply_narrators(document, chosen)
        narrator_review.validate_narrator_revision(document, revised)
        dialogue = deepcopy(revised)
        tom_role = next(role for role in document["cast"]["roles"] if role["character_id"] == tom["id"])
        dialogue["segments"][1].update(role_id=tom_role["id"], voice_id=tom["voice_id"])
        with self.assertRaisesRegex(ValueError, "only move narration"):
            narrator_review.validate_narrator_revision(document, dialogue)
        stranger = deepcopy(revised)
        stranger["cast"]["roles"][-1]["voice_id"] = tom["voice_id"]
        with self.assertRaisesRegex(ValueError, "new voice linked to an existing character"):
            narrator_review.validate_narrator_revision(document, stranger)

    def test_analyze_book_with_instructions_runs_the_check(self):
        self.make_book(risk=False, prepare=two_scenes)
        skip_rerun_reviews(self, keep={"epub_tts_narrator.narrator_review.review_narrators"})
        config = {**deepcopy(DEFAULTS), "analysis": deepcopy(DEFAULTS["analysis"]),
                  "provider": {**deepcopy(DEFAULTS["provider"]), "model": "test-model",
                               "base_url": "https://example.invalid"}}
        client = PointOfViewClient()
        output, errors = io.StringIO(), io.StringIO()
        with (patch("epub_tts_narrator.cli.load_config", return_value=config),
              patch("epub_tts_narrator.direction_refresh_command.refresh_outdated_directions", return_value=False),
              patch("epub_tts_narrator.cli.OpenAICompatibleClient", return_value=client),
              patch("sys.stdin", io.StringIO()),
              contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors)):
            code = main(["analyze", str(self.book), "--instructions", NOTES])
        self.assertIn(code, (0, 2), errors.getvalue() + output.getvalue())
        self.assertEqual([(call["mode"], call["notes"]) for call in client.calls],
                         [("narration_spans", NOTES)])
        self.assertIn("Narrator check: who tells each part", output.getvalue())

    def test_a_first_person_books_main_narrator_is_whoever_tells_most_of_it_without_any_notes(self):
        self.make_book(risk=False, prepare=told_by_tom)
        client = FirstPersonClient()
        changed, output = self.review(client, instructions=None)
        self.assertTrue(changed, output)
        self.assertIn("the book's main narrator is Mara, not Tom", output)
        analysis = self.analysis()
        cast = {row["name"]: row for row in analysis["cast"]["characters"]}
        roles = {role["id"]: role for role in analysis["cast"]["roles"]}
        self.assertEqual(roles["narrator_main"]["character_id"], cast["Mara"]["id"])
        links = linked_voices(analysis["cast"])
        self.assertEqual(links[roles["narrator_main"]["voice_id"]], cast["Mara"]["voice_id"])
        # Its old voice was Tom's for good (the voice store records it): the narration has one of its own now.
        own = narrator_review.main_voice_id(analysis, cast["Mara"]["id"])
        self.assertEqual(roles["narrator_main"]["voice_id"], own)
        self.assertEqual(analysis["provenance"]["narrator_review"]["main_voices"], {own: cast["Mara"]["id"]})
        self.assertEqual({row["voice_id"] for row in analysis["segments"] if row.get("role_id") == "narrator_main"},
                         {own})
        from epub_tts_narrator.renderer.voice_bindings import cast_voice_owners
        self.assertEqual(cast_voice_owners(analysis["cast"])[own], cast["Mara"]["id"])
        tom = f"narrator_{cast['Tom']['id']}"
        self.assertEqual(links[roles[tom]["voice_id"]], cast["Tom"]["voice_id"])
        readers = self.readers()
        self.assertEqual((readers["b1:0:18"], readers["b2:0:10"], readers["b4:0:34"]), ("narrator_main",) * 2 + (tom,))
        saved = analysis["provenance"]["narrator_review"]
        self.assertEqual((saved["kind"], saved["notes"]), ("tellers", ""))
        # A later rerun reuses the answers and asks nothing.
        again = FirstPersonClient()
        self.assertFalse(self.review(again, instructions=None)[0])
        self.assertEqual(again.calls, [])

    def test_an_authors_note_around_a_story_no_character_tells_leaves_the_main_narration_to_a_narrator(self):
        # Most of the narration is told by no "I"; Tom's short note is his, but it does not make him the narrator.
        self.make_book(risk=False, prepare=self.reworded("I, Tom, wrote this note."))
        before = self.analysis()
        old_voice = next(role["voice_id"] for role in before["cast"]["roles"] if role["id"] == "narrator_main")
        client = AuthorNoteClient()
        changed, output = self.review(client, instructions=None)
        self.assertTrue(changed, output)
        self.assertIn("told by none of its characters", output)
        analysis = self.analysis()
        cast = {row["name"]: row for row in analysis["cast"]["characters"]}
        roles = {role["id"]: role for role in analysis["cast"]["roles"]}
        main_role = roles["narrator_main"]
        self.assertIsNone(main_role["character_id"])
        self.assertEqual(main_role["description"], narrator_review.UNTOLD)
        # A narrator voice of its own, designed, never any character's.
        self.assertEqual(main_role["voice_id"], narrator_review.narrator_voice_id(analysis, "narrator_main"))
        voice = next(row for row in analysis["cast"]["voices"] if row["id"] == main_role["voice_id"])
        self.assertTrue(voice["description"].startswith("Male, sounds about sixty"))
        self.assertNotIn(main_role["voice_id"], linked_voices(analysis["cast"]))
        self.assertEqual([call["mode"] for call in client.calls].count("narrator_voices"), 1)
        # Tom reads his own note, in the voice the main narration had when it was his.
        tom = roles[f"narrator_{cast['Tom']['id']}"]
        self.assertEqual(tom["voice_id"], old_voice)
        readers = self.readers()
        self.assertEqual((readers["b1:0:18"], readers["b2:0:10"], readers["b4:0:24"]),
                         ("narrator_main", "narrator_main", tom["id"]))
        self.assertEqual({row["voice_id"] for row in analysis["segments"] if row.get("role_id") == "narrator_main"},
                         {main_role["voice_id"]})
        # A later rerun keeps it and asks nothing.
        again = AuthorNoteClient()
        self.assertFalse(self.review(again, instructions=None)[0])
        self.assertEqual(again.calls, [])

    def reworded(self, text):
        """``told_by_tom`` with Tom's paragraph (b4) replaced by ``text``."""
        def prepare(document):
            told_by_tom(document)
            document["source"]["blocks"][3]["text"] = text
            document["segments"][-1].update(text=text, end=len(text), id=f"b4:0:{len(text)}")
        return prepare

    def test_narration_naming_its_own_teller_as_someone_else_is_read_again(self):
        self.make_book(risk=False, prepare=self.reworded("I hated Mara."))
        clued = []

        def fix(payload, ids):
            clued.append(payload["clue"])
            first = int(payload["text"].splitlines()[0].split("|")[0])
            return {"r": [[first, "?"], [4, ids["Tom"], 4, "I hated"]]}
        # The first read takes "I hated Mara." for Mara's (it names her); the text's own sign sends it back once.
        client = FirstPersonClient(fix=fix)
        changed, output = self.review(client, instructions=None)
        self.assertTrue(changed, output)
        self.assertTrue(any("names Mara as someone else" in clue for clue in clued), clued)
        cast = {row["name"]: row for row in self.analysis()["cast"]["characters"]}
        self.assertEqual(self.readers()["b4:0:13"], f"narrator_{cast['Tom']['id']}")

    def test_a_third_person_book_with_two_main_viewpoints_reads_each_in_a_narrator_voice_of_its_gender(self):
        self.make_book(risk=False, prepare=gendered)
        client = ViewpointClient()
        changed, output = self.review(client, instructions=None)
        self.assertTrue(changed, output)
        self.assertIn("several main viewpoints", output)
        analysis = self.analysis()
        cast = {row["name"]: row for row in analysis["cast"]["characters"]}
        roles = {role["id"]: role for role in analysis["cast"]["roles"]}
        voices = {voice["id"]: voice for voice in analysis["cast"]["voices"]}
        mara, tom = (narrator_review.viewpoint_role_id(cast[name]["id"]) for name in ("Mara", "Tom"))
        # Separate narrator voices, never the characters' own, matching each character's gender.
        self.assertEqual((roles[mara]["character_id"], roles[tom]["character_id"]), (None, None))
        self.assertNotIn(roles[mara]["voice_id"], {row["voice_id"] for row in cast.values()})
        self.assertTrue(voices[roles[mara]["voice_id"]]["description"].startswith("Female"))
        self.assertTrue(voices[roles[tom]["voice_id"]]["description"].startswith("Male"))
        designed = next(call for call in client.calls if call["mode"] == "narrator_voices")
        self.assertEqual(sorted(row[2] for row in designed["voices"]), ["f", "m"])
        self.assertTrue(all("Mara" not in json.dumps(row) and "Tom" not in json.dumps(row)
                            for row in designed["voices"]), "the designer never sees a book's names")
        readers = self.readers()
        self.assertEqual((readers["b2:0:10"], readers["b4:0:34"]), (mara, tom))
        # Mara's own line stays in her own voice.
        self.assertEqual(readers["b1:18:26"], "mara")
        self.assertIsNone(roles["narrator_main"]["character_id"])
        # A rerun asks nothing and designs nothing again.
        again = ViewpointClient()
        self.assertFalse(self.review(again, instructions=None)[0])
        self.assertEqual(again.calls, [])

    def test_one_viewpoint_carrying_most_of_the_book_keeps_one_narrator(self):
        def prepare(document):
            gendered(document)
            text = "Mara " + "walked on and on. " * 20
            next(block for block in document["source"]["blocks"] if block["id"] == "b2")["text"] = text
            [segment] = [segment for segment in document["segments"] if segment["block_id"] == "b2"]
            segment.update(text=text, end=len(text), id=f"b2:0:{len(text)}")
        self.make_book(risk=False, prepare=prepare)
        client = ViewpointClient()
        changed, output = self.review(client, instructions=None)
        self.assertIn("one viewpoint carries the third-person narration", output)
        self.assertFalse(any(call["mode"] == "narrator_voices" for call in client.calls))
        self.assertFalse(any(role["id"].startswith(narrator_review.VIEWPOINT)
                             for role in self.analysis()["cast"]["roles"]))

    def read_says_mara_tells_it_all(self):
        """A book whose fresh read saved Mara as the teller of every paragraph (b4 wrongly), not yet applied."""
        from epub_tts_narrator.narration_spans import text_hash
        self.make_book(risk=False, prepare=self.reworded("I hated Mara."))
        document = self.analysis()
        mara = next(row["id"] for row in document["cast"]["characters"] if row["name"] == "Mara")
        saved = deepcopy(document)
        saved["provenance"]["narrator_review"] = {
            "version": narrator_review.SPANS_FORMAT, "kind": narrator_review.KIND, "notes": "",
            "spans": [{"start": "b1", "narrator": mara, "evidence": [], "basis": "analysis"}],
            "checked": {block["id"]: text_hash(block["text"]) for block in document["source"]["blocks"]}}
        revise_directories({self.book: saved}, scope="narrators", progress=lambda message: None)

    def tom_fix(self, payload, ids):
        first = int(payload["text"].splitlines()[0].split("|")[0])
        return {"r": [[first, "?"], [4, ids["Tom"], 4, "I hated"]]}

    def test_the_fresh_reads_own_tellers_apply_without_asking_and_only_this_runs_changes_are_asked(self):
        self.read_says_mara_tells_it_all()
        changed, output = self.review(FirstPersonClient(fix=self.tom_fix), instructions=None, answer="l\n")
        self.assertTrue(changed, output)
        # Asked only about Tom's paragraph, which this run's sign changed: Mara's own parts are not shown as changes.
        self.assertIn("[A] use the new voices", output)
        self.assertIn("  1 passage would change voice:\n    OLD voice: Mara", output)
        self.assertIn("    NEW voice: Tom", output)
        self.assertNotIn("OLD voice: The book's narrator", output)
        self.assertNotIn("the next render makes", output)
        # Left: the read's tellers are saved (Mara reads the main narration, Tom's paragraph included).
        analysis = self.analysis()
        cast = {row["name"]: row["id"] for row in analysis["cast"]["characters"]}
        main = next(role for role in analysis["cast"]["roles"] if role["id"] == "narrator_main")
        self.assertEqual(main["character_id"], cast["Mara"])
        self.assertEqual(self.readers()["b4:0:13"], "narrator_main")

    def test_without_a_terminal_the_fresh_reads_own_tellers_are_still_saved(self):
        self.read_says_mara_tells_it_all()
        changed, output = self.review(FirstPersonClient(fix=self.tom_fix), instructions=None, interactive=False)
        self.assertFalse(changed, output)
        self.assertIn("this run's answers were not saved (the readers found before are applied)", output)
        analysis = self.analysis()
        cast = {row["name"]: row["id"] for row in analysis["cast"]["characters"]}
        main = next(role for role in analysis["cast"]["roles"] if role["id"] == "narrator_main")
        self.assertEqual(main["character_id"], cast["Mara"])
        # This run's answer stays askable: a later run in a terminal reads Tom's paragraph again and asks.
        changed, output = self.review(FirstPersonClient(fix=self.tom_fix), instructions=None, answer="a\n")
        self.assertTrue(changed, output)
        self.assertEqual(self.readers()["b4:0:13"], f"narrator_{cast['Tom']}")

    def test_a_label_naming_the_teller_and_the_i_addressed_by_name_are_signs_too(self):
        from epub_tts_narrator.narration_spans import clues
        self.make_book(risk=False, prepare=told_by_tom)
        document = self.analysis()
        cast = {row["name"]: row["id"] for row in document["cast"]["characters"]}
        blocks = document["source"]["blocks"]
        # Mara's own paragraphs (which name her) have no teller here, so only the signs being tested are found.
        owners = {block["id"]: (None if block["id"] in ("b1", "b2") else cast["Mara"]) for block in blocks}
        blocks[2]["text"] = "Tom's Perspective"
        blocks[3]["text"] = "I watched the door and wondered."
        [(index, pointed, reason)] = clues(document, owners)
        self.assertEqual((index, pointed), (3, cast["Tom"]))
        self.assertIn("“Tom's Perspective” names Tom", reason)
        # Above third-person narration the label names whom the book's narrator follows: no sign of a teller.
        saved = [block["text"] for block in blocks[3:6]]
        for block in blocks[3:6]:
            block["text"] = "Tom watched the door and wondered."
        self.assertEqual(clues(document, {block_id: None for block_id in owners}), [])
        for block, text in zip(blocks[3:6], saved):
            block["text"] = text
        blocks[2]["text"] = "#"
        blocks[3]["text"] = "“Come on, Tom,” my father said to me."
        [(index, pointed, reason)] = clues(document, owners)
        self.assertEqual((index, pointed), (3, cast["Tom"]))
        self.assertIn("said to the “I” as Tom", reason)
        blocks[3]["text"] = "“Come on, Tom,” I said to him."
        self.assertEqual(clues(document, owners), [])

    def test_the_voice_a_first_person_read_made_belongs_to_its_own_narrator(self):
        document = {"cast": {"roles": [{"id": "narrator_main", "voice_id": "series_voice_n", "character_id": "char_wes"}]},
                    "provenance": {"narrator_read": {"ledger": {"narration": {"mode": "first", "narrator": "10"}}},
                                   "series": {"voice_id_map": {"voice_narrator_main": "series_voice_n"},
                                              "character_id_map": {"char_10": "char_chris"}}}}
        self.assertEqual(narrator_review.main_voice_owner(document), "char_chris")
        document["provenance"]["narrator_review"] = {"main_voices": {"series_voice_n": "char_wes"}}
        self.assertEqual(narrator_review.main_voice_owner(document), "char_wes")

    def test_a_main_narration_left_on_another_characters_voice_is_given_its_own_before_the_checks(self):
        # Saved by an older narrator check: Tom's main narration on the voice made for Mara.
        self.make_book(risk=False, prepare=told_by_tom)
        document = self.analysis()
        cast = {row["name"]: row["id"] for row in document["cast"]["characters"]}
        main = next(role for role in document["cast"]["roles"] if role["id"] == "narrator_main")
        broken = deepcopy(document)
        broken["provenance"]["narrator_review"] = {"main_voices": {main["voice_id"]: cast["Mara"]}}
        revise_directories({self.book: broken}, scope="narrators", progress=lambda message: None)
        self.assertEqual(narrator_review.misvoiced_main(self.analysis()), (cast["Mara"], cast["Tom"]))
        said = []
        self.assertTrue(narrator_review.repair_narration_voices(self.book, said.append))
        repaired = self.analysis()
        voice = narrator_review.main_voice_id(document, cast["Tom"])
        roles = {role["id"]: role for role in repaired["cast"]["roles"]}
        self.assertEqual((roles["narrator_main"]["character_id"], roles["narrator_main"]["voice_id"]), (cast["Tom"], voice))
        self.assertTrue(all(row["voice_id"] == voice for row in repaired["segments"] if row.get("role_id") == "narrator_main"))
        self.assertIsNone(narrator_review.misvoiced_main(repaired))
        self.assertIn("was on the voice made for Mara", said[-1])
        self.assertFalse(narrator_review.repair_narration_voices(self.book, said.append), "nothing left to repair")

    def test_narration_voices_carry_their_characters_speech_traits_so_a_later_book_can_refine_them(self):
        def tom_has_traits(document):
            told_by_tom(document)
            for row in document["cast"]["characters"]:
                next(voice for voice in document["cast"]["voices"]
                     if voice["id"] == row["voice_id"])["speechTraits"] = f"low steady cadence ({row['name']})"
        self.make_book(risk=False, prepare=tom_has_traits)
        document = self.analysis()
        cast = {row["name"]: row for row in document["cast"]["characters"]}
        voices = {voice["id"]: voice for voice in document["cast"]["voices"]}
        traits = voices[cast["Tom"]["voice_id"]]["speechTraits"]
        main = next(role for role in document["cast"]["roles"] if role["id"] == "narrator_main")
        # Saved by an older check: Tom's main narration on a voice of its own, made without his traits.
        own = narrator_review.main_voice_id(document, cast["Tom"]["id"])
        broken = deepcopy(document)
        broken["cast"]["voices"].append({"id": own, "description": voices[cast["Tom"]["voice_id"]]["description"],
                                         "traits": []})
        next(role for role in broken["cast"]["roles"] if role["id"] == "narrator_main")["voice_id"] = own
        for segment in broken["segments"]:
            if segment.get("role_id") == "narrator_main":
                segment["voice_id"] = own
        broken["provenance"]["narrator_review"] = {"main_voices": {main["voice_id"]: cast["Tom"]["id"], own: cast["Tom"]["id"]}}
        # (Saved the way the older check saved it, which today's revision rules refuse.)
        with patch.object(narrator_review, "validate_narrator_revision", return_value=[own]):
            revise_directories({self.book: broken}, scope="narrators", progress=lambda message: None)
        self.assertEqual(narrator_review.traitless_narration_voices(self.analysis()), {own: traits})
        said = []
        self.assertTrue(narrator_review.repair_narration_voices(self.book, said.append))
        repaired = {voice["id"]: voice for voice in self.analysis()["cast"]["voices"]}
        self.assertEqual(repaired[own]["speechTraits"], traits)
        self.assertIn("speech traits", said[-1])
        self.assertFalse(narrator_review.repair_narration_voices(self.book, said.append))
        # A new linked voice has them from the start, and the revision allows only its character's.
        block = self.analysis()["source"]["blocks"][3]["id"]
        revised = narrator_review.apply_readers(self.analysis(), {block: cast["Mara"]["id"]})
        linked = next(voice for voice in revised["cast"]["voices"]
                      if voice["id"] == narrator_review.narrator_voice_id(self.analysis(), f"narrator_{cast['Mara']['id']}"))
        self.assertEqual(linked["speechTraits"], voices[cast["Mara"]["voice_id"]]["speechTraits"])
        # It records where it came from: the first narration it reads.
        first = next(row for row in revised["segments"] if row.get("voice_id") == linked["id"])
        self.assertEqual(linked["origin"]["kind"], "narration")
        self.assertEqual(linked["origin"]["evidence"], [{"block_id": block, "quote": first["text"].strip()}])
        self.assertEqual(linked["origin"]["reason"], "Narration told by Mara.")
        narrator_review.validate_narrator_revision(self.analysis(), revised)
        linked["speechTraits"] = "something else"
        with self.assertRaisesRegex(ValueError, "one plain linked voice"):
            narrator_review.validate_narrator_revision(self.analysis(), revised)

    def test_a_paragraph_whose_i_cannot_be_told_keeps_the_teller_before_it(self):
        self.make_book(risk=False, prepare=told_by_tom)
        changed, output = self.review(FirstPersonClient(unsure={"Tom"}), instructions=None)
        self.assertTrue(changed, output)
        self.assertEqual(self.readers()["b4:0:34"], "narrator_main", "after the scene break: the main narration")

    def test_new_instructions_on_a_first_person_book_go_to_the_check_as_leads(self):
        self.make_book(risk=False, prepare=told_by_tom)
        client = FirstPersonClient()
        self.assertTrue(self.review(client, instructions="Mara narrates; Tom tells the last scene.")[0])
        self.assertEqual({call["notes"] for call in client.calls}, {"Mara narrates; Tom tells the last scene."})

    def test_the_main_narration_moves_only_to_a_cast_character_and_never_off_its_own_voice(self):
        self.make_book(risk=False, prepare=told_by_tom)
        document = self.analysis()
        with self.assertRaisesRegex(ValueError, "not a character of the cast"):
            narrator_review.apply_narrators(document, {}, main="nobody")
        mara = document["cast"]["characters"][0]["id"]
        revised = narrator_review.apply_narrators(document, {}, main=mara)
        self.assertEqual(narrator_review.validate_narrator_revision(document, revised),
                         [narrator_review.main_voice_id(document, mara)])
        bad = deepcopy(revised)
        next(role for role in bad["cast"]["roles"] if role["id"] == "narrator_main")["character_id"] = "nobody"
        with self.assertRaisesRegex(ValueError, "only to a cast character"):
            narrator_review.validate_narrator_revision(document, bad)

    def test_the_fresh_reads_main_narrator_is_the_one_whose_claims_cover_the_most_text(self):
        from epub_tts_narrator.narrator_ledger import main_narrator
        blocks = [{"id": f"b{number}", "text": "x" * 100, "source": {"tag": "p"}} for number in range(1, 11)]
        # Wes from the start, Chris for the last two paragraphs (the model never says Wes is back).
        ledger = {"narration": {"mode": "first", "narrator": "10",
                                "claims": [["b1", "first", "1"], ["b9", "first", "10"]]}}
        self.assertEqual(main_narrator(ledger, blocks), "1")
        # An author's "I" opening and closing a story no "I" tells is not the book's narrator.
        ledger["narration"]["claims"] = [["b1", "first", "1"], ["b2", "third", None], ["b10", "first", "1"]]
        self.assertIsNone(main_narrator(ledger, blocks))
        # Any narration of the book's narrator (a closing omniscient stretch) makes the main narration nobody's.
        ledger["narration"]["claims"] = [["b1", "first", "1"], ["b3", "first", None], ["b9", "third", None]]
        self.assertIsNone(main_narrator(ledger, blocks))
        # A stretch whose reader is unknown counts for no one; a heading is no narration.
        ledger["narration"]["claims"] = [["b1", "first", "1"], ["b3", "first", None]]
        self.assertEqual(main_narrator(ledger, blocks), "1")
        blocks[8]["source"]["tag"] = "h2"
        ledger["narration"]["claims"] = [["b1", "first", "1"], ["b9", "third", None], ["b10", "first", "1"]]
        self.assertEqual(main_narrator(ledger, blocks), "1")
        ledger["narration"]["claims"] = []
        self.assertEqual(main_narrator(ledger, blocks), "10", "without claims the latest stays")

    def test_a_first_person_narrator_has_its_own_voice_linked_to_the_character(self):
        row = {"id": "7", "name": "Wren", "aliases": [], "note": "The narrator.", "voice": [], "series": None}
        ledger = {"characters": [row], "narration": {"mode": "first", "narrator": "7"}}
        cast = build_cast({"blocks": []}, ledger, {"7"})
        narrator = next(role for role in cast["roles"] if role["id"] == "narrator_main")
        self.assertEqual((narrator["character_id"], narrator["voice_id"]), ("char_7", "voice_narrator_main"))
        self.assertEqual(linked_voices(cast), {"voice_narrator_main": "voice_7"})
        next(voice for voice in cast["voices"] if voice["id"] == "voice_7")["description"] = "Female, dry and low."
        described = _narrating_description(cast, "voice_narrator_main", "voice_7")
        self.assertEqual(next(voice for voice in described["voices"] if voice["id"] == "voice_narrator_main")
                         ["description"], "Female, dry and low.")

    def test_auditions_follow_the_new_cast(self):
        self.make_book(risk=False, prepare=two_scenes)
        document = self.analysis()
        write_json(self.book / "audition-scripts.json",
                   {"version": 1, "source_fingerprint": fingerprint(document["source"]),
                    "cast_fingerprint": fingerprint(document["cast"]), "scripts": {}})
        self.assertTrue(self.review(PointOfViewClient())[0])
        saved = json.loads((self.book / "audition-scripts.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["cast_fingerprint"], fingerprint(self.analysis()["cast"]))

    def test_a_narrator_on_the_characters_own_voice_moves_to_a_linked_voice(self):
        def old_shape(document):
            # What the first version saved: a narration role on the character's own voice.
            two_scenes(document)
            document["cast"]["roles"].append({"id": "pov_mara", "kind": "narration", "character_id": "c1",
                                              "voice_id": "v1", "description": "Mara's point of view."})
            document["segments"][2].update(role_id="pov_mara", voice_id="v1")
        self.make_book(risk=False, prepare=old_shape)
        document = self.analysis()
        mara = next(row for row in document["cast"]["characters"] if row["name"] == "Mara")
        self.assertEqual(narrator_review.upgradable_roles(document), ["pov_mara"])
        revised = narrator_review.apply_narrators(document, {})
        self.assertEqual(narrator_review.validate_narrator_revision(document, revised),
                         [narrator_review.narrator_voice_id(document, "pov_mara")])
        role = next(item for item in revised["cast"]["roles"] if item["id"] == "pov_mara")
        self.assertEqual(linked_voices(revised["cast"])[role["voice_id"]], mara["voice_id"])
        self.assertEqual(next(row for row in revised["segments"] if row["id"] == "b2:0:10")["voice_id"],
                         role["voice_id"])
        hashes = {str(self.book): hashlib.sha256((self.book / "manifest.json").read_bytes()).hexdigest()}
        revise_directories({self.book: revised}, directories=[self.book], expected_manifest_hashes=hashes,
                           scope="narrators", progress=lambda _: None)
        self.assertEqual(narrator_review.upgradable_roles(self.analysis()), [])

if __name__ == "__main__":
    unittest.main()
