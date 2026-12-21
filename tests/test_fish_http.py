"""Real loopback HTTP integration with a deterministic, model-free engine."""

import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import io
import json
from pathlib import Path
import struct
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import wave

from epub_tts_narrator.spoken_text import MAX_DELIVERY_CHARACTERS
from epub_tts_narrator.renderer.engines import EngineError
from epub_tts_narrator.renderer.fish_http import PROTOCOL, FishHTTPEngine, FishHTTPError
from epub_tts_narrator.renderer.fish_http import trim_wire_text, validate_wire_text
from epub_tts_narrator.renderer.speech_text import trim_speech_text
from epub_tts_narrator.renderer.server import make_server, serve
from shared_fixtures import PARENTHESIS_TRIM_CASES


def wav_bytes():
    output = io.BytesIO()
    with wave.open(output, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(struct.pack("<h", 1000) * 4000)
    return output.getvalue()


_DEFAULT = object()


def echo(request):
    """The sampling and seed a correct worker applies: exactly the client's."""
    import msgpack
    sent = msgpack.unpackb(request.data, raw=False)
    headers = {key.lower(): value for key, value in request.header_items()}
    return {"sampling": {"temperature": sent["temperature"], "top_p": sent["top_p"],
                         "top_k": int(headers["x-audiobook-top-k"]),
                         "max_new_tokens": sent["max_new_tokens"]},
            "seed": int(headers["x-audiobook-seed"])}


def wire_body(*, audio=None, codes=_DEFAULT, codebook_size=1024, history_turns=0, request=None,
              sampling=None, seed=None, finish_reason=None):
    """A serve-protocol response body: WAV, generated codes, history and sampling used."""
    import msgpack
    body = {"audio": wav_bytes() if audio is None else audio, "codebook_size": codebook_size,
            "history_sha256": "0" * 64,
            **(echo(request) if request is not None else
               {"sampling": sampling or {"temperature": 0.7, "top_p": 0.7, "top_k": 30, "max_new_tokens": 2048},
                "seed": seed})}
    if codes is _DEFAULT:
        codes = [[1] * 3 for _ in range(10)]
    if codes is not None:
        body["codes"] = codes
    if history_turns is not None:
        body["history_turns"] = history_turns
    if finish_reason is not None:
        body["finish_reason"] = finish_reason
    return msgpack.packb(body, use_bin_type=True)


def wire_response(*, raw=None, content_type="application/msgpack", headers=None,
                  declared_length=_DEFAULT, **body):
    """A mocked ``build_opener().open`` response carrying ``wire_body``."""
    from email.message import Message
    blob = wire_body(**body) if raw is None else raw
    response = io.BytesIO(blob)
    response.status = 200
    message = Message()
    message["Content-Type"] = content_type
    if declared_length is _DEFAULT:
        declared_length = len(blob)
    if declared_length is not None:
        message["Content-Length"] = str(declared_length)
    for key, value in (headers or {}).items():
        message[key] = value
    response.headers = message
    return response


class FakeEngine:
    def __init__(self):
        self.calls = []
        self.active = 0
        self.max_active = 0
        self.temperature = 1.0
        self.top_p = 0.9
        self.top_k = 30
        self.max_new_tokens = 2048
        self.error = None
        self.closed = False
        self.close_thread = None
        self.warmup_thread = None

    def synthesize_fish(self, text, voices, path, *, seed, history=()):
        from epub_tts_narrator.renderer.main_token import requested
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            rule = requested()
            self.calls.append({"text": text, "seed": seed, "temperature": self.temperature, "main_token": rule,
                               "thread": threading.get_ident(), "history": list(history),
                               "output_path": Path(path).name,
                               "reference_paths": [Path(v["reference_audio"]).name for v in voices],
                               "references": [(Path(v["reference_audio"]).read_bytes(), v["reference_text"], v["speaker"])
                                              for v in voices]})
            time.sleep(0.02)
            if self.error:
                raise EngineError(self.error)
            path.write_bytes(wav_bytes())
            return {"seed": seed, "codes": [[len(self.calls) % 1024] * 3 for _ in range(10)],
                    "codebook_size": 1024, "history_turns": len(history), "history_sha256": "0" * 64,
                    **({"finish_reason": self.finish_reason} if getattr(self, "finish_reason", None) else {}),
                    **({"main_token": rule} if rule and getattr(self, "draws_main_token", True) else {})}
        finally:
            self.active -= 1

    def close(self):
        self.closed = True
        self.close_thread = threading.get_ident()

    def warmup(self):
        self.warmup_thread = threading.get_ident()


class SpeechTargetTests(unittest.TestCase):
    def test_alternating_wrapping_marks_and_unicode_whitespace_leave_interior_exact(self):
        interior = 'Don\'t  call the children’s room "empty"…!'
        for left, right in (("'", "'"), ('"', '"'), ("‘", "’"), ("“", "”"),
                            ("«", "»"), ("‹", "›"), ("„", "“")):
            with self.subTest(left=left, right=right):
                source = f"\u2003{left} \t{left}{interior}{right}\n {right}\u00a0"
                self.assertEqual(trim_speech_text(source), interior)
                self.assertEqual(trim_speech_text(trim_speech_text(source)), interior)
        self.assertEqual(trim_speech_text(' ” \t\n\u2003« '), "")

    def test_invisible_format_characters_are_not_sent_to_the_engine(self):
        # Book UI lists put a zero-width space after each bullet; a soft
        # hyphen, joiner or byte-order mark is likewise never spoken.
        for source, expected in ((" ●​ Pinnacle Abilities: ", "● Pinnacle Abilities:"),
                                 ("Paired Devices ●​ ", "Paired Devices ●"),
                                 ("﻿“A won­der⁠ful day.”​", "A wonderful day."),
                                 ("(​quietly​)", "quietly")):
            with self.subTest(source=source):
                prepared = trim_speech_text(source)
                self.assertEqual(prepared, expected)
                validate_wire_text("<|speaker:0|> " + prepared, {0})
        self.assertEqual(trim_speech_text(" ●​ "), "●")
        self.assertEqual(trim_speech_text("​ ​"), "")

    def test_each_wire_target_is_trimmed_inside_tags_and_prefix_controls(self):
        source = ('<|speaker:0|> [nervous] “ Hello. ”\n'
                  '<|speaker:1|> “ <whisper> « Stay here. » </whisper> ”')
        expected = ('<|speaker:0|> [nervous] Hello.\n'
                    '<|speaker:1|> <whisper>Stay here.</whisper>')
        self.assertEqual(trim_wire_text(source, {0, 1}), expected)

    def test_wire_parenthesis_fragments_are_cleaned_inside_controls(self):
        source = ("<|speaker:0|> [nervous] (Lie, \n"
                  "<|speaker:1|> <whisper>I thought fiercely). </whisper>\n"
                  "<|speaker:0|> He said (quietly) that he agreed.")
        expected = ("<|speaker:0|> [nervous] Lie,\n"
                    "<|speaker:1|> <whisper>I thought fiercely.</whisper>\n"
                    "<|speaker:0|> He said (quietly) that he agreed.")
        self.assertEqual(trim_wire_text(source, {0, 1}), expected)

    def test_empty_or_invalid_wire_turns_are_rejected_even_with_valid_neighbors(self):
        for invalid in ('<|speaker:1|> “”', '<|speaker:1|> <whisper> “” </whisper>',
                        '<|speaker:1|> [nervous] “”', '<|speaker:1|> [nested [style]] Hi.',
                        '<|speaker:1|> [two\nlines] Hi.',
                        '<|speaker:1|> [' + 'a' * (MAX_DELIVERY_CHARACTERS + 1) + '] Hi.'):
            with self.subTest(invalid=invalid), self.assertRaises(EngineError):
                trim_wire_text('<|speaker:0|> Valid words.\n' + invalid, {0, 1})

    def test_style_prefix_survives_transport_while_quotes_are_trimmed(self):
        source = '<|speaker:0|> [sibilant with prolonged s sounds] “ This is stupid. ”'
        self.assertEqual(trim_wire_text(source, {0}),
                         '<|speaker:0|> [sibilant with prolonged s sounds] This is stupid.')


@unittest.skipUnless(importlib.util.find_spec("msgpack"), "requires msgpack")
class FishHTTPErrorBodyTests(unittest.TestCase):
    def test_connection_error_reports_the_redacted_destination_and_original_errno(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "reference.wav"
            reference.write_bytes(wav_bytes())
            voice = {"kind": "reference", "reference_audio": str(reference), "reference_text": "Hello."}
            for secret_path in (False, True):
                with self.subTest(secret_path=secret_path):
                    path = "/DO-NOT-ECHO/v1/tts" if secret_path else "/v1/tts"
                    url = "http://172.19.32.6:8080" + path
                    client = FishHTTPEngine({"name": "second-mac", "url": url, "api_key": "DO-NOT-ECHO"})
                    opener = Mock()
                    opener.open.side_effect = URLError(OSError(65, "No route to host DO-NOT-ECHO"))
                    with patch("epub_tts_narrator.renderer.fish_http.build_opener", return_value=opener):
                        with self.assertRaises(FishHTTPError) as raised:
                            client.synthesize("Hello.", voice, root / "take.wav", seed=1)
                    message = str(raised.exception)
                    self.assertIn("172.19.32.6:8080", message)
                    self.assertIn("No route to host", message)
                    self.assertIn("65", message)
                    self.assertNotIn("DO-NOT-ECHO", message)
                    if not secret_path:
                        self.assertIn(url, message)

    def test_broken_error_body_preserves_status_detail_and_retryability(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "reference.wav"
            reference.write_bytes(wav_bytes())
            voice = {"kind": "reference", "reference_audio": str(reference), "reference_text": "Hello."}
            client = FishHTTPEngine({"url": "https://example.invalid/v1/tts", "api_key": "private-test-key"})
            client.timeout = 1  # too short to wait out a full queue: a 503 fails at once
            for status in (401, 503):
                for body_error in (
                    http.client.IncompleteRead(b"Detail before truncation private-test-key", 100),
                    TimeoutError("timed out reading error body"),
                ):
                    with self.subTest(status=status, error=type(body_error).__name__):
                        body = Mock()
                        body.read.side_effect = body_error
                        failure = HTTPError(client.url, status, "Provider error", {}, body)
                        opener = Mock()
                        opener.open.side_effect = failure
                        with patch("epub_tts_narrator.renderer.fish_http.build_opener", return_value=opener), self.assertRaises(FishHTTPError) as raised:
                            client.synthesize("Hello.", voice, root / "take.wav", seed=1)
                        error = raised.exception
                        self.assertTrue(error.transport_error)
                        self.assertEqual(error.retryable, status == 503)
                        self.assertIn(str(status), str(error))
                        self.assertIn("could not be read completely", str(error))
                        if isinstance(body_error, http.client.IncompleteRead):
                            self.assertIn("Detail before truncation", str(error))
                        self.assertNotIn("private-test-key", str(error))
                        self.assertFalse((root / "take.wav").exists())

    def test_production_server_finishes_warmup_before_announcing_readiness(self):
        events = []
        server = Mock(server_address=("127.0.0.1", 8080))
        server.warmup.side_effect = lambda: events.append("warmup")
        server.serve_forever.side_effect = lambda: events.append("serve")
        with patch("epub_tts_narrator.renderer.server.make_server", return_value=server) as factory:
            serve({}, notify=events.append)
        self.assertEqual(factory.call_args.kwargs, {"notify": events.append})
        self.assertIn("Loading", events[0])
        self.assertEqual(events[1], "warmup")
        self.assertIn("listening", events[2])
        self.assertEqual(events[-1], "serve")
        server.server_close.assert_called_once()

    def test_warmup_failure_keeps_original_error_and_closes_server(self):
        events = []
        server = Mock(server_address=("127.0.0.1", 8080))
        server.warmup.side_effect = ImportError("missing MLX dependency")
        with patch("epub_tts_narrator.renderer.server.make_server", return_value=server), self.assertRaisesRegex(ImportError, "missing MLX"):
            serve({}, notify=events.append)
        self.assertFalse(any("listening" in event for event in events))
        server.serve_forever.assert_not_called()
        server.server_close.assert_called_once()


@unittest.skipUnless(importlib.util.find_spec("msgpack") and importlib.util.find_spec("soundfile"),
                     "requires renderer HTTP dependencies")
class HistoryWireTransportTests(unittest.TestCase):
    """Exercise the chapter-history wire contract without a server, model or GPU."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        reference = self.root / "reference.wav"
        reference.write_bytes(wav_bytes())
        self.voice = {"kind": "reference", "reference_audio": str(reference),
                      "reference_text": "Reference words.", "voice_id": "one"}
        self.requests = []
        self.response_headers = {}
        self.applied = None  # a misbehaving worker's own sampling/seed, if set
        opener = Mock()

        self.finish_reason = None  # a worker's reported finish reason, if set

        def respond(request, **kwargs):
            self.requests.append(request)
            if self.applied is not None:
                return wire_response(headers=self.response_headers, **self.applied)
            return wire_response(headers=self.response_headers, request=request, finish_reason=self.finish_reason)

        opener.open.side_effect = respond
        patcher = patch("epub_tts_narrator.renderer.fish_http.build_opener", return_value=opener)
        patcher.start()
        self.addCleanup(patcher.stop)

    def client(self, **settings):
        return FishHTTPEngine({"url": "http://127.0.0.1:8080/v1/tts", **settings})

    def payload(self):
        import msgpack
        request = self.requests[-1]
        return msgpack.unpackb(request.data, raw=False), dict(request.header_items())

    def test_request_is_speaker_tagged_msgpack_with_history_and_full_uint32_seed_header(self):
        seed = 0xFFFFFFFF
        self.response_headers["X-Audiobook-Seed-Applied"] = str(seed)
        client = self.client()
        result = client.synthesize("Hello.", self.voice, self.root / "inline-seed.wav", seed=seed)
        payload, headers = self.payload()
        self.assertEqual(payload, {
            "text": "<|speaker:0|> Hello.",
            "references": [{"audio": wav_bytes(), "text": "Reference words.", "speaker": 0}],
            "history": [], "format": "wav", "normalize": False,
            "temperature": 0.7, "top_p": 0.7, "max_new_tokens": 2048,
        })
        self.assertEqual(headers["Content-type"], "application/msgpack")
        self.assertEqual(headers["Accept"], "application/msgpack")
        self.assertEqual(headers["X-audiobook-seed"], str(seed))
        self.assertEqual(headers["X-audiobook-top-k"], "30")
        self.assertEqual(result["seed_requested"], seed)
        self.assertTrue(result["seed_applied"])
        self.assertNotIn("seed_effective", result)
        self.assertEqual((result["history_turns"], result["history_available"]), (0, 0))
        self.assertEqual((self.root / "inline-seed.wav").read_bytes(), wav_bytes())
        self.assertEqual(client.identity, {
            "engine": "fish_http", "model": "drama-3", "protocol": PROTOCOL,
            "sampling": {"temperature": 0.7, "top_p": 0.7, "top_k": 30, "max_new_tokens": 2048},
            "multi_speaker": True,
        })
        self.assertTrue(client.capabilities["chapter_continuity"])

    def test_controlling_sampling_is_sent_and_proven_by_the_worker(self):
        client = self.client(temperature=0.3)  # worker-table values never override the controller
        engine = FishHTTPEngine({"url": "http://127.0.0.1:8080/v1/tts"},
                                sampling={"temperature": 0.55, "top_p": 0.65, "top_k": 25, "max_new_tokens": 900})
        result = engine.synthesize("Hello.", self.voice, self.root / "controlled.wav", seed=8)
        payload, headers = self.payload()
        self.assertEqual((payload["temperature"], payload["top_p"], payload["max_new_tokens"]), (0.55, 0.65, 900))
        self.assertEqual((headers["X-audiobook-top-k"], headers["X-audiobook-seed"]), ("25", "8"))
        self.assertTrue(result["seed_applied"])
        self.assertEqual(client.sampling["temperature"], 0.3)
        cases = [("own sampling", {"sampling": {"temperature": 1.0, "top_p": 0.9, "top_k": 30, "max_new_tokens": 2048},
                                   "seed": 8}),
                 ("own seed", {"sampling": {"temperature": 0.55, "top_p": 0.65, "top_k": 25, "max_new_tokens": 900},
                               "seed": 9}),
                 ("no echo", {"sampling": None, "seed": None})]
        for index, (name, applied) in enumerate(cases):
            with self.subTest(case=name):
                self.applied = applied
                output = self.root / f"uncontrolled-{index}.wav"
                with self.assertRaisesRegex(FishHTTPError, "did not apply the controlling sampling"):
                    engine.synthesize("Hello.", self.voice, output, seed=8)
                self.assertFalse(output.exists())

    def test_a_requests_own_sampling_is_sent_and_must_be_proven(self):
        # Character speech ([dialogue_sampling]) runs inside request_sampling.
        from epub_tts_narrator.renderer.request_sampling import request_sampling
        engine = FishHTTPEngine({"url": "http://127.0.0.1:8080/v1/tts"},
                                sampling={"temperature": 0.7, "top_p": 0.7, "top_k": 30, "max_new_tokens": 2048})
        with request_sampling({"temperature": 0.95}):
            engine.synthesize("Hello.", self.voice, self.root / "dialogue.wav", seed=8)
        payload, headers = self.payload()
        self.assertEqual((payload["temperature"], payload["top_p"], headers["X-audiobook-top-k"]), (0.95, 0.7, "30"))
        engine.synthesize("Hello.", self.voice, self.root / "narration.wav", seed=8)
        self.assertEqual(self.payload()[0]["temperature"], 0.7)
        self.assertEqual(engine.identity["sampling"]["temperature"], 0.7)
        self.applied = {"sampling": {"temperature": 0.7, "top_p": 0.7, "top_k": 30, "max_new_tokens": 2048},
                        "seed": 8}
        with request_sampling({"temperature": 0.95}), \
                self.assertRaisesRegex(FishHTTPError, "did not apply the controlling sampling"):
            engine.synthesize("Hello.", self.voice, self.root / "ignored.wav", seed=8)
        self.assertFalse((self.root / "ignored.wav").exists())

    def test_http_target_quotes_are_trimmed_before_controls_but_reference_is_unchanged(self):
        voice = {**self.voice, "reference_text": ' “Saved reference.” '}
        self.client().synthesize('  “ Don\'t call it "easy". ” ', voice,
                                 self.root / "trimmed.wav", seed=3, direction="whisper")
        payload, _ = self.payload()
        self.assertEqual(payload["text"], '<|speaker:0|> <whisper>Don\'t call it "easy".</whisper>')
        self.assertEqual(payload["references"][0]["text"], ' “Saved reference.” ')

    def test_http_style_prefix_retains_reference_voice(self):
        direction = "a strong rural drawl"
        self.client().synthesize("Well, I do not know.", self.voice,
                                 self.root / "styled.wav", seed=3, direction=direction)
        payload, _ = self.payload()
        self.assertEqual(payload["text"], "<|speaker:0|> [a strong rural drawl] Well, I do not know.")
        self.assertEqual(payload["references"], [{"audio": wav_bytes(), "text": "Reference words.", "speaker": 0}])

    def test_http_parenthesis_fragments_are_cleaned_without_changing_reference(self):
        voice = {**self.voice, "reference_text": "(A saved reference)."}
        original = dict(voice)
        cases = PARENTHESIS_TRIM_CASES
        for index, (source, target) in enumerate(cases):
            with self.subTest(source=source):
                self.client().synthesize(
                    source, voice, self.root / f"parenthesis-{index}.wav",
                    seed=3, direction="whisper",
                )
                payload, _ = self.payload()
                self.assertEqual(payload["text"], f"<|speaker:0|> <whisper>{target}</whisper>")
                self.assertEqual(payload["references"][0]["text"], "(A saved reference).")
                self.assertEqual(payload["references"][0]["audio"], wav_bytes())
                self.assertEqual(voice, original)

    def test_a_take_the_worker_cut_after_going_silent_is_kept_only_for_chapter_speech(self):
        self.finish_reason = "silence"
        output = self.root / "chapter-take.wav"
        metadata, codes, size = self.client()._generate_wire("<|speaker:0|> Hello.", [dict(self.voice, speaker=0)],
                                                              [], output, seed=1)
        self.assertEqual(metadata["finish_reason"], "silence")
        self.assertTrue(output.exists())
        # A preview or casting take has no chapter to verify it: still a failure.
        preview = self.root / "preview-take.wav"
        with self.assertRaisesRegex(EngineError, "did not finish the text: 'silence'"):
            self.client().synthesize("Hello.", self.voice, preview, seed=1)
        self.assertFalse(preview.exists())
        self.finish_reason = "exploded"
        with self.assertRaisesRegex(FishHTTPError, "unknown finish reason"):
            self.client().synthesize("Hello.", self.voice, self.root / "odd-take.wav", seed=1)

    def test_dialogue_keeps_individual_reference_speaker_bindings(self):
        client = self.client()
        other = {**self.voice, "voice_id": "two", "reference_text": "Another voice."}
        client.synthesize_dialogue([
            {"text": "First speaker.", "voice": self.voice},
            {"text": "Second speaker.", "voice": other},
            {"text": "First again.", "voice": self.voice},
        ], self.root / "dialogue.wav", seed=7)
        payload, _ = self.payload()
        self.assertEqual([(reference["text"], reference["speaker"]) for reference in payload["references"]],
                         [("Reference words.", 0), ("Another voice.", 1)])
        self.assertEqual(payload["text"],
                         "<|speaker:0|> First speaker.\n<|speaker:1|> Second speaker.\n<|speaker:0|> First again.")
        self.assertEqual(payload["history"], [])

    def test_response_without_valid_codes_or_history_count_is_never_published(self):
        cases = (
            ("non-msgpack", wire_response(content_type="audio/wav", raw=wav_bytes()), "chapter-history output"),
            ("undecodable", wire_response(raw=b"\xc1not msgpack"), "invalid response body"),
            ("no audio", wire_response(audio=b""), "WAV audio and generated codes"),
            ("no codes", wire_response(codes=None), "invalid generated codes"),
            ("ragged codes", wire_response(codes=[[1, 2], [3]] + [[1, 2]] * 8), "invalid generated codes"),
            ("code out of range", wire_response(codes=[[1024] * 2] * 10), "invalid generated codes"),
            ("missing turns", wire_response(history_turns=None), "history turns"),
            ("too many turns", wire_response(history_turns=1), "history turns"),
        )
        for index, (label, response, message) in enumerate(cases):
            with self.subTest(case=label):
                output = self.root / f"invalid-{index}.wav"
                opener = Mock()
                opener.open.return_value = response
                with patch("epub_tts_narrator.renderer.fish_http.build_opener", return_value=opener):
                    with self.assertRaisesRegex(FishHTTPError, message):
                        self.client().synthesize("Hello.", self.voice, output, seed=1)
                self.assertFalse(output.exists())
                self.assertFalse([path for path in self.root.iterdir() if path.name.startswith(".")])

    def test_oversized_declared_or_received_response_is_refused(self):
        with patch("epub_tts_narrator.renderer.fish_http.MAX_AUDIO_BYTES", 64 * 1024):
            cases = (("declared", wire_response(declared_length=64 * 1024 + 1), "Content-Length"),
                     ("received", wire_response(declared_length=None, audio=wav_bytes() * 10), "100 MiB"))
            for index, (label, response, message) in enumerate(cases):
                with self.subTest(case=label):
                    opener = Mock()
                    opener.open.return_value = response
                    output = self.root / f"oversized-{index}.wav"
                    with patch("epub_tts_narrator.renderer.fish_http.build_opener", return_value=opener):
                        with self.assertRaisesRegex(FishHTTPError, message):
                            self.client().synthesize("Hello.", self.voice, output, seed=1)
                    self.assertFalse(output.exists())

    def test_continuity_check_reads_health_once_and_requires_history_protocol(self):
        opener = Mock()
        health = {"status": "ready", "protocol": PROTOCOL}
        def respond(request, **kwargs):
            self.requests.append(request)
            response = io.BytesIO(json.dumps(health).encode())
            response.status = 200
            return response
        opener.open.side_effect = respond
        with patch("epub_tts_narrator.renderer.fish_http.build_opener", return_value=opener):
            client = self.client(api_key="private-test-key")
            client.check_continuity()
            client.check_continuity()
            self.assertEqual([request.full_url for request in self.requests], ["http://127.0.0.1:8080/health"])
            self.assertEqual(self.requests[0].get_method(), "GET")
            health["protocol"] = "fish-inline-reference-wav-v1"
            with self.assertRaisesRegex(EngineError, "does not support chapter history"):
                self.client().check_continuity()

    def test_transport_rejects_unsupported_settings_without_sending(self):
        for settings in ({"protocol": []}, {"protocol": "unknown"},
                         {"protocol": "fish_native_drama3"}, {"protocol": "fish_sglang_drama3"},
                         {"multi_speaker": "yes"}, {"model": ""}, {"timeout_seconds": 0},
                         {"timeout_seconds": True}, {"name": "bad\nname"},
                         {"url": "http://user:pass@127.0.0.1:8080/v1/tts"},
                         {"url": "http://127.0.0.1:8080/v1/tts?key=1"}, {"url": "ftp://host/v1/tts"}):
            with self.subTest(settings=settings), self.assertRaises(EngineError):
                self.client(**settings)
        self.assertFalse(self.requests)


@unittest.skipUnless(importlib.util.find_spec("msgpack") and importlib.util.find_spec("soundfile"),
                     "requires renderer HTTP dependencies")
class FishHTTPTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.reference = self.root / "reference.wav"
        self.reference.write_bytes(wav_bytes())
        self.voice = {"kind": "reference", "reference_audio": str(self.reference),
                      "reference_text": "The reference words.", "voice_id": "character-1",
                      "reference_sha256": hashlib.sha256(wav_bytes()).hexdigest()}
        self.engine = FakeEngine()
        self.activity = []
        self.activity_changed = threading.Condition()
        def notify(message):
            with self.activity_changed:
                self.activity.append(message)
                self.activity_changed.notify_all()
        self.config = {"server": {"host": "127.0.0.1", "port": 0, "api_key": "private-test-key",
                                  "max_request_bytes": 104857600, "max_pending_requests": 4},
                       "engine": {"type": "drama3_mlx"}}
        try:
            self.server = make_server(self.config, self.engine, notify=notify)
        except PermissionError:
            self.skipTest("localhost sockets are disabled by the sandbox")
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01})
        self.thread.start()
        self.addCleanup(self.stop_server)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1/tts"
        self.client = FishHTTPEngine({"url": self.url, "name": "other-mac", "api_key": "private-test-key"})

    def stop_server(self):
        self.server.shutdown()
        self.thread.join()
        self.server.server_close()

    def post(self, body, *, headers=None):
        values = {"Content-Type": "application/json", "Authorization": "Bearer private-test-key",
                  "X-Audiobook-Seed": "5", "X-Audiobook-Top-K": "30"}
        values.update(headers or {})
        return urlopen(Request(self.url, data=json.dumps(body).encode(), headers=values), timeout=5)

    def json_body(self):
        return {"text": "Hello.", "format": "wav", "normalize": False,
                "temperature": 0.7, "top_p": 0.7, "max_new_tokens": 2048,
                "references": [{"audio": base64.b64encode(wav_bytes()).decode(), "text": "Reference."}]}

    def wait_activity(self, marker, count=1):
        with self.activity_changed:
            ready = self.activity_changed.wait_for(
                lambda: sum(marker in event for event in self.activity) >= count, timeout=5)
            self.assertTrue(ready, self.activity)
            return [event for event in self.activity if marker in event]

    def test_single_voice_roundtrip_uses_bytes_seed_and_direction(self):
        output = self.root / "take.wav"
        metadata = self.client.synthesize("Hello.", self.voice, output, seed=19, direction="whisper")
        self.assertEqual(output.read_bytes(), wav_bytes())
        self.assertEqual(self.engine.calls[0]["text"], "<|speaker:0|> <whisper>Hello.</whisper>")
        self.assertEqual(self.engine.calls[0]["references"], [(wav_bytes(), "The reference words.", 0)])
        self.assertEqual(self.engine.calls[0]["seed"], 19)
        self.assertEqual(self.engine.calls[0]["history"], [])
        self.assertTrue(metadata["seed_applied"])
        self.assertEqual(metadata["worker"], "other-mac")
        self.assertEqual(metadata["sample_count"], 4000)
        self.assertEqual((metadata["history_turns"], metadata["history_available"]), (0, 0))
        self.assertEqual(metadata["history_sha256"], "0" * 64)
        self.assertFalse(list(self.root.glob(".fish-*")))

    def test_narration_asks_for_the_open_main_token_draw_only_from_workers_that_offer_it(self):
        from epub_tts_narrator.renderer.main_token import RULE
        from epub_tts_narrator.renderer.request_sampling import request_sampling
        # An older worker advertises no rules: the request is sent without one and records none.
        self.client.check_continuity()
        with request_sampling({"main_token": RULE}):
            metadata = self.client.synthesize("Hello.", self.voice, self.root / "older.wav", seed=3)
        self.assertIsNone(self.engine.calls[-1]["main_token"])
        self.assertNotIn("main_token", metadata)

        self.engine.main_token_rules = frozenset({RULE})
        self.client.recheck_continuity()
        with request_sampling({"main_token": RULE}):
            metadata = self.client.synthesize("Hello.", self.voice, self.root / "open.wav", seed=3)
        self.assertEqual(self.engine.calls[-1]["main_token"], RULE)
        self.assertEqual(metadata["main_token"], RULE)
        metadata = self.client.synthesize("Hello.", self.voice, self.root / "plain.wav", seed=3)
        self.assertIsNone(self.engine.calls[-1]["main_token"])
        self.assertNotIn("main_token", metadata)

        # A worker that offers the rule must prove it drew with it.
        self.engine.draws_main_token = False
        with request_sampling({"main_token": RULE}), \
                self.assertRaisesRegex(FishHTTPError, "did not draw with the requested"):
            self.client.synthesize("Hello.", self.voice, self.root / "unproven.wav", seed=3)
        self.assertFalse((self.root / "unproven.wav").exists())

    def test_a_main_token_rule_the_engine_cannot_draw_is_refused(self):
        body = dict(self.json_body(), main_token="open-v1")
        with self.assertRaises(HTTPError) as caught:
            self.post(body)
        self.assertEqual(caught.exception.code, 400)
        self.assertIn("main-token rule", caught.exception.read().decode())
        caught.exception.close()

    def test_synthesis_scratch_names_carry_request_speaker_and_purpose(self):
        self.client.synthesize("Hello.", self.voice, self.root / "take.wav", seed=3)

        call = self.engine.calls[0]
        self.assertRegex(call["output_path"], r"^request-\d{6}-synthesis-take\.wav$")
        self.assertRegex(call["reference_paths"][0], r"^request-\d{6}-speaker-0-reference\.wav$")
        self.assertEqual(call["references"][0][0], wav_bytes())

    def test_dialogue_reference_names_identify_each_speaker_of_one_request(self):
        voice2 = {**self.voice, "reference_text": "Another voice.", "voice_id": "character-2"}
        turns = [{"text": "First.", "voice": self.voice}, {"text": "Second.", "voice": voice2}]
        self.client.synthesize_dialogue(turns, self.root / "dialogue.wav", seed=2)

        self.assertEqual(len(self.engine.calls), 1)
        reference_paths = self.engine.calls[0]["reference_paths"]
        self.assertRegex(reference_paths[0], r"^request-\d{6}-speaker-0-reference\.wav$")
        self.assertRegex(reference_paths[1], r"^request-\d{6}-speaker-1-reference\.wav$")

    def test_a_take_cut_after_going_silent_is_returned_with_its_finish_reason(self):
        import msgpack
        with self.post(self.json_body()) as response:
            self.assertEqual(msgpack.unpackb(response.read(), raw=False)["finish_reason"], "eos")
        self.engine.finish_reason = "silence"
        with self.post(self.json_body()) as response:
            result = msgpack.unpackb(response.read(), raw=False)
        self.assertEqual((result["finish_reason"], result["audio"]), ("silence", wav_bytes()))

    def test_speakerless_reference_names_fall_back_to_their_index(self):
        with self.post(self.json_body()) as response:
            import msgpack
            self.assertEqual(msgpack.unpackb(response.read(), raw=False)["audio"], wav_bytes())

        self.assertEqual(len(self.engine.calls), 1)
        self.assertRegex(self.engine.calls[0]["reference_paths"][0],
                         r"^request-\d{6}-index-0-reference\.wav$")

    def test_dialogue_matches_reference_tags_and_reuses_same_voice(self):
        voice2 = {**self.voice, "reference_text": "Another voice.", "voice_id": "character-2"}
        turns = [{"text": "First. ", "voice": self.voice}, {"text": "Second.", "voice": self.voice},
                 {"text": "Quiet.", "voice": voice2, "direction": "whisper"}]
        result = self.client.synthesize_dialogue(turns, self.root / "dialogue.wav", seed=2)
        self.assertEqual(self.engine.calls[0]["text"], "<|speaker:0|> First. Second.\n<|speaker:1|> <whisper>Quiet.</whisper>")
        self.assertEqual([r[2] for r in self.engine.calls[0]["references"]], [0, 1])
        self.assertEqual(result["speaker_count"], 2)
        self.assertEqual(result["rendered_turn_count"], 2)

    def test_concurrent_http_requests_share_only_one_model_inference(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(self.client.synthesize, f"Sentence {i}.", self.voice,
                                   self.root / f"take-{i}.wav", seed=i) for i in range(4)]
            for future in futures:
                future.result()
        self.assertEqual(len(self.engine.calls), 4)
        self.assertEqual(self.engine.max_active, 1)

    def test_activity_distinguishes_queue_wait_from_active_inference(self):
        entered, release = threading.Event(), threading.Event()
        original = self.engine.synthesize_fish
        def blocked(*args, **kwargs):
            entered.set()
            if not release.wait(5):
                raise RuntimeError("test did not release generation")
            return original(*args, **kwargs)
        self.engine.synthesize_fish = blocked
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(self.client.synthesize, "Private first passage.", self.voice,
                                self.root / "first.wav", seed=1)
            try:
                self.assertTrue(entered.wait(5))
                second = pool.submit(self.client.synthesize, "Private second passage.", self.voice,
                                     self.root / "second.wav", seed=2)
                self.wait_activity("queued:", 2)
                self.assertEqual(sum("inference started" in event for event in self.activity), 1)
            finally:
                release.set()
            first.result()
            second.result()
        self.wait_activity("completed", 2)
        for request_id in ("request-000001", "request-000002"):
            events = [event for event in self.activity if request_id in event]
            self.assertEqual(len(events), 3, events)
            self.assertRegex(events[0], r"^\[\d{4}-\d{2}-\d{2}T.+\] request-\d{6}: queued: \d+ characters, 1 reference\(s\), 0 history turn\(s\)(?:, 1 reused)?$")
            self.assertIn("inference started (queued ", events[1])
            self.assertIn("completed in ", events[2])
            self.assertRegex(events[2], r"0\.25s audio, 16000 Hz, \d+ bytes$")
        combined = "\n".join(self.activity)
        for secret in ("Private first passage", "Private second passage", "The reference words.",
                       "private-test-key", base64.b64encode(wav_bytes()).decode()):
            self.assertNotIn(secret, combined)

    def test_disconnect_is_logged_without_claiming_delivery(self):
        from epub_tts_narrator.renderer.server import _Handler

        class Disconnected:
            """The client vanished after the headers: body writes break the pipe."""

            def __init__(self, stream):
                self.stream = stream

            def write(self, data):
                raise BrokenPipeError("private text")

            def __getattr__(self, name):
                return getattr(self.stream, name)

        original = _Handler.end_headers
        def end_headers(handler):
            original(handler)
            handler.wfile = Disconnected(handler.wfile)
        with patch.object(_Handler, "end_headers", end_headers):
            with self.assertRaises(FishHTTPError):
                self.client.synthesize("Private passage.", self.voice, self.root / "disconnect.wav", seed=1)
            self.wait_activity("client disconnected")
        self.assertEqual(len(self.engine.calls), 1)
        self.assertFalse(any("completed" in event for event in self.activity))
        self.assertFalse(any("private text" in event or "Private passage" in event for event in self.activity))

    def test_closed_activity_output_does_not_fail_inference_or_leak_queue_slot(self):
        original_notify = self.server.notify
        for index, failure in enumerate((BrokenPipeError("closed pipe"), ValueError("closed stream"))):
            with self.subTest(failure=type(failure).__name__):
                self.server.notify = Mock(side_effect=failure)
                # One occupied slot makes this a queue-rejection logging test.
                self.server.admission = threading.BoundedSemaphore(1)
                self.assertTrue(self.server.admission.acquire(blocking=False))
                self.client.timeout = 1  # fail the 503 at once instead of waiting it out
                try:
                    with self.assertRaises(FishHTTPError) as raised:
                        self.client.synthesize("Queued.", self.voice, self.root / f"queued-{index}.wav", seed=1)
                    self.assertIn("503", str(raised.exception))
                finally:
                    self.server.admission.release()
                # All inference lifecycle logs also hit the failing notifier.
                output = self.root / f"closed-log-{index}.wav"
                self.client.synthesize("Hello.", self.voice, output, seed=1)
                self.assertEqual(output.read_bytes(), wav_bytes())
                # Admission release occurs just after delivery; wait for it.
                self.assertTrue(self.server.admission.acquire(timeout=5))
                self.server.admission.release()
                self.assertGreaterEqual(self.server.notify.call_count, 4)
        self.server.notify = original_notify

    def test_model_warmup_inference_and_close_share_one_persistent_thread(self):
        request_threads = []
        original = self.server.process_request_thread
        def record_request_thread(*args):
            request_threads.append(threading.get_ident())
            return original(*args)
        self.server.process_request_thread = record_request_thread
        self.server.warmup()
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(self.client.synthesize, f"Sentence {i}.", self.voice,
                                   self.root / f"thread-{i}.wav", seed=i) for i in range(3)]
            for future in futures:
                future.result()
        inference_threads = {call["thread"] for call in self.engine.calls}
        self.assertEqual(inference_threads, {self.engine.warmup_thread})
        self.assertFalse(inference_threads.intersection(request_threads))
        self.assertNotIn(threading.get_ident(), inference_threads)
        self.stop_server()
        self.assertEqual(self.engine.close_thread, self.engine.warmup_thread)

    def test_full_server_error_is_preserved_with_secret_redaction(self):
        self.engine.error = "Detailed GPU failure: layer 17 / key=private-test-key"
        with self.assertRaises(FishHTTPError) as raised:
            self.client.synthesize("Hello.", self.voice, self.root / "failed.wav", seed=1)
        self.assertIn("Detailed GPU failure: layer 17", str(raised.exception))
        self.assertNotIn("private-test-key", str(raised.exception))
        self.assertTrue(raised.exception.retryable)
        self.assertTrue(raised.exception.transport_error)
        self.assertFalse((self.root / "failed.wav").exists())
        self.wait_activity("failed (EngineError: details were returned to the client)")
        self.assertFalse(any("completed" in event for event in self.activity))
        self.assertNotIn("Detailed GPU failure", "\n".join(self.activity))
        self.assertNotIn("private-test-key", "\n".join(self.activity))

    def test_auth_failure_is_permanent_for_this_run(self):
        self.client.api_key = "wrong"
        with self.assertRaises(FishHTTPError) as raised:
            self.client.synthesize("Hello.", self.voice, self.root / "failed.wav", seed=1)
        self.assertIn("401", str(raised.exception))
        self.assertFalse(raised.exception.retryable)
        self.assertEqual(self.engine.calls, [])
        self.wait_activity("rejected (HTTP 401)")
        self.assertNotIn("wrong", "\n".join(self.activity))

    def test_checksum_mismatch_and_existing_output_never_make_requests(self):
        self.voice["reference_sha256"] = "0" * 64
        with self.assertRaisesRegex(EngineError, "checksum"):
            self.client.synthesize("Hello.", self.voice, self.root / "take.wav", seed=1)
        self.voice.pop("reference_sha256")
        output = self.root / "take.wav"
        output.write_bytes(b"accepted")
        with self.assertRaisesRegex(EngineError, "already exists"):
            self.client.synthesize("Hello.", self.voice, output, seed=1)
        self.assertEqual(output.read_bytes(), b"accepted")
        self.assertEqual(self.engine.calls, [])

    def test_json_base64_and_sampling_overrides_restore_engine_defaults(self):
        body = self.json_body()
        body["temperature"] = 0.2
        import msgpack
        with self.post(body) as response:
            self.assertEqual(response.headers.get_content_type(), "application/msgpack")
            result = msgpack.unpackb(response.read(), raw=False)
        self.assertEqual(result["audio"], wav_bytes())
        self.assertEqual((result["codebook_size"], result["history_turns"]), (1024, 0))
        self.assertEqual(len(result["codes"]), 10)
        self.assertEqual(self.engine.calls[0]["temperature"], 0.2)
        self.assertEqual(result["sampling"], {"temperature": 0.2, "top_p": 0.7, "top_k": 30, "max_new_tokens": 2048})
        self.assertEqual(result["seed"], 5)
        self.assertEqual(self.engine.temperature, 1.0)

    def test_invalid_options_references_controls_and_models_are_400(self):
        bodies = []
        for key, value in (("reference_id", "remote-id"), ("format", "mp3"), ("normalize", True),
                           ("max_new_tokens", 1.1), ("max_new_tokens", 2049), ("temperature", 0),
                           ("text", "<|im_end|> inject"),
                           ("text", "<|speaker:1|> Missing voice."),
                           ("references", [{"audio_path": "/etc/passwd", "text": "x"}])):
            bodies.append({**self.json_body(), key: value})
        for body in bodies:
            with self.subTest(body=body), self.assertRaises(HTTPError) as raised:
                self.post(body)
            self.assertEqual(raised.exception.code, 400)
            raised.exception.close()
        self.assertEqual(self.engine.calls, [])

    def test_request_size_limit_checked_before_body_read(self):
        self.server.settings["max_request_bytes"] = 10
        with self.assertRaises(HTTPError) as raised:
            self.post(self.json_body())
        self.assertEqual(raised.exception.code, 413)
        raised.exception.close()

    def test_health_is_authenticated_and_excludes_private_config(self):
        request = Request(self.url.replace("/v1/tts", "/health"), headers={"Authorization": "Bearer private-test-key"})
        with urlopen(request) as response:
            body = response.read().decode()
        self.assertIn("ready", body)
        self.assertNotIn("private-test-key", body)
        self.assertNotIn(str(self.root), body)

    def test_identity_is_stable_when_url_key_and_worker_name_change(self):
        other = FishHTTPEngine({"url": "https://example.invalid/v1/tts", "name": "cloud", "api_key": "other"})
        self.assertEqual(self.client.identity, other.identity)
        self.assertNotIn("private-test-key", json.dumps(self.client.identity))
        self.assertEqual(self.client.voice_binding_identity, {"engine": "drama3_mlx", "model": "fishaudio/drama-3"})

    def test_non_loopback_requires_api_key_before_binding(self):
        with self.assertRaisesRegex(EngineError, "api_key"):
            make_server({"server": {"host": "0.0.0.0", "api_key": ""}}, FakeEngine())

    def test_reference_speakers_must_be_unambiguous(self):
        reference = self.json_body()["references"][0]
        cases = [
            [reference, reference],
            [{**reference, "speaker": 0}] * 4,  # more clips of one voice than a worker takes
            [{**reference, "speaker": 1, "text": "<|speaker:0|> Conflict."}],
        ]
        for references in cases:
            with self.subTest(references=references), self.assertRaises(HTTPError) as raised:
                self.post({**self.json_body(), "text": "<|speaker:0|> Hello.", "references": references})
            self.assertEqual(raised.exception.code, 400)
            raised.exception.close()
        self.assertEqual(self.engine.calls, [])

    def test_one_voice_may_come_as_three_clips_each_its_own_reference_in_order(self):
        import base64
        clips = [wav_bytes(), wav_bytes(), wav_bytes()]
        body = {**self.json_body(), "text": "<|speaker:0|> Hello.", "references": [
            {"audio": base64.b64encode(audio).decode(), "text": f"Clip {number} words.", "speaker": 0}
            for number, audio in enumerate(clips, 1)]}
        self.post(body).close()
        [call] = self.engine.calls
        self.assertEqual([(text, speaker) for _, text, speaker in call["references"]],
                         [("Clip 1 words.", 0), ("Clip 2 words.", 0), ("Clip 3 words.", 0)])
        self.assertEqual(len(set(call["reference_paths"])), 3, "each clip keeps its own scratch file")
        health = json.loads(urlopen(Request(self.url.rsplit("/v1/", 1)[0] + "/health", headers={
            "Authorization": "Bearer private-test-key"}), timeout=5).read())
        self.assertEqual(health["references_per_speaker"], 3)

    def test_the_client_sends_several_clips_only_to_a_worker_that_takes_them(self):
        clips = []
        for number in (1, 2):
            path = self.root / f"reference-clip-{number}.wav"
            path.write_bytes(wav_bytes())
            clips.append({**self.voice, "reference_audio": str(path), "reference_text": f"Clip {number} words.",
                          "speaker": 0})
        old = FishHTTPEngine({"url": self.url, "name": "other-mac", "api_key": "private-test-key"})
        old._advertisement = dict(old.advertised(), references_per_speaker=1)  # a worker from before several clips
        with self.assertRaisesRegex(EngineError, "update and restart audiobook-render serve"):
            old._generate_wire("<|speaker:0|> Hello.", clips, [], self.root / "old-worker-take.wav", seed=5)
        # A caller that never checked the worker first (pronounce, auditions) asks it before sending.
        fresh = FishHTTPEngine({"url": self.url, "name": "local-serve", "api_key": "private-test-key"})
        fresh._generate_wire("<|speaker:0|> Hello.", clips, [], self.root / "new-worker-take.wav", seed=5)
        self.assertEqual([text for _, text, _ in self.engine.calls[-1]["references"]],
                         ["Clip 1 words.", "Clip 2 words."])

    def _temporary_endpoint(self, handler):
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        def stop():
            server.shutdown()
            thread.join()
            server.server_close()
        self.addCleanup(stop)
        return f"http://127.0.0.1:{server.server_port}/v1/tts"

    def test_valid_wav_with_incomplete_http_body_is_not_published(self):
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                # Drain inbound bytes so closing sends EOF rather than a reset.
                self.rfile.read(int(self.headers["Content-Length"]))
                payload = wire_body()
                self.send_response(200)
                self.send_header("Content-Type", "application/msgpack")
                self.send_header("Content-Length", str(len(payload) + 100))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass
        client = FishHTTPEngine({"url": self._temporary_endpoint(Handler)})
        with self.assertRaisesRegex(FishHTTPError, "truncated"):
            client.synthesize("Hello.", self.voice, self.root / "short.wav", seed=1)
        self.assertFalse((self.root / "short.wav").exists())
        self.assertFalse(list(self.root.glob(".fish-*")))

    def test_redirect_does_not_forward_reference_or_key(self):
        seen = []
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                seen.append(self.path)
                self.send_response(307)
                self.send_header("Location", "/unwanted")
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args):
                pass
        client = FishHTTPEngine({"url": self._temporary_endpoint(Handler), "api_key": "private"})
        with self.assertRaises(FishHTTPError) as raised:
            client.synthesize("Hello.", self.voice, self.root / "redirect.wav", seed=1)
        self.assertFalse(raised.exception.retryable)
        self.assertEqual(seen, ["/v1/tts"])

    def test_a_full_queue_is_waited_out_without_spending_the_attempt(self):
        self.server.admission = threading.BoundedSemaphore(1)
        self.voice = dict(self.voice, reference_text="x" * 1000000)
        entered, release = threading.Event(), threading.Event()
        original = self.engine.synthesize_fish
        def blocked(*args, **kwargs):
            entered.set()
            if not release.wait(10):
                raise RuntimeError("test did not release generation")
            return original(*args, **kwargs)
        self.engine.synthesize_fish = blocked
        with ThreadPoolExecutor(max_workers=2) as pool:
            active = pool.submit(self.client.synthesize, "First.", self.voice, self.root / "first.wav", seed=1)
            self.assertTrue(entered.wait(5))
            waiting = pool.submit(self.client.synthesize, "Second.", self.voice, self.root / "second.wav", seed=2)
            self.wait_activity("queue is full (HTTP 503)")
            # The rejected request never started inference; it retries after Retry-After.
            self.assertEqual(len(self.engine.calls), 0)
            self.assertFalse(waiting.done())
            release.set()
            active.result(timeout=10)
            waiting.result(timeout=15)
        self.assertEqual(len(self.engine.calls), 2)
        self.assertTrue((self.root / "second.wav").exists())

    def test_malformed_audio_response_never_published(self):
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                payload = wire_body(audio=b"oops")
                self.send_response(200)
                self.send_header("Content-Type", "application/msgpack")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass
        remote = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=remote.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            client = FishHTTPEngine({"url": f"http://127.0.0.1:{remote.server_port}/v1/tts"})
            with self.assertRaisesRegex(FishHTTPError, "invalid WAV"):
                client.synthesize("Hello.", self.voice, self.root / "bad.wav", seed=1)
            self.assertFalse((self.root / "bad.wav").exists())
            self.assertFalse(list(self.root.glob(".fish-*")))
        finally:
            remote.shutdown()
            thread.join()
            remote.server_close()


if __name__ == "__main__":
    unittest.main()


class LocalNetworkHintTests(unittest.TestCase):
    """macOS refuses a blocked app's connections to its own network with "No route to host"."""

    def unreachable(self, url, *, platform="darwin", code=65):
        from epub_tts_narrator.renderer import fish_http
        engine = fish_http.FishHTTPEngine({"url": url, "name": "second-mac"})
        refusal = URLError(OSError(code, "No route to host"))
        with patch("sys.platform", platform), \
                patch.object(fish_http, "build_opener", return_value=Mock(open=Mock(side_effect=refusal))):
            with self.assertRaises(fish_http.FishHTTPError) as caught:
                engine.check_continuity()
        return caught.exception

    def test_a_nearby_worker_refused_on_macos_names_the_local_network_setting(self):
        error = self.unreachable("http://172.19.32.6:8080/v1/tts")
        self.assertIn("Local Network", str(error))
        self.assertIsNone(error.status)  # still "no answer", so the render sets it aside and keeps asking

    def test_other_failures_and_platforms_get_no_hint(self):
        for url, platform, code in (("http://172.19.32.6:8080/v1/tts", "linux", 65),
                                    ("http://172.19.32.6:8080/v1/tts", "darwin", 61),
                                    ("https://tts.example.com/v1/tts", "darwin", 65)):
            with self.subTest(url=url, platform=platform, code=code):
                self.assertNotIn("Local Network", str(self.unreachable(url, platform=platform, code=code)))
