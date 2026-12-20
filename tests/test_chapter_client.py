"""Remote chapter orchestration preserves jobs, voice references and compressed wire data."""

import base64
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import hashlib
from io import BytesIO, StringIO
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import Mock, patch

from epub_tts_narrator.cli import export_bundle
from epub_tts_narrator.renderer.bundle import load_bundle
from epub_tts_narrator.renderer.chapter_client import (
    ChapterClient, ChapterClientError, PROTOCOL, _assemble_downloads, _cached_artifacts_present,
    _migrate_legacy_job, _read_cache, _read_job, _render_remote_locked, _selection, _submit_chapter,
    _voice_assets, _wait_jobs, _validate_metadata, assemble_remote,
)
from epub_tts_narrator.renderer.cli import main
from epub_tts_narrator.renderer.common import digest, file_hash, read_json, write_json
from epub_tts_narrator.renderer.config import DEFAULTS
from epub_tts_narrator.renderer.quality import validate_policy
from epub_tts_narrator.renderer.workflow import make_render_plan
from audition_fixtures import prepare_document
from shared_fixtures import rebind_audiobook_filename
from test_contracts import valid_document
from test_chapter_export import chapter_document
from test_renderer_workflow import write_tone, FFMPEG, FFPROBE
from epub_tts_narrator.renderer import stored_audio


def fixture_artifacts(spec, mutate=None, mutate_manifest=None, *, descriptive=False):
    """A complete transport fixture; real codec coverage uses ChapterExecutor below."""
    chapter = spec["chapter"]
    audio_file = f"chapter-{chapter['number']:04d}.m4a" if descriptive else "chapter.m4a"
    lossless_file = f"chapter-{chapter['number']:04d}.flac" if descriptive else "chapter.flac"
    segments, cursor = [], 0
    for chunk in chapter["chunks"]:
        row = chunk["segment"]
        duration = 0 if chunk["silent_control"] else 4410
        timing = {"chunk_id": chunk["chunk_id"], "segment_id": row["id"],
                  "block_id": row["block_id"], "voice_id": row.get("voice_id"), "role_id": row.get("role_id"),
                  "source_text": row["text"], "source_start": row["start"], "source_end": row["end"],
                  "source_ranges": deepcopy(chunk["source_ranges"]), "spoken_text": chunk["spoken_text"],
                  "spoken_start": chunk["spoken_start"], "spoken_end": chunk["spoken_end"],
                  "no_speech": chunk["silent_control"], "chapter_start_frame": cursor,
                  "chapter_end_frame": cursor + duration}
        if duration:
            timing.update(source_audio_start_frame=0, source_audio_end_frame=duration)
        if "paragraph_turns" in chunk:
            timing["precision"] = "paragraph"
            timing["source_segments"] = [{
                "chunk_id": turn["chunk_id"], "segment_id": turn["segment"]["id"],
                "block_id": turn["segment"]["block_id"], "voice_id": turn["segment"]["voice_id"],
                "role_id": turn["segment"]["role_id"], "source_ranges": deepcopy(turn["source_ranges"]),
                "spoken_text": turn["spoken_text"], "spoken_start": turn["spoken_start"],
                "spoken_end": turn["spoken_end"],
            } for turn in chunk["paragraph_turns"]]
        if row.get("performance"):
            timing["performance"] = deepcopy(row["performance"])
        segments.append(timing)
        cursor += duration
    encoded = b"compressed chapter fixture"
    audio_hash = hashlib.sha256(encoded).hexdigest() if cursor else None
    metadata = {"format": "epub-tts-narrator-chapter", "version": 1, "spec_hash": digest(spec),
                "source_fingerprint": spec["source_fingerprint"], "voice_bindings": spec["voice_bindings"],
                "id": chapter["id"], "number": chapter["number"], "title": chapter["title"],
                "frames": cursor, "channels": 1, "sample_rate": 44100, "segments": segments,
                "status": "complete" if cursor else "empty", "audio_file": audio_file if cursor else None,
                "lossless_file": lossless_file if cursor else None,
                "encoded_sha256": audio_hash, "pcm_data_sha256": "a" * 64 if cursor else None}
    context = {"spec_hash": digest(spec), "source_fingerprint": spec["source_fingerprint"],
               "voice_assets": spec["voice_bindings"], "engine": {"engine": "fixture"},
               "verifier": {"verifier": "fixture"}, "quality_version": 1, "quality": {}}
    verification = {"format": "audiobook-renderer-chapter-verification", "version": 1,
                    "spec_hash": digest(spec), "passed": True,
                    **{key: context[key] for key in ("engine", "verifier", "quality_version", "quality")},
                    "acceptance": [{"chunk_id": chunk["chunk_id"], "report": {"passed": True}}
                                   for chunk in chapter["chunks"] if not chunk["silent_control"]]}
    sync = {"format": "audiobook-renderer-chapter-sync", "version": 1, "book_id": spec["book"].get("id"),
            "source_fingerprint": spec["source_fingerprint"], "spec_hash": digest(spec),
            "chapter_id": chapter["id"], "chapter_number": chapter["number"], "sample_rate": 44100,
            "timebase": "1/44100", "range_end": "exclusive", "frames": cursor,
            "timing_basis": "PCM sample frames after trimming and inserted pauses",
            "precision": "paragraph" if any("source_segments" in row for row in segments) else "chunk",
            "audio_file": metadata["audio_file"], "audio_sha256": audio_hash,
            "playback_note": "Use codec delay/padding-aware playback; word alignment is not provided.",
            "segments": deepcopy(segments)}
    files = {"chapter.json": metadata, "sync.json": sync, "verification.json": verification}
    if cursor:
        files.update({audio_file: encoded, lossless_file: b"fLaCfixture"})
    if mutate:
        mutate(files)
    data = {name: value if isinstance(value, bytes) else json.dumps(value).encode() for name, value in files.items()}
    manifest = {"format": "epub-tts-narrator-chapter-artifacts", "version": 1,
                "identity": {"spec_hash": digest(spec), "context": context, "prepared_sha256": "b" * 64},
                "spec_hash": digest(spec), "source_fingerprint": spec["source_fingerprint"],
                "status": metadata["status"], "artifacts": {
                    name: {"sha256": hashlib.sha256(value).hexdigest(), "bytes": len(value)} for name, value in data.items()}}
    if mutate_manifest:
        mutate_manifest(manifest)
    data["manifest.json"] = json.dumps({**manifest, "record_sha256": digest(manifest)}).encode()
    return data


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.client = ChapterClient({"url": "https://worker.example", "api_key": "secret-fixture",
                                     "timeout_seconds": 5, "poll_seconds": .1, "websocket": False})
        self.body = b"compressed fixture"
        self.artifact = {"name": "chapter.flac", "sha256": hashlib.sha256(self.body).hexdigest(),
                         "size": len(self.body), "url": "https://objects.example/chapter.flac?signature=fixture"}
        self.client.opener = Mock()
        self.client.opener.open.side_effect = lambda *args, **kwargs: BytesIO(self.body)

    def test_signed_external_download_does_not_receive_service_credentials_and_reuses_cache(self):
        target = self.root / "chapter.flac"
        self.client.download(self.artifact, target)
        request = self.client.opener.open.call_args.args[0]
        self.assertIsNone(request.get_header("Authorization"))
        self.assertEqual(target.read_bytes(), self.body)
        self.client.download(self.artifact, target)
        self.assertEqual(self.client.opener.open.call_count, 1)

    def test_same_origin_download_uses_authentication(self):
        self.artifact["url"] = "/v1/jobs/job/artifacts/chapter.flac"
        self.client.download(self.artifact, self.root / "chapter.flac")
        self.assertEqual(self.client.opener.open.call_args.args[0].get_header("Authorization"),
                         "Bearer secret-fixture")

    def test_never_downloads_wav_or_untrusted_url(self):
        for changed in ({"name": "chapter.wav"}, {"name": "../chapter.flac"},
                        {"url": "file:///tmp/chapter.flac"}, {"url": "http://objects.example/chapter.flac"}):
            with self.subTest(changed=changed), self.assertRaises(ChapterClientError):
                self.client.download({**self.artifact, **changed}, self.root / "target")
        self.client.opener.open.assert_not_called()

    def test_bad_checksum_is_not_published_and_existing_modified_file_is_not_overwritten(self):
        target = self.root / "chapter.flac"
        with self.assertRaisesRegex(ChapterClientError, "integrity"):
            self.client.download({**self.artifact, "sha256": "0" * 64}, target)
        self.assertFalse(target.exists())
        self.assertEqual(list(self.root.iterdir()), [])
        target.write_bytes(b"manual edit")
        with self.assertRaisesRegex(ChapterClientError, "changed"):
            self.client.download(self.artifact, target)
        self.assertEqual(target.read_bytes(), b"manual edit")

    def test_websocket_does_not_read_proxy_environment_settings(self):
        self.client.settings["websocket"] = True
        connect = Mock()
        with patch.dict("sys.modules", {"websockets.sync.client": Mock(connect=connect)}):
            self.client.websocket("job", 0)
        self.assertIsNone(connect.call_args.kwargs["proxy"])

    def test_staged_download_names_destination_and_stage_without_leftovers(self):
        # Given an HTTP boundary serving a numbered chapter artifact.
        target = self.root / "chapter-0042.flac"
        artifact = {**self.artifact, "name": "chapter-0042.flac",
                    "url": "/v1/jobs/job/artifacts/chapter-0042.flac"}
        original = tempfile.mkstemp
        with patch("tempfile.mkstemp", side_effect=lambda *a, **k: original(*a, **k)) as mkstemp:
            self.client.download(artifact, target)

        # Then the staged file names its destination and download stage,
        # publishes the exact bytes, and leaves no hidden temporary behind.
        prefix = mkstemp.call_args.kwargs["prefix"]
        self.assertTrue(prefix.startswith("."))
        self.assertIn("chapter-0042.flac", prefix)
        self.assertIn("download", prefix)
        self.assertLessEqual(len(prefix.encode("utf-8")) + 8, 255)
        self.assertEqual(target.read_bytes(), self.body)
        self.assertEqual([path.name for path in self.root.iterdir()], ["chapter-0042.flac"])


@unittest.skipUnless(FFMPEG and FFPROBE, "FFmpeg required")
class ChapterOrchestrationTests(unittest.TestCase):
    def test_a_transient_heartbeat_failure_keeps_the_session_alive(self):
        """One failed beat must not end a session the server still holds."""
        from itertools import count
        from epub_tts_narrator.renderer.chapter_client import ClientHeartbeat
        client = Mock()
        client.request.side_effect = [ChapterClientError("busy", status=503),
                                      ChapterClientError("busy", status=503), None]
        clock = count(step=0.5)
        with patch("epub_tts_narrator.renderer.chapter_client.time.monotonic",
                   side_effect=lambda: next(clock)):
            heartbeat = ClientHeartbeat(client, "a" * 64, 0.01, ttl=30.0)
            heartbeat.start()
            heartbeat._thread.join(timeout=2)
        self.assertIsNone(heartbeat.failure)
        heartbeat.check()

    def test_a_heartbeat_failure_past_the_session_ttl_ends_the_run(self):
        from itertools import count
        from epub_tts_narrator.renderer.chapter_client import ClientHeartbeat
        client = Mock()
        client.request.side_effect = ChapterClientError("busy", status=503)
        clock = count(step=20.0)
        with patch("epub_tts_narrator.renderer.chapter_client.time.monotonic",
                   side_effect=lambda: next(clock)):
            heartbeat = ClientHeartbeat(client, "a" * 64, 0.01, ttl=30.0)
            heartbeat.start()
            heartbeat._thread.join(timeout=2)
        self.assertIsNotNone(heartbeat.failure)
        with self.assertRaisesRegex(ChapterClientError, "heartbeat failed"):
            heartbeat.check()

    def test_observing_another_clients_paused_job_does_not_wait_forever(self):
        client = Mock()
        client.settings = {"poll_seconds": 0}
        identifier = "a" * 64
        client.request.side_effect = [
            {"events": [], "job": {"id": identifier, "state": "queued", "paused": True}},
            AssertionError("Observer kept waiting after the owner disconnected")]
        client.websocket.return_value = None
        with tempfile.TemporaryDirectory() as folder, self.assertRaisesRegex(ChapterClientError, "lost this run's session"):
            _wait_jobs(client, {identifier: (Path(folder), {"last_event": 0})}, lambda message: None)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.config = deepcopy(DEFAULTS)
        self.config["render"].update(work_dir=str(self.root / "work"), output_dir=str(self.root / "output"),
                                     ffmpeg=FFMPEG, ffprobe=FFPROBE, paragraph_synthesis=False, require_cover=False,
                                     ending=False, opening=False)
        self.config["quality"] = validate_policy({})
        self.config["remote_chapters"].update(url="https://worker.example", websocket=False, poll_seconds=.1)
        self.config["voices"].update(directory=str(self.root / "voices"), series_id="fixture-series")
        document = prepare_document(valid_document())
        export_bundle(document, self.root / "book")
        self.bundle = load_bundle(self.root / "book")
        self.plan = make_render_plan(self.bundle, self.config)
        # A second chapter exercises queue submission before progress waiting.
        first = self.plan["chapters"][0]
        second = deepcopy(first)
        second.update(number=2, id="chapter-0002", title="Second chapter")
        self.plan["chapters"].append(second)
        self.bundle["chapters"].append(deepcopy(self.bundle["chapters"][0]))
        reference = self.root / "reference.wav"
        write_tone(reference)
        self.reference_before = reference.read_bytes()
        self.voice = {"reference_audio": str(reference), "reference_text": "A saved voice reference.",
                      "asset_hash": "a" * 64}
        self.store = Mock()
        self.store.load.return_value = self.voice

    def fake_client(self, *, descriptive=False):
        owner = self
        class FakeClient:
            settings = owner.config["remote_chapters"]
            def __init__(self, settings):
                self.calls, self.jobs, self.artifacts, self.uploads = [], {}, {}, []
                self.sessions_opened, self.sessions_revoked = 0, 0
            def websocket(self, *args):
                return None
            def request(self, method, path, payload=None, timeout=None):
                self.calls.append((method, path, payload))
                if path == "v1/capabilities":
                    return {"protocol": PROTOCOL, "multi_speaker": True, "renderer_fingerprint": "f" * 64,
                            "client_sessions": 1, "session_ttl_seconds": 30, "ephemeral_runs": 1}
                if path == "v1/sessions":
                    self.sessions_opened += 1
                    return {"opened": True}
                if path.startswith("v1/sessions/"):
                    if method == "POST":
                        return {"renewed": True}
                    self.sessions_revoked += 1
                    return {"revoked": True}
                if path == "v1/voices/ensure":
                    return {"missing": payload["voices"]}
                if method == "PUT":
                    self.uploads.append(payload)
                    return {"registered": True}
                if path == "v1/jobs":
                    spec = payload["spec"]
                    job_id = digest(spec)
                    files = fixture_artifacts(spec, descriptive=descriptive)
                    artifacts = []
                    for name, data in files.items():
                        url = f"/{job_id}/{name}"
                        self.artifacts[url] = data
                        artifacts.append({"name": name, "sha256": hashlib.sha256(data).hexdigest(),
                                          "size": len(data), "url": url})
                    self.jobs[job_id] = {"id": job_id, "state": "completed", "artifacts": artifacts, "last_event": 1}
                    return {"id": job_id, "state": "queued"}
                if "/events?" in path:
                    job_id = path.split("/")[2]
                    return {"events": [{"sequence": 1, "message": "Ready"}], "job": self.jobs[job_id]}
                if path.endswith("/ack"):
                    return {"acknowledged": True}
                raise AssertionError((method, path))
            def download(self, artifact, target):
                target.write_bytes(self.artifacts[artifact["url"]])
        return FakeClient

    def start_numbered_job(self, *, number=1):
        bindings = {key: "a" * 64 for key in self.plan["voice_ids"]}
        selection = deepcopy(_selection(self.bundle, self.plan["chapters"][0], self.config, bindings))
        selection["chapter"].update(id=f"chapter-{number:04d}", number=number)
        selection["total_chapters"] = number
        spec = {**selection, "renderer_fingerprint": "f" * 64}
        client = self.fake_client(descriptive=True)(self.config["remote_chapters"])
        submitted = client.request("POST", "v1/jobs", {"spec": spec})
        folder = self.root / "work" / "remote-chapters" / digest(selection)
        if folder.exists():
            shutil.rmtree(folder)
        record = {"id": submitted["id"], "selection": selection, "spec": spec, "last_event": 0}
        return client, folder, record

    def test_registers_flac_once_queues_all_chapters_and_resumes_without_service(self):
        client = self.fake_client()(self.config["remote_chapters"])
        with patch("epub_tts_narrator.renderer.chapter_client.ChapterClient", return_value=client):
            result = _render_remote_locked(self.bundle, self.config, self.plan, self.store,
                                           notify=lambda _: None, chapters_only=True)
        self.assertEqual(len(client.uploads), 1)
        self.assertTrue(base64.b64decode(client.uploads[0]["audio_base64"]).startswith(b"fLaC"))
        first_event = next(index for index, (_, path, _) in enumerate(client.calls) if "/events?" in path)
        self.assertEqual(sum(path == "v1/jobs" for _, path, _ in client.calls[:first_event]), 2)
        self.assertEqual(len(result["chapters"]), 2)
        self.assertTrue(all(Path(item["audio_file"]).is_file() for item in result["chapters"]))
        for path in (self.root / "work" / "remote-chapters").glob("*/cache.json"):
            descriptor = json.loads(path.read_text())
            for artifact in descriptor["artifacts"]:
                if artifact["name"] == "chapter.flac":
                    self.assertTrue((path.parent / "chapter.flac").is_file())
        self.assertEqual(Path(self.voice["reference_audio"]).read_bytes(), self.reference_before)
        with patch("epub_tts_narrator.renderer.chapter_client.ChapterClient") as factory:
            _render_remote_locked(self.bundle, self.config, self.plan, self.store,
                                  notify=lambda _: None, chapters_only=True)
        factory.assert_not_called()
        for path in (self.root / "work" / "remote-chapters").glob("*/cache.json"):
            self.assertNotIn("api_key", path.read_text())
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            descriptor = read_json(path)
            self.assertNotIn("last_event", descriptor)
            self.assertNotIn("id", descriptor)
            self.assertNotIn("state", descriptor)

    def test_remote_chapter_links_exist_before_ack_and_are_backfilled_offline(self):
        client = self.fake_client()(self.config["remote_chapters"])
        request = client.request
        linked = []

        def acknowledge(method, path, payload=None, timeout=None):
            if path.endswith("/ack"):
                spec = next(call[2]["spec"] for call in client.calls
                            if call[1] == "v1/jobs" and digest(call[2]["spec"]) == path.split("/")[2])
                link = self.root / "work" / "chapter-links" / f"chapter-{spec['chapter']['number']:02d}.m4a"
                self.assertTrue(link.is_symlink())
                self.assertTrue(link.resolve().is_file())
                linked.append(link)
            return request(method, path, payload, timeout)

        client.request = acknowledge
        with patch("epub_tts_narrator.renderer.chapter_client.ChapterClient", return_value=client):
            _render_remote_locked(self.bundle, self.config, self.plan, self.store,
                                  notify=lambda _: None, chapters_only=True)

        self.assertEqual(len(linked), 2)
        self.assertFalse((self.root / "output").exists())
        for link in linked:
            link.unlink()
        with patch("epub_tts_narrator.renderer.chapter_client.ChapterClient") as factory:
            _render_remote_locked(self.bundle, self.config, self.plan, self.store,
                                  notify=lambda _: None, chapters_only=True)
        factory.assert_not_called()
        self.assertTrue(all(link.is_symlink() and link.resolve().is_file() for link in linked))

    def test_numbered_artifacts_drive_download_checksums_links_and_offline_resume(self):
        client = self.fake_client(descriptive=True)(self.config["remote_chapters"])
        with patch("epub_tts_narrator.renderer.chapter_client.ChapterClient", return_value=client):
            result = _render_remote_locked(self.bundle, self.config, self.plan, self.store,
                                           notify=lambda _: None, chapters_only=True)
        self.assertEqual({Path(item["audio_file"]).name for item in result["chapters"]},
                         {"chapter-0001.m4a", "chapter-0002.m4a"})
        before = {}
        for cache in (self.root / "work" / "remote-chapters").glob("*/cache.json"):
            folder = cache.parent
            metadata = read_json(folder / "chapter.json")
            audio = folder / metadata["audio_file"]
            master = folder / metadata["lossless_file"]
            self.assertTrue(audio.is_file())
            self.assertTrue(master.is_file())
            self.assertEqual(file_hash(audio), metadata["encoded_sha256"])
            self.assertEqual(read_json(folder / "sync.json")["audio_file"], metadata["audio_file"])
            link = self.root / "work" / "chapter-links" / f"chapter-{metadata['number']:02d}.m4a"
            self.assertEqual(link.resolve(), audio.resolve())
            before[cache] = {path: file_hash(path) for path in folder.iterdir() if path.is_file()}
        with patch("epub_tts_narrator.renderer.chapter_client.ChapterClient") as factory:
            resumed = _render_remote_locked(self.bundle, self.config, self.plan, self.store,
                                            notify=lambda _: None, chapters_only=True)
        factory.assert_not_called()
        self.assertEqual(resumed, result)
        self.assertEqual(before, {cache: {path: file_hash(path) for path in cache.parent.iterdir() if path.is_file()}
                                  for cache in before})

    def test_chapter_only_download_defers_numbered_master_and_links_chapter_42(self):
        client, folder, record = self.start_numbered_job(number=42)
        _wait_jobs(client, {record["id"]: (folder, record)}, lambda _: None,
                   include_masters=False, session="d" * 64)
        self.assertTrue((folder / "chapter-0042.m4a").is_file())
        self.assertFalse((folder / "chapter-0042.flac").exists())
        link = self.root / "work" / "chapter-links" / "chapter-42.m4a"
        self.assertEqual(link.resolve(), (folder / "chapter-0042.m4a").resolve())
        descriptor = _read_cache(folder, record["selection"])
        self.assertTrue(_cached_artifacts_present(folder, descriptor, require_masters=False))
        self.assertFalse(_cached_artifacts_present(folder, descriptor))

    def test_completed_numbered_inventory_rejects_duplicates_wrong_chapter_extra_and_traversal(self):
        mutations = {
            "duplicate": lambda artifacts: artifacts.append(deepcopy(artifacts[0])),
            "wrong chapter": lambda artifacts: [item.update(name="chapter-0002.m4a")
                                                  for item in artifacts if item["name"] == "chapter-0001.m4a"],
            "extra artifact": lambda artifacts: artifacts.append(
                dict(next(item for item in artifacts if item["name"] == "chapter-0001.m4a"),
                     name="chapter-0002.m4a")),
            "traversal": lambda artifacts: [item.update(name="../chapter-0001.m4a")
                                             for item in artifacts if item["name"] == "chapter-0001.m4a"],
        }
        for label, mutate in mutations.items():
            with self.subTest(label=label):
                client, folder, record = self.start_numbered_job()
                mutate(client.jobs[record["id"]]["artifacts"])
                with self.assertRaises(ChapterClientError):
                    _wait_jobs(client, {record["id"]: (folder, record)}, lambda _: None,
                               include_masters=False, session="d" * 64)
                self.assertFalse((folder / "cache.json").exists())

    def test_single_speaker_worker_accepts_unchanged_uniform_paragraphs(self):
        from test_renderer_workflow import EXAMPLE
        bundle = load_bundle(EXAMPLE / "bundle")
        for row in bundle["chapters"][0]["rows"]:
            if row["block_id"] == "b000003":
                row["role_id"] = "mara_dialogue"
        config = deepcopy(self.config)
        config["render"]["paragraph_synthesis"] = True
        plan = make_render_plan(bundle, config)
        self.assertTrue(any(chunk.get("paragraph_turns") for chapter in plan["chapters"]
                            for chunk in chapter["chunks"]))
        client = self.fake_client()(config["remote_chapters"])
        request = client.request

        def single_voice_capabilities(method, path, payload=None, timeout=None):
            result = request(method, path, payload)
            if path == "v1/capabilities":
                result.update(multi_speaker=False, single_speaker_paragraph=True)
            return result

        with patch.object(client, "request", side_effect=single_voice_capabilities), \
             patch("epub_tts_narrator.renderer.chapter_client.ChapterClient", return_value=client):
            result = _render_remote_locked(bundle, config, plan, self.store,
                                           notify=lambda _: None, chapters_only=True)
        self.assertEqual(len(result["chapters"]), len(plan["chapters"]))
        submitted = [payload["spec"]["chapter"] for _, path, payload in client.calls if path == "v1/jobs"]
        self.assertEqual(submitted, plan["chapters"])

    def test_recovery_never_reobserves_a_chapter_already_downloaded_and_acknowledged(self):
        base = self.fake_client()

        class Client(base):
            def __init__(self, settings):
                super().__init__(settings)
                self.retired = set()
                self.failed = False

            def request(self, method, path, payload=None, timeout=None):
                if "/events?" in path and path.split("/")[2] in self.retired:
                    raise AssertionError("Reobserved an acknowledged completed run")
                result = super().request(method, path, payload, timeout=timeout)
                if path.endswith("/ack"):
                    self.retired.add(path.split("/")[2])
                if path == "v1/jobs" and payload["spec"]["chapter"]["number"] == 2 and not self.failed:
                    self.failed = True
                    self.jobs[result["id"]].update(state="failed", error="SpeechVerificationFailed: fixture", artifacts=[])
                return result

        client = Client(self.config["remote_chapters"])
        revised = deepcopy(self.plan)
        replacement = revised["chapters"][1]
        replacement["chunks"][0]["segment"]["delivery"]["direction"] = "gently"
        with patch("epub_tts_narrator.renderer.chapter_client.ChapterClient", return_value=client), \
                patch("epub_tts_narrator.renderer.chapter_client._recover_failed_paragraph",
                      return_value=(revised, replacement)):
            result = _render_remote_locked(self.bundle, self.config, self.plan, self.store,
                                           notify=lambda _: None, chapters_only=True)
        self.assertEqual(len(result["chapters"]), 2)
        self.assertEqual(len(client.retired), 2)

    def test_missing_voice_fails_before_contacting_service(self):
        self.store.load.return_value = None
        with patch("epub_tts_narrator.renderer.chapter_client.ChapterClient") as factory:
            with self.assertRaisesRegex(ChapterClientError, "cast first"):
                _render_remote_locked(self.bundle, self.config, self.plan, self.store,
                                      notify=lambda _: None, chapters_only=True)
        factory.assert_not_called()

    def test_late_invalid_chapter_fails_before_compression_or_service_requests(self):
        self.plan["chapters"][-1]["chunks"][0]["segment"]["delivery"] = {
            "direction": "<|speaker:1|>", "evidence": []}
        with patch("epub_tts_narrator.renderer.chapter_client.ChapterClient") as factory, \
                patch("epub_tts_narrator.renderer.chapter_client._voice_assets") as assets:
            with self.assertRaisesRegex(ChapterClientError, "Chapter 2 / 2.*delivery"):
                _render_remote_locked(self.bundle, self.config, self.plan, self.store,
                                      notify=lambda _: None, chapters_only=True)
        factory.assert_not_called()
        assets.assert_not_called()

    def fresh_server_client(self, notes, *, event_messages=("Chapter generating", "Encoding chapter")):
        """A fake service backed by a freshly created database: its event
        counter starts at 1, with no memory of any past run."""
        owner = self
        base = owner.fake_client()

        class FreshServerClient(base):
            def __init__(self, settings):
                super().__init__(settings)
                self.event_cursors, self.idempotency_keys, self.sessions = [], [], []

            def request(self, method, path, payload=None, timeout=None):
                self.calls.append((method, path, payload))
                if path == "v1/capabilities":
                    return {"protocol": PROTOCOL, "multi_speaker": True, "renderer_fingerprint": "f" * 64,
                            "client_sessions": 1, "session_ttl_seconds": 30, "ephemeral_runs": 1}
                if path == "v1/sessions":
                    self.sessions.append(payload["id"])
                    return {"opened": True}
                if path.startswith("v1/sessions/"):
                    if method == "POST":
                        return {"renewed": True}
                    return {"revoked": True}
                if path == "v1/voices/ensure":
                    return {"missing": payload["voices"]}
                if method == "PUT":
                    self.uploads.append(payload)
                    return {"registered": True}
                if path == "v1/jobs":
                    spec = payload["spec"]
                    self.idempotency_keys.append(payload["idempotency_key"])
                    job_id = digest({"fresh": len(self.idempotency_keys)})
                    files = fixture_artifacts(spec)
                    artifacts = []
                    for name, data in files.items():
                        url = f"/{job_id}/{name}"
                        self.artifacts[url] = data
                        artifacts.append({"name": name, "sha256": hashlib.sha256(data).hexdigest(),
                                          "size": len(data), "url": url})
                    self.jobs[job_id] = {"id": job_id, "state": "completed", "artifacts": artifacts,
                                         "last_event": len(event_messages)}
                    return {"id": job_id, "state": "queued"}
                if "/events?" in path:
                    job_id = path.split("/")[2]
                    self.event_cursors.append(int(path.split("after=")[1]))
                    events = [{"sequence": number, "message": message}
                              for number, message in enumerate(event_messages, 1)]
                    return {"events": events, "job": self.jobs[job_id]}
                if path.endswith("/ack"):
                    notes.append("acked")
                    return {"acknowledged": True}
                raise AssertionError((method, path))

        return FreshServerClient(owner.config["remote_chapters"])

    def test_old_server_cursor_and_receipt_cannot_suppress_a_fresh_run(self):
        notes = []
        voices = {voice_id: self.voice for voice_id in self.plan["voice_ids"]}
        bindings, _ = _voice_assets(voices, self.root / "regression-work", FFMPEG)
        chapter = self.plan["chapters"][0]
        selection = _selection(self.bundle, chapter, self.config, bindings)
        folder = self.root / "work" / "remote-chapters" / digest(selection)
        folder.mkdir(parents=True)
        stale = {"format": PROTOCOL, "version": 1, "id": "c" * 64, "selection": selection,
                 "spec": {**selection, "renderer_fingerprint": "f" * 64},
                 "last_event": 16740, "state": "generating"}
        write_json(folder / "job.json", dict(stale, record_sha256=digest(stale)))
        client = self.fresh_server_client(notes)
        seen = []
        with patch("epub_tts_narrator.renderer.chapter_client.ChapterClient", return_value=client):
            result = _render_remote_locked(self.bundle, self.config, self.plan, self.store,
                                           notify=seen.append, chapters_only=True)
        # The fresh run polls from this run's own beginning, never from the
        # dead server's 16740, so new progress stays visible.
        self.assertTrue(client.event_cursors and all(cursor == 0 for cursor in client.event_cursors))
        printed = "\n".join(seen)
        self.assertIn("Chapter generating", printed)
        self.assertIn("Encoding chapter", printed)
        self.assertIn("downloading verified chapter artifacts", printed)
        # Run-scoped idempotency: the key binds this invocation's session, so a
        # fresh database cannot collide with the old deterministic job identity.
        self.assertEqual(len(client.idempotency_keys), 2)
        self.assertTrue(all(key != digest(payload["spec"])
                            for key, (_, _, payload) in zip(client.idempotency_keys,
                                                            [call for call in client.calls if call[1] == "v1/jobs"])))
        posted = next(payload for _, path, payload in client.calls if path == "v1/jobs")
        self.assertNotEqual(posted["idempotency_key"], digest(posted["spec"]))
        self.assertEqual(notes, ["acked", "acked"])
        self.assertFalse((folder / "job.json").exists())
        self.assertTrue((folder / "cache.json").is_file())
        self.assertNotIn("last_event", read_json(folder / "cache.json"))
        self.assertEqual(len(result["chapters"]), 2)
        # A second invocation reuses the validated cache entirely offline.
        with patch("epub_tts_narrator.renderer.chapter_client.ChapterClient") as factory:
            rerun = _render_remote_locked(self.bundle, self.config, self.plan, self.store,
                                          notify=lambda _: None, chapters_only=True)
        factory.assert_not_called()
        self.assertEqual(len(rerun["chapters"]), 2)

    def metadata_fixture(self, *, spec=None, mutate=None, mutate_manifest=None, descriptive=False):
        if spec is None:
            bindings = {key: "a" * 64 for key in self.plan["voice_ids"]}
            spec = _selection(self.bundle, self.plan["chapters"][0], self.config, bindings)
            spec["renderer_fingerprint"] = "f" * 64
        folder = self.root / "metadata"
        folder.mkdir(exist_ok=True)
        for path in folder.iterdir():
            path.unlink()
        artifacts = []
        for name, data in fixture_artifacts(spec, mutate, mutate_manifest, descriptive=descriptive).items():
            (folder / name).write_bytes(data)
            artifacts.append({"name": name, "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)})
        record = {"spec": spec, "selection": {"chapter": spec["chapter"]}, "artifacts": artifacts}
        return folder, record

    def legacy_fixture(self, *, state="failed", last_event=16740, corrupt_receipt=False):
        selection = _selection(self.bundle, self.plan["chapters"][0], self.config,
                               {key: "a" * 64 for key in self.plan["voice_ids"]})
        spec = {**deepcopy(selection), "renderer_fingerprint": "f" * 64}
        folder = self.root / "legacy"
        folder.mkdir(exist_ok=True)
        record = {"format": PROTOCOL, "version": 1, "id": digest({"legacy": last_event}),
                  "selection": selection, "spec": spec, "last_event": last_event, "state": state}
        if corrupt_receipt:
            (folder / "job.json").write_bytes(b"{not json")
        else:
            write_json(folder / "job.json", dict(record, record_sha256=digest(record)))
        return folder, selection, spec, record

    def test_submission_uses_a_run_scoped_idempotency_key_and_retries_in_run(self):
        selection = _selection(self.bundle, self.plan["chapters"][0], self.config,
                               {key: "a" * 64 for key in self.plan["voice_ids"]})
        spec = {**deepcopy(selection), "renderer_fingerprint": "f" * 64}
        session = "d" * 64
        client = Mock()
        client.request.side_effect = [{"id": "e" * 64, "state": "failed"},
                                      {"id": "e" * 64, "state": "queued"}]
        record, status = _submit_chapter(client, selection, spec, submission="a" * 64,
                                         session=session, notify=Mock())
        submitted, retried = client.request.call_args_list
        self.assertEqual(submitted.args[:2], ("POST", "v1/jobs"))
        payload = submitted.args[2]
        self.assertEqual(payload["idempotency_key"], digest({"spec": digest(spec), "run": session}))
        self.assertEqual(payload["submission"], "a" * 64)
        self.assertEqual(payload["session"], session)
        self.assertEqual(retried.args[:2], ("POST", f"v1/jobs/{'e' * 64}/retry"))
        self.assertEqual(retried.args[2], {"session": session, "submission": "a" * 64})
        self.assertEqual(record["id"], "e" * 64)
        self.assertEqual(record["last_event"], 0)
        self.assertEqual(status["state"], "queued")
        other_session = "1" * 64
        self.assertNotEqual(digest({"spec": digest(spec), "run": other_session}), payload["idempotency_key"])

    def test_completed_legacy_receipt_migrates_to_cache_descriptor_and_reuses_offline(self):
        folder, selection, spec, record = self.legacy_fixture(state="completed", last_event=16795)
        files = fixture_artifacts(spec)
        record["artifacts"] = [{"name": name, "sha256": hashlib.sha256(data).hexdigest(),
                                "size": len(data), "url": f"https://objects.example/{name}"}
                               for name, data in files.items()]
        write_json(folder / "job.json", dict(record, record_sha256=digest(record)))
        for name, data in files.items():
            (folder / name).write_bytes(data)
        descriptor = _migrate_legacy_job(folder, selection)
        self.assertIsNotNone(descriptor)
        self.assertFalse((folder / "job.json").exists())
        self.assertEqual(_read_cache(folder, selection)["spec"], spec)
        self.assertTrue(_cached_artifacts_present(folder, descriptor, require_masters=False))
        self.assertTrue(_cached_artifacts_present(folder, descriptor))
        for key in ("id", "state", "last_event"):
            self.assertNotIn(key, descriptor)
        # Migration is consumed once: only the descriptor remains.
        self.assertIsNone(_migrate_legacy_job(folder, selection))

    def test_legacy_receipts_and_generic_audio_resume_without_any_service_calls(self):
        voices = {voice_id: self.voice for voice_id in self.plan["voice_ids"]}
        bindings, _ = _voice_assets(voices, self.root / "receipt-assets", FFMPEG)
        before = {}
        for chapter in self.plan["chapters"]:
            selection = _selection(self.bundle, chapter, self.config, bindings)
            spec = {**deepcopy(selection), "renderer_fingerprint": "f" * 64}
            folder = self.root / "work" / "remote-chapters" / digest(selection)
            folder.mkdir(parents=True)
            files = fixture_artifacts(spec)
            artifacts = [{"name": name, "sha256": hashlib.sha256(data).hexdigest(),
                          "size": len(data), "url": f"https://objects.example/{name}"}
                         for name, data in files.items()]
            record = {"format": PROTOCOL, "version": 1, "id": digest(spec), "selection": selection,
                      "spec": spec, "last_event": 99, "state": "completed", "artifacts": artifacts}
            write_json(folder / "job.json", dict(record, record_sha256=digest(record)))
            for name, data in files.items():
                (folder / name).write_bytes(data)
            before[folder] = {name: data for name, data in files.items()}
        with patch("epub_tts_narrator.renderer.chapter_client.ChapterClient") as factory:
            first = _render_remote_locked(self.bundle, self.config, self.plan, self.store,
                                          notify=lambda _: None, chapters_only=True)
            second = _render_remote_locked(self.bundle, self.config, self.plan, self.store,
                                           notify=lambda _: None, chapters_only=True)
        factory.assert_not_called()
        self.assertEqual(first, second)
        for folder, files in before.items():
            self.assertEqual({name: (folder / name).read_bytes() for name in files}, files)
            self.assertFalse((folder / "job.json").exists())
            self.assertTrue((folder / "cache.json").is_file())
        self.assertEqual({Path(item["audio_file"]).name for item in first["chapters"]},
                         {"chapter.m4a"})

    def test_incomplete_legacy_receipts_and_leftovers_cannot_steer_a_fresh_run(self):
        voices = {voice_id: self.voice for voice_id in self.plan["voice_ids"]}
        bindings, _ = _voice_assets(voices, self.root / "legacy-assets", FFMPEG)
        chapter = self.plan["chapters"][0]
        selection = _selection(self.bundle, chapter, self.config, bindings)
        for state, corrupt in (("generating", False), ("completed", False), ("failed", True)):
            with self.subTest(state=state, corrupt_receipt=corrupt):
                config = deepcopy(self.config)
                config["render"]["work_dir"] = str(self.root / f"work-{state}-{int(corrupt)}")
                folder = Path(config["render"]["work_dir"]) / "remote-chapters" / digest(selection)
                folder.mkdir(parents=True)
                spec = {**deepcopy(selection), "renderer_fingerprint": "f" * 64}
                record = {"format": PROTOCOL, "version": 1, "id": "c" * 64, "selection": selection,
                          "spec": spec, "last_event": 16740, "state": state}
                if corrupt:
                    (folder / "job.json").write_bytes(b"{not json")
                else:
                    write_json(folder / "job.json", dict(record, record_sha256=digest(record)))
                stale = folder / "chapter.m4a"
                stale.write_bytes(b"stale past-run audio")
                client = self.fake_client()(config["remote_chapters"])
                with patch("epub_tts_narrator.renderer.chapter_client.ChapterClient", return_value=client):
                    result = _render_remote_locked(self.bundle, config, self.plan, self.store,
                                                   notify=lambda _: None, chapters_only=True)
                submitted = [payload["spec"]["chapter"]["number"] for _, path, payload in client.calls
                             if path == "v1/jobs"]
                self.assertIn(1, submitted)
                self.assertFalse((folder / "job.json").exists())
                self.assertTrue((folder / "cache.json").is_file())
                self.assertEqual(stale.read_bytes(), fixture_artifacts(spec)["chapter.m4a"])
                self.assertEqual(len(result["chapters"]), 2)

    def test_corrupted_legacy_downloads_are_cleared_and_regenerated_not_trusted(self):
        voices = {voice_id: self.voice for voice_id in self.plan["voice_ids"]}
        bindings, _ = _voice_assets(voices, self.root / "corrupt-assets", FFMPEG)
        chapter = self.plan["chapters"][0]
        selection = _selection(self.bundle, chapter, self.config, bindings)
        folder = self.root / "work" / "remote-chapters" / digest(selection)
        folder.mkdir(parents=True)
        spec = {**deepcopy(selection), "renderer_fingerprint": "f" * 64}
        files = fixture_artifacts(spec)
        record = {"format": PROTOCOL, "version": 1, "id": "c" * 64, "selection": selection,
                  "spec": spec, "last_event": 16737, "state": "completed",
                  "artifacts": [{"name": name, "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
                                for name, data in files.items()]}
        write_json(folder / "job.json", dict(record, record_sha256=digest(record)))
        (folder / "chapter.m4a").write_bytes(b"corrupted past download")
        self.assertIsNone(_migrate_legacy_job(folder, selection))
        client = self.fake_client()(self.config["remote_chapters"])
        with patch("epub_tts_narrator.renderer.chapter_client.ChapterClient", return_value=client):
            _render_remote_locked(self.bundle, self.config, self.plan, self.store,
                                  notify=lambda _: None, chapters_only=True)
        self.assertFalse((folder / "job.json").exists())
        self.assertTrue((folder / "cache.json").is_file())
        self.assertEqual((folder / "chapter.m4a").read_bytes(), files["chapter.m4a"])

    def test_service_without_ephemeral_run_support_fails_closed(self):
        client = self.fake_client()(self.config["remote_chapters"])
        original = client.request

        def legacy_capabilities(method, path, payload=None, timeout=None):
            result = original(method, path, payload)
            if path == "v1/capabilities":
                result.pop("ephemeral_runs")
            return result

        with patch.object(client, "request", side_effect=legacy_capabilities), \
                patch("epub_tts_narrator.renderer.chapter_client.ChapterClient", return_value=client):
            with self.assertRaisesRegex(ChapterClientError, "update the worker"):
                _render_remote_locked(self.bundle, self.config, self.plan, self.store,
                                      notify=lambda _: None, chapters_only=True)
        self.assertFalse(any(path == "v1/jobs" for _, path, _ in client.calls))

    def test_a_service_that_does_not_apply_voice_effects_is_never_sent_an_effected_chapter(self):
        from epub_tts_narrator.renderer.bundle import chunk_speakers
        from epub_tts_narrator.renderer.voice_sound import attach
        voice_id = next(speaker["voice_id"] for chunk in self.plan["chapters"][0]["chunks"]
                        for speaker in chunk_speakers(chunk))
        plan = attach(self.plan, {voice_id: {"effect": "radio"}})
        self.assertTrue(plan["chapters"][0]["voice_effects"])
        # A line's equipment effect alone: an older service would give it the older effect.
        equipment = deepcopy(self.plan)
        chunk = equipment["chapters"][0]["chunks"][0]
        chunk["segment"] = dict(chunk["segment"], voice_effect={"preset": "phone", "evidence": []})
        for sent in (plan, equipment):
            client = self.fake_client()(self.config["remote_chapters"])
            with patch("epub_tts_narrator.renderer.chapter_client.ChapterClient", return_value=client):
                with self.assertRaisesRegex(ChapterClientError, "does not apply voices' effects"):
                    _render_remote_locked(self.bundle, self.config, sent, self.store,
                                          notify=lambda _: None, chapters_only=True)
            self.assertFalse(any(path == "v1/jobs" for _, path, _ in client.calls))

    def test_http_errors_carry_status_and_transport_failures_do_not(self):
        from urllib.error import HTTPError, URLError
        cases = ((HTTPError("https://worker.example/v1/jobs", 404, "missing", None, BytesIO(b"")), 404),
                 (URLError("unreachable"), None))
        for error, expected in cases:
            with self.subTest(expected=expected):
                opener = Mock()
                opener.open.side_effect = error
                with patch("epub_tts_narrator.renderer.chapter_client.build_opener", return_value=opener):
                    client = ChapterClient(self.config["remote_chapters"])
                    with self.assertRaises(ChapterClientError) as caught:
                        client.request("GET", "v1/jobs/" + "a" * 64)
                self.assertEqual(caught.exception.status, expected)

    def test_downloaded_metadata_requires_complete_speech_and_exact_source_mapping(self):
        def both(files, change):
            change(files["chapter.json"])
            files["sync.json"]["segments"] = deepcopy(files["chapter.json"]["segments"])
        mutations = {
            "zero frames despite spoken chunks": lambda files: files["chapter.json"].update(frames=0),
            "changed source text": lambda files: both(files, lambda value: value["segments"][0].update(source_text="Another passage")),
            "changed spoken text": lambda files: both(files, lambda value: value["segments"][0].update(spoken_text="Another passage")),
            "changed source offsets": lambda files: both(files, lambda value: value["segments"][0].update(source_start=12345)),
            "changed source ranges": lambda files: both(files, lambda value: value["segments"][0].update(source_ranges=[{"start": 7, "end": 8}])),
            "changed voice": lambda files: both(files, lambda value: value["segments"][0].update(voice_id="different-voice")),
            "reversed source order": lambda files: both(files, lambda value: value["segments"].reverse()),
            "missing speech marked silent": lambda files: both(files, lambda value: value["segments"][0].update(no_speech=True)),
            "overlapping frame ranges": lambda files: both(files, lambda value: value["segments"][1].update(chapter_start_frame=1)),
            "frames outside chapter": lambda files: both(files, lambda value: value["segments"][-1].update(chapter_end_frame=value["frames"] + 1)),
            "empty synchronization": lambda files: files.update({"sync.json": {}}),
            "different synchronization audio": lambda files: files["sync.json"].update(audio_sha256="0" * 64),
            "different synchronization timeline": lambda files: files["sync.json"].update(frames=1),
            "different audio checksum": lambda files: files["chapter.json"].update(encoded_sha256="0" * 64),
        }
        for label, mutate in mutations.items():
            with self.subTest(label=label):
                folder, record = self.metadata_fixture(mutate=mutate)
                # Every changed file has a matching transport hash and manifest:
                # rejection must come from source/timeline consistency checks.
                with self.assertRaises(ChapterClientError):
                    _validate_metadata(folder, record)

    def test_downloaded_manifest_binds_job_inventory_and_file_bytes(self):
        mutations = {
            "different job": lambda value: value.update(spec_hash="0" * 64),
            "different identity": lambda value: value["identity"].update(spec_hash="0" * 64),
            "different source": lambda value: value["identity"]["context"].update(source_fingerprint="0" * 64),
            "different voices": lambda value: value["identity"]["context"].update(voice_assets={}),
            "missing master": lambda value: value["artifacts"].pop("chapter.flac"),
            "mismatched checksum": lambda value: value["artifacts"]["chapter.m4a"].update(sha256="0" * 64),
            "mismatched size": lambda value: value["artifacts"]["chapter.m4a"].update(bytes=1),
            "unexpected artifact": lambda value: value["artifacts"].update({"chapter.wav": {"sha256": "0" * 64, "bytes": 1}}),
        }
        for label, mutate in mutations.items():
            with self.subTest(label=label):
                folder, record = self.metadata_fixture(mutate_manifest=mutate)
                with self.assertRaises(ChapterClientError):
                    _validate_metadata(folder, record)
        folder, record = self.metadata_fixture()
        manifest = read_json(folder / "manifest.json")
        manifest["record_sha256"] = "0" * 64
        write_json(folder / "manifest.json", manifest)
        with self.assertRaisesRegex(ChapterClientError, "manifest"):
            _validate_metadata(folder, record)

    def test_legacy_chapter_only_metadata_allows_deferred_lossless_master_but_not_missing_audio(self):
        folder, record = self.metadata_fixture()
        (folder / "chapter.flac").unlink()
        _validate_metadata(folder, record)
        (folder / "chapter.m4a").unlink()
        with self.assertRaises((ChapterClientError, ValueError, FileNotFoundError)):
            _validate_metadata(folder, record)

    def test_legacy_metadata_without_filename_fields_falls_back_to_generic_files(self):
        def remove_pointers(files):
            files["chapter.json"].pop("audio_file")
            files["chapter.json"].pop("lossless_file")
        folder, record = self.metadata_fixture(mutate=remove_pointers)
        metadata = _validate_metadata(folder, record)
        self.assertEqual(metadata["audio_file"], "chapter.m4a")
        self.assertEqual(metadata["lossless_file"], "chapter.flac")

    def test_numbered_metadata_uses_recorded_names_for_manifest_and_deferred_master(self):
        folder, record = self.metadata_fixture(descriptive=True)
        metadata = _validate_metadata(folder, record)
        self.assertEqual(metadata["audio_file"], "chapter-0001.m4a")
        self.assertEqual(metadata["lossless_file"], "chapter-0001.flac")
        (folder / metadata["lossless_file"]).unlink()
        _validate_metadata(folder, record)
        (folder / metadata["audio_file"]).unlink()
        with self.assertRaises((ChapterClientError, ValueError, FileNotFoundError)):
            _validate_metadata(folder, record)

    def test_empty_chapter_metadata_remains_valid(self):
        _, record = self.metadata_fixture()
        spec = deepcopy(record["spec"])
        spec["chapter"]["chunks"] = []
        spec["voice_bindings"] = {}
        folder, record = self.metadata_fixture(spec=spec)
        self.assertEqual(_validate_metadata(folder, record)["frames"], 0)

    def test_paragraph_source_turns_must_match_the_submitted_script(self):
        from test_renderer_workflow import EXAMPLE
        bundle = load_bundle(EXAMPLE / "bundle")
        for row in bundle["chapters"][0]["rows"]:
            if row["block_id"] == "b000003":
                row["role_id"] = "mara_dialogue"
        config = deepcopy(self.config)
        config["render"]["paragraph_synthesis"] = True
        plan = make_render_plan(bundle, config)
        spec = _selection(bundle, plan["chapters"][0], config, {key: "a" * 64 for key in plan["voice_ids"]})
        spec["renderer_fingerprint"] = "f" * 64
        self.assertTrue(any("paragraph_turns" in chunk for chunk in spec["chapter"]["chunks"]))
        folder, record = self.metadata_fixture(spec=spec)
        _validate_metadata(folder, record)
        def change_turn(files):
            timing = next(row for row in files["chapter.json"]["segments"] if "source_segments" in row)
            timing["source_segments"][0]["voice_id"] = "different-voice"
            files["sync.json"]["segments"] = deepcopy(files["chapter.json"]["segments"])
        folder, record = self.metadata_fixture(spec=spec, mutate=change_turn)
        with self.assertRaisesRegex(ChapterClientError, "source turns"):
            _validate_metadata(folder, record)

    def test_voice_transfer_uses_descriptive_name_and_reuses_it_without_reencoding(self):
        # Given a WAV reference owned by a specific remote voice.
        bindings, assets = _voice_assets({"hero": self.voice}, self.root / "named-assets", FFMPEG)
        path = assets[bindings["hero"]]["path"]
        record = read_json(path.parent / (digest({"audio": file_hash(Path(self.voice["reference_audio"])),
                                                   "encoding": "flac-v1"}) + ".json"))

        # Then the physical cache file names its source role and owner in metadata.
        self.assertIn("hero", path.name)
        self.assertIn("reference", path.name)
        self.assertIn("remote-reference", path.name)
        self.assertNotRegex(path.name, r"^[0-9a-f]{64}\.flac$")
        self.assertEqual(record["audio_file"], path.name)

        # When reopening the exact saved conversion, no encoder runs again.
        with patch("epub_tts_narrator.renderer.chapter_client._run_audio",
                   side_effect=AssertionError("unexpected reencode")):
            resumed_ids, resumed = _voice_assets({"hero": self.voice}, self.root / "named-assets", FFMPEG)
        self.assertEqual(resumed[resumed_ids["hero"]]["path"], path)

    def test_legacy_hash_named_voice_transfer_resumes_without_rename_or_reencode(self):
        # Given a previously valid hash-named FLAC and its original JSON receipt.
        bindings, assets = _voice_assets({"hero": self.voice}, self.root / "legacy-transfer", FFMPEG)
        current = assets[bindings["hero"]]["path"]
        conversion_key = digest({"audio": file_hash(Path(self.voice["reference_audio"])),
                                 "encoding": "flac-v1"})
        legacy = current.parent / (conversion_key + ".flac")
        current.rename(legacy)
        receipt = current.parent / (conversion_key + ".json")
        saved = read_json(receipt)
        saved.pop("audio_file")
        write_json(receipt, saved)
        before = receipt.read_bytes()

        # When reusing the old cache through the public conversion boundary.
        with patch("epub_tts_narrator.renderer.chapter_client._run_audio",
                   side_effect=AssertionError("unexpected reencode")):
            resumed_ids, resumed = _voice_assets({"hero": self.voice}, self.root / "legacy-transfer", FFMPEG)

        # Then the established bytes and receipt stay in place without migration.
        self.assertEqual(resumed[resumed_ids["hero"]]["path"], legacy)
        self.assertEqual(receipt.read_bytes(), before)

    def test_same_audio_different_transcript_has_distinct_registered_identity(self):
        bindings, assets = _voice_assets({"one": self.voice,
                                         "two": {**self.voice, "reference_text": "Another transcript."}},
                                        self.root / "work", FFMPEG)
        self.assertNotEqual(bindings["one"], bindings["two"])
        self.assertEqual(len({str(value["path"]) for value in assets.values()}), 1)

    def test_partial_local_speech_blocks_unintended_remote_regeneration(self):
        chunk = self.plan["chapters"][0]["chunks"][0]
        folder = self.root / "work" / "clips" / ("b" * 64)
        folder.mkdir(parents=True)
        audio = folder / "accepted.wav"
        shutil.copyfile(self.voice["reference_audio"], audio)
        write_json(folder / "accepted.json", {
            "request": {"kind": "speech", "chunk": chunk}, "audio_file": audio.name,
            "audio_sha256": file_hash(audio), "report": {"passed": True}})
        before = {path: path.read_bytes() for path in folder.iterdir()}
        with patch("epub_tts_narrator.renderer.chapter_client.ChapterClient") as factory:
            with self.assertRaisesRegex(ChapterClientError, "Partial local clip migration"):
                _render_remote_locked(self.bundle, self.config, self.plan, self.store,
                                      notify=lambda _: None, chapters_only=True)
        factory.assert_not_called()
        self.assertEqual(before, {path: path.read_bytes() for path in folder.iterdir()})

    def _render_local_revision_fixture(self):
        from epub_tts_narrator.renderer.book_context import voice_store
        from shared_fixtures import render_after_casting as render
        from test_renderer_workflow import FixtureEngine, FixtureVerifier
        engine = FixtureEngine({})
        render(self.bundle, self.config, engine, FixtureVerifier(engine.fixture_transcripts),
               notify=lambda _: None, chapters_only=True)
        self.store = voice_store(self.bundle, self.config)
        self.plan = make_render_plan(self.bundle, self.config)
        self.plan["chapters"][0]["chunks"][0]["segment"]["delivery"]["direction"] = "gently"

    def test_changed_local_chapter_renders_remote_revision_and_reuses_unchanged_local_chapter(self):
        self._render_local_revision_fixture()
        retained = {path: path.read_bytes() for name in ("clips", "chapters", "completed-chapters")
                    for path in (self.root / "work" / name).rglob("*") if path.is_file()}
        client = self.fake_client()(self.config["remote_chapters"])
        with patch("epub_tts_narrator.renderer.chapter_client.ChapterClient", return_value=client):
            result = _render_remote_locked(self.bundle, self.config, self.plan, self.store,
                                           notify=lambda _: None, chapters_only=True)
        submitted = [payload["spec"]["chapter"]["number"] for _, path, payload in client.calls
                     if path == "v1/jobs"]
        self.assertEqual(submitted, [1])
        self.assertEqual(len(result["chapters"]), 2)
        self.assertEqual(retained, {path: path.read_bytes() for path in retained})
        with patch("epub_tts_narrator.renderer.chapter_client.ChapterClient") as factory:
            resumed = _render_remote_locked(self.bundle, self.config, self.plan, self.store,
                                            notify=lambda _: None, chapters_only=True)
        factory.assert_not_called()
        self.assertEqual(result, resumed)

    def test_stale_local_checkpoint_does_not_hide_corrupted_chapter_audio(self):
        self._render_local_revision_fixture()
        checkpoint = read_json(self.root / "work" / "completed-chapters" / "chapter-0001.json")
        audio = self.root / "work" / "chapters" / checkpoint["cache_key"] / "chapter-0001.wav"
        audio.write_bytes(stored_audio.read_bytes(audio)[:-2] + b"xx")
        with patch("epub_tts_narrator.renderer.chapter_client.ChapterClient") as factory:
            with self.assertRaisesRegex(ChapterClientError, "PCM failed integrity"):
                _render_remote_locked(self.bundle, self.config, self.plan, self.store,
                                      notify=lambda _: None, chapters_only=True)
        factory.assert_not_called()

    def test_stale_local_checkpoint_does_not_hide_corrupted_accepted_clip(self):
        self._render_local_revision_fixture()
        accepted_path = next((self.root / "work" / "clips").glob("*/accepted.json"))
        accepted = read_json(accepted_path)
        audio = accepted_path.parent / accepted["audio_file"]
        audio.write_bytes(stored_audio.read_bytes(audio)[:-2] + b"xx")
        with patch("epub_tts_narrator.renderer.chapter_client.ChapterClient") as factory:
            with self.assertRaisesRegex(ChapterClientError, "Cached audio changed"):
                _render_remote_locked(self.bundle, self.config, self.plan, self.store,
                                      notify=lambda _: None, chapters_only=True)
        factory.assert_not_called()

    def paragraph_plan(self):
        from test_renderer_workflow import EXAMPLE
        bundle = load_bundle(EXAMPLE / "bundle")
        for row in bundle["chapters"][0]["rows"]:
            if row["block_id"] == "b000003":
                row["role_id"] = "mara_dialogue"
        config = deepcopy(self.config)
        config["render"]["paragraph_synthesis"] = True
        plan = make_render_plan(bundle, config)
        paragraph = next(chunk for chunk in plan["chapters"][0]["chunks"] if "paragraph_turns" in chunk)
        return bundle, config, plan, paragraph

    def splitting_client(self, paragraph, voices, config, *, include_detail=True, request_hash=None,
                         chunk_hash=None):
        from epub_tts_narrator.renderer.chapter_protocol import FAILED_PARAGRAPH_FIELD
        from epub_tts_narrator.renderer.workflow import _paragraph_request
        request = _paragraph_request(paragraph, voices, {"engine": "fixture"}, config)
        detail = {"request_hash": request_hash or digest(request), "chunk_id": paragraph["chunk_id"],
                  "chunk_hash": chunk_hash or digest(paragraph)}
        base = self.fake_client()

        class SplittingClient(base):
            def __init__(self, settings):
                super().__init__(settings)
                self.specs = []

            def request(self, method, path, payload=None, timeout=None):
                if path == "v1/capabilities":
                    return {"protocol": PROTOCOL, "multi_speaker": True,
                            "renderer_fingerprint": "f" * 64, "submission_budget": True,
                            "client_sessions": 1, "session_ttl_seconds": 30, "ephemeral_runs": 1,
                            "engine": {"engine": {"engine": "fixture"}}}
                if path == "v1/sessions" or path.startswith("v1/sessions/"):
                    return super().request(method, path, payload)
                if path == "v1/jobs":
                    self.specs.append(deepcopy(payload["spec"]))
                    if len(self.specs) == 1:
                        job_id = digest(payload["spec"])
                        error = "SpeechVerificationFailed: failed after 2 attempts"
                        if include_detail:
                            error += "\n" + FAILED_PARAGRAPH_FIELD + json.dumps(detail, sort_keys=True)
                        self.jobs[job_id] = {"id": job_id, "state": "failed", "artifacts": [],
                                             "last_event": 1, "error": error}
                        return {"id": job_id, "state": "queued"}
                    return super().request(method, path, payload)
                if "/events?" in path:
                    job = self.jobs[path.split("/")[2]]
                    if job["state"] == "failed":
                        return {"events": [{"sequence": 1, "message": "Chapter failed"}], "job": job}
                    return super().request(method, path, payload)
                return super().request(method, path, payload)

        return SplittingClient(self.config["remote_chapters"])

    def test_failed_paragraph_is_recorded_and_the_split_chapter_is_resubmitted(self):
        from epub_tts_narrator.renderer.paragraph_recovery import load_paragraph_fallbacks
        bundle, config, plan, paragraph = self.paragraph_plan()
        voices = {voice_id: self.voice for voice_id in plan["voice_ids"]}
        client = self.splitting_client(paragraph, voices, config)
        with patch("epub_tts_narrator.renderer.chapter_client.ChapterClient", return_value=client):
            result = _render_remote_locked(bundle, config, plan, self.store,
                                           notify=lambda _: None, chapters_only=True)
        self.assertEqual(len(client.specs), 2)
        grouped, split = client.specs
        self.assertTrue(any("paragraph_turns" in chunk for chunk in grouped["chapter"]["chunks"]))
        self.assertTrue(all("paragraph_turns" not in chunk for chunk in split["chapter"]["chunks"]))
        self.assertEqual(grouped["chapter"]["id"], split["chapter"]["id"])
        self.assertEqual("".join(chunk["spoken_text"] for chunk in grouped["chapter"]["chunks"]),
                         "".join(chunk["spoken_text"] for chunk in split["chapter"]["chunks"]))
        submissions = [payload["submission"] for _, path, payload in client.calls if path == "v1/jobs"]
        self.assertEqual(submissions, [submissions[0]])
        self.assertRegex(submissions[0], r"[0-9a-f]{64}")
        self.assertEqual(load_paragraph_fallbacks(config["render"]["work_dir"]),
                         {turn["chunk_id"] for turn in paragraph["paragraph_turns"]})
        self.assertEqual(len(result["chapters"]), len(plan["chapters"]))
        self.assertTrue(all(Path(item["audio_file"]).is_file() for item in result["chapters"]))

    def test_unidentified_paragraph_failure_stops_without_replanning(self):
        bundle, config, plan, paragraph = self.paragraph_plan()
        voices = {voice_id: self.voice for voice_id in plan["voice_ids"]}
        client = self.splitting_client(paragraph, voices, config, include_detail=False)
        with patch("epub_tts_narrator.renderer.chapter_client.ChapterClient", return_value=client):
            with self.assertRaisesRegex(ChapterClientError, "Remote chapter 1 failed"):
                _render_remote_locked(bundle, config, plan, self.store,
                                      notify=lambda _: None, chapters_only=True)
        self.assertEqual(len(client.specs), 1)
        self.assertEqual(list((Path(config["render"]["work_dir"]) / "paragraph-fallbacks").glob("*.json")), [])

    def test_paragraph_failure_with_a_mismatched_chunk_stops_without_recording(self):
        bundle, config, plan, paragraph = self.paragraph_plan()
        voices = {voice_id: self.voice for voice_id in plan["voice_ids"]}
        client = self.splitting_client(paragraph, voices, config, chunk_hash="0" * 64)
        with patch("epub_tts_narrator.renderer.chapter_client.ChapterClient", return_value=client):
            with self.assertRaisesRegex(ChapterClientError, "does not match the service's"):
                _render_remote_locked(bundle, config, plan, self.store,
                                      notify=lambda _: None, chapters_only=True)
        self.assertEqual(len(client.specs), 1)
        self.assertEqual(list((Path(config["render"]["work_dir"]) / "paragraph-fallbacks").glob("*.json")), [])

    def test_a_server_side_request_hash_difference_still_recovers_the_paragraph(self):
        """The service's request hash covers state the client cannot rebuild."""
        bundle, config, plan, paragraph = self.paragraph_plan()
        voices = {voice_id: self.voice for voice_id in plan["voice_ids"]}
        client = self.splitting_client(paragraph, voices, config, request_hash="1" * 64)
        with patch("epub_tts_narrator.renderer.chapter_client.ChapterClient", return_value=client):
            result = _render_remote_locked(bundle, config, plan, self.store,
                                           notify=lambda _: None, chapters_only=True)
        self.assertEqual(len(client.specs), 2)
        self.assertEqual(len(result["chapters"]), len(plan["chapters"]))

    def test_submission_is_sent_only_when_the_service_advertises_budget_support(self):
        client = self.fake_client()(self.config["remote_chapters"])
        with patch("epub_tts_narrator.renderer.chapter_client.ChapterClient", return_value=client):
            _render_remote_locked(self.bundle, self.config, self.plan, self.store,
                                  notify=lambda _: None, chapters_only=True)
        payloads = [payload for _, path, payload in client.calls if path == "v1/jobs"]
        self.assertTrue(payloads)
        self.assertTrue(all("submission" not in payload for payload in payloads))

    def test_assembly_does_not_automatically_render_stale_local_chapter(self):
        from epub_tts_narrator.renderer.chapter_client import _local_chapter
        self._render_local_revision_fixture()
        voices = {key: self.store.load(key) for key in self.plan["voice_ids"]}
        with self.assertRaisesRegex(ChapterClientError, "is stale"):
            _local_chapter(self.bundle, self.plan["chapters"][0], self.config, voices)

    def test_existing_flac_is_copied_byte_for_byte_without_reencoding(self):
        original_ids, assets = _voice_assets({"voice": self.voice}, self.root / "first", FFMPEG)
        source = assets[original_ids["voice"]]["path"]
        voice = {**self.voice, "reference_audio": str(source)}
        with patch("epub_tts_narrator.renderer.chapter_client._run_audio", side_effect=AssertionError("reencoded")):
            copied_ids, copied = _voice_assets({"voice": voice}, self.root / "second", FFMPEG)
        self.assertEqual(copied_ids, original_ids)
        self.assertEqual(copied[copied_ids["voice"]]["path"].read_bytes(), source.read_bytes())

    def test_changed_samples_during_flac_conversion_fail_before_upload(self):
        wrong = self.root / "wrong.wav"
        write_tone(wrong, frequency=440)
        _, assets = _voice_assets({"voice": {**self.voice, "reference_audio": str(wrong)}},
                                 self.root / "wrong-flac", FFMPEG)
        encoded_wrong = next(iter(assets.values()))["path"]
        def corrupt_conversion(arguments):
            shutil.copyfile(encoded_wrong, arguments[-1])
        with patch("epub_tts_narrator.renderer.chapter_client._run_audio", side_effect=corrupt_conversion):
            with self.assertRaisesRegex(ChapterClientError, "original PCM samples"):
                _voice_assets({"voice": self.voice}, self.root / "damaged-conversion", FFMPEG)
        self.assertEqual(Path(self.voice["reference_audio"]).read_bytes(), self.reference_before)

    def test_real_queue_executor_download_and_final_m4b_use_only_compressed_transfers(self):
        from epub_tts_narrator.renderer.chapter_executor import ChapterExecutor
        from epub_tts_narrator.renderer.chapter_jobs import ChapterJobs
        from epub_tts_narrator.renderer.assembly import probe_audio
        from test_renderer_workflow import FixtureEngine, FixtureVerifier
        fixtures = {}
        engine = FixtureEngine(fixtures)
        executor = ChapterExecutor(self.config, engine=engine, verifier=FixtureVerifier(fixtures))

        class ObjectStore:
            """Independent compressed-artifact storage whose links outlive job rows."""
            def __init__(self):
                self.objects = {}
            def publish(self, job_id, name, path, sha256):
                self.objects[self.url({"key": f"{job_id}/{name}"})] = Path(path).read_bytes()
                return {"key": f"{job_id}/{name}"}
            def url(self, record):
                return f"https://objects.example/{record['key']}?signature=fixture"

        store = ObjectStore()
        service = ChapterJobs(self.root / "server", executor,
                              {"ffprobe": FFPROBE, "assembly_workers": 2, "max_pending_jobs": 10},
                              publisher=store)
        self.addCleanup(service.close)
        service.start()
        downloads, uploads = [], []
        class InProcessClient:
            settings = self.config["remote_chapters"]
            def __init__(self, settings):
                pass
            def websocket(self, *args):
                return None
            def request(self, method, path, payload=None, timeout=None):
                if path == "v1/capabilities":
                    return service.capabilities()
                if path == "v1/sessions":
                    service.sessions.open(payload["id"])
                    return {"opened": True, "session_ttl_seconds": service.sessions.ttl}
                if path.startswith("v1/sessions/"):
                    identifier = path.split("/")[2]
                    if method == "POST":
                        service.sessions.heartbeat(identifier)
                        return {"renewed": True}
                    return {"revoked": service.sessions.revoke(identifier)}
                if path == "v1/voices/ensure":
                    return {"missing": service.ensure_voices(payload["voices"])}
                if method == "PUT":
                    audio = base64.b64decode(payload["audio_base64"])
                    uploads.append(audio)
                    return service.register_voice(path.rsplit("/", 1)[-1], payload["manifest"], audio)
                if path == "v1/jobs":
                    return service.submit(payload["spec"], payload["idempotency_key"],
                                          payload.get("submission"), payload.get("session"))
                if "/events?after=" in path:
                    identifier = path.split("/")[2]
                    return {"events": service.events(identifier, int(path.split("after=")[1])),
                            "job": service.status(identifier)}
                if path.endswith("/ack"):
                    return service.acknowledge(path.split("/")[2], payload["session"])
                if method == "GET" and path.startswith("v1/jobs/"):
                    return service.status(path.rsplit("/", 1)[-1])
                raise AssertionError((method, path))
            def download(self, artifact, target):
                if target.exists():
                    if file_hash(target) != artifact["sha256"]:
                        raise ChapterClientError("fixture cached artifact differs")
                    return target
                downloads.append(artifact["name"])
                target.write_bytes(store.objects[artifact["url"]])
                if file_hash(target) != artifact["sha256"]:
                    raise AssertionError("transfer changed bytes")
                return target
        with patch("epub_tts_narrator.renderer.chapter_client.ChapterClient", InProcessClient):
            _render_remote_locked(self.bundle, self.config, self.plan, self.store,
                                  notify=lambda _: None, chapters_only=True)
            recorded_audio = set()
            for checkpoint in (self.root / "work" / "remote-chapters").glob("*/chapter.json"):
                metadata = read_json(checkpoint)
                recorded_audio.update((metadata["audio_file"], metadata["lossless_file"]))
            self.assertTrue(recorded_audio <= set(downloads))
            calls_before_assembly = len(engine.speech_calls)
            # Cached durable artifact URLs suffice even after the job API stops.
            with patch.object(InProcessClient, "request", side_effect=AssertionError("service offline")):
                result = _render_remote_locked(self.bundle, self.config, self.plan, self.store,
                                               notify=lambda _: None, chapters_only=False)
        self.assertEqual(len(engine.speech_calls), calls_before_assembly)
        self.assertTrue(all(audio.startswith(b"fLaC") for audio in uploads))
        self.assertFalse(any(name.endswith(".wav") for name in downloads))
        self.assertEqual(result["status"], "complete")
        book = self.root / "output" / result["audio"]["audiobook"]["path"]
        self.assertNotEqual(book.name, "book.m4b")
        self.assertTrue(book.is_file())
        self.assertEqual(len(probe_audio(book, ffprobe=FFPROBE)["chapters"]), 2)
        sync = read_json(self.root / "output" / "sync.json")
        self.assertEqual(len(sync["chapters"]), 2)
        self.assertEqual(list((self.root / "work" / "remote-chapters").rglob("*.wav")), [])
        self.assertEqual(list(self.root.glob(".remote-audiobook-*")), [])
        self.assertEqual(engine.voice_calls, [])

        # A revised script updates the same complete audiobook, retaining the
        # unchanged remote chapter and the server's accepted unchanged clips.
        original_book_name = book.name
        rebind_audiobook_filename(self.root / "output", "Existing Remote Book.m4b")
        book = self.root / "output" / "Existing Remote Book.m4b"
        previous = read_json(self.root / "output" / "render.json")
        self.config["_publication_expected"] = digest(previous)
        unchanged_chapter = file_hash(self.root / "output" / "chapters" / "chapter-0002.m4a")
        self.plan["chapters"][0]["chunks"][0]["segment"]["delivery"]["direction"] = "gently"
        self.bundle["bundle_hash"] = digest({"old": self.bundle["bundle_hash"], "revision": 1})
        self.plan["bundle_hash"] = self.bundle["bundle_hash"]
        with patch("epub_tts_narrator.renderer.chapter_client.ChapterClient", InProcessClient):
            revised = _render_remote_locked(self.bundle, self.config, self.plan, self.store,
                                            notify=lambda _: None, chapters_only=False)
        # Later takes by the changed take's voice heard it as chapter history.
        # Tolerant history reuse (the default, from the chapter service's own
        # configuration) keeps them, so only the changed take regenerates;
        # other voices' takes and chapter 2 are untouched.
        from epub_tts_narrator.renderer.bundle import chunk_speakers
        chunks = [chunk for chunk in self.plan["chapters"][0]["chunks"] if not chunk["silent_control"]]
        voice = {speaker["voice_id"] for speaker in chunk_speakers(chunks[0])}
        spoken = [chunk for chunk in chunks if {speaker["voice_id"] for speaker in chunk_speakers(chunk)} <= voice]
        self.assertGreater(len(spoken), 1)
        self.assertEqual(len(engine.speech_calls), calls_before_assembly + 1)
        self.assertNotEqual(revised["chapter_identities"]["chapter-0001"],
                            previous["chapter_identities"]["chapter-0001"])
        self.assertEqual(revised["chapter_identities"]["chapter-0002"],
                         previous["chapter_identities"]["chapter-0002"])
        self.assertEqual(revised, read_json(self.root / "output" / "render.json"))
        self.assertEqual(revised["bundle_hash"], self.bundle["bundle_hash"])
        self.assertEqual(revised["audio"]["audiobook"]["path"], book.name)
        self.assertFalse((self.root / "output" / original_book_name).exists())
        self.assertEqual(unchanged_chapter, file_hash(self.root / "output" / "chapters" / "chapter-0002.m4a"))
        self.assertEqual(len(probe_audio(book, ffprobe=FFPROBE)["chapters"]), 2)
        self.assertEqual(list(self.root.glob(".output.previous-*")), [])

        # A caller that observed an earlier publication must not replace a newer
        # result, even when every remote chapter is already downloaded.
        from epub_tts_narrator.renderer.workflow import RenderBlocked
        preserved = {path: path.read_bytes() for path in (self.root / "output").rglob("*") if path.is_file()}
        with patch("epub_tts_narrator.renderer.chapter_client.ChapterClient") as factory:
            with self.assertRaisesRegex(RenderBlocked, "changed during rendering"):
                _render_remote_locked(self.bundle, self.config, self.plan, self.store,
                                      notify=lambda _: None, chapters_only=False)
        factory.assert_not_called()
        self.assertEqual(preserved, {path: path.read_bytes() for path in preserved})
        self.assertEqual(list(self.root.glob(".remote-audiobook-*")), [])


class RemotePublicationReuseTests(unittest.TestCase):
    """The remote packaging path honors the publication reuse contract: an
    intact completed publication whose packaged chapters, acceptance, voices,
    and configuration are unchanged is reused without repackaging, and its
    recorded provenance lets a later local rerun reuse the book too."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.config = deepcopy(DEFAULTS)
        self.config["render"].update(work_dir=str(self.root / "work"), output_dir=str(self.root / "output"),
                                     ffmpeg=FFMPEG, ffprobe=FFPROBE, paragraph_synthesis=False, require_cover=False,
                                     ending=False, opening=False)
        self.config["quality"] = validate_policy({})
        self.config["remote_chapters"].update(url="https://worker.example", websocket=False, poll_seconds=.1)
        self.config["voices"].update(directory=str(self.root / "voices"), series_id="fixture-series")
        document = prepare_document(valid_document())
        export_bundle(document, self.root / "book")
        self.bundle = load_bundle(self.root / "book")
        self.plan = make_render_plan(self.bundle, self.config)
        second = deepcopy(self.plan["chapters"][0])
        second.update(number=2, id="chapter-0002", title="Second chapter")
        self.plan["chapters"].append(second)
        self.bundle["chapters"].append(deepcopy(self.bundle["chapters"][0]))
        self.voice = {"reference_audio": str(self.root / "reference.wav"),
                      "reference_text": "A saved voice reference.", "asset_hash": "a" * 64}
        self.voices = {"voice": self.voice}

    def local_chapters(self, verifier_version=1):
        context = {"engine": {"engine": "fixture-pool"},
                   "verifier": {"backend": "fixture-whisper", "version": verifier_version}}
        local = {}
        for chapter in self.plan["chapters"]:
            composed = {"id": chapter["id"], "number": chapter["number"], "title": chapter["title"],
                        "script_path": chapter["script_path"], "total_chapters": len(self.bundle["chapters"]),
                        "frames": 0, "sample_rate": 44100, "segments": [],
                        "context": context, "settings": {}, "encoded_path": None}
            local[chapter["id"]] = {"composed": composed, "acceptance": [{"chunk_id": "fixture-accepted"}]}
        return local

    def fake_package_audio(self, calls):
        def package(chapters, output_dir, *, book, audiobook_name, **kwargs):
            target = Path(output_dir)
            audio = {"book": deepcopy(book), "chapters": [{"id": chapter["id"]} for chapter in chapters],
                     "audiobook": {"path": audiobook_name, "sha256": "b" * 64}}
            write_json(target / "audio-manifest.json", audio)
            write_json(target / "sync.json", {"audio_file": audiobook_name})
            (target / audiobook_name).write_bytes(b"fixture audiobook bytes")
            calls.append(audiobook_name)
            return audio
        return package

    def assemble(self, local, *, notify=None):
        calls, messages = [], [] if notify is None else notify
        sink = messages.append if notify is None else notify
        with patch("epub_tts_narrator.renderer.assembly.package_audio",
                   side_effect=self.fake_package_audio(calls)):
            result = _assemble_downloads(self.bundle, self.config, self.plan, {}, local,
                                         notify=sink, voices=self.voices)
        return result, calls, messages

    def test_completed_unchanged_publication_is_reused_without_repackaging(self):
        local = self.local_chapters()
        first, calls, _ = self.assemble(local)
        self.assertEqual(len(calls), 1)
        record = read_json(self.root / "output" / "render.json")
        self.assertIn("publication_key", record)
        self.assertEqual(record["engine"], {"engine": "fixture-pool"})
        self.assertEqual(record["verifier"], {"backend": "fixture-whisper", "version": 1})
        self.assertEqual(record["voice_assets"], {"voice": "a" * 64})
        audiobook = self.root / "output" / record["audio"]["audiobook"]["path"]
        saved_bytes, saved_mtime = audiobook.read_bytes(), audiobook.stat().st_mtime_ns

        second, calls, messages = self.assemble(local)

        self.assertEqual(second, first)
        self.assertEqual(calls, [], "an unchanged completed book must not repackage its audio")
        self.assertEqual(audiobook.read_bytes(), saved_bytes)
        self.assertEqual(audiobook.stat().st_mtime_ns, saved_mtime)
        self.assertTrue(any("reusing" in message for message in messages))

    def test_changed_published_file_is_recreated_instead_of_reused(self):
        local = self.local_chapters()
        self.assemble(local)
        audiobook = next((self.root / "output").glob("*.m4b"))
        saved_mtime = audiobook.stat().st_mtime_ns
        (self.root / "output" / "verification.json").write_text("[]\n")

        _, calls, messages = self.assemble(local)

        self.assertEqual(len(calls), 1)
        self.assertTrue(any("missing or changed" in message for message in messages))
        self.assertGreater(audiobook.stat().st_mtime_ns, saved_mtime)

    def test_local_rerun_of_a_remotely_published_book_reuses_with_drifted_verifier(self):
        local = self.local_chapters(verifier_version=1)
        first, _, _ = self.assemble(local)
        from epub_tts_narrator.renderer.workflow import _package
        store = Mock()
        store.series_id = "fixture-series"
        rendered = [entry["composed"] for entry in local.values()]
        acceptance = [record for entry in local.values() for record in entry["acceptance"]]
        calls, messages = [], []

        with patch("epub_tts_narrator.renderer.workflow.package_audio",
                   side_effect=self.fake_package_audio(calls)):
            result = _package(self.bundle, self.config, self.plan, store, self.voices, rendered, acceptance,
                              {"engine": "fixture-pool"}, {"backend": "fixture-whisper", "version": 2},
                              notify=messages.append)

        self.assertEqual(calls, [], "a verifier-side update must not re-encode the remotely published book")
        self.assertEqual(result, first)
        self.assertTrue(any("reusing" in message for message in messages))


class RemoteChapterUpdateReuseTests(unittest.TestCase):
    """A book update that edits one chapter must not resubmit unchanged chapters.

    The remote selection identity binds the same pinned chunk-identity source
    fingerprint the local chunk IDs and chapter contexts use, so an unchanged
    chapter's completed remote cache stays valid across serial updates."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.config = deepcopy(DEFAULTS)
        self.config["render"].update(work_dir=str(self.root / "work"), output_dir=str(self.root / "output"),
                                     ffmpeg=FFMPEG, ffprobe=FFPROBE, paragraph_synthesis=False, require_cover=False,
                                     ending=False, opening=False)
        self.config["quality"] = validate_policy({})
        self.config["remote_chapters"].update(url="https://worker.example", websocket=False, poll_seconds=.1)
        self.config["voices"].update(directory=str(self.root / "voices"), series_id="fixture-series")
        self.document = prepare_document(chapter_document([
            ("CHAPTER ONE", "heading", "p"),
            ("Let us leave before the morning bell.", "narration", "p"),
            ("The boat is already waiting for us.", "dialogue", "p"),
            ("CHAPTER TWO", "heading", "p"),
            ("At dawn the boat returned safely to shore.", "narration", "p"),
        ]))
        self.document["segments"][2].update(role_id="mara", voice_id="v1")
        self.save_revision()
        reference = self.root / "reference.wav"
        write_tone(reference)
        self.voice = {"reference_audio": str(reference), "reference_text": "A saved voice reference.",
                      "asset_hash": "a" * 64}
        self.store = Mock()
        self.store.load.return_value = self.voice
        self.messages = []

    def save_revision(self):
        replacement = self.root / "next-bundle"
        export_bundle(self.document, replacement)
        if (self.root / "book").exists():
            shutil.rmtree(self.root / "book")
        replacement.rename(self.root / "book")
        self.bundle = load_bundle(self.root / "book")
        self.plan = make_render_plan(self.bundle, self.config)

    def render_remote(self, client):
        with patch("epub_tts_narrator.renderer.chapter_client.ChapterClient", return_value=client):
            return _render_remote_locked(self.bundle, self.config, self.plan, self.store,
                                         notify=self.messages.append, chapters_only=True)

    def fake_client(self):
        owner = self
        class FakeClient:
            settings = owner.config["remote_chapters"]
            def __init__(self, settings):
                self.calls, self.jobs, self.artifacts, self.uploads = [], {}, {}, []
            def websocket(self, *args):
                return None
            def request(self, method, path, payload=None, timeout=None):
                self.calls.append((method, path, payload))
                if path == "v1/capabilities":
                    return {"protocol": PROTOCOL, "multi_speaker": True, "renderer_fingerprint": "f" * 64,
                            "client_sessions": 1, "session_ttl_seconds": 30, "ephemeral_runs": 1}
                if path == "v1/sessions":
                    return {"opened": True}
                if path.startswith("v1/sessions/"):
                    return {"revoked": True}
                if path == "v1/voices/ensure":
                    return {"missing": payload["voices"]}
                if method == "PUT":
                    self.uploads.append(payload)
                    return {"registered": True}
                if path == "v1/jobs":
                    spec = payload["spec"]
                    job_id = digest(spec)
                    files = fixture_artifacts(spec, descriptive=True)
                    artifacts = []
                    for name, data in files.items():
                        url = f"/{job_id}/{name}"
                        self.artifacts[url] = data
                        artifacts.append({"name": name, "sha256": hashlib.sha256(data).hexdigest(),
                                          "size": len(data), "url": url})
                    self.jobs[job_id] = {"id": job_id, "state": "completed", "artifacts": artifacts, "last_event": 1}
                    return {"id": job_id, "state": "queued"}
                if "/events?" in path:
                    job_id = path.split("/")[2]
                    return {"events": [{"sequence": 1, "message": "Ready"}], "job": self.jobs[job_id]}
                if path.endswith("/ack"):
                    return {"acknowledged": True}
                raise AssertionError((method, path))
            def download(self, artifact, target):
                target.write_bytes(self.artifacts[artifact["url"]])
        return FakeClient

    def submitted_chapters(self, client):
        return [payload["spec"]["chapter"]["number"] for _, path, payload in client.calls
                if path == "v1/jobs"]

    def test_book_update_resubmits_only_the_edited_chapter(self):
        client = self.fake_client()(self.config["remote_chapters"])
        self.render_remote(client)
        self.assertEqual(self.submitted_chapters(client), [1, 2])
        cached = {path.parent.name for path in (self.root / "work" / "remote-chapters").glob("*/cache.json")}
        saved_artifacts = {folder: {path.name: file_hash(path)
                                    for path in (self.root / "work" / "remote-chapters" / folder).iterdir()}
                           for folder in cached}
        self.messages.clear()

        # A serial update pins the pre-update source fingerprint, then edits
        # only chapter two's text; chapter one's plan is unchanged.
        from epub_tts_narrator.pipeline import fingerprint
        self.document["provenance"].setdefault(
            "chunk_identity_source_fingerprint", fingerprint(self.document["source"]))
        new_text = "At dawn the boat returned safely to the harbor."
        self.document["source"]["blocks"][4]["text"] = new_text
        self.document["segments"][4]["text"] = new_text
        self.document["segments"][4]["end"] = len(new_text)
        self.save_revision()

        resumed = self.fake_client()(self.config["remote_chapters"])
        self.render_remote(resumed)

        self.assertEqual(self.submitted_chapters(resumed), [2],
                         "an unchanged chapter's completed remote cache must be reused")
        self.assertTrue(any("Reusing downloaded chapter 1 / 2" in message for message in self.messages),
                        self.messages)
        for folder, hashes in saved_artifacts.items():
            current = {path.name: file_hash(path)
                       for path in (self.root / "work" / "remote-chapters" / folder).iterdir()}
            self.assertEqual(current, hashes, f"cached chapter {folder[:12]} artifacts changed")

    def test_selection_binds_the_pinned_chunk_identity_fingerprint(self):
        from epub_tts_narrator.renderer.bundle import chunk_identity_fingerprint
        from epub_tts_narrator.pipeline import fingerprint
        bindings = {key: "a" * 64 for key in self.plan["voice_ids"]}
        selection = _selection(self.bundle, self.plan["chapters"][0], self.config, bindings)
        self.assertEqual(selection["source_fingerprint"],
                         chunk_identity_fingerprint(self.bundle["manifest"]))
        self.document["provenance"].setdefault(
            "chunk_identity_source_fingerprint", fingerprint(self.document["source"]))
        new_text = "At dawn the boat returned safely to the harbor."
        self.document["source"]["blocks"][4]["text"] = new_text
        self.document["segments"][4]["text"] = new_text
        self.document["segments"][4]["end"] = len(new_text)
        self.save_revision()
        rebound = {key: "a" * 64 for key in self.plan["voice_ids"]}
        self.assertEqual(_selection(self.bundle, self.plan["chapters"][0], self.config, rebound),
                         selection, "an unchanged chapter's remote selection must survive a book update")


class ChapterCLITests(unittest.TestCase):
    def test_remote_render_routes_before_any_model_setup_or_verifier_loading(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = root / "global.toml"
            config.write_text('[remote_chapters]\nurl="https://worker.example"\n')
            export_bundle(prepare_document(valid_document()), root / "book")
            with (patch("epub_tts_narrator.renderer.chapter_client.render_remote", return_value={"chapters": []}) as remote,
                  patch("epub_tts_narrator.renderer.model_setup.ModelSetup.ensure") as setup,
                  patch("epub_tts_narrator.renderer.verification.create_verifier") as verifier,
                  redirect_stdout(StringIO()), redirect_stderr(StringIO()) as error):
                status = main(["render", str(root / "book"), "--config", str(config), "--chapters-only"])
            self.assertEqual(status, 0, error.getvalue())
            remote.assert_called_once()
            setup.assert_not_called()
            verifier.assert_not_called()


if __name__ == "__main__":
    unittest.main()
