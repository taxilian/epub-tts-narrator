"""Shared test helpers used by multiple test modules (not a test module itself)."""

from copy import deepcopy
import hashlib
import io
import os
from pathlib import Path
import shutil
import wave
import zipfile

from epub_tts_narrator.renderer.common import file_hash, read_json, write_json
from epub_tts_narrator.renderer.config import DEFAULTS
from epub_tts_narrator.renderer.quality import validate_policy
import local_server_guard  # noqa: F401  (tests never reach the shared Drama 3 server by surprise)


FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")


def service_session(service):
    """Open an ephemeral connected-client session for a ChapterJobs under test."""
    session = os.urandom(32).hex()
    service.sessions.open(session)
    return session


class Terminal(io.StringIO):
    def isatty(self):
        return True


def snapshot(directory):
    return {str(path.relative_to(directory)): path.read_bytes()
            for path in directory.rglob("*") if path.is_file()}


def rebind_audiobook_filename(directory, filename, *, record_path=True):
    """Simulate an intact preexisting publication with its recorded output name."""
    directory = Path(directory)
    record = read_json(directory / "render.json")
    audio = record["audio"]
    sync = read_json(directory / "sync.json")
    current = audio.get("audiobook", {}).get("path") or sync.get("audio_file") or "book.m4b"
    if current != filename:
        (directory / current).rename(directory / filename)
    audiobook = audio.setdefault("audiobook", {})
    if record_path:
        audiobook["path"] = filename
    else:
        audiobook.pop("path", None)
    sync["audio_file"] = filename
    write_json(directory / "sync.json", sync)
    if isinstance(audio.get("sync"), dict):
        audio["sync"]["sha256"] = file_hash(directory / "sync.json")
    write_json(directory / "audio-manifest.json", audio)
    files = record["files_sha256"]
    files.pop(current, None)
    files[filename] = file_hash(directory / filename)
    files["sync.json"] = file_hash(directory / "sync.json")
    files["audio-manifest.json"] = file_hash(directory / "audio-manifest.json")
    write_json(directory / "render.json", record)
    return record


def pcm_hash(path):
    from epub_tts_narrator.renderer.stored_audio import open_wave
    with open_wave(path) as audio:  # a kept take may be its exact FLAC
        return hashlib.sha256(audio.readframes(audio.getnframes())).hexdigest()


def make_epub(path, title, identifier, body):
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("mimetype", "application/epub+zip")
        archive.writestr("META-INF/container.xml", '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>')
        archive.writestr("content.opf", f'<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="id"><metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>{title}</dc:title><dc:identifier id="id">{identifier}</dc:identifier><dc:language>en</dc:language></metadata><manifest><item id="one" href="one.xhtml" media-type="application/xhtml+xml"/></manifest><spine><itemref idref="one"/></spine></package>')
        archive.writestr("one.xhtml", body)
    return path


def repack_epub(epub, path):
    """Rewrite an EPUB with different archive bytes and identical documents.

    A rebuilt or re-exported edition of the same book changes container bytes
    (and with them the EPUB's SHA-256) without changing its extracted content.
    """
    with zipfile.ZipFile(epub) as archive:
        entries = [(info.filename, archive.read(info.filename)) for info in archive.infolist()]
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in entries:
            info = zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, data)
    return path


def make_serial_epub(path, title, identifier, chapters):
    """An EPUB with one spine document per (heading, paragraphs) chapter.

    Serial publications grow by appending chapters; writing the same leading
    chapters again reproduces their extracted blocks exactly.
    """
    manifest, spine, documents = [], [], {}
    for number, (heading, paragraphs) in enumerate(chapters, 1):
        name = f"chapter-{number:03d}.xhtml"
        manifest.append(f'<item id="c{number}" href="{name}" media-type="application/xhtml+xml"/>')
        spine.append(f'<itemref idref="c{number}"/>')
        body = "".join(f"<p>{paragraph}</p>" for paragraph in paragraphs)
        documents[name] = (f'<html xmlns="http://www.w3.org/1999/xhtml"><head><title>{heading}</title></head>'
                           f'<body><h1>{heading}</h1>{body}</body></html>')
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("mimetype", "application/epub+zip")
        archive.writestr("META-INF/container.xml", '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>')
        archive.writestr("content.opf", f'<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="id"><metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>{title}</dc:title><dc:identifier id="id">{identifier}</dc:identifier><dc:language>en</dc:language></metadata><manifest>{"".join(manifest)}</manifest><spine>{"".join(spine)}</spine></package>')
        for name, document in documents.items():
            archive.writestr(name, document)
    return path


def timed_transcript(text):
    words = text.split()
    return {"text": text, "segments": [{
        "text": text, "start": 0.0, "end": 1.0,
        "avg_logprob": -0.1, "no_speech_prob": 0.001,
        "words": [
            {"word": word, "start": index / len(words),
             "end": (index + 1) / len(words), "probability": 0.99}
            for index, word in enumerate(words)
        ],
    }]}


class FakeEntryPoints(list):
    def select(self, *, name):
        return FakeEntryPoints(entry for entry in self if entry.name == name)


PARENTHESIS_TRIM_CASES = (
    ("(Lie, ", "Lie,"),
    ("I thought fiercely). ", "I thought fiercely."),
    ("(Lie.)", "Lie."),
    ("He said (quietly) that he agreed.", "He said (quietly) that he agreed."),
    ("He said (quietly).", "He said (quietly)."),
)


def renderer_config(root=None, *, series_id=None, checkpoint="unused-tts", asr_model="unused-asr",
                    max_attempts=2, ffmpeg=FFMPEG, ffprobe=FFPROBE, **render):
    config = deepcopy(DEFAULTS)
    # Synthetic renderer fixtures have no publication EPUB/artwork, and their
    # chapter and take counts exclude the spoken opening and ending
    # (test_renderer_spoken_ending.py covers them).
    render.setdefault("require_cover", False)
    render.setdefault("ending", False)
    render.setdefault("opening", False)
    if root is not None:
        config["engine"]["checkpoint"] = str(root / checkpoint)
        config["verification"]["model"] = str(root / asr_model)
        config["voices"].update(directory=str(root / "voices"), series_id=series_id)
        render.setdefault("work_dir", str(root / "work"))
        render.setdefault("output_dir", str(root / "output"))
    config["render"].update(max_attempts=max_attempts, ffmpeg=ffmpeg, ffprobe=ffprobe, **render)
    config["quality"] = validate_policy({})
    return config


def fixture_codes(text, voices, *, frames=4):
    """Generated-codes metadata that a chapter-history fake engine returns.

    Every renderer engine must return the codec tokens it generated so the
    next take can continue the chapter. Fakes return small valid codes for
    the speaker-tagged text they were asked to speak.
    """
    voices = list(voices)
    distinct = []
    for voice in voices:
        if voice.get("asset_hash") not in [item.get("asset_hash") for item in distinct]:
            distinct.append(voice)
    if not text.lstrip().startswith("<|speaker:"):
        text = f"<|speaker:0|> {text}"
    seed = sum(map(ord, text)) % 1000
    return {"generated_codes": {"codes": [[(seed + row) % 1024] * frames for row in range(10)],
                                "codebook_size": 1024, "text": text,
                                "speakers": [voice.get("asset_hash") for voice in distinct]}}


HISTORY_CAPABILITY = {"chapter_continuity": True}


def route_mlx_takes_to_fake_generate(testcase):
    """Serve the MLX engine's watched decode loop from a fake model's ``generate``.

    Fake Drama 3 models implement only the vendored ``Drama3.generate``
    interface. The engine now runs its own copy of that loop
    (``mlx_drama3_decode.generate_segment``, checked against the vendored
    runtime by ``scripts/check_drama3_silence_stop.py --mlx``), so this routes
    each take to ``model.generate(..., single_chunk=True, attempts=1)`` with the
    engine's arguments and records the take's silence watch in
    ``testcase.mlx_watches``. A fake that yields nothing is a take without frames.
    """
    from unittest.mock import patch
    from epub_tts_narrator.renderer.silence_stop import SilenceWatch

    testcase.mlx_watches = []

    def generate_segment(model, text, *, watch=None, **options):
        testcase.mlx_watches.append(watch)
        return next(iter(model.generate(text, single_chunk=True, attempts=1, **options)), None)

    def silence_watch(model, text):
        return SilenceWatch(text, lambda frames: None, sample_rate=44100)

    for name, fake in (("generate_segment", generate_segment), ("silence_watch", silence_watch)):
        patcher = patch(f"epub_tts_narrator.renderer.mlx_drama3_decode.{name}", fake)
        patcher.start()
        testcase.addCleanup(patcher.stop)


def skip_rerun_reviews(testcase, keep=()):
    """Rerunning ``analyze BOOK`` here skips its reviews of a saved book (author, chapter titles, cast, genders, narrators, groups and their setup, speakers and splits, known speakers, voice changes and their pitch, directions and their refresh by newer rules).

    For tests of other rerun behaviour whose fake models do not answer those
    reviews; ``test_cast_review``, ``test_gender_review``, ``test_narrator_review``, ``test_attribution_recheck``
    and ``test_direction_review`` test them. ``keep``: targets to leave running.
    """
    from unittest.mock import patch
    for target in ("epub_tts_narrator.narrator_review.review_narrators",
                   "epub_tts_narrator.attribution_recheck.recheck_attributions",
                   "epub_tts_narrator.cast_review.review_cast",
                   "epub_tts_narrator.group_proposals.review_groups",
                   "epub_tts_narrator.group_check.review_group_tags",
                   "epub_tts_narrator.group_setup.set_up_groups",
                   "epub_tts_narrator.joint_lines.review_joint_lines",
                   "epub_tts_narrator.character_split.review_splits",
                   "epub_tts_narrator.direction_review.review_book_directions",
                   "epub_tts_narrator.direction_refresh_command.refresh_outdated_directions",
                   "epub_tts_narrator.gender_review.review_genders",
                   "epub_tts_narrator.name_review.review_names",
                   "epub_tts_narrator.known_speakers.review_known_speakers",
                   "epub_tts_narrator.voice_changes.review_voice_changes",
                   "epub_tts_narrator.voice_pitch.review_voice_pitch",
                   "epub_tts_narrator.author_review.review_author",
                   "epub_tts_narrator.chapter_titles.review_chapter_titles"):
        if target in keep:
            continue
        patcher = patch(target, return_value=False)
        patcher.start()
        testcase.addCleanup(patcher.stop)


class ScreenHost:
    """Stands in for the run shell's ``screen_host`` show: builds each screen, records it, answers in turn.

    Use as ``with tui_support.screen_host(host): ...``; ``host.screens`` are
    the screens a review opened (their ``view`` is what they would draw).
    """

    def __init__(self, *answers):
        self.answers, self.screens = list(answers), []

    def __call__(self, make_screen):
        self.screens.append(make_screen())
        return self.answers.pop(0)


def render_after_casting(bundle, config, engine, verifier, **options):
    """Make every voice the book needs as cast does (``workflow.create_voices``), then ``workflow.render``.

    Render makes no voices; a test of rendering stands in for the person who
    cast the book first. Voices already made are reused, so calling it again
    re-renders only.
    """
    from epub_tts_narrator.renderer.book_context import resolve_book_config
    from epub_tts_narrator.renderer.bundle import make_plan
    from epub_tts_narrator.renderer.workflow import create_voices, render
    try:
        resolved = resolve_book_config(bundle, config)
        voice_ids = make_plan(bundle, resolved)["voice_ids"]
    except ValueError:
        voice_ids = None  # a book render refuses to plan: render says why
    if voice_ids is not None:
        create_voices(bundle, resolved, engine, verifier, voice_ids=voice_ids, notify=options.get("notify", print))
    return render(bundle, config, engine, verifier, **options)


def publish_cast_voices(bundle_directory, config_path, *, every_voice=False):
    """Give every voice the book's plan uses a verified recording, as a person casting it would.

    For command-line tests whose engine is a stand-in: render makes no voices.
    ``every_voice`` records the whole cast without planning (a book that cannot be planned yet).
    """
    import tempfile
    from epub_tts_narrator.renderer.book_context import resolve_book_config, voice_store
    from epub_tts_narrator.renderer.bundle import load_bundle, make_plan
    from epub_tts_narrator.renderer.config import load_config
    bundle = load_bundle(bundle_directory)
    config = resolve_book_config(bundle, load_config(config_path, require_verifier=False, require_engine=False))
    store = voice_store(bundle, config)
    with tempfile.TemporaryDirectory() as temporary:
        recording = Path(temporary) / "cast-fixture-voice-recording.wav"
        with wave.open(str(recording), "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(24000)
            audio.writeframes(b"\x01\x00" * 12000)
        voices = ([voice["id"] for voice in bundle["cast"]["voices"]] if every_voice
                  else make_plan(bundle, config)["voice_ids"])
        for voice_id in dict.fromkeys(store.canonical_id(voice) for voice in voices):
            if store.load(voice_id) is None:
                store.publish(voice_id, {"description": "A clear voice."}, recording, "A cast test recording.",
                              {"engine": "fixture"}, {"passed": True}, {})
