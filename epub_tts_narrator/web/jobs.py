"""Commands run from the web: each in its own worker process (``worker.py``); stdlib only.

``Jobs.start`` takes a command's form (``catalog``), builds its argv, checks
where it leads (``shell_spec.route``: a page instead of a job) and what may
run beside it:

- one job that writes a book per series chain (two ``analyze BOOK`` runs would
  double the cost and race each other's records);
- one job that may load a Drama 3 model of its own;
- never a paid Runpod Pod (``catalog.PAID_WORDS``).

A book's views (``VIEWS``: cast, accents, pronunciations, notes) are commands
whose screen the page shows, opened by address at any time (``open_view``). An
open view that does nothing holds no lock and no model, so it is never refused
and never in the way: each thing it does takes its own locks, as beside another
terminal. It counts as writing only while its work runs, and takes the one
model place when its work is about to load a model (``_claim``), keeping it
until it closes; a command that needs the place closes an idle view (its page
opens it again on the next visit).

A job's questions wait here for the person's answer; verify-attribution's
findings are a surface the worker hosts (``JobSurface`` relays its flow calls).

A render running in a terminal of this machine is followed as a job too
(``follow_renders``, ``Job.outside``): shown and worked with like the others,
but its terminal's own. It is no reason to refuse anything here (the locks on
the book decide, as beside any other program), and ending the server leaves it
running.

Records: ``state_dir/jobs/<id>/job.json`` and ``result.json`` (0600, in 0700
folders: argv may hold a person's instructions).
"""

from __future__ import annotations

import json
import os
import re
import secrets as tokens
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

from . import catalog as forms
from .library import SHARED_VOICES
from .wire import Connection

LOG_LIMIT = 5000
CALL_SECONDS = 60
UPLOAD_LIMIT = 64 * 1024 * 1024
# Commands that only read: they never take a chain's one writer place.
READ_ONLY = {"analyzer:validate", "analyzer:review", "analyzer:extract", "analyzer:plan", "renderer:plan",
             "renderer:cache-report", "renderer:voices", "renderer:doctor", "renderer:history-echoes",
             "renderer:take-feedback", "renderer:runpod status", "renderer:runpod progress"}
#: A book's views by their address: the command whose screen they are, and the field that names the book.
VIEWS = {"cast": ("renderer:cast", "bundle"), "accents": ("renderer:cast", "bundle"),
         "notes": ("analyzer:notes", "directory")}
#: What a word's listening runs as; the Pronunciations page (``words_surface``) shows the one that is open.
PRONOUNCE = ("renderer:pronounce", "renderer:pronounce-name", "renderer:pronunciations")
_VIEW_OF = {"renderer:cast": "cast", "renderer:accents": "accents", "analyzer:notes": "notes", **{key: "pronunciations" for key in PRONOUNCE}}
SCREENS = {"cast", "accents", "pronounce", "queue", "notes"}
CLOSE_SECONDS = 30
LOOK_SECONDS = 2.0      # how often renders in terminals are looked for, at most
AGAIN_SECONDS = 30.0    # before one that could not be followed, or stopped answering, is tried again
_NAME = re.compile(r"^[^./\\\-][^/\\]*$")
_UPLOAD = re.compile(r"^upload:[A-Za-z0-9_-]{8,64}$")


def _private_dir(path):
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path, 0o700)
    return path


def _write_private(path, data):
    temporary = path.with_name(path.name + ".tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, default=str)
    os.replace(temporary, path)


class Uploads:
    """Files sent from the page (an EPUB for a new book, an edits file): private, each only usable as the argument
    it was sent for."""

    def __init__(self, state_dir):
        self.root = Path(state_dir) / "uploads"

    def save(self, name, chunks, *, limit=None):
        from ..epub import MAX_ARCHIVE_BYTES
        _private_dir(self.root.parent)
        name = Path(str(name or "upload")).name.strip() or "upload"
        if not _NAME.match(name) or len(name) > 200:
            raise forms.FormError("That file name cannot be used")
        limit = limit or (MAX_ARCHIVE_BYTES if name.lower().endswith(".epub") else UPLOAD_LIMIT)
        upload_id = tokens.token_urlsafe(12)
        folder = _private_dir(_private_dir(self.root) / upload_id)
        path = folder / name
        size = 0
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "wb") as handle:
            for chunk in chunks:
                size += len(chunk)
                if size > limit:
                    handle.close()
                    path.unlink(missing_ok=True)
                    raise forms.FormError(f"The file is larger than {limit // (1024 * 1024)} MiB")
                handle.write(chunk)
        return {"upload_id": f"upload:{upload_id}", "name": name, "size": size}

    def path(self, upload_id):
        if not isinstance(upload_id, str) or not _UPLOAD.match(upload_id):
            raise forms.FormError("Send the file first")
        folder = self.root / upload_id.removeprefix("upload:")
        files = [item for item in folder.iterdir() if item.is_file() and not item.is_symlink()] if folder.is_dir() else []
        if len(files) != 1:
            raise forms.FormError("That file is no longer here; send it again")
        return files[0]

    def remove(self, upload_id):
        """Forget a file that was taken over (a recorded clip): nothing else uses it."""
        import shutil
        shutil.rmtree(self.path(upload_id).parent, ignore_errors=True)


class InTheWay(forms.FormError):
    """Another job is in the way: which one, and the view of its book that shows it (``schema.Blocker``)."""

    def __init__(self, words, job):
        super().__init__(words)
        self.blocker = {"job_id": job.id, "title": job.title, "view": job.view_kind,
                        "book": next((book for book, _ in job.books if book), None)}


class Job:
    def __init__(self, job_id, spec, argv, shell, books, folder):
        self.id = job_id
        self.key = spec.key
        self.cli = spec.cli
        self.command = spec.command
        self.argv = argv
        # A book's own name, never the file a command reads inside it (validate — analysis.json).
        self.title = f"{spec.command} — {Path(books[0][1]).name}" if books else shell.title
        self.layout = shell.layout
        self.is_view = shell.layout == "surface"
        self.view_kind = (_VIEW_OF.get(spec.key) if self.is_view else "render" if shell.layout == "render" else None)
        self.loads_model = shell.loads_model
        self.has_model = shell.loads_model and not self.is_view   # a view takes it when its work loads one
        self.seen = time.monotonic()     # when a page last asked for it
        self.stamp = None                # the book's saved state its screen was opened on
        self.resuming = False            # a held render was allowed to run again and is starting
        self.done = threading.Event()
        self.writes = spec.key not in READ_ONLY
        self.books = books               # [(book ID or None, path)]
        self.folder = folder
        self.started = time.time()
        self.ended = None
        self.state = "starting"
        self.status = None
        self.words = ""
        self.closing = []
        self.view = {}
        self.logs = deque(maxlen=LOG_LIMIT)
        self.questions = {}
        self.answered = {}
        self.surfaces = []
        self.outputs = []
        self.notices = deque(maxlen=50)  # the run view's words to the person (``RunController.say``)
        self.notice_seq = 0
        # A render's accepted takes, the passages it makes now and its chapter states, for the live book view;
        # ``seq`` numbers the takes, so a page asks only for those it has not seen.
        self.live = {"takes": {}, "books": {}, "working": [], "seq": 0}
        self.fields = {}
        self.again = None                # the argv that resumes it (a fresh run's --resume RUN_ID)
        self.then = None                 # (key, fields) started once it finishes cleanly
        self.next_job = None             # that job's ID once started
        self.resumable = True
        self.pid = None
        self.conn = None
        self.process = None
        self.counter = 0
        self.calls = {}
        self.outside = False             # a render in a terminal: followed, not started here
        self.lock = threading.Lock()

    @property
    def running(self):
        return self.state in {"starting", "running", "stopping"}

    @property
    def held(self):
        """A render that has ended and stays open for its repairs: it uses no model and changes nothing."""
        return (self.layout == "render" and self.state == "running" and not self.resuming
                and self.view.get("running") is False)

    def summary(self):
        return {"job_id": self.id, "key": self.key, "command": self.command, "title": self.title,
                "state": self.state, "status": self.status, "words": self.words, "started": self.started,
                "ended": self.ended, "books": [book for book, _ in self.books if book],
                "questions": len(self.questions), "view_kind": self.view_kind, "held": self.held,
                "counter": self.counter, "next_job": self.next_job, "outside": self.outside,
                "then": self.then[0].split(":", 1)[-1] if self.then else None,
                "can_run_again": self.state in {"failed", "stopped", "needs you"} and self.resumable}

    def snapshot(self, after=0):
        with self.lock:
            logs = [item for item in self.logs if item["seq"] > after]
            return {**self.summary(), "layout": self.layout, "view": self.view or None, "logs": logs[-3000:],
                    "closing": list(self.closing), "outputs": list(self.outputs),
                    "questions": list(self.questions.values()), "surfaces": list(self.surfaces),
                    "notices": list(self.notices)}


class JobSurface:
    """A surface a job's worker hosts (verify-attribution's findings); every flow call goes to the worker."""

    def __init__(self, jobs, job, surface_id, kind, snapshot):
        self.jobs, self.job, self.surface_id, self.kind, self.latest = jobs, job, surface_id, kind, snapshot

    def snapshot(self):
        return self.latest

    def call(self, operation, **values):
        reply = self.jobs.call(self.job, {"operation": operation, "surface_id": self.surface_id, **values})
        result = self.jobs.shown(self.jobs.audio_urls(reply.get("result")))
        if operation in {"start", "answer"} and isinstance(result, dict) and result.get("flow_id"):
            self.jobs.flow_owners[result["flow_id"]] = self
        return result


class Jobs:
    def __init__(self, *, hub, settings, safe=str, spawn=None, roots=None, audio=None):
        self.hub = hub
        self.audio = audio
        self.settings = settings
        self.safe = safe
        self.roots = tuple(roots if roots is not None else settings.roots)
        # Folders whose audio the page may play: the books', and the shared voices kept beside them.
        self.audio_roots = (*self.roots, *([settings.shared_voices] if settings.shared_voices else []))
        self.folder = Path(settings.state_dir) / "jobs"
        self.uploads = Uploads(settings.state_dir)
        self.spawn = spawn or spawn_worker
        self.jobs = {}
        self.started = {}
        self.surfaces = {}
        self.flow_owners = {}
        self.reserved = set()
        self._prefixes = self._path_prefixes()
        self.lock = threading.Lock()
        self.opening = {}                 # (view, book ID) -> its lock: one open view of a kind per book
        self._catalog = None
        self._sweeper = None
        self._looking = threading.Lock()  # one look for renders in terminals at a time
        self._looked = 0.0
        self._passed = {}                 # a render's ID -> when it may be tried again

    # The forms ------------------------------------------------------------------------------

    def catalog(self):
        if self._catalog is None:
            self._catalog = forms.catalog()
        return self._catalog

    def commands(self):
        return [spec.as_dict() for spec in self.catalog().values()]

    # Starting a job -------------------------------------------------------------------------

    def start(self, key, fields, request_id=None, *, then=None):
        """A started job's summary, or ``{"route": …}`` when the command is done on a page instead.

        ``then`` (``(key, fields)``) starts once this job finishes cleanly, as its next step (a re-render, then
        packaging the book); it is checked now, so a form the next step would refuse refuses this one too.
        """
        if then is not None:
            next_spec = self.catalog().get(then[0])
            if next_spec is None or next_spec.paid:
                raise forms.FormError("That next step cannot run here")
        with self.lock:
            if request_id and request_id in self.started:
                return self.started[request_id]
        spec = self.catalog().get(key)
        if spec is None:
            raise LookupError("No such command here")
        if spec.paid:
            raise forms.FormError(forms.PAID_WORDS)
        if not isinstance(fields, dict):
            raise forms.FormError("Give the form's fields")
        job_id = tokens.token_urlsafe(9)
        folder = self.folder / job_id
        books, reserved = [], []
        try:
            fields = self._prepare_new_book(spec, dict(fields), reserved)

            def resolve(kind, value):
                if key == "renderer:cast" and kind == "book" and value == SHARED_VOICES:
                    books.append((SHARED_VOICES, self._shared_voices()))
                    return books[-1][1]
                return self._resolve(kind, value, folder, books, reserved)
            config = self.settings.config_path
            argv, expected = forms.build_argv(spec, fields, resolve, config)
            args = forms.round_trip(spec, argv, expected, config)
            shell = self._module(spec.cli).shell_spec(args, argv)
            if shell.remote:
                raise forms.FormError(forms.PAID_WORDS)
            if shell.route.page:
                book = next((book for book, _ in books if book), None)
                return {"route": {"page": shell.route.page, "state": shell.route.state, "book": book}}
            job = Job(job_id, spec, argv, shell, books, folder)
            job.fields = fields
            job.then = then
            if job.is_view and key in _VIEW_OF and books and (opened := self._open_job(key, books[0][1])):
                if key not in PRONOUNCE:
                    return opened.summary()  # one screen of a kind per book, however it is asked for
                raise InTheWay(f"{opened.title} is open: finish the word there, or quit it, first.", opened)
            self._make_room(job)
            with self.lock:
                self._check_beside(job)
                self.jobs[job_id] = job
                self.reserved.update(reserved)
        except BaseException:
            with self.lock:
                self.reserved.difference_update(reserved)
            raise
        for each in (self.folder.parent, self.folder, folder):
            _private_dir(each)
        _write_private(folder / "job.json", {"job_id": job_id, "cli": spec.cli, "argv": argv, "books": [
            str(path) for _, path in books], "started": job.started, "code": _code_version()})
        self._launch(job, reserved)
        summary = job.summary()
        if request_id:
            with self.lock:
                self.started[request_id] = summary
        self._changed(job)
        return summary

    @staticmethod
    def _module(cli):
        if cli == "renderer":
            from ..renderer import cli as module
        else:
            from .. import cli as module
        return module

    def _book(self, value):
        from .library import resolve_book
        try:
            path = resolve_book(self.roots, value)
        except LookupError:
            raise forms.FormError("Choose a book from the library") from None
        return value, path

    def _shared_voices(self):
        """The shared voices' folder: their cast opens like a book's (``renderer/shared_casting``)."""
        if self.settings.shared_voices is None:
            raise forms.FormError("This studio keeps no shared voices: [voices] shared_directory is empty in its "
                                  "configuration")
        return Path(self.settings.shared_voices)

    def _new_book_path(self, value):
        value = str(value or "").strip()
        index, separator, name = value.partition(":") if ":" in value else ("0", ":", value)
        if not separator or not index.isdigit() or int(index) >= len(self.roots):
            raise forms.FormError("Choose where the new book goes")
        if not name or not _NAME.match(name) or ".." in name or len(name) > 120:
            raise forms.FormError("A book's name cannot start with . or -, or hold a / or ..")
        root = Path(self.roots[int(index)])
        taken = {child.name.casefold() for child in root.iterdir()} if root.is_dir() else set()
        if name.casefold() in taken or (str(root), name.casefold()) in self.reserved:
            raise forms.FormError(f"There is already a book called {name}; updating a book from a new EPUB is its own action")
        return root, name

    def _prepare_new_book(self, spec, fields, reserved):
        """A new book from an uploaded EPUB: the upload is linked as ``ROOT/epubs/<name>.epub`` (never replacing
        another book's remembered EPUB) and the form then names that file."""
        if spec.key != "analyzer:analyze" or not _UPLOAD.match(str(fields.get("input") or "")):
            return fields
        if not fields.get("output"):
            raise forms.FormError("Give the new book a name")
        root, name = self._new_book_path(fields["output"])
        upload = self.uploads.path(fields["input"])
        if upload.suffix.lower() != ".epub":
            raise forms.FormError("A new book starts from an EPUB file")
        target = _private_dir(root / "epubs") / f"{name}.epub"
        try:
            os.link(upload, target)
        except FileExistsError:
            raise forms.FormError(f"{target.name} is already another book's EPUB") from None
        except OSError:
            descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "wb") as handle, open(upload, "rb") as source:
                while chunk := source.read(1 << 20):
                    handle.write(chunk)
        reserved.append((str(root), name.casefold()))
        return {**fields, "input": f"linked:{target}"}

    def _resolve(self, kind, value, folder, books, reserved):
        if kind == "book_or_epub" and isinstance(value, str) and value.startswith("linked:"):
            path = Path(value.removeprefix("linked:"))
            if path.parent.name != "epubs" or not any(path.parent.parent == Path(root) for root in self.roots):
                raise forms.FormError("Choose a book from the library")
            return path
        if kind == "book_analysis":
            book, path = self._book(value)
            books.append((book, path))
            if not (path / "analysis.json").is_file():
                raise forms.FormError("This book has no analysis.json")
            return path / "analysis.json"
        if kind in {"book", "book_or_epub"} and not (kind == "book_or_epub" and _UPLOAD.match(str(value))):
            book, path = self._book(value)
            books.append((book, path))
            return path
        if kind in {"upload", "book_or_epub"}:
            return self.uploads.path(value)
        if kind == "new_book":
            root, name = self._new_book_path(value)
            if (str(root), name.casefold()) not in reserved:
                reserved.append((str(root), name.casefold()))
            path = root / name
            books.insert(0, (None, path))
            return path
        if kind == "output":
            name = Path(str(value or "")).name
            if not name or not _NAME.match(name):
                raise forms.FormError("Give the file a plain name")
            return _private_dir(folder / "outputs") / name
        raise forms.FormError("This field cannot be set here")

    def _chain(self, path):
        """The series chain a book folder belongs to (its first book's ID), or the folder itself."""
        from .library import scan
        for book in scan(self.roots)["books"]:
            try:
                from .library import resolve_book
                if resolve_book(self.roots, book["book_id"]).resolve() == Path(path).resolve():
                    return book["chain"]
            except LookupError:
                continue
        return str(Path(path).resolve())

    def _other_books(self, job):
        """The library's books a render may add (``[(book ID, label, path)]``): analyzed ones not already in it."""
        from .library import resolve_book, scan
        mine = {str(Path(path).resolve()) for _, path in job.books}
        found = []
        for book in scan(self.roots)["books"]:
            if book.get("state") != "published":
                continue
            try:
                path = resolve_book(self.roots, book["book_id"])
            except LookupError:
                continue
            if str(path.resolve()) not in mine:
                found.append((book["book_id"], f"{book.get('title') or path.name} — {book['book_id'].split(':', 1)[-1]}",
                              str(path)))
        return found

    # What the page may see ----------------------------------------------------------------------

    def _path_prefixes(self):
        """Folders whose paths a job's words may name, longest first, each with what the page reads instead:
        the library roots and the shared voices by name, this program's source by its package path, the server's state, the home."""
        import epub_tts_narrator
        source = Path(epub_tts_narrator.__file__).resolve().parent.parent
        pairs = [(Path(root).resolve(), Path(root).name) for root in self.audio_roots]
        pairs += [(Path(self.settings.state_dir).resolve(), "(web state)"), (source, ""), (Path.home(), "~")]
        prefixes = []
        for folder, name in pairs:
            for form in {str(folder), str(folder).replace("/private/", "/", 1)}:
                prefixes.append((form + "/", f"{name}/" if name else ""))
                prefixes.append((form, name or "."))
        return sorted(prefixes, key=lambda pair: -len(pair[0]))

    def shown(self, value):
        """``value`` as the page may see it: no absolute folder of this machine in any words (WEB_DESIGN.md §6)."""
        if isinstance(value, str):
            for prefix, name in self._prefixes:
                if prefix in value:
                    value = value.replace(prefix, name)
            return value
        if isinstance(value, dict):
            return {key: self.shown(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.shown(item) for item in value]
        return value

    # Audio and the live book view -------------------------------------------------------------

    def audio_urls(self, value):
        """A worker's audio references (``worker.AUDIO`` + path) as tokens; any other path never leaves."""
        from .worker import AUDIO
        if isinstance(value, str) and value.startswith(AUDIO):
            path = Path(value[len(AUDIO):])
            if self.audio is None or not self._in_library(path):
                return None
            try:
                return self.audio.url(path)
            except ValueError:  # gone since the worker named it (set aside, kept as FLAC): the job goes on
                return None
        if isinstance(value, dict):
            return {key: self.audio_urls(item) for key, item in value.items()}
        if isinstance(value, list):
            found = [self.audio_urls(item) for item in value]
            # A voice's clips play together or not at all: with one outside the library there is nothing to play.
            return [] if any(item is None and isinstance(was, str) for item, was in zip(found, value)) else found
        return value

    def _in_library(self, path):
        try:
            resolved = path.resolve()
        except OSError:
            return False
        return any(resolved.is_relative_to(Path(root).resolve()) for root in self.audio_roots)

    # Renders in a terminal --------------------------------------------------------------------

    def follow_renders(self):
        """Follow every render in a terminal of this machine that has a book of this library (``render_link``)."""
        from . import render_link
        if time.monotonic() - self._looked < LOOK_SECONDS or not self._looking.acquire(blocking=False):
            return
        try:
            now = time.monotonic()
            with self.lock:
                followed = {job.link_id for job in self.jobs.values() if job.outside and job.running}
            for link_id in render_link.running():
                if link_id in followed or self._passed.get(link_id, 0) > now:
                    continue
                self._passed[link_id] = now + AGAIN_SECONDS
                found = render_link.connect(link_id)
                if found is not None:
                    self._follow(link_id, *found)
            self._looked = time.monotonic()
        finally:
            self._looking.release()

    def _follow(self, link_id, conn, hello):
        from ..shell_spec import ShellSpec
        ids = self._library_ids()
        books = [(ids.get(str(Path(path).resolve())), Path(path)) for path in hello.get("books") or []]
        if not any(book for book, _ in books):
            conn.close(flush_seconds=0)
            return
        spec = self.catalog()["renderer:render"]
        job_id = tokens.token_urlsafe(9)
        job = Job(job_id, spec, [], ShellSpec(title=self.shown(str(hello.get("title") or "render")), layout="render"),
                  books, self.folder / job_id)
        job.outside, job.link_id = True, link_id
        job.has_model = job.writes = job.resumable = False
        job.started = float(hello.get("started") or job.started)
        job.conn, job.state, job.pid = conn, "running", hello.get("pid")
        with self.lock:
            # One it was followed as before a lost connection gives way to this one.
            for old in [old for old in self.jobs.values() if old.outside and old.link_id == link_id]:
                del self.jobs[old.id]
            self.jobs[job_id] = job
        conn.send({"type": "books", "books": self._other_books(job)})
        threading.Thread(target=self._read, args=(job, []), name=f"web-job-{job_id}", daemon=True).start()
        self._changed(job)

    def _library_ids(self):
        """``{resolved folder: book ID}`` of the library's books."""
        from .library import resolve_book, scan
        found = {}
        for book in scan(self.roots)["books"]:
            try:
                found[str(resolve_book(self.roots, book["book_id"]).resolve())] = book["book_id"]
            except LookupError:
                continue
        return found

    def _note_books(self, job, paths):
        """Books a running render was given since it started are its books too."""
        known = {str(Path(path).resolve()) for _, path in job.books}
        new = [path for path in paths if path and str(Path(path).resolve()) not in known]
        if new:
            ids = self._library_ids()
            job.books = [*job.books, *((ids.get(str(Path(path).resolve())), Path(path)) for path in new)]

    def live_for(self, book_path, *, job_id=None, after=0):
        """A followed render of ``book_path`` (running or held): its chapter states, the passages it makes now, and the
        takes it accepted (only those after ``after``, for a page that already follows ``job_id``)."""
        self.follow_renders()
        target = str(Path(book_path).resolve())
        with self.lock:
            jobs = [job for job in self.jobs.values() if job.layout == "render" and job.running]
        for job in reversed(jobs):
            if target not in {str(Path(path).resolve()) for _, path in job.books}:
                continue
            with job.lock:
                books = job.live.get("books", {})
                chapters, failed, book_state = {}, {}, None
                for entry in books.values():
                    key = entry.get("key")
                    if key and str(Path(key).resolve()) == target:
                        chapters = dict(entry.get("chapters") or {})
                        failed = dict(entry.get("failed") or {})
                        book_state = entry.get("state")
                work = str((Path(book_path) / "render-work").resolve())
                takes = {segment_id: {"chapter": take["chapter"], "audio": take["audio"]}
                         for segment_id, take in job.live.get("takes", {}).get(work, {}).items()
                         if job.id != job_id or take["seq"] > after}
                working = [{key: item[key] for key in ("chapter", "segment_ids", "stage", "node", "rejected")}
                           for item in job.live["working"] if str(Path(item["work"]).resolve()) == work]
                seq = job.live["seq"]
                run = next((item["surface_id"] for item in job.surfaces if item["kind"] == "run"), None)
                view = dict(job.view or {})
            if job.state == "stopping":
                words = "The render of this book is stopping"
            elif view.get("running", True):
                words = ("This book stopped with failures; the render's Errors say why" if book_state == "failed"
                         else "This book waits for its turn in the render" if book_state == "queued"
                         else "This book is rendering")
            elif view.get("state") == "finished":
                words = "The render finished; rejected takes wait for you to judge them"
            else:
                words = "The render stopped and waits for you: its failures can be repaired or run again"
            return {"job_id": job.id, "title": job.title, "state": job.state, "words": words, "run_surface": run,
                    "chapters": chapters, "takes": takes, "seq": seq, "working": working, "failed": failed}
        return None

    def _check_beside(self, job):
        """Refuse ``job`` while another holds the model it needs or changes its series (call holding the lock).

        A view is never refused here: opening one loads nothing and saves nothing."""
        if job.is_view:
            return
        running = [other for other in self.jobs.values() if other.running and other is not job and not other.held]
        if job.loads_model:
            for other in running:
                if other.has_model:
                    raise InTheWay(self._model_words(other) + " Start this once it ends.", other)
        if not job.writes or not job.books:
            return
        chains = {self._chain(path) for _, path in job.books[:1]}
        for other in running:
            if not other.is_view and other.writes and other.books and self._chain(other.books[0][1]) in chains:
                raise InTheWay(f"{other.title} is already changing this series; start this once it ends.", other)

    @staticmethod
    def _model_words(other):
        if other.is_view:
            return f"{other.title} has a speech model loaded; only one command uses one at a time."
        return f"{other.title} is using a Drama 3 model; only one runs at a time."

    # A book's views ---------------------------------------------------------------------------

    def open_view(self, view, book_id):
        """The summary of the job showing ``view`` of a book: the open one, else a new one (``VIEWS``).

        One whose book was saved by something else since it opened is opened again on the saved book, when
        nothing runs in it and nothing would be lost."""
        if view not in VIEWS:
            raise LookupError("No such view")
        key, field = VIEWS[view]
        path = self._shared_voices() if view == "cast" and book_id == SHARED_VOICES else self._book(book_id)[1]
        with self.lock:
            opening = self.opening.setdefault((key, book_id), threading.Lock())
        with opening:
            # The accent plan is the open cast's (``Worker.accents_beside``), unless ``accents BOOK`` itself runs.
            job = (self._open_job("renderer:accents", path) if view == "accents" else None) or self._open_job(key, path)
            if job is not None and job.state != "stopping" and job.stamp != _saved_state(path):
                self._close_idle(job)
            if job is not None and job.state == "stopping":
                # Two of one screen would answer for each other: the closing one ends first.
                job.done.wait(CLOSE_SECONDS)
            if job is None or not job.running:
                job = self.get(self.start(key, {field: book_id})["job_id"])
                self._sweep_later()
            job.seen = time.monotonic()
            return job.summary()

    def _open_job(self, key, path):
        path, kind = Path(path).resolve(), _VIEW_OF.get(key)
        return next((job for job in list(self.jobs.values()) if job.view_kind == kind and job.is_view and job.running
                     and job.books and Path(job.books[0][1]).resolve() == path), None)

    def _standing(self, job, operation="standing"):
        """What an open view is doing (``Worker.standing``); one that does not answer counts as working."""
        try:
            return self.call(job, {"operation": operation}, seconds=10)["result"]
        except (LookupError, ValueError):
            return {"running": [] if not job.running else ["opening"], "unsaved": False, "open": False,
                    "closed": not job.running}

    def _close_idle(self, job):
        """Close an open view with nothing running and nothing to lose; whether it has ended."""
        if not self._standing(job, "close_idle")["closed"]:
            return False
        with job.lock:
            if job.running:
                job.state = "stopping"
        return job.done.wait(CLOSE_SECONDS)

    def _make_room(self, job):
        """Before a command starts: close idle views holding the model it needs; refuse beside a view at work."""
        if job.is_view:
            return
        views = [other for other in list(self.jobs.values()) if other.running and other.is_view]
        if job.loads_model:
            for other in views:
                if other.has_model and not self._close_idle(other):
                    self._refuse_for(other, self._model_words(other))
        if job.writes and job.books:
            chain = self._chain(job.books[0][1])
            for other in views:
                if other.running and other.writes and other.books and self._chain(other.books[0][1]) == chain:
                    running = [label for label in self._standing(other)["running"] if label != "opening"]
                    if running:
                        raise InTheWay(f"{other.title} is still working ({running[0]}); start this once it is done.",
                                       other)

    def _refuse_for(self, other, words):
        standing = self._standing(other)
        if standing["running"]:
            raise InTheWay(f"{words} It is still working ({standing['running'][0]}); start this once it is done.",
                           other)
        raise InTheWay(f"{words} Something there is not finished (an open dialog or unsaved changes): finish or "
                       "close it first.", other)

    def _claim(self, job, message):
        """A view's work is about to load a speech model, or a held render to run again: the one model place (and,
        for the render, its series), or why not."""
        if not job.is_view:
            words = None
            try:
                self._make_room(job)
                with self.lock:
                    self._check_beside(job)
                    job.resuming = True
            except forms.FormError as error:
                words = str(error)
            job.conn.send({"type": "claimed", "id": message.get("id"), "ok": words is None, "error": words})
            return
        others = [other for other in list(self.jobs.values()) if other is not job and other.running and not other.held]
        for other in others:
            if other.is_view and other.has_model:
                self._close_idle(other)
        with self.lock:
            other = next((other for other in others if other.running and other.has_model), None)
            if other is None:
                job.has_model = True
        words = None if other is None else f"{self._model_words(other)} Try again once it has ended or is closed."
        job.conn.send({"type": "claimed", "id": message.get("id"), "ok": other is None, "error": words})

    def _sweep_later(self):
        """Views no page has shown for a while are closed when idle, so their processes do not pile up."""
        minutes = self.settings.idle_render_minutes
        with self.lock:
            if not minutes or self._sweeper is not None:
                return
            self._sweeper = threading.Thread(target=self._sweep, args=(minutes * 60,), name="web-views", daemon=True)
            self._sweeper.start()

    def _sweep(self, idle, every=30.0):
        while True:
            time.sleep(every)
            self.close_unseen(idle)

    def close_unseen(self, idle):
        for job in list(self.jobs.values()):
            if job.is_view and job.state == "running" and time.monotonic() - job.seen > idle:
                self._close_idle(job)

    def _launch(self, job, reserved):
        if job.is_view and job.books:
            job.stamp = _saved_state(job.books[0][1])
        start = {"type": "start", "job_id": job.id, "cli": job.cli, "argv": job.argv,
                 "config": str(self.settings.config_path), "idle_minutes": self.settings.idle_render_minutes,
                 "library_books": self._other_books(job) if job.layout == "render" else []}
        try:
            job.conn, job.process = self.spawn(start, job.folder)
        except OSError as error:
            self._end(job, {"status": 1, "words": "failed", "closing": [f"The job could not start: {error}"]}, reserved)
            return
        job.pid = getattr(job.process, "pid", None)
        job.state = "running"
        threading.Thread(target=self._read, args=(job, reserved), name=f"web-job-{job.id}", daemon=True).start()

    # Messages from a worker -----------------------------------------------------------------

    def _read(self, job, reserved):
        result = None
        while True:
            message = job.conn.receive()
            if message is None:
                break
            kind = message.get("type")
            with job.lock:
                if kind == "hello":
                    job.pid = message.get("pid") or job.pid
                elif kind == "logs":
                    job.logs.extend(self.shown(message.get("items") or []))
                elif kind == "view":
                    job.view = self.shown(message.get("view") or {})
                    if job.view.get("running") is not False:
                        job.resuming = False
                    elif job.layout == "render" and job.state == "stopping":
                        job.state = "running"   # it has stopped, and stays open for the person (``held``)
                    if job.view.get("stopping") and job.view.get("running") and job.state == "running":
                        job.state = "stopping"  # stopped from the run view, or in its terminal
                elif kind == "question":
                    job.questions[message["id"]] = self.shown(self._question(message))
                elif kind == "question_withdrawn":
                    job.questions.pop(message.get("id"), None)
                elif kind == "result":
                    result = message
                elif kind == "reply":
                    waiting = job.calls.pop(message.get("call"), None)
                    if waiting is not None:
                        waiting["reply"] = message
                        waiting["event"].set()
                    continue
            if kind == "event":
                data = self.shown(self.audio_urls(message.get("data") or {}))
                self.hub.publish(message.get("kind"), data)
                continue
            if kind == "notice":
                with job.lock:
                    job.notice_seq += 1
                    job.notices.append({"seq": job.notice_seq, "text": self.shown(str(message.get("text") or "")),
                                        "severity": message.get("severity") or "info"})
            if kind == "live":
                with job.lock:
                    for take in message.get("takes") or []:
                        job.live["seq"] += 1
                        job.live["takes"].setdefault(str(Path(take["work"]).resolve()), {})[take["segment_id"]] = {
                            "chapter": take.get("chapter"), "audio": self.audio_urls(take.get("audio")),
                            "seq": job.live["seq"]}
                    job.live["books"] = message.get("books") or {}
                    job.live["working"] = message.get("working") or []
                self._note_books(job, [entry.get("key") for entry in (message.get("books") or {}).values()])
                self.hub.publish("live_changed", {"job_id": job.id,
                                                  "books": [book for book, _ in job.books if book]})
            if kind == "surface":
                self._surface(job, message)
                continue
            if kind == "claim":
                # On its own thread: making room asks other workers, and this one's messages keep coming.
                threading.Thread(target=self._claim, args=(job, message), daemon=True).start()
                continue
            if kind == "surface_closed":
                was = next((item["kind"] for item in job.surfaces
                            if item["surface_id"] == message.get("surface_id")), None)
                if job.is_view and was in SCREENS and job.books:
                    # The command may open its screen again, on the book as it is saved now (after a merge).
                    job.stamp = _saved_state(job.books[0][1])
                self._close_surface(job, message.get("surface_id"))
            self._changed(job)
        process = job.process
        if process is not None:
            try:
                process.wait(timeout=10)
            except Exception:  # noqa: BLE001 - a worker that does not end is left to its own stop
                pass
        if result is None:
            code = getattr(process, "returncode", None)
            result = {"status": code if isinstance(code, int) else 1, "words": "ended without a result",
                      "closing": ["The job's process ended without saying how; its book may need its last command "
                                  "run again."]}
            if job.outside:
                self._passed[job.link_id] = time.monotonic() + AGAIN_SECONDS
                result.update(words="no longer followed", resumable=False, closing=[
                    "The connection to this render ended without a result: its terminal was closed or killed, or it "
                    "stopped answering. If it still runs, it is shown again here by itself."])
        if job.outside:
            job.conn.close(flush_seconds=0)
        self._end(job, result, reserved)

    def _question(self, message):
        from ..rerun_questions import CHOICES, LATER, question_blocks
        kind = message.get("kind")
        view = message.get("view")
        question = {"id": message["id"], "kind": kind, "asked": time.time()}
        if kind == "speaker":
            from .flows import speaker_shape
            # The speaker screen's own choices in a command (``speaker_tui.SpeakerScreen``); going back to the
            # previous passage is a menu row of its own when the view has one.
            question.update(speaker_shape(view, ("more", "together", "new", "skip", "stop")))
        elif kind == "prompt":
            question.update(view=view)
        elif kind == "listen":
            question.update(audio=self.audio_urls(view["audio"]))
        elif kind == "choice":
            # Drawn as a flow's choice list (FlowDialog); an option's ID is its index.
            question.update(ask={"kind": "choice", "ask_id": message["id"], "title": view["title"],
                                 "help": view.get("help", ""), "error": None, "filterable": True,
                                 "filter": view.get("filter", ""),
                                 "options": [{"id": str(index), "label": row["label"], "detail": row.get("detail", ""),
                                              "disabled": bool(row.get("disabled"))}
                                             for index, row in enumerate(view["options"])]})
        elif kind in CHOICES:
            question.update(title=view.get("title", ""), blocks=question_blocks(kind, view),
                            choices=[{"letter": letter, "label": label, "primary": variant == "primary"}
                                     for letter, label, variant in CHOICES[kind]],
                            later=LATER[kind][0], later_words=LATER[kind][1])
        return question

    def _surface(self, job, message):
        surface_id = message.get("surface_id")
        if not isinstance(surface_id, str):
            return
        with self.lock:
            surface = self.surfaces.get(surface_id)
            if surface is None:
                surface = self.surfaces[surface_id] = JobSurface(self, job, surface_id, message.get("kind"),
                                                                self.shown(self.audio_urls(message.get("snapshot"))))
                with job.lock:
                    job.surfaces.append({"surface_id": surface_id, "kind": message.get("kind")})
            else:
                surface.latest = self.shown(self.audio_urls(message.get("snapshot")))
        self.hub.publish("surface_changed", {"surface_id": surface_id, "version": (surface.latest or {}).get("version")})
        self._changed(job)

    def _close_surface(self, job, surface_id):
        with self.lock:
            self.surfaces.pop(surface_id, None)
        with job.lock:
            job.surfaces = [item for item in job.surfaces if item["surface_id"] != surface_id]

    def _end(self, job, result, reserved):
        with job.lock:
            job.again = result.get("again") if isinstance(result.get("again"), list) else None
            job.resumable = result.get("resumable", True) is not False
            job.status = result.get("status")
            job.words = result.get("words") or ""
            job.closing = self.shown(list(result.get("closing") or []))
            job.state = "stopped" if job.status == 130 else "finished" if job.status == 0 else (
                "needs you" if job.words == "needs your decision" else "failed")
            job.ended = time.time()
            job.questions.clear()
            outputs = job.folder / "outputs"
            job.outputs = sorted(item.name for item in outputs.iterdir() if item.is_file()) if outputs.is_dir() else []
            for waiting in job.calls.values():
                waiting["event"].set()
        for item in list(job.surfaces):
            self._close_surface(job, item["surface_id"])
        with self.lock:
            self.reserved.difference_update(reserved)
        if job.folder.is_dir():
            _write_private(job.folder / "result.json", {"status": job.status, "words": job.words,
                                                       "closing": job.closing, "ended": job.ended})
        job.has_model = False
        job.done.set()
        if job.then is not None and job.status == 0:
            self._start_next(job)
        self._changed(job)

    def _start_next(self, job):
        key, fields = job.then
        try:
            started = self.start(key, fields)
        except (forms.FormError, LookupError, ValueError) as error:
            with job.lock:
                job.closing.append(f"The next step ({key.split(':', 1)[-1]}) did not start: {self.safe(error)}")
            return
        with job.lock:
            job.next_job = started.get("job_id")

    def _changed(self, job):
        job.counter += 1
        self.hub.publish("job_changed", {"job_id": job.id, "state": job.state, "counter": job.counter})

    # What the page asks ---------------------------------------------------------------------

    def get(self, job_id):
        job = self.jobs.get(job_id)
        if job is None:
            raise LookupError("No such job")
        return job

    def list(self):
        self.follow_renders()
        return [job.summary() for job in sorted(self.jobs.values(), key=lambda item: -item.started)]

    def answer(self, job_id, question_id, answer, request_id=None):
        job = self.get(job_id)
        key = f"{question_id}:{request_id}"
        with job.lock:
            if request_id and key in job.answered:
                return job.answered[key]
            question = job.questions.get(question_id)
            if question is None:
                raise ValueError("This question was already answered")
            _check_answer(question, answer)
            job.questions.pop(question_id)
            response = {"ok": True}
            if request_id:
                job.answered[key] = response
        job.conn.send({"type": "answer", "id": question_id, "answer": answer})
        self._changed(job)
        return response

    def again(self, job_id, request_id=None):
        """Run an ended job's command again (the run shell's R): resuming it where it stopped, as its own new job.

        Its argv may differ from the first only by the resume option the command itself printed (``--resume=RUN_ID``
        before the positionals; a queue's unfinished books); anything else is refused."""
        with self.lock:
            if request_id and request_id in self.started:
                return self.started[request_id]
        old = self.get(job_id)
        if old.running or not old.resumable:
            raise forms.FormError("Only a job that has ended without finishing can be run again")
        spec = self.catalog()[old.key]
        argv = list(old.again or old.argv)
        args = self._same_command(spec, old.argv, argv)
        shell = self._module(spec.cli).shell_spec(args, argv)
        job_id = tokens.token_urlsafe(9)
        job = Job(job_id, spec, argv, shell, old.books, self.folder / job_id)
        job.fields = old.fields
        self._make_room(job)
        with self.lock:
            self._check_beside(job)
            self.jobs[job_id] = job
        for each in (self.folder.parent, self.folder, job.folder):
            _private_dir(each)
        _write_private(job.folder / "job.json", {"job_id": job_id, "cli": spec.cli, "argv": argv, "again": old.id,
                                                 "started": job.started, "code": _code_version()})
        self._launch(job, [])
        summary = job.summary()
        if request_id:
            with self.lock:
                self.started[request_id] = summary
        self._changed(job)
        return summary

    def _same_command(self, spec, first, again):
        """``again`` parsed, when it is ``first`` but for its resume option and the books it names."""
        parser = forms.parsers()[spec.cli]
        try:
            before, after = forms._parse(parser, first), forms._parse(parser, again)
        except forms._ParseError as error:
            raise forms.FormError(str(error)) from None
        books = {"bundles", "directories", "bundle", "directory"}
        for name, value in vars(after).items():
            if name == "resume" or name in books:
                continue
            if getattr(before, name, None) != value:
                raise forms.FormError("Running it again would change the command")
        for name in books & set(vars(after)):
            chosen = getattr(after, name)
            first_books = getattr(before, name)
            if isinstance(chosen, list) and not set(map(str, chosen)) <= set(map(str, first_books or [])):
                raise forms.FormError("Running it again would change the command")
            if not isinstance(chosen, list) and str(chosen) != str(first_books):
                raise forms.FormError("Running it again would change the command")
        return after

    def stop(self, job_id, *, now=False):
        job = self.get(job_id)
        if job.running and job.conn is not None:
            if not now and job.state == "stopping":
                return job.summary()
            if job.outside and job.view.get("running") is False:
                raise forms.FormError("This render has ended; its terminal closes it (q there).")
            job.state = "stopping"
            job.conn.send({"type": "stop_now" if now else "stop"})
            self._changed(job)
        return job.summary()

    def output(self, job_id, name):
        job = self.get(job_id)
        if name not in job.outputs:
            raise LookupError("No such file")
        return job.folder / "outputs" / name

    # Calls to a worker's hosted surface -------------------------------------------------------

    def call(self, job, message, seconds=CALL_SECONDS):
        if not job.running or job.conn is None:
            raise LookupError("The job has ended")
        call_id = tokens.token_urlsafe(8)
        waiting = {"event": threading.Event(), "reply": None}
        with job.lock:
            job.calls[call_id] = waiting
        job.conn.send({"type": "call", "call": call_id, **message})
        if not waiting["event"].wait(seconds) or waiting["reply"] is None:
            with job.lock:
                job.calls.pop(call_id, None)
            raise LookupError("The job did not answer")
        reply = waiting["reply"]
        if reply.get("ok"):
            return reply
        if reply.get("refresh"):
            from .flows import Refresh
            raise Refresh()
        if reply.get("status") == 404:
            raise LookupError(reply.get("error") or "Not found")
        raise ValueError(reply.get("error") or "Refused")

    def surface(self, surface_id):
        surface = self.surfaces.get(surface_id)
        if surface is None:
            raise LookupError("That view has closed")
        return surface

    def flow_surface(self, flow_id):
        return self.flow_owners.get(flow_id)

    # Ending -----------------------------------------------------------------------------------

    def busy(self):
        return [job.title for job in self.jobs.values() if job.running and not job.outside]

    def shutdown(self, *, now=False):
        """Ask every running job to stop (at safe boundaries, or ``now``); their sockets close with the server.
        A render in a terminal goes on without this server."""
        self._looked = float("inf")
        for job in list(self.jobs.values()):
            if job.running and job.outside:
                job.conn.close(flush_seconds=0)
            elif job.running and job.conn is not None:
                job.conn.send({"type": "stop_now" if now else "stop"})


def _check_answer(question, answer):
    kind = question["kind"]
    if kind == "prompt":
        if answer is not None and (not isinstance(answer, str) or len(answer) > 10000):
            raise ValueError("Type an answer")
    elif kind == "listen":
        if answer not in {"finished", "stopped", "failed"}:
            raise ValueError("Say how the audio ended")
    elif kind == "choice":
        if answer not in {option["id"] for option in question["ask"]["options"] if not option["disabled"]}:
            raise ValueError("Choose one of the options")
    elif kind == "speaker":
        if not isinstance(answer, dict) or answer.get("action") not in {
                "assign", "new", "skip", "stop", "back", "more", "unresolved"}:
            raise ValueError("Choose who speaks")
        if answer["action"] == "assign" and not (isinstance(answer.get("roles"), list) and answer["roles"]
                                                 and all(isinstance(role, str) for role in answer["roles"])):
            raise ValueError("Choose voices from the list")
        if answer["action"] == "new" and not all(isinstance(answer.get(key), str) and answer[key].strip()
                                                 for key in ("name", "description")):
            raise ValueError("A new character needs a name and a voice description")
    else:
        letters = {choice["letter"] for choice in question.get("choices", [])}
        if answer not in letters:
            raise ValueError("Choose one of the answers")


def _saved_state(path):
    """The book's saved analysis as it is now (its manifest's size and time), or None."""
    try:
        found = (Path(path) / "manifest.json").stat()
        return (found.st_mtime_ns, found.st_size)
    except OSError:
        return None


def _code_version():
    try:
        root = Path(__file__).resolve().parents[2]
        head = (root / ".git" / "HEAD")
        return head.read_text(encoding="utf-8").strip()[:200] if head.is_file() else ""
    except OSError:
        return ""


def _worker_environment():
    """The server's environment, importing this same package first (a worker runs the server's code)."""
    environment = dict(os.environ)
    package_root = str(Path(__file__).resolve().parents[2])
    environment["PYTHONPATH"] = os.pathsep.join(filter(None, [package_root, environment.get("PYTHONPATH", "")]))
    return environment


def spawn_worker(start, folder):
    """Start ``python -m epub_tts_narrator.web.worker`` over one end of a socket pair; ``(connection, process)``."""
    _private_dir(folder)
    parent, child = socket.socketpair()
    log = os.open(folder / "worker.log", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        process = subprocess.Popen(
            [sys.executable, "-m", "epub_tts_narrator.web.worker", "--fd", str(child.fileno())],
            pass_fds=(child.fileno(),), stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True,
            cwd=str(Path(start["config"]).parent), env=_worker_environment())
    finally:
        os.close(log)
        child.close()
    conn = Connection(parent)
    conn.send(start)
    return conn, process
