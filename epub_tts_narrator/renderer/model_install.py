"""Install one of ``local_designers``' models: its files and its own Python environment, at their pinned versions.

``install`` puts in place whatever ``local_designers.missing`` says a model
needs. ``serve`` runs it in a process of its own for each missing model
(``model_downloads``; this module's ``main``), and
``scripts/setup_zonos3_mini.py`` calls it directly. It loads no model.

Model files come from Hugging Face with the standard library, not its own
downloader, which starts a file again from nothing when it was interrupted; the
largest here is 8.5 GB. A file grows in ``FOLDER/.cache/epub-tts-narrator``, is
continued from where it stopped, and is moved to its place only when its
checksum is the published one. The record Hugging Face's downloader would write
is written too, so both find the same files, and a voice names the same model
(``local_designers._model_files``), whichever downloaded them.

What is half made is marked (``local_designers.unfinished``) and does not count
as installed until it is whole. A folder with files that something else put
there is never filled or replaced.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import errno
from fnmatch import fnmatch
import hashlib
import http.client
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .local_designers import (
    ROOT, _environment, _environment_ready, _missing_files, _present, _python, _site_packages, estimated_gb, missing, spec_of, unfinished,
)

HUB = "https://huggingface.co"
FILES_AT_ONCE = 4
CHUNK = 1 << 20
TIMEOUT = 60
TRIES, TRY_AGAIN_SECONDS = 6, 5.0   # connection problems in a row, without a byte in between, before a file fails
MADE_HERE = ".made-by-epub-tts-narrator"
ENVIRONMENT_GB = 2                  # room for a Python environment, with some to spare
SPARE_GB = 10                       # disk space always left free
GB = 10 ** 9
DISK_PROBLEMS = (errno.ENOSPC, errno.EACCES, errno.EPERM, errno.EROFS)


class InstallError(RuntimeError):
    """It could not be installed; what was downloaded is kept. ``again``: trying later may help by itself."""

    def __init__(self, message, *, again=False):
        super().__init__(message)
        self.again = again


# From Hugging Face ------------------------------------------------------------


class _Redirects(HTTPRedirectHandler):
    """The files are on another host than the list: the token is for the first one only."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        old, new = urlsplit(req.full_url), urlsplit(newurl)
        if old.scheme == "https" and new.scheme != "https":
            raise HTTPError(newurl, code, "Refused to leave https", headers, fp)
        request = super().redirect_request(req, fp, code, msg, headers, newurl)
        if request is not None and old.netloc != new.netloc:
            request.remove_header("Authorization")
        return request


_OPENER = build_opener(_Redirects())


def _open(url, token, *, start=0):
    request = Request(url, headers={"User-Agent": "epub-tts-narrator", "Accept-Encoding": "identity"})
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    if start:
        request.add_header("Range", f"bytes={start}-")
    return _OPENER.open(request, timeout=TIMEOUT)


def _refused(exc, repo):
    words = {401: "it needs an account's token ([huggingface] api_key)", 403: "access to it was refused",
             404: "the pinned version is no longer there"}.get(exc.code)
    return InstallError(f"{repo}: {words or f'Hugging Face answered HTTP {exc.code}'}", again=words is None)


def _patiently(attempt, *, stop, moved=lambda: 0):
    """``attempt()``, again after a connection problem; gives up after ``TRIES`` in a row without progress."""
    failures, seen = 0, moved()
    while True:
        try:
            return attempt()
        except HTTPError as exc:
            exc.close()
            if exc.code not in (408, 416, 425, 429) and exc.code < 500:
                raise
            problem = exc
        except (URLError, OSError, http.client.HTTPException) as exc:
            if isinstance(exc, OSError) and exc.errno in DISK_PROBLEMS:
                raise
            problem = exc
        failures, seen = (1 if moved() != seen else failures + 1), moved()
        if failures >= TRIES:
            raise problem
        if stop.wait(TRY_AGAIN_SECONDS * failures):
            raise InstallError("Stopped", again=True)


class _File:
    """One file of a model: where it comes from, where it goes, and how it is known to be right."""

    def __init__(self, part, folder, name, size, etag):
        self.part, self.folder, self.etag, self.size = part, folder, etag, size
        self.remote = f"{part.remote}/{name}" if part.remote else name
        self.target = folder / name
        self.partial = folder / ".cache/epub-tts-narrator" / f"{name.replace('/', '__')}.{etag[:16]}.partial"
        # Hugging Face's own record of a download (``_local_folder.py``): commit, etag, time.
        self.record = None if part.checksums else folder / ".cache/huggingface/download" / f"{name}.metadata"

    def right(self, path):
        """Whether ``path`` is this file, byte for byte: a large file's SHA-256, a small one's git checksum."""
        if not path.is_file() or path.stat().st_size != self.size:
            return False
        checksum = hashlib.sha256() if len(self.etag) == 64 else hashlib.sha1(b"blob %d\0" % self.size)
        with open(path, "rb") as source:
            while data := source.read(CHUNK * 8):
                checksum.update(data)
        return checksum.hexdigest() == self.etag

    def there(self):
        """Whether it is in place already; one without a record is read and then given one."""
        try:
            if self.record is not None and self.target.stat().st_size == self.size and (
                    self.record.read_text(encoding="utf-8").splitlines()[1] == self.etag):
                return True
        except (OSError, IndexError, ValueError):
            pass
        if not self.right(self.target):
            return False
        self.recorded()
        return True

    def recorded(self):
        if self.record is not None:
            self.record.parent.mkdir(parents=True, exist_ok=True)
            self.record.write_text(f"{self.part.revision}\n{self.etag}\n{time.time()}\n", encoding="utf-8")

    def have(self):
        try:
            return min(self.partial.stat().st_size, self.size)
        except OSError:
            return 0


def _listing(part, folder, token, stop):
    """Every file of ``part``, from Hugging Face's list for its pinned version."""
    url = f"{HUB}/api/models/{part.repo}/revision/{part.revision}?blobs=true"

    def read():
        with _open(url, token) as response:
            return json.loads(response.read(32 * CHUNK))
    try:
        entries = _patiently(read, stop=stop)["siblings"]
        found = {}
        for entry in entries:
            name = entry["rfilename"]
            if part.remote:
                if not name.startswith(part.remote + "/"):
                    continue
                name = name[len(part.remote) + 1:]
            if part.checksums:
                if name not in part.checksums:
                    continue
            elif part.include and not any(fnmatch(name, pattern) for pattern in part.include):
                continue
            path, etag = PurePosixPath(name), (entry.get("lfs") or {}).get("sha256") or entry["blobId"]
            if path.is_absolute() or ".." in path.parts or path.parts[0] == ".cache" or "\\" in name:
                raise ValueError("an unsafe file name")
            etag = part.checksums.get(name, etag)
            if re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", etag) is None or type(entry["size"]) is not int:
                raise ValueError("a file without a checksum")
            found[name] = _File(part, folder, name, entry["size"], etag)
    except HTTPError as exc:
        raise _refused(exc, part.repo) from None
    except (URLError, OSError, http.client.HTTPException) as exc:
        raise InstallError(f"Hugging Face could not be reached ({_reason(exc)})", again=True) from None
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise InstallError(f"{part.repo}: Hugging Face's file list could not be read ({exc})", again=True) from None
    absent = [name for name in part.files if name not in found]
    if absent:
        raise InstallError(f"{part.repo}: the pinned version has no {', '.join(absent)}")
    return list(found.values())


def _reason(exc):
    reason = getattr(exc, "reason", None) or exc
    return str(reason) or type(reason).__name__


def _download(file, token, stop, moved, room):
    """Put one file in place, continuing what is there of it."""
    file.partial.parent.mkdir(parents=True, exist_ok=True)
    url = f"{HUB}/{file.part.repo}/resolve/{file.part.revision}/{quote(file.remote)}"

    def read():
        have = file.have()
        if have >= file.size:
            file.partial.touch()   # an empty file has nothing to fetch
            return
        with _open(url, token, start=have) as response:
            continued = (response.status == 206
                         and response.headers.get("Content-Range", "").startswith(f"bytes {have}-"))
            if have and not continued:
                moved(-have)       # it sends the whole file again
            with open(file.partial, "ab" if continued else "wb") as output:
                while data := response.read(CHUNK):
                    if stop.is_set():
                        raise InstallError("Stopped", again=True)
                    room()
                    output.write(data)
                    moved(len(data))
        if file.have() < file.size:
            raise http.client.IncompleteRead(b"")
    try:
        _patiently(read, stop=stop, moved=file.have)
    except HTTPError as exc:
        raise _refused(exc, file.part.repo) from None
    except (OSError, http.client.HTTPException) as exc:
        if isinstance(exc, OSError) and exc.errno in DISK_PROBLEMS:
            raise
        words = "the connection kept breaking off" if isinstance(exc, http.client.HTTPException) else _reason(exc)
        raise InstallError(f"{file.part.repo}: the download stopped ({words})", again=True) from None
    if not file.right(file.partial):
        moved(-file.have())
        file.partial.unlink()
        raise InstallError(f"{file.target.name} is not the expected file (its checksum differs), so it was not kept",
                           again=True)
    file.target.parent.mkdir(parents=True, exist_ok=True)
    os.replace(file.partial, file.target)
    file.recorded()


# Whose folder it is -----------------------------------------------------------


def _somebody_elses(part, folder):
    """Why ``folder`` may not be filled: files are in it that no download of this version put there."""
    if part.checksums or unfinished(folder).exists() or not folder.exists():
        return None                # each pinned file is checked by itself
    if not folder.is_dir():
        return f"{folder} is not a folder"
    if not any(path.name not in (".DS_Store", ".cache") for path in folder.iterdir()):
        return None
    commits = set()
    for record in (folder / ".cache/huggingface/download").rglob("*.metadata"):
        try:
            commits.add(record.read_text(encoding="utf-8").splitlines()[0])
        except (OSError, ValueError, IndexError):
            pass
    if commits == {part.revision}:
        return None
    return (f"{folder} has files in it that were not downloaded for this version of {part.repo}, so it was left "
            "as it is. Move them away, or name another folder in the configuration")


# The steps ----------------------------------------------------------------------


class _Progress:
    """What ``say`` is told: ``{"step", "done", "total"}``, at most every half second."""

    def __init__(self, say, estimate):
        self._say, self._lock, self._said = say, threading.Lock(), 0.0
        self.step, self.done, self.total = "starting", 0, estimate

    def tell(self, step=None):
        with self._lock:
            self.step, self._said = step or self.step, time.monotonic()
            self._say({"step": self.step, "done": self.done, "total": self.total})

    def moved(self, count):
        with self._lock:
            self.done += count
            due = time.monotonic() - self._said >= 0.5
        if due:
            self.tell()


def _free(folder):
    folder = Path(folder)
    while not folder.exists():
        folder = folder.parent
    return shutil.disk_usage(folder).free


def _run(command, **options):
    """A setup command; its last words are the error."""
    program = shutil.which(str(command[0])) or next(
        (str(path) for path in (Path.home() / ".local/bin" / str(command[0]), Path("/opt/homebrew/bin") / str(command[0]))
         if path.is_file()), None)
    if program is None:
        raise InstallError(f"{command[0]} is not installed on this Mac")
    environment = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "NO_COLOR": "1", **options.pop("env", {})}
    result = subprocess.run([program, *map(str, command[1:])], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE, text=True, errors="replace", env=environment, **options)
    if result.returncode:
        lines = [line.strip() for line in result.stderr.splitlines() if line.strip()]
        raise InstallError(f"{command[0]} failed: {' '.join(lines[-3:])[:400] or 'no message'}", again=True)


def _clone(url, folder):
    """A program's source in ``folder``, which appears only once it is whole."""
    staged = folder.with_name(f".{folder.name}.partial")
    if staged.exists():
        shutil.rmtree(staged)      # an earlier try of ours
    staged.parent.mkdir(parents=True, exist_ok=True)
    _run(["git", "clone", "--quiet", "--filter=blob:none", "--no-checkout", url, staged])
    return staged


def _source(part, folder):
    staged = _clone(part.repo, folder)
    _run(["git", "-C", staged, "checkout", "--quiet", part.revision])
    if folder.exists():
        folder.rmdir()             # empty: ``_somebody_elses`` has looked
    os.replace(staged, folder)


def _packages_into(spec, settings):
    """The model's own Python environment."""
    python, environment = _python(settings), _environment(settings)
    if spec.requirements is None:
        raise InstallError("it needs Python packages of the audiobook renderer itself, which are never changed while "
                           f"it runs: {missing(spec.name, settings)[0][1][0]}")
    mark, ours = unfinished(environment), environment / MADE_HERE
    if (environment.exists() and any(environment.iterdir()) and not mark.exists() and not ours.exists()
            and (not _present(python) or any(any(site.glob("*.dist-info")) for site in _site_packages(python)))):
        commands = "; ".join(missing(spec.name, settings)[0][1])
        raise InstallError(f"{environment} was not made by this program and lacks what the model needs, so it was left "
                           f"as it is. To install it there yourself: {commands}")
    mark.parent.mkdir(parents=True, exist_ok=True)
    mark.touch()
    if not _present(python):
        if environment.exists():
            shutil.rmtree(environment)
        _run(["uv", "venv", "--quiet", "--python", "3.12", environment])
        ours.touch()
    _run(["uv", "pip", "install", "--quiet", "--python", python, "-r", ROOT / spec.requirements])


ZONOS3_MINI_CODE = "https://github.com/Zyphra/ZONOS3-Mini.git"
ZONOS3_MINI_REVISION = "9d9dfaae33f8b8303f22966e7b047fb976f261b2"


def _zonos3_mini(spec, settings):
    """Zyphra's own code (MIT), and its MLX package in an environment beside it, as its lock file pins them."""
    environment = _environment(settings)
    code = environment.parent / "code"
    unfinished(environment).parent.mkdir(parents=True, exist_ok=True)
    unfinished(environment).touch()
    if not (code / ".git").exists():
        os.replace(_clone(ZONOS3_MINI_CODE, code), code)
    _run(["git", "-C", code, "checkout", "--quiet", ZONOS3_MINI_REVISION])
    _run(["git", "-C", code, "submodule", "--quiet", "update", "--init", "third_party/fusealign-multilingual"])
    _run(["uv", "sync", "--quiet", "--locked", "--package", "zonos3-mlx", "--no-dev"], cwd=code,
         env={"UV_PROJECT_ENVIRONMENT": str(environment)})


SETUPS = {"zonos3_mini": _zonos3_mini}


def _copied(files, source):
    """Files copied from the folder ``source`` instead of downloaded, checked in the same way."""
    for file in files:
        file.partial.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / file.target.name, file.partial)
        if not file.right(file.partial):
            file.partial.unlink()
            raise InstallError(f"{file.target.name} is not the expected file (its checksum differs), so it was not kept")


def install(name, settings, *, token=None, say=lambda progress: None, stop=None, files_from=None):
    """Put in place all that model ``name`` still needs; ``InstallError`` says why not.

    ``say`` is told ``{"step", "done", "total"}`` (bytes of model files) as it goes. ``files_from`` copies the
    model files from a folder. Whoever calls this holds ``model_downloads``' lock.
    """
    spec, stop = spec_of(name), stop or threading.Event()
    progress = _Progress(say, int(estimated_gb(spec) * GB))
    progress.tell()
    try:
        weights = [(part, Path(settings[part.setting])) for part in spec.parts]
        weights = [(part, folder) for part, folder in weights if _missing_files(part, folder)]
        for part, folder in weights:
            problem = _somebody_elses(part, folder)
            if problem:
                raise InstallError(problem)
        listed = [(folder, _listing(part, folder, token, stop)) for part, folder in weights if not part.source]
        progress.tell("checking what is here")
        wanted = [file for _folder, files in listed for file in files if not file.there()]
        everything = [file for _folder, files in listed for file in files]
        if everything:
            progress.total = sum(file.size for file in everything)
            progress.done = progress.total - sum(file.size - file.have() for file in wanted)
        ready = _environment_ready(spec, settings)
        # What is needed must fit before anything is begun.
        needs = sum(file.size - file.have() for file in wanted) + (0 if ready else ENVIRONMENT_GB * GB)
        free = _free(weights[0][1] if weights else _environment(settings))
        if needs and free < needs + SPARE_GB * GB:
            raise InstallError(f"not enough free disk space: it needs {max(1, round(needs / GB))} GB more with "
                               f"{SPARE_GB} GB left over, and {free / GB:.0f} GB is free")
        if not ready:
            progress.tell("installing its Python packages")
            SETUPS.get(name, _packages_into)(spec, settings)
            if not _environment_ready(spec, settings, whole=True):
                raise InstallError("its Python environment was installed but lacks what the model needs")
            unfinished(_environment(settings)).unlink(missing_ok=True)
        for part, folder in weights:
            if part.source:
                progress.tell("fetching its program")
                _source(part, folder)
        for folder, files in listed:
            folder.mkdir(parents=True, exist_ok=True)
            unfinished(folder).touch()
        if files_from is not None:
            _copied(wanted, Path(files_from))
        progress.tell("downloading")
        _all(wanted, token, stop, progress)
        for folder, files in listed:
            shutil.rmtree(folder / ".cache/epub-tts-narrator", ignore_errors=True)
            unfinished(folder).unlink(missing_ok=True)
    except OSError as exc:
        words = ("the disk is full" if exc.errno == errno.ENOSPC else str(exc))
        raise InstallError(words, again=False) from None
    left = missing(name, settings)
    if left:
        raise InstallError("it was downloaded but is not whole: " + ", ".join(words for words, _commands in left))


def _all(files, token, stop, progress):
    """Download ``files``, ``FILES_AT_ONCE`` together; the first failure stops the others."""
    ended = threading.Event()
    checked = [0.0]

    def room():
        # Something else may be filling the disk: stop while there is still space for it.
        if time.monotonic() - checked[0] > 5:
            checked[0] = time.monotonic()
            if _free(files[0].folder) < SPARE_GB * GB / 2:
                raise InstallError("the disk is almost full, so the download was stopped")

    class Either:
        """Stopped by the caller or by another file's failure."""
        is_set = staticmethod(lambda: stop.is_set() or ended.is_set())

        @staticmethod
        def wait(seconds):
            deadline = time.monotonic() + seconds
            while not Either.is_set() and time.monotonic() < deadline:
                ended.wait(0.2)
            return Either.is_set()

    def one(file):
        if Either.is_set():
            return None
        try:
            return _download(file, token, Either, progress.moved, room)
        except BaseException:
            ended.set()
            raise
    with ThreadPoolExecutor(FILES_AT_ONCE, thread_name_prefix="model-download") as pool:
        failures = [error for error in [future.exception() for future in [pool.submit(one, file) for file in files]]
                    if error is not None]
    if failures:   # the first real one, not the files that stopped because of it
        raise next((error for error in failures if str(error) != "Stopped"), failures[0])
    progress.tell()


# In a process of its own --------------------------------------------------------


def _say(message):
    sys.stdout.write(json.dumps(message, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main():
    """Install the model named on the first line of standard input (JSON ``{name, settings, token}``).

    Answers JSON lines: progress, then ``{"ok": true}`` or ``{"ok": false, "error", "again"}``. Standard input
    stays open for as long as whoever asked is there: when it closes, this ends, and git or uv with it.
    """
    request = json.loads(sys.stdin.readline())
    try:
        os.nice(10)
    except OSError:
        pass

    def watch():
        while os.read(0, 4096):
            pass
        os.killpg(0, signal.SIGKILL)
    threading.Thread(target=watch, daemon=True, name="model-install-watch").start()
    try:
        install(request["name"], request["settings"], token=request["token"], say=_say)
    except InstallError as exc:
        _say({"ok": False, "error": str(exc), "again": exc.again})
        return
    except Exception as exc:   # said, never a traceback nobody reads
        _say({"ok": False, "error": f"{type(exc).__name__}: {exc}", "again": False})
        return
    _say({"ok": True})


if __name__ == "__main__":
    main()
