"""Locks a killed program can never leave held.

A stable sibling file carries an OS lease, which the kernel frees the moment its
holder ends, however it ends. The lock directory only makes the lock visible. A
directory whose lease nobody holds is left over from a program that no longer
runs: whoever takes the lock next clears it, and nobody is ever asked to.
"""

from __future__ import annotations

from contextlib import contextmanager
import errno
import fcntl
import json
import os
from pathlib import Path
import stat
import time
import uuid

from .common import write_json
from .interrupts import defer_force_stop


_OWNER = "owner.json"
_FORMAT = "audiobook-render-directory-lock"
_WRITING = "." + _OWNER  # ``common.write_json``'s half-written files
JUNK = frozenset({".DS_Store"})  # macOS Finder writes it into any folder a person opens


# Another program only looking whether the lock is held (``directory_lock_status``) has it for microseconds.
PROBE_WAITS = (0, 0.005, 0.02)


def _occupied(path):
    return FileExistsError(errno.EEXIST, "Another running program holds this lock", str(path))


def _identity(info):
    return info.st_dev, info.st_ino


def _read_owner(path, lease_info):
    """The owner record of a lock this program holds, or refuse without changing the directory."""
    try:
        info = path.lstat()
        if not stat.S_ISDIR(info.st_mode) or {item.name for item in path.iterdir()} - JUNK != {_OWNER}:
            raise _occupied(path)
        marker = path / _OWNER
        marker_info = marker.lstat()
        if (not stat.S_ISREG(marker_info.st_mode) or marker_info.st_nlink != 1
                or marker_info.st_size > 4096):
            raise _occupied(path)
        owner = json.loads(marker.read_text(encoding="utf-8"))
        expected = {"format", "version", "path", "token", "lease_device", "lease_inode",
                    "directory_device", "directory_inode"}
        if (not isinstance(owner, dict) or set(owner) != expected
                or owner["format"] != _FORMAT or type(owner["version"]) is not int
                or owner["version"] != 1 or owner["path"] != str(path)
                or not isinstance(owner["token"], str) or len(owner["token"]) != 32
                or any(char not in "0123456789abcdef" for char in owner["token"])
                or any(type(owner[key]) is not int for key in
                       ("lease_device", "lease_inode", "directory_device", "directory_inode"))
                or (owner["lease_device"], owner["lease_inode"]) != _identity(lease_info)
                or (owner["directory_device"], owner["directory_inode"]) != _identity(info)):
            raise _occupied(path)
        return owner
    except (OSError, ValueError, UnicodeError):
        raise _occupied(path) from None


def _remove_owned(path, lease_info, owner):
    if _read_owner(path, lease_info) != owner:
        raise _occupied(path)
    _clear_left_behind(path)


def _set_aside(path):
    path.rename(path.with_name(f"{path.name}.set-aside-{uuid.uuid4().hex[:12]}"))


def _open_lease(lease, *, create):
    """The lease file's descriptor and identity. Only a file this program could have made is ever locked."""
    flags = os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK | (os.O_CREAT if create else 0)
    if create and (lease.is_symlink() or lease.is_dir()):
        _set_aside(lease)  # nothing this program makes, so nothing it could be holding
    descriptor = os.open(lease, flags, 0o600)
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise OSError(errno.EEXIST, "not a regular file", str(lease))
        if stat.S_IMODE(info.st_mode) & 0o077:
            os.fchmod(descriptor, 0o600)  # a copied or restored book's lease
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor, info


def directory_lock_status(path: Path) -> str | None:
    """Report why ``path`` counts as a held lock, or None when no running program holds it.

    The kernel decides: every holder keeps the lease file locked for as long as it lives, whatever the lock
    directory looks like. So a directory without its lease held (a killed program's, half made or half removed,
    copied with its book, or an older version's plain one) is only left over, and the next program that takes
    the lock clears it. The probe itself is read-only: it never removes a lock directory or a lease file, and
    never keeps the lease locked.
    """
    path = Path(path).absolute()
    lease = path.with_name(path.name + ".lease")
    try:
        # Never O_CREAT: the probe leaves nothing behind. A holder makes its lease before its directory.
        descriptor, lease_info = _open_lease(lease, create=False)
    except FileNotFoundError:
        return None
    except OSError:
        if lease.is_symlink() or not lease.is_file():
            return None  # never a lease of this program: nobody holds it
        return f"its lease file cannot be opened (check its permissions): {lease}"
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_SH | fcntl.LOCK_NB)  # shared: two probes never see each other
        except OSError:
            return "a live process holds its kernel lease; finish or stop that program first"
        try:
            current = lease.lstat()
        except FileNotFoundError:
            return None
        if _identity(current) != _identity(lease_info):
            return "another program is taking it at this moment"
        return None
    finally:
        os.close(descriptor)


def _ours(name):
    """A file a lock directory may hold: the owner record, its half-written copy, or macOS Finder's own file."""
    return name == _OWNER or name.startswith(_WRITING) or name in JUNK


def _clear_left_behind(path):
    """Clear what a program that no longer runs left at ``path``; the caller holds the lease.

    What this program makes is removed. Anything else is moved beside it under a new name, never deleted, and
    never a reason to stop.
    """
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    if stat.S_ISREG(info.st_mode) and not info.st_size:
        path.unlink()  # an older version's plain lock file
        return
    if stat.S_ISDIR(info.st_mode):
        items = list(path.iterdir())
        if all(_ours(item.name) and stat.S_ISREG(item.lstat().st_mode) for item in items):
            for item in items:
                item.unlink()
            path.rmdir()
            return
    _set_aside(path)


class DirectoryLock:
    """Path-like ownership handle; rmdir() releases both sentinel and lease."""

    def __init__(self, path, descriptor, lease_info, owner):
        self.path = path
        self._descriptor = descriptor
        self._lease_info = lease_info
        self._owner = owner

    def __fspath__(self):
        return os.fspath(self.path)

    def __str__(self):
        return str(self.path)

    def __getattr__(self, name):
        return getattr(self.path, name)

    def rmdir(self):
        if self._descriptor is None:
            return
        with defer_force_stop():
            descriptor, self._descriptor = self._descriptor, None
            try:
                _remove_owned(self.path, self._lease_info, self._owner)
            finally:
                os.close(descriptor)

    def still_owns(self, path) -> bool:
        """True while this open handle exclusively owns the exact lock at ``path``.

        Proves the lease descriptor is still open (not released), the lease file
        on disk is still the inode this handle flocked, and the marked directory
        still carries this handle's ownership record unchanged. Read-only: it
        never acquires, releases, creates, or removes anything, so a caller
        holding a reservation can reverify it without disturbing ownership.
        """
        if self._descriptor is None:
            return False
        path = Path(path).absolute()
        if self.path != path:
            return False
        try:
            open_info = os.fstat(self._descriptor)
            if not stat.S_ISREG(open_info.st_mode) or _identity(open_info) != _identity(self._lease_info):
                return False
            current = path.with_name(path.name + ".lease").lstat()
            if not stat.S_ISREG(current.st_mode) or _identity(current) != _identity(self._lease_info):
                return False
            return _read_owner(path, self._lease_info) == self._owner
        except (OSError, FileExistsError):
            return False


def acquire_directory_lock(path: Path) -> DirectoryLock:
    """Take a directory lock; refused only while a running program holds its lease.

    Whatever a program that no longer runs left at ``path`` is cleared first
    (``_clear_left_behind``). The lease inode is never removed or replaced:
    unlinking it could allow a new process to lock a different inode while an
    existing owner still writes. Explicit force-stop signals are deferred only
    across marker publication and removal.
    """
    path = Path(path).absolute()
    lease = path.with_name(path.name + ".lease")
    descriptor = None
    try:
        try:
            descriptor, lease_info = _open_lease(lease, create=True)
            for delay in PROBE_WAITS:
                time.sleep(delay)
                try:
                    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if delay == PROBE_WAITS[-1]:
                        raise
            current = lease.lstat()
            if not stat.S_ISREG(current.st_mode) or _identity(current) != _identity(lease_info):
                raise _occupied(path)
        except OSError as exc:
            if exc.errno in (errno.EEXIST, errno.ELOOP, errno.EAGAIN, errno.EACCES,
                             errno.ENXIO, errno.EISDIR, errno.ENOTDIR):
                raise _occupied(path) from None
            raise
        with defer_force_stop():
            _clear_left_behind(path)
            path.mkdir(mode=0o700)
            info = path.lstat()
            owner = {"format": _FORMAT, "version": 1, "path": str(path), "token": uuid.uuid4().hex,
                     "lease_device": lease_info.st_dev, "lease_inode": lease_info.st_ino,
                     "directory_device": info.st_dev, "directory_inode": info.st_ino}
            try:
                write_json(path / _OWNER, owner)
            except BaseException:
                if _identity(path.lstat()) == _identity(info):
                    _clear_left_behind(path)
                raise
            result = DirectoryLock(path, descriptor, lease_info, owner)
            descriptor = None
            return result
    finally:
        if descriptor is not None:
            os.close(descriptor)


# A short wait for a lock another person's command holds only while it saves one small file.
BRIEF_WAITS = (0, 0.05, 0.1, 0.2, 0.4, 0.8)


def acquire_briefly(path, waits=BRIEF_WAITS):
    """``acquire_directory_lock`` tried once after each delay in ``waits``: a lock another program holds only
    for a moment (a check that nothing renders before a take changes) never makes this fail; one held longer
    raises the last ``FileExistsError`` about 1.5 s later (WEB_DESIGN.md "Locks")."""
    failure = None
    for delay in waits:
        if delay:
            time.sleep(delay)
        try:
            return acquire_directory_lock(path)
        except FileExistsError as exc:
            failure = exc
    raise failure


@contextmanager
def holding(path, *, busy=None, waits=(0,)):
    """Hold the recoverable lock at ``path`` for the block, then release it.

    Tries once after each delay in ``waits`` (``BRIEF_WAITS`` for a lock held
    only across a small save). A lock a running program still holds raises
    ``ValueError(busy)`` with ``busy``, else the ``FileExistsError``. Every
    sidecar save that excludes concurrent writers takes its lock here, never
    with a bare ``mkdir``.
    """
    lock = failure = None
    for delay in waits:
        if delay:
            time.sleep(delay)
        try:
            lock = acquire_directory_lock(path)
            break
        except FileExistsError as exc:
            failure = exc
    if lock is None:
        if busy is not None:
            raise ValueError(busy) from None
        raise failure
    try:
        yield lock
    finally:
        lock.rmdir()
