"""Coordinate pending profile refreshes with book generation entry points."""

from contextlib import contextmanager
from pathlib import Path
import shlex
import sys

from .voice_profile_state import LOCKNAME, read_state


_SAID = set()  # books whose unfinished refresh this process has mentioned


def require_valid_profiles(directory):
    """Refuse while a running program refreshes the voice profiles of ``directory`` or a book it continues.

    A refresh that was started and stopped changes nothing until it publishes, so the saved profiles are whole
    and used; it is only mentioned, with the command that finishes it."""
    from .analysis_directory import _continuation_entry, _saved_manifest, continuation_directories
    current, chain = Path(directory).resolve(), []
    while current not in chain:
        chain.append(current)
        _require_ready(current)
        link = _continuation_entry(_saved_manifest(current))
        if link is None:
            break
        current = (current / link["path"]).resolve()
    else:
        raise ValueError("Cycle in voice profile refresh continuation chain")
    continuation_directories(directory)


def _require_ready(directory):
    from .analysis_revision import BookBusy
    from .renderer.run_locks import directory_lock_status
    directory = Path(directory)
    if directory_lock_status(directory / LOCKNAME):
        raise BookBusy(f"Another running program is saving this book or refreshing its voice profiles: {directory}. "
                       "Let it finish, then rerun.")
    if (state := read_state(directory)) is not None and directory not in _SAID:
        _SAID.add(directory)
        command = state.get("resume_command")
        if not isinstance(command, str):
            command = f"epub-tts-narrator refresh-voice-profiles {shlex.quote(str(directory))}"
        print(f"A refresh of the voice profiles in {directory} was started and not finished; the saved profiles are "
              f"used as they are. To finish it: {command}", file=sys.stderr)


@contextmanager
def refresh_locks(directory, *, renders_in_chain=True):
    """Hold the chain's refresh locks; refuse while a book in it is rendered, cast or saved.

    ``renders_in_chain=False`` (a change to ``directory`` alone, which only relinks the others) refuses
    only a render of ``directory`` itself; a profile refresh of the whole chain keeps every render out.
    """
    from .analysis_directory import continuation_directories
    from .analysis_revision import BookBusy, related_directories, _render_active
    from .renderer.run_locks import acquire_directory_lock, directory_lock_status
    directory = Path(directory).resolve()
    paths = sorted(set(related_directories([directory]) + continuation_directories(directory)))
    locks = []
    try:
        for path in paths:
            try:
                locks.append(acquire_directory_lock(path / LOCKNAME))
            except FileExistsError as exc:
                raise BookBusy(f"Another running program is saving this book or refreshing its voice profiles: {path}. "
                               "Let it finish, then rerun.") from exc
        for path in paths:
            # Every lock is probed through its lease: a bare existence check would keep
            # blocking on a lock whose process is provably gone (a casting session that
            # was killed leaves its voice-store lock behind).
            sentinels = [path / "voices" / ".lock", path / ".analysis-update.lock"]
            sentinels.extend((path / "voices").glob("*/.lock"))
            held = [f"{marker}: {reason}" for marker in sentinels
                    if (marker.exists() or marker.is_symlink()) and (reason := directory_lock_status(marker))]
            # A change to this book alone only relinks the others (see reserve_revision_scope).
            if (renders_in_chain or path == directory) and (reason := _render_active(path)):
                held.insert(0, reason)
            if held:
                raise BookBusy(f"Rendering, casting, or analysis revision is active in the refresh chain: {path} "
                                 f"({'; '.join(held)}). Let it finish, then rerun.")
        yield
    finally:
        for lock in reversed(locks):
            lock.rmdir()
