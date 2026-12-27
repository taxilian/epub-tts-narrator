"""Decide when a command uses its full-screen terminal UI (stdlib only).

Full-screen UIs are built with Textual. The normal setup installs it
(``renderer.requirements.txt``, or the analyzer's ``.[tui]`` extra) while the
core package keeps no required dependencies. A command uses one only on an interactive terminal, when Textual
is installed, and without ``--plain``; otherwise it keeps its line-based
output exactly, so scripts, pipes and logs see what they always have.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import importlib.util
import os
import sys
import threading


INSTALL_HINT = ("The full-screen interface needs Textual, which this environment lacks; rerun the "
                "install steps (uv pip install --python .venv-renderer/bin/python -r renderer.requirements.txt, "
                'or pip install -e ".[tui]" for the analyzer). Using the line interface.')


def matches(text, *haystack):
    """Whether every word typed in a filter box appears in ``haystack`` (any case, any order).

    The one filter rule of every full-screen list: choice dialogs, speaker
    and accent pickers, the cast list and the run shell's log and errors.
    An empty filter matches everything.
    """
    words = str(text or "").casefold().split()
    if not words:
        return True
    found = " ".join(str(part or "") for part in haystack).casefold()
    return all(word in found for word in words)


def textual_available():
    try:
        return importlib.util.find_spec("textual") is not None
    except (ImportError, ValueError):
        return False


def add_plain_option(parser):
    parser.add_argument("--plain", action="store_true",
                        help="Use line-based output instead of the full-screen interface")
    return parser


def interactive_terminal(stdin=None, stdout=None, environ=None):
    stdin = sys.stdin if stdin is None else stdin
    stdout = sys.stdout if stdout is None else stdout
    environ = os.environ if environ is None else environ
    try:
        interactive = stdin.isatty() and stdout.isatty()
    except (AttributeError, ValueError):
        return False
    return bool(interactive and environ.get("TERM") not in (None, "", "dumb"))


# Set in a web job's worker: a command there never opens a full-screen app of its own.
HEADLESS = False


def wants_tui(args=None, *, stdin=None, stdout=None, environ=None, available=None, warn=None):
    """Whether to open the full-screen UI for this invocation.

    On an interactive terminal without Textual, ``warn`` (default: stderr)
    receives one hint and the line interface is used.
    """
    if HEADLESS or getattr(args, "plain", False) or not interactive_terminal(stdin, stdout, environ):
        return False
    if available is None:
        available = textual_available()
    if not available:
        (warn or (lambda text: print(text, file=sys.stderr)))(INSTALL_HINT)
        return False
    return True


_PROMPT_STREAMS = None


@contextmanager
def prompt_streams(input_stream, output_stream):
    """While a full-screen UI is open, terminal questions use these streams.

    Code that asks a person something on the terminal (model download
    confirmation) reads ``active_prompt_streams()`` before touching the real
    terminal, which the UI owns. Process-wide, because the asking code runs
    on a worker thread.
    """
    global _PROMPT_STREAMS
    previous, _PROMPT_STREAMS = _PROMPT_STREAMS, (input_stream, output_stream)
    try:
        yield
    finally:
        _PROMPT_STREAMS = previous


def active_prompt_streams():
    """``(input, output)`` of the open full-screen UI, or ``None``."""
    return _PROMPT_STREAMS


_SCREEN_HOST = None


@contextmanager
def screen_host(show):
    """While a full-screen UI is open, ``show(make_screen)`` opens a screen and waits for its result.

    Code on the command's worker thread that has a screen of its own for a
    question (the speaker chooser) asks through ``active_screen_host()``
    instead of a line prompt. ``make_screen`` runs on the UI thread.
    """
    global _SCREEN_HOST
    previous, _SCREEN_HOST = _SCREEN_HOST, show
    try:
        yield
    finally:
        _SCREEN_HOST = previous


def active_screen_host():
    """The open full-screen UI's ``show(make_screen)``, or ``None``."""
    return _SCREEN_HOST


_SURFACE_HOST = None
_THREAD = threading.local()


@contextmanager
def surface_host(host, *, this_thread=False):
    """While a front end other than the terminal runs a command (a web job), ``host(kind, controller,
    title=)`` shows an interactive command's own screen there and returns once the person closes it.

    A command with a full-screen UI of its own (``cast BOOK``, ``accents BOOK``) asks
    ``active_surface_host()`` first and hands its Textual-free controller to it instead of opening
    Textual; everything after (saving, reopening after a merge) runs as on the terminal.
    ``this_thread``: only for commands run on this thread (one screen opened from another, such as
    the cast's pronounce).
    """
    global _SURFACE_HOST
    if this_thread:
        previous, _THREAD.host = getattr(_THREAD, "host", None), host
        try:
            yield
        finally:
            _THREAD.host = previous
        return
    previous, _SURFACE_HOST = _SURFACE_HOST, host
    try:
        yield
    finally:
        _SURFACE_HOST = previous


def active_surface_host():
    """The running front end's ``host(kind, controller, title=)``, or ``None`` (the terminal)."""
    return getattr(_THREAD, "host", None) or _SURFACE_HOST


_MODEL_HOST = None


@contextmanager
def model_host(claim):
    """While a front end other than the terminal shows an interactive command's screen, ``claim()`` runs before
    the command loads a speech or recognition model (or starts the shared local server), and raises
    ``ValueError`` when another command there is using one. A screen only opened loads none, so it may stay
    open beside a render."""
    global _MODEL_HOST
    previous, _MODEL_HOST = _MODEL_HOST, claim
    try:
        yield
    finally:
        _MODEL_HOST = previous


_SHARES_SERVER = ContextVar("shares_speech_server", default=False)


@contextmanager
def shares_speech_server(shares=True):
    """While this runs, speech is made by the shared speech server, which gives its one model to whoever's turn it
    is (``renderer/model_seat.py``): there is no model place to claim, only a recognizer beside it to load."""
    token = _SHARES_SERVER.set(bool(shares))
    try:
        yield
    finally:
        _SHARES_SERVER.reset(token)


def claim_speech_model():
    """Called before a speech or recognition model loads in this process; does nothing on the terminal."""
    if _MODEL_HOST is not None and not _SHARES_SERVER.get():
        _MODEL_HOST()


_PLAYBACK_HOST = None


@contextmanager
def playback_host(play):
    """While a front end other than the terminal runs a command (a web job), audio plays there, never on
    this machine: ``audition.AudioPlayer`` starts no player process and hands each file to ``play(path)``.

    ``play`` returns the playback: ``poll()`` is ``None`` while it plays, then ``"finished"``, ``"stopped"``
    (by the person) or ``"failed"``; ``stop()`` ends it.
    """
    global _PLAYBACK_HOST
    previous, _PLAYBACK_HOST = _PLAYBACK_HOST, play
    try:
        yield
    finally:
        _PLAYBACK_HOST = previous


def active_playback_host():
    """The running front end's ``play(path)``, or ``None`` (this machine's audio player)."""
    return _PLAYBACK_HOST


def wants_screen(args=None, **options):
    """Whether this invocation opens its own screen: the running front end's (a web job, unless ``--plain``),
    else the full-screen terminal UI (``wants_tui``)."""
    if active_surface_host() is not None and not getattr(args, "plain", False):
        return True
    return wants_tui(args, **options)


# How long a closing screen may take to give the terminal back before Quit now ends the process anyway.
FORCED_EXIT_GRACE_SECONDS = 3.0


def quit_now(app, *, code=130, cleanup=(), grace=FORCED_EXIT_GRACE_SECONDS):
    """Close a full-screen UI and end its process at once, without waiting for work in progress.

    Quitting normally waits for running work, and Python itself waits at exit
    for worker threads (Textual runs thread workers in the default executor).
    ``cleanup`` steps (stopping audio, cancelling queued jobs) run first; each
    must be quick, and a failing one never stops the exit. The screen then
    closes the ordinary way, so Textual restores the terminal, and the
    launcher calls ``end_forced_quit`` once ``App.run`` returns. A screen that
    has not closed within ``grace`` seconds ends the process anyway. Nothing
    else is lost: every save is atomic and every lock is released by the
    operating system with the process (``run_locks`` uses ``flock``), and
    long commands resume from what they saved. ``app.exit_process`` (tests)
    replaces the real process exit.
    """
    import threading
    for step in cleanup:
        try:
            step()
        except Exception:  # noqa: BLE001 - nothing may delay the exit
            pass
    app.forced_exit = code
    timer = threading.Timer(grace, _leave, (app, code))
    timer.daemon = True
    timer.start()
    try:
        app.call_from_thread(app.exit)
    except RuntimeError:  # Already on the screen's own thread.
        app.exit()


def quit_when_idle(app, describe, *, cleanup=(), title="Quitting…", waiting="Quitting when this finishes:",
                   consequence="Quit now ends at once: work in progress is lost, and everything already saved stays.",
                   on_done=None, on_now=None, on_cancel=None):
    """Quit ``app`` once nothing runs, the same way on every screen.

    ``describe()`` gives the lines saying what still runs (cheap: it is read
    every half second). With nothing running the app quits at once
    (``on_done``, else ``app.exit``). Otherwise a ``tui_widgets.QuitWaitScreen``
    shows it live and quits when it is done; Quit now (``Q``) runs ``on_now``,
    else ``quit_now(app, cleanup=cleanup)``; Escape keeps working and says so
    (``on_cancel`` replaces the notice). Asked again while it waits, nothing
    more opens.
    """
    from .tui_widgets import QuitWaitScreen
    done = on_done or app.exit
    if any(isinstance(screen, QuitWaitScreen) for screen in app.screen_stack):
        return  # Already quitting; its dialog offers Quit now.
    if not list(describe()):
        done()
        return

    def chosen(choice):
        if choice == "done":
            done()
        elif choice == "now":
            (on_now or (lambda: quit_now(app, cleanup=cleanup)))()
        elif on_cancel is not None:
            on_cancel()
        else:
            app.notify("Not quitting; the work in progress carries on.", severity="warning")
    app.push_screen(QuitWaitScreen(describe, title=title, waiting=waiting, consequence=consequence), chosen)


def end_forced_quit(app):
    """After ``app.run()``: when the person chose Quit now, end the process here (the terminal is restored)."""
    code = getattr(app, "forced_exit", None)
    if code is not None:
        _leave(app, code)


def _leave(app, code):
    leave = getattr(app, "exit_process", None)
    if leave is None:
        from .renderer.interrupts import hard_exit as leave
    leave(code)
