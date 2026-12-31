"""How a command runs under a front end (the run shell, a web job): one description per parsed command.

Each CLI's ``shell_spec(args, argv)`` returns a ``ShellSpec``; the run shell
(``run_shell.run_in_shell``) and the web's job worker both read it, so a
command behaves the same under either: its title and layout, whether its
terminal questions become dialogs, how Ctrl-C stops it, how it resumes, what
its exit statuses mean, whether it may load a Drama 3 model of its own, and
where its arguments lead (``route``): a job, or a page that already does it.
Stdlib only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

ANALYZER_EXITS = {2: "needs your decision"}
RENDERER_EXITS = {2: "stopped"}


@dataclass(frozen=True)
class Route:
    """Where a parsed command leads: ``page`` None = a job; else the page and its opening state."""
    page: str | None = None
    state: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ShellSpec:
    title: str
    layout: str = "task"                  # "render": the render dashboard; "task": step, requests, output; "surface": the command's own screen (cast, accents)
    interactive_input: bool = False       # terminal questions (stdin after a printed question) become dialogs
    graceful_render_stop: bool = False    # the first stop ends a render at safe boundaries
    resumable: bool = True                # R (run again) may resume it
    # The argv that resumes it once it ended (``resume_argv(model, chosen_books)``), when that differs from
    # running the same argv again: a fresh run's --resume RUN_ID, a queue's unfinished books. None: the same.
    resume_argv: Callable[..., Any] | None = None
    main: Callable[..., Any] | None = None  # the CLI's ``main(argv, in_shell=True)``
    exit_meanings: dict = field(default_factory=lambda: dict(ANALYZER_EXITS))
    loads_model: bool = False             # may load a Drama 3 model outside the shared local server
    remote: bool = False                  # renders through the paid managed chapter service
    route: Route = field(default_factory=Route)
    books: tuple = ()                     # the book directories it names, first the one it writes
    config: Any = None                    # the settings file it was given, or None for the default one

    def shell_options(self):
        """The keyword arguments ``run_shell.run_in_shell`` takes."""
        return {"title": self.title, "graceful_render_stop": self.graceful_render_stop,
                "interactive_input": self.interactive_input, "resumable": self.resumable,
                "resume_command": self.resume_command(), "layout": self.layout,
                "exit_meanings": self.exit_meanings, "books": self.books, "remote": self.remote,
                "config": self.config}

    def resume_command(self):
        """The run shell's ``resume_command``: ``resume_argv`` run by ``main``."""
        if self.resume_argv is None or self.main is None:
            return None

        def command(model, chosen=None):
            argv = self.resume_argv(model, chosen)
            return None if argv is None else (lambda: self.main(argv, in_shell=True))
        return command

    def exit_words(self, status):
        """What an exit status means for this command, in a person's words."""
        if status == 0:
            return "finished"
        if status == 130:
            return "stopped"
        return self.exit_meanings.get(status, "failed")
