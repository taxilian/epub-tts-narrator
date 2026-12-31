"""Every command the web offers, as a form generated from the CLIs' own argparse parsers (stdlib only).

One form per command: each field is a parser action, its words the
parser's ``help=``. ``HINTS`` only classify widgets: what a path names (a
book, an uploaded file, a new book's name, a file the run writes), pickers
and danger. ``build_argv`` turns a form's fields into the argv the CLI
parses, never taking argv from the browser:

- the server's own ``--config`` is always added; ``--override-config``,
  ``--work-dir`` and the other never-fields cannot be set;
- options are written ``--opt=value`` and positionals follow ``--``, then
  the argv is parsed again and every dest compared with its own field
  (``round_trip``), so a value (a character named ``--yes``) never becomes a
  flag;
- a path is resolved by the caller from a book ID, an upload ID or an output
  slot, never taken as typed.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

CLIS = ("analyzer", "renderer")
# Servers belong in a terminal; local-server is on the Render page.
NOT_OFFERED = {("renderer", "serve"), ("renderer", "serve-chapters"), ("renderer", "web"),
               ("renderer", "local-server"),
               ("analyzer", "import-hambook"),  # reads a prepared folder on this Mac, not a file to upload
               ("renderer", "add-shared-voice")}  # the shared voices' cast records and takes files itself
# Commands that create or start paid Runpod Pods: the web refuses them without a price (WEB_DESIGN §8).
PAID = {("renderer", "runpod bootstrap"), ("renderer", "runpod update"), ("renderer", "runpod encode")}
PAID_WORDS = "Runpod Pods are a paid resource; start this from the terminal."
# Fields never set from the browser: the server's config is the only config.
NEVER = {"config", "override_config", "work_dir", "plain", "help", "version", "series"}

# What a Path field names, by dest; (cli, command, dest) overrides.
PATH_KINDS = {
    "bundle": "book", "directory": "book", "directories": "book", "continue_from": "book", "source_book": "book",
    "epub": "upload", "edits": "upload", "performance_plan": "upload", "plan_file": "upload", "audio": "upload",
    "transcript": "upload", "prompt_file": "upload", "text_file": "upload", "attempt_file": "upload",
    "import_file": "upload", "export": "output", "feedback_file": "output",
}
HINTS = {
    ("analyzer", "analyze", "input"): {"path": "book_or_epub"},
    ("analyzer", "analyze", "output"): {"path": "new_book"},
    ("analyzer", "extract", "input"): {"path": "upload"},
    ("analyzer", "extract", "output"): {"path": "output"},
    ("analyzer", "plan", "input"): {"path": "upload"},
    ("analyzer", "plan", "output"): {"path": "output"},
    ("analyzer", "review-attribution", "input"): {"path": "book_analysis"},
    ("analyzer", "review-attribution", "output"): {"path": "output"},
    ("analyzer", "series-import", "input"): {"path": "book_analysis"},
    ("analyzer", "series-import", "output"): {"path": "never"},
    ("analyzer", "validate", "input"): {"path": "book_analysis"},
    ("analyzer", "review", "input"): {"path": "book_analysis"},
    ("analyzer", "apply", "input"): {"path": "book_analysis"},
    ("analyzer", "apply", "output"): {"path": "output"},
    ("analyzer", "export", "input"): {"path": "book_analysis"},
    ("analyzer", "export", "output"): {"path": "output"},
    ("renderer", "compare-performance", "directory"): {"path": "output"},
    ("renderer", "runpod encode", "bundle"): {"path": "book"},
}
# The renderer's book-specific audio output directory is never moved from the web.
RENDERER_NEVER = {"output"}
PICKERS = {"voice_id": "voice", "source": "character", "target": "character", "character": "character",
           "chapters": "chapters", "chapter": "chapter"}
DANGER = {"yes", "force", "remote", "apply"}


@dataclass
class FieldSpec:
    dest: str
    flags: list[str]
    kind: str                     # flag · switch (--x/--no-x) · choice · text · integer · number · path · list
    help: str = ""
    required: bool = False
    positional: bool = False
    multiple: bool = False        # several values (nargs +/* or append)
    choices: list = field(default_factory=list)
    default: object = None
    path: str | None = None       # book · book_or_epub · upload · new_book · output
    picker: str | None = None
    danger: bool = False
    group: int | None = None      # a mutually exclusive group's number
    metavar: str = ""

    def as_dict(self):
        values = {key: getattr(self, key) for key in self.__dataclass_fields__}
        values["choices"] = [str(choice) for choice in self.choices]
        default = self.default
        if isinstance(default, (list, tuple)):
            values["default"] = [str(item) for item in default]
        elif default is not None and not isinstance(default, (str, int, float, bool)):
            values["default"] = str(default)
        return values


@dataclass
class CommandSpec:
    cli: str
    command: str                  # "analyze", "runpod status"
    help: str
    fields: list[FieldSpec]
    parser: argparse.ArgumentParser = field(repr=False, default=None)
    paid: bool = False

    @property
    def key(self):
        return f"{self.cli}:{self.command}"

    def as_dict(self):
        return {"cli": self.cli, "command": self.command, "key": self.key, "help": self.help, "paid": self.paid,
                "fields": [spec.as_dict() for spec in self.fields]}


def parsers():
    from .. import cli as analyzer
    from ..renderer import cli as renderer
    return {"analyzer": analyzer.parser(), "renderer": renderer.parser()}


def _subcommands(parser, prefix=()):
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            helps = {choice.dest: choice.help for choice in action._choices_actions}
            for name, sub in action.choices.items():
                yield from _subcommands(sub, (*prefix, name)) if _has_subcommands(sub) else [
                    ((*prefix, name), sub, helps.get(name) or sub.description or "")]


def _has_subcommands(parser):
    return any(isinstance(action, argparse._SubParsersAction) for action in parser._actions)


def path_kind(cli, command, dest):
    """What a ``Path`` field names; ``never`` for fields the browser may not set. KeyError if unclassified."""
    hint = HINTS.get((cli, command, dest), {})
    if "path" in hint:
        return hint["path"]
    if dest in NEVER or cli == "renderer" and dest in RENDERER_NEVER:
        return "never"
    return PATH_KINDS[dest]


def _is_path(action):
    return action.type is Path or getattr(action.type, "__name__", "") == "Path"


def _kind(action):
    if isinstance(action, argparse.BooleanOptionalAction):
        return "switch"
    if isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction)):
        return "flag"
    if action.choices:
        return "choice"
    if _is_path(action):
        return "path"
    if action.type is int:
        return "integer"
    if action.type is float:
        return "number"
    return "text"


def _default(value):
    return value if isinstance(value, (str, int, float, bool)) or value is None else str(value)


def command_spec(cli, path, parser, help_text):
    command = " ".join(path)
    groups = {id(action): number for number, group in enumerate(parser._mutually_exclusive_groups)
              for action in group._group_actions}
    fields = []
    for action in parser._actions:
        if isinstance(action, (argparse._HelpAction, argparse._VersionAction, argparse._SubParsersAction)):
            continue
        if action.dest in NEVER:
            continue
        if type(action) is argparse._StoreConstAction:
            continue   # a shortcut for one choice of another option (cast --prune), which the form already offers
        kind = _kind(action)
        spec = FieldSpec(
            dest=action.dest, flags=list(action.option_strings), kind=kind,
            help="" if action.help == argparse.SUPPRESS else (action.help or ""),
            required=bool(action.required) or (not action.option_strings and action.nargs not in ("?", "*")),
            positional=not action.option_strings,
            multiple=action.nargs in ("+", "*") or isinstance(action, argparse._AppendAction),
            choices=list(action.choices or []), default=_default(action.default),
            danger=action.dest in DANGER, group=groups.get(id(action)),
            metavar=action.metavar if isinstance(action.metavar, str) else "")
        if kind == "path":
            spec.path = path_kind(cli, command, action.dest)
            if spec.path == "never":
                continue
        spec.picker = PICKERS.get(action.dest)
        fields.append(spec)
    return CommandSpec(cli, command, help_text, fields, parser, paid=(cli, command) in PAID)


def catalog():
    """Every command the web offers: ``{key: CommandSpec}``."""
    found = {}
    for cli, parser in parsers().items():
        for path, sub, help_text in _subcommands(parser):
            command = " ".join(path)
            if (cli, path[0]) in NOT_OFFERED or (cli, command) in NOT_OFFERED:
                continue
            spec = command_spec(cli, path, sub, help_text)
            found[spec.key] = spec
    return found


class FormError(ValueError):
    """A form that cannot become a command; its text is said beside the form."""


def build_argv(spec, fields, resolve, config):
    """The argv for ``spec`` from the form's ``fields`` (``{dest: value}``).

    ``resolve(kind, value)`` turns a path field's value (a book ID, an upload
    ID, a new book's name, an output slot) into a path, raising ``FormError``
    when it names nothing the server may use. ``config`` is the server's own
    config file. Returns ``(argv, expected)``; ``round_trip`` checks them.
    """
    unknown = set(fields) - {item.dest for item in spec.fields}
    if unknown:
        raise FormError("Unknown field(s): " + ", ".join(sorted(unknown)))
    options, positionals, expected = [], [], {}
    for item in spec.fields:
        value = fields.get(item.dest)
        if value in (None, "", []) or (item.kind == "flag" and value is False):
            if item.required:
                raise FormError(f"{item.metavar or item.dest} is required")
            continue
        flag = next((option for option in item.flags if option.startswith("--")), item.flags[0] if item.flags else "")
        values = value if isinstance(value, list) else [value]
        if not item.multiple and len(values) != 1:
            raise FormError(f"{item.dest} takes one value")
        if item.kind == "flag":
            if value is not True:
                raise FormError(f"{item.dest} is a checkbox")
            options.append(flag)
            expected[item.dest] = not isinstance(_action(spec, item.dest), argparse._StoreFalseAction)
            continue
        if item.kind == "switch":
            if not isinstance(value, bool):
                raise FormError(f"{item.dest} is on or off")
            options.append(flag if value else "--no-" + flag[2:])
            expected[item.dest] = value
            continue
        converted = []
        for one in values:
            if item.kind == "path":
                converted.append(str(resolve(item.path, one)))
            elif item.kind == "integer":
                if isinstance(one, bool) or not isinstance(one, int) and not (isinstance(one, str) and one.strip().lstrip("-").isdigit()):
                    raise FormError(f"{item.dest} must be a whole number")
                converted.append(str(int(one)))
            elif item.kind == "number":
                try:
                    converted.append(str(float(one)))
                except (TypeError, ValueError):
                    raise FormError(f"{item.dest} must be a number") from None
            else:
                if not isinstance(one, str):
                    raise FormError(f"{item.dest} must be text")
                if item.choices and one not in item.choices:
                    raise FormError(f"{item.dest} must be one of: " + ", ".join(map(str, item.choices)))
                converted.append(one)
        action = _action(spec, item.dest)
        typed = [action.type(one) if action.type and action.type is not str else one for one in converted]
        expected[item.dest] = typed if item.multiple else typed[0]
        if item.positional:
            positionals.extend(converted)
        elif isinstance(action, argparse._AppendAction):
            options.extend(f"{flag}={one}" for one in converted)
        elif item.multiple:
            raise FormError(f"{item.dest} cannot be set from the web")
        else:
            options.append(f"{flag}={converted[0]}")
    has_config = any(action.dest == "config" for action in spec.parser._actions)
    argv = [*spec.command.split(), *options, *([f"--config={config}"] if has_config else []), "--", *positionals]
    return argv, expected


def _action(spec, dest):
    return next(action for action in spec.parser._actions if action.dest == dest)


def round_trip(spec, argv, expected, config):
    """Parse ``argv`` with the whole CLI and check every dest was set only by its own field. Returns the args."""
    parser = parsers()[spec.cli]
    try:
        args = _parse(parser, argv)
    except _ParseError as error:
        raise FormError(str(error)) from None
    for item in spec.fields:
        if item.dest in expected:
            got = getattr(args, item.dest, None)
            want = expected[item.dest]
            if got != want:
                raise FormError(f"{item.dest} did not reach the command as given")
        elif getattr(args, item.dest, None) != _action(spec, item.dest).default:
            raise FormError(f"{item.dest} was set without its field")
    if hasattr(args, "config") and str(args.config) != str(config):
        raise FormError("The command must use the server's configuration")
    return args


class _ParseError(Exception):
    pass


def _parse(parser, argv):
    """``parser.parse_args(argv)`` with argparse's error message instead of an exit."""
    def fail(message):
        raise _ParseError(message)

    def patch(each):
        each.error = fail
        each.exit = lambda status=0, message=None: fail(message or "invalid arguments")
        for action in each._actions:
            if isinstance(action, argparse._SubParsersAction):
                for sub in action.choices.values():
                    patch(sub)
    patch(parser)
    return parser.parse_args(argv)
