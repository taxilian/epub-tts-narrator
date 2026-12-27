"""Parity between the terminal and the web page (WEB_DESIGN.md, "Parity"; offline).

Every key a full-screen terminal screen binds is either a registered flow (``ui_flows``), an answer from a
shared word list both front ends draw (pronounce's actions, the rerun questions' letters, the speaker menu,
the take verdicts, the cast editors' web actions), a navigation or view control the page has its own of, a
driver drawing a flow's question, or listed in ``UNCONVERTED`` below. That list only shrinks: a new key
that is none of these fails, and so does a listed one that has since been converted.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import unittest
from unittest import mock

from textual.app import App
from textual.binding import Binding
from textual.screen import Screen

from epub_tts_narrator import finding_flows, notes_flows, review_flows, run_flows, take_flows
from epub_tts_narrator.renderer import accent_flows, cast_flows, pronounce_words, shared_cast_flows
from epub_tts_narrator.renderer.cast_tui_model import CastController
from epub_tts_narrator.renderer.shared_casting import SharedCastController
from epub_tts_narrator.rerun_questions import CHOICES
from epub_tts_narrator.speaker_decisions import SPEAKER_ACTIONS
from epub_tts_narrator.web import editor_surfaces, run_surface
from epub_tts_narrator.web.accent_surface import AccentSurface
from epub_tts_narrator.web.cast_surface import CastSurface
from epub_tts_narrator.web.findings_surface import FindingsSurface
from epub_tts_narrator.web.notes_surface import NotesSurface
from epub_tts_narrator.web.review_surface import ReviewSurface
from epub_tts_narrator.web.takes_surface import TakesSurface

SCREEN_MODULES = (
    "epub_tts_narrator.review_tui_app", "epub_tts_narrator.attribution_review_tui", "epub_tts_narrator.notes_tui",
    "epub_tts_narrator.speaker_tui", "epub_tts_narrator.rerun_review_tui", "epub_tts_narrator.run_shell",
    "epub_tts_narrator.run_shell_screens", "epub_tts_narrator.tui_widgets", "epub_tts_narrator.renderer.cast_tui",
    "epub_tts_narrator.renderer.accent_tui", "epub_tts_narrator.renderer.pronounce_tui",
    "epub_tts_narrator.renderer.voice_effects_tui", "epub_tts_narrator.renderer.sample_text_tui",
    "epub_tts_narrator.renderer.voice_tuning_tui", "epub_tts_narrator.renderer.recording_tui",
    "epub_tts_narrator.renderer.trial_tui",
)


def _web_run_flows():
    return run_surface._web_flows(object())


# The screens whose actions are flows: ``flow('id')`` bindings, and actions named as a flow of the registry.
FLOW_SCREENS = {
    "ReviewTuiApp": review_flows.FLOWS, "FindingsScreen": finding_flows.FLOWS, "NotesApp": notes_flows.FLOWS,
    "CastApp": cast_flows.FLOWS, "SharedCastApp": shared_cast_flows.FLOWS, "AccentScreen": accent_flows.FLOWS, "CastAccentScreen": accent_flows.FLOWS,
    "AccentApp": accent_flows.FLOWS, "RunApp": _web_run_flows(), "TaskApp": _web_run_flows(),
}
# An action standing for flows of another name: the one key that picks by focus, the stop key.
ALIASES = {("ReviewTuiApp", "ignore"): ("ignore_line", "ignore_chapter"), ("RunApp", "interrupt"): ("stop",),
           ("TaskApp", "interrupt"): ("stop",)}

# Answers from word lists both front ends draw.
PRONOUNCE_KEYS = {key for key, _ in pronounce_words.DEFINE_ACTIONS + pronounce_words.TAG_ACTIONS}
RERUN_KINDS = {"MergeScreen": "merge", "GenderScreen": "gender", "NarratorScreen": "narrator",
               "JointLineScreen": "joint", "SplitScreen": "split"}
# The cast editors' terminal actions and the web editor action (``_Editor.edit`` → ``do_<action>``) each is.
EDITOR_ACTIONS = {
    "EffectsScreen": (editor_surfaces.EffectsEditor, {"change": "set", "clear": "clear", "listen": "listen"}),
    "TuningScreen": (editor_surfaces.TuningEditor, {"change": "step", "put_back": "put_back", "clear": "clear"}),
    "SampleTextScreen": (editor_surfaces.SampleEditor, {"edit": "set_text", "leave_out": "leave_out",
                                                        "listen": "listen", "listen_all": "listen"}),
    # f: a file named in the terminal; the page records it, or sends one (``Recorder.tsx``).
    "RecordingScreen": (editor_surfaces.RecordingEditor, {"edit": "set_text", "listen": "listen",
                                                          "remove": "remove", "check": "check"}),
    "TrialScreen": (editor_surfaces.TrialEditor, {"listen": "listen", "listen_all": "listen", "redo": "redo", "make": "make",
                                                  "halt": "stop", "delete": "delete"}),
    "ScriptsScreen": (editor_surfaces.SampleEditor, {"edit": "set_text"}),
}

# Permanent exemptions, with their reasons.
# Drivers: they draw a flow's question (or answer an editor's Open); the page draws its own.
DRIVERS = {"Dialog", "ConfirmScreen", "QuitWaitScreen", "KeysScreen", "DetailScreen", "TextEditScreen",
           "ChoiceScreen", "UnsavedChangesScreen", "MultiChoiceScreen", "PromptScreen", "NewVoiceScreen",
           "QuestionScreen", "RevisionScreen"}
# Navigation and view controls: moving, scrolling, help, search, filters and sorting, playback, closing.
# The page has its own of each; they change nothing.
NAVIGATION = {"vim_key", "keys", "center", "move", "tab", "switch", "to_cast", "search", "filter", "next_match",
              "previous_match", "clear_filters", "pick", "severity", "whose", "show_ignored", "failed",
              "status_filter", "sort", "show_all", "collapse_completed", "detail", "details", "speed", "stop",
              "stop_audio", "play", "close", "cancel", "back", "leave", "save"}
NAVIGATION_PREFIXES = ("quit_", "scroll_")

# Not converted yet: (screen, action as bound) → why. Only shrinks.
UNCONVERTED = {
    ("HistoryTakesScreen", "avoid(False)"): "history repairs are terminal-only for now (run_surface.TERMINAL_ONLY)",
    ("HistoryTakesScreen", "avoid(True)"): "history repairs are terminal-only for now",
    ("HistoryTakesScreen", "stream_from"): "history repairs are terminal-only for now",
    ("HistoryTakesScreen", "immediate"): "history repairs are terminal-only for now",
}
UNCONVERTED_COUNT = 4


def _screens():
    for name in SCREEN_MODULES:
        module = importlib.import_module(name)
        for cls in vars(module).values():
            if inspect.isclass(cls) and cls.__module__ == name and issubclass(cls, (App, Screen)):
                yield cls


def _bindings(cls):
    for binding in cls.__dict__.get("BINDINGS", []):
        key, action = (binding.key, binding.action) if isinstance(binding, Binding) else binding[:2]
        name, _, rest = action.partition("(")
        args = ast.literal_eval(f"({rest[:-1]},)") if rest else ()
        yield key, action, name, args


def _classify(screen, name, args):
    """Why a binding of ``screen`` has a web path, or None."""
    if name == "vim_key" or name in NAVIGATION or name.startswith(NAVIGATION_PREFIXES):
        return "navigation"
    if screen in DRIVERS:
        return "driver"
    flows = FLOW_SCREENS.get(screen)
    if flows is not None:
        if name == "flow":
            return "flow" if args[0] in flows else None
        named = ALIASES.get((screen, name), (name,))
        return "flow" if all(flow_id in flows for flow_id in named) else None
    if screen == "PronounceApp" and name == "command":
        return "pronounce words" if args[0] in PRONOUNCE_KEYS else None
    if screen == "PronunciationQueueApp" and name == "command":
        return "pronounce words" if args[0] in pronounce_words.QUEUE_COMMANDS else None
    if screen in RERUN_KINDS:
        letters = {choice[0] for choice in CHOICES[RERUN_KINDS[screen]]}
        answer = args[0] if name == "choose" else "l" if name == "later" else None
        return "rerun choices" if answer in letters else None
    if screen == "SpeakerScreen":
        # speaker_menu's rows: its actions, the numbered likely speakers and the previous passage.
        return "speaker menu" if name in SPEAKER_ACTIONS or name in {"suggestion", "previous"} else None
    if screen in {"_TakesDialog", "TakesScreen", "HistoryTakesScreen"}:
        if name == "mark":
            return "take flows" if args[0] is None or args[0] in take_flows.VERDICT_WORDS else None
        return "take flows" if name == "use" else None
    if screen == "RecordingScreen" and name == "file":
        return "upload"  # RecordingEditor.put, from the page's recorder or a file chosen there
    if screen == "TrialScreen" and name == "use":
        return "answer"  # TrialEditor.result_of_open
    if screen in EDITOR_ACTIONS:
        editor, actions = EDITOR_ACTIONS[screen]
        return "editor" if name in actions and callable(getattr(editor, f"do_{actions[name]}", None)) else None
    return None


class BindingParityTests(unittest.TestCase):
    def test_every_terminal_key_has_a_web_path_or_is_listed(self):
        unconverted = {}
        screens = list(_screens())
        self.assertGreater(len(screens), 30)
        for cls in screens:
            for key, action, name, args in _bindings(cls):
                if _classify(cls.__name__, name, args) is None:
                    unconverted[(cls.__name__, action)] = key
        new = sorted(set(unconverted) - set(UNCONVERTED))
        converted = sorted(set(UNCONVERTED) - set(unconverted))
        self.assertEqual(new, [], "Keys with no web path: make them flows (ui_flows) or shared words")
        self.assertEqual(converted, [], "Listed keys now have a web path: take them off UNCONVERTED")
        self.assertEqual(len(UNCONVERTED), UNCONVERTED_COUNT, "The list of unconverted keys only shrinks")

    def test_the_screens_on_the_flows_bind_every_keyed_flow(self):
        bound = {}
        for cls in _screens():
            for _key, _action, name, args in _bindings(cls):
                if name == "flow":
                    bound.setdefault(cls.__name__, set()).add(args[0])
                else:
                    bound.setdefault(cls.__name__, set()).update(ALIASES.get((cls.__name__, name), (name,)))
        for screens, flows in ((("ReviewTuiApp",), review_flows.FLOWS), (("FindingsScreen",), finding_flows.FLOWS),
                               (("NotesApp",), notes_flows.FLOWS), (("CastApp",), cast_flows.FLOWS),
                               (("SharedCastApp", "CastApp"), shared_cast_flows.FLOWS),   # on top of the cast's own keys
                               (("AccentScreen", "CastAccentScreen", "AccentApp"), accent_flows.FLOWS),
                               (("RunApp",), run_flows.RUN_FLOWS)):
            reached = set().union(*(bound.get(screen, set()) for screen in screens))
            for flow_id, spec in flows.items():
                if spec.keys:
                    self.assertIn(flow_id, reached, f"{screens[0]} has no key for the {flow_id} flow")


class FlowWebPathTests(unittest.TestCase):
    """Every registered flow reaches the page: the web surface lists the same registry."""

    def test_each_registry_is_a_web_surfaces(self):
        self.assertIs(ReviewSurface.flows, review_flows.FLOWS)
        self.assertIs(FindingsSurface.flows, finding_flows.FLOWS)
        notes = NotesSurface("n", 1, mock.Mock(opening_notices=lambda: []))
        self.assertIs(notes.flows, notes_flows.FLOWS)
        with mock.patch("epub_tts_narrator.renderer.accent_review.opening", return_value=None):
            accents = AccentSurface("a", 1, mock.Mock())
        self.assertIs(accents.flows, accent_flows.FLOWS)
        for controller, flows in ((CastController, cast_flows.FLOWS), (SharedCastController, shared_cast_flows.FLOWS)):
            shown = controller.__new__(controller)
            shown.book = "The Book"
            self.assertIs(CastSurface("c", 1, shown).flows, flows)
        self.assertLessEqual(set(run_flows.RUN_FLOWS), set(_web_run_flows()))
        self.assertEqual(set(TakesSurface.flows), {"mark", "use"})

    def test_the_take_flows_are_the_shared_ones(self):
        source = inspect.getsource(importlib.import_module("epub_tts_narrator.web.takes_surface"))
        self.assertIn("take_flows.mark", source)
        self.assertIn("take_flows.use", source)


class CommandRouteTests(unittest.TestCase):
    """Every subcommand of both CLIs is a job, a page, or kept to the terminal with a reason."""

    def test_every_subcommand_is_offered_or_kept_to_the_terminal(self):
        from epub_tts_narrator.web import catalog
        offered = catalog.catalog()
        for cli, parser in catalog.parsers().items():
            for path, _sub, _help in catalog._subcommands(parser):
                command = " ".join(path)
                kept = (cli, path[0]) in catalog.NOT_OFFERED or (cli, command) in catalog.NOT_OFFERED
                self.assertTrue(kept or f"{cli}:{command}" in offered, f"{cli} {command} has no web path")

    def test_the_interactive_commands_open_their_screen_in_the_page(self):
        from epub_tts_narrator import cli as analyzer
        from epub_tts_narrator.renderer import cli as renderer
        cases = [(renderer, ["cast", "book"], "surface"), (renderer, ["accents", "book"], "surface"),
                 (renderer, ["pronounce", "book", "Word"], "surface"),
                 (renderer, ["pronunciations", "book"], "surface"), (renderer, ["render", "book"], "render"),
                 (analyzer, ["notes", "book"], "surface"), (analyzer, ["analyze", "book.epub"], "task")]
        for module, argv, layout in cases:
            args = module.parser().parse_args(argv)
            self.assertEqual(module.shell_spec(args, argv).layout, layout, argv)
        args = analyzer.parser().parse_args(["review-ui", "book"])
        self.assertEqual(analyzer.shell_spec(args, ["review-ui", "book"]).route.page, "read")
        plain = renderer.parser().parse_args(["accents", "book", "--plain"])
        self.assertEqual(renderer.shell_spec(plain, ["accents", "book", "--plain"]).layout, "task")


if __name__ == "__main__":
    unittest.main()
