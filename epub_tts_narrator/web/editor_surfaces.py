"""The editors a cast flow opens on the web (``cast_flows``' ``Open(what)``), each a sub-surface of the cast (stdlib).

The terminal draws them as dialogs; here each is served from the cast job's worker beside the cast:
``effects``, ``tuning`` (a changed voice's ZONOS3-Mini controls) and ``sample_text``/``scripts`` over the same drafts (``cast_tui_model``) and the same
rules and words (``renderer/cast_editors``), ``revision`` (the model's revised descriptions),
``recording`` (a person's own clips for a new shared voice: the page records them),
``murmur_takes`` (the run shell's takes view, ``takes_surface``) and ``pronounce`` (the ``pronounce``
command for one word, run inside this worker as the terminal runs it beside the cast). ``accents`` has no
editor: the page goes to the book's Accents page, the same plan (``Worker.accents_beside``). The page changes an editor with ``edit(action,
values)`` and answers the flow's ``Open`` with ``"save"`` (or the chosen voices, take, …), which
``result_of_open`` turns into the flow's answer; nothing is saved until the flow's own ``Run``.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager

from .audio import references
from .surfaces import Surface


def _pieces(pieces):
    return [{"text": text, "tone": tone} for text, tone in pieces]


SPEED_WORDS = "> plays at 1x or 2x"


class _Editor(Surface):
    flows = {}

    def __init__(self, surface_id, epoch, ctl, row, *, title, audio_ref):
        super().__init__(surface_id, epoch)
        self.ctl, self.row, self.title, self.audio_ref = ctl, row, title, audio_ref

    @contextmanager
    def focused(self, target):
        with self.lock:
            yield self

    def edit(self, action, values):
        """One change to the draft (or a listen): ``{"ok", "error", "audio"}``; the draft is drawn again."""
        method = getattr(self, "do_" + str(action), None)
        if method is None:
            raise ValueError("This editor cannot do that")
        with self.lock:
            try:
                audio = method(values or {})
            except ValueError as error:
                return {"ok": False, "error": str(error), "audio": []}
        self.changed()
        return {"ok": True, "error": "", "audio": references(audio, self.audio_ref)}

    def _position(self, values):
        position = values.get("position")
        if type(position) is not int or not 0 <= position < len(self.draft.texts):
            raise ValueError("Choose a clip")
        return position


class EffectsEditor(_Editor):
    """A voice's pitch and sound (cast ``E``)."""

    kind = "effects"

    def __init__(self, surface_id, epoch, ctl, row, draft, **kwargs):
        super().__init__(surface_id, epoch, ctl, row, **kwargs)
        self.draft = draft

    def snapshot(self):
        from ..renderer import cast_editors as words
        draft = self.draft
        with self.lock:
            fields = []
            for field in draft.FIELDS:
                options = draft.options(field)
                values = [value for value, _ in options]
                fields.append({"field": field, "label": draft.LABELS[field], "editable": draft.editable(field),
                               "value_text": draft.value_text(field), "help": draft.help_text(field),
                               "options": [shown for _, shown in options],
                               "index": values.index(draft.value(field)) if draft.value(field) in values else 0})
            return {"surface_id": self.surface_id, "kind": self.kind, "version": self.version(), "title": self.title,
                    "fields": fields, "summary": draft.summary(), "changed": draft.changed,
                    "save_question": words.effects_save_question(draft) or "", "save_title": words.EFFECTS_SAVE_TITLE,
                    "unsaved": words.effects_unsaved(draft),
                    "keys": words.EFFECTS_KEYS.format(speed=SPEED_WORDS)}

    def do_set(self, values):
        field, index = values.get("field"), values.get("index")
        if field not in self.draft.FIELDS or type(index) is not int:
            raise ValueError("Choose a setting")
        if not self.draft.editable(field):
            from ..renderer.cast_editors import effects_refusal
            raise ValueError(effects_refusal(self.draft, field) or self.draft.value_text(field))
        options = self.draft.options(field)
        if not 0 <= index < len(options):
            raise ValueError("Choose one of its values")
        setattr(self.draft, field, options[index][0])

    def do_clear(self, values):
        self.draft.reset()

    def do_listen(self, values):
        from copy import copy
        return self.ctl.effect_preview(self.row, copy(self.draft), dry=bool(values.get("dry")))

    def result_of_open(self, answer):
        if answer != "save":
            raise ValueError("Save or close the effects")
        return self.draft if self.draft.changed else None


class TuningEditor(_Editor):
    """A changed voice's ZONOS3-Mini controls (cast ``g``), set before it makes the clips."""

    kind = "tuning"

    def __init__(self, surface_id, epoch, ctl, row, draft, **kwargs):
        super().__init__(surface_id, epoch, ctl, row, **kwargs)
        self.draft = draft

    def snapshot(self):
        from ..renderer import cast_editors as words
        draft = self.draft
        with self.lock:
            fields = []
            for field in draft.FIELDS:
                options = draft.options(field)
                fields.append({"field": field, "label": draft.LABELS[field], "group": draft.GROUPS[field],
                               "editable": draft.editable(field), "help": draft.help_text(field),
                               "moved": draft.value(field) != draft.DEFAULTS[field],
                               "options": [shown for _, shown in options],
                               "index": [value for value, _ in options].index(draft.value(field))})
            return {"surface_id": self.surface_id, "kind": self.kind, "version": self.version(), "title": self.title,
                    "fields": fields, "summary": draft.summary(), "changed": draft.changed,
                    "unsaved": words.tuning_unsaved(draft), "keys": words.TUNING_KEYS, "make": words.TUNING_MAKE}

    def _field(self, values):
        field = values.get("field")
        if field not in self.draft.FIELDS:
            raise ValueError("Choose a control")
        return field

    def do_set(self, values):
        field, index = self._field(values), values.get("index")
        if self.draft.refusal(field):
            raise ValueError(self.draft.refusal(field))
        options = self.draft.options(field)
        if type(index) is not int or not 0 <= index < len(options):
            raise ValueError("Choose one of its values")
        self.draft.set(field, options[index][0])

    def do_step(self, values):
        """One option along from what it is now, so keys pressed faster than the page redraws all count."""
        field = self._field(values)
        if self.draft.refusal(field):
            raise ValueError(self.draft.refusal(field))
        self.draft.step(field, 1 if values.get("up") is True else -1)

    def do_put_back(self, values):
        self.draft.put_back(self._field(values))

    def do_clear(self, values):
        self.draft.reset()

    def result_of_open(self, answer):
        if answer != "save":
            raise ValueError("Make the clips or close the controls")
        return self.draft


class SampleEditor(_Editor):
    """The words a voice's sample is sent with, clip by clip (cast ``T``), or the next generation's scripts (``s``)."""

    def __init__(self, surface_id, epoch, ctl, row, draft, *, scripts=False, **kwargs):
        super().__init__(surface_id, epoch, ctl, row, **kwargs)
        self.draft, self.scripts = draft, scripts
        self.kind = "scripts" if scripts else "sample_text"

    def snapshot(self):
        from ..renderer import cast_editors as words
        draft = self.draft
        with self.lock:
            if self.scripts:
                clips, note, keys = words.script_clips(draft), words.SCRIPTS_NOTE, words.SCRIPTS_KEYS
                unsaved, question, reason = words.scripts_unsaved(draft), "", None
            else:
                clips, note = words.sample_clips(draft), words.sample_note(draft, self.row)
                keys, unsaved = words.SAMPLE_KEYS.format(speed=SPEED_WORDS), words.sample_unsaved(draft)
                question, reason = words.sample_save_question(draft), words.sample_editable(draft)
            for clip in clips:
                clip.setdefault("source", "")
                clip["edit_title"] = (words.script_edit_title(self.row, clip["position"]) if self.scripts else
                                      words.sample_edit_title(draft, self.row, clip["position"]))
                clip["edit_start"] = (draft.texts[clip["position"]] if self.scripts else
                                      words.sample_edit_start(draft, clip["position"]))
            return {"surface_id": self.surface_id, "kind": self.kind, "version": self.version(), "title": self.title,
                    "clips": clips, "note": note, "keys": keys, "summary": draft.summary(), "changed": draft.changed,
                    "save_question": question, "save_title": words.sample_save_title(draft), "unsaved": unsaved,
                    "savable": draft.changed if self.scripts else draft.savable,
                    "locked": reason or "", "playable": not self.scripts,
                    "edit_help": words.SCRIPT_EDIT_HELP if self.scripts else words.SAMPLE_EDIT_HELP}

    def check(self, text):
        """A clip's new words: ``ValueError`` saying why they cannot be kept (the page's text box shows it)."""
        from ..renderer import cast_editors as words
        if self.scripts:
            words.check_script(self.ctl, self.row, text)
        else:
            words.check_sample_words(self.ctl, text)

    def do_set_text(self, values):
        from ..renderer import cast_editors as words
        position, text = self._position(values), values.get("text")
        if not isinstance(text, str) or len(text) > 4000:
            raise ValueError("Type the clip's words")
        if not self.scripts and (reason := words.sample_editable(self.draft)):
            raise ValueError(reason)
        self.check(text)
        self.draft.set_text(position, text)

    def do_leave_out(self, values):
        from ..renderer import cast_editors as words
        if self.scripts:
            raise ValueError("A script cannot be left out; the number of clips is c")
        refused = words.leave_out(self.draft, self._position(values))
        if refused:
            raise ValueError(refused)

    def do_listen(self, values):
        if self.scripts:
            raise ValueError("A script is heard once the voice is generated (g)")
        if values.get("position") is None:
            return self.ctl.sample(self.row)
        return self.ctl.clip_audio(self.row, self._position(values))

    def result_of_open(self, answer):
        if answer != "save":
            raise ValueError("Save or close the editor")
        return self.draft if (self.draft.changed if self.scripts else self.draft.savable) else None


class RecordingEditor(_Editor):
    """A person's recordings for a new shared voice, made in the page (``Recorder.tsx``).

    Each clip is sent as soon as it is recorded (``put``, the upload route
    only: the page never names a path) and kept in the shared voices' folder,
    whatever becomes of the page.
    """

    kind = "recording"

    def __init__(self, surface_id, epoch, ctl, recording, *, opener=None, **kwargs):
        super().__init__(surface_id, epoch, ctl, None, **kwargs)
        self.recording, self.flow = recording, opener
        self.recording.listeners.append(self.changed)

    def dispose(self):
        self.recording.listeners.remove(self.changed)

    def _in_use(self):
        """Reading three texts takes a while: work here keeps the flow that opened it from being given up as idle."""
        if self.flow is not None:
            sessions, web_flow = self.flow
            web_flow.used = sessions.clock()

    def edit(self, action, values):
        self._in_use()
        return super().edit(action, values)

    def put(self, position, path):
        """Take an uploaded file as one clip: ``{"ok", "error", "audio"}``."""
        self._in_use()
        try:
            self.ctl.put_recording(self.recording, self._position({"position": position}), path)
        except ValueError as error:
            return {"ok": False, "error": str(error), "audio": []}
        self.changed()
        return {"ok": True, "error": "", "audio": []}

    def _position(self, values):
        position = values.get("position")
        if type(position) is not int or not 0 <= position < len(self.recording.clips):
            raise ValueError("Choose a clip")
        return position

    def snapshot(self):
        from ..renderer import cast_editors as words
        from ..renderer.recorded_voices import RECORD_SECONDS, WANTED_SECONDS
        recording = self.recording
        with self.lock:
            clips = words.recording_clips(recording)
            for clip in clips:
                clip["said"] = words.recording_heard(clip)
                clip["edit_title"] = words.recording_edit_title(recording, clip["position"])
            return {"surface_id": self.surface_id, "kind": self.kind, "version": self.version(), "title": self.title,
                    "recording_id": recording.id, "clips": clips, "together": words.recording_together(recording),
                    "note": words.RECORDING_NOTE, "kept": words.RECORDING_KEPT, "tip": words.RECORDING_TIP,
                    "begun": recording.begun, "savable": bool(recording.recorded),
                    "nothing": words.RECORDING_NOTHING, "save_question": words.recording_save_question(recording),
                    "save_title": words.RECORDING_SAVE_TITLE, "leaving": words.recording_leaving(recording),
                    "keep": words.RECORDING_KEEP, "checking": words.CHECKING_WORDS,
                    "file_help": words.recording_upload_help(), "microphone": dict(words.MICROPHONE),
                    "processing": {"names": dict(words.PROCESSING), "on": words.PROCESSING_ON,
                                   "unknown": words.PROCESSING_UNKNOWN},
                    "max_seconds": RECORD_SECONDS, "wanted_seconds": list(WANTED_SECONDS)}

    def do_set_text(self, values):
        self.recording.set_text(self._position(values), values.get("text"))

    def _recorded(self, values):
        position = self._position(values)
        if position not in self.recording.recorded:
            raise ValueError("This clip is not recorded yet")
        return position

    def do_listen(self, values):
        return self.recording.audio(self._recorded(values))

    def do_remove(self, values):
        self.recording.clear(self._recorded(values))

    def do_check(self, values):
        from ..renderer.cast_editors import RECORDING_NOTHING
        if not self.recording.recorded:
            raise ValueError(RECORDING_NOTHING)
        self.ctl.check_recorded_words(self.recording)

    def do_discard(self, values):
        self.recording.discard()

    def result_of_open(self, answer):
        from ..renderer.cast_editors import RECORDING_NOTHING
        if answer != "save":
            raise ValueError("Save or close the recordings")
        if not self.recording.recorded:
            raise ValueError(RECORDING_NOTHING)
        return self.recording


class TrialEditor(_Editor):
    """A voice tried on lines of the book (cast ``y``): the lines as they are made, heard beside the book's own."""

    kind = "trial"

    def __init__(self, surface_id, epoch, ctl, trial, *, opener=None, **kwargs):
        super().__init__(surface_id, epoch, ctl, None, **kwargs)
        self.trial, self.flow = trial, opener
        self.trial.listeners.append(self._moved)

    def dispose(self):
        """However the page left it: no more lines are made."""
        self.trial.listeners.remove(self._moved)
        self.ctl.stop_trial(self.trial)

    def _moved(self):
        self._in_use()
        self.changed()

    def _in_use(self):
        """Lines being made, and listening to them, keep the flow that opened it from being given up as idle."""
        if self.flow is not None:
            sessions, web_flow = self.flow
            web_flow.used = sessions.clock()

    def edit(self, action, values):
        self._in_use()
        return super().edit(action, values)

    def snapshot(self):
        from ..renderer.cast_editors import TRIAL_DELETE, trial_view
        return {"surface_id": self.surface_id, "kind": self.kind, "version": self.version(), "title": self.title,
                "delete_question": TRIAL_DELETE, **trial_view(self.trial)}

    def _line(self, values):
        position = values.get("position")
        if type(position) is not int or not 0 <= position < len(self.trial.lines):
            raise ValueError("Choose a line")
        return position

    def do_listen(self, values):
        from ..renderer.cast_editors import trial_audio
        return trial_audio(self.trial, values.get("position"), book=values.get("book") is True)

    def do_redo(self, values):
        self.ctl.redo_trial(self.trial, self._line(values))

    def do_make(self, values):
        self.ctl.make_trial(self.trial)

    def do_stop(self, values):
        self.ctl.stop_trial(self.trial)

    def do_delete(self, values):
        self.trial.delete()

    def result_of_open(self, answer):
        if answer != "use" or not self.trial.usable:
            raise ValueError("Use the voice or close the trial")
        return "use"


class RevisionEditor(_Editor):
    """The model's revised descriptions (cast ``i``, or after notes): the page answers with the voices to save."""

    kind = "revision"

    def __init__(self, surface_id, epoch, ctl, args, **kwargs):
        super().__init__(surface_id, epoch, ctl, None, **kwargs)
        self.changes = {voice_id: tuple(pair) for voice_id, pair in args["changes"].items()}
        self.names, self.instructions = args["names"], args["instructions"]

    def snapshot(self):
        from ..renderer.cast_editors import REVISION_HELP, word_changes
        return {"surface_id": self.surface_id, "kind": self.kind, "version": self.version(), "title": self.title,
                "help": REVISION_HELP,
                "voices": [{"voice_id": voice_id, "name": self.names.get(voice_id, voice_id), "now": now,
                            "revised": _pieces(word_changes(now, revised))}
                           for voice_id, (now, revised) in self.changes.items()]}

    def result_of_open(self, answer):
        if not isinstance(answer, list) or any(voice_id not in self.changes for voice_id in answer):
            raise ValueError("Choose from the revised voices")
        return list(dict.fromkeys(answer))


class PronounceFromCast:
    """``pronounce`` for one word opened from the cast (``w``): the command runs on its own thread inside this
    worker, its screen this ``PronounceSurface``; the cast's flow waits until the page closes it."""

    def __init__(self, surface, ctl, row, word, argv):
        self.surface, self.ctl, self.row, self.word = surface, ctl, row, word
        self.thread = threading.Thread(target=self._run, args=(argv,), name="web-pronounce-from-cast", daemon=True)

    def start(self):
        self.ctl.log(f"Opening pronounce for {self.word}; the cast stays open beside it.")
        self.thread.start()

    def _run(self, argv):
        from ..renderer.cli import main
        from ..tui_support import surface_host
        surface, code = self.surface, 1

        def host(kind, command, *, title="", **options):
            surface.command = command
            surface.title = title or surface.title
            return surface.run()
        try:
            with surface_host(host, this_thread=True):
                code = main(argv, in_shell=True)
        except SystemExit as stop:
            code = stop.code if isinstance(stop.code, int) else 1
        except Exception as error:  # noqa: BLE001 - said in the cast's log, as a closed pronounce's code is
            from ..tui_jobs import described
            surface._output(f"Pronounce stopped: {described(error)}")
        finally:
            if not surface.closed.is_set():  # it ended before (or without) its screen
                surface.closed.set()
                surface.changed()
            self.ctl.log(f"Pronounce for {self.word} closed" + ("." if code == 0 else f" (exit code {code})."),
                         "info" if code in (0, 2) else "error")
            self.ctl.refresh()

    def dispose(self):
        self.surface.end_input()
        self.thread.join(timeout=5)


def editor_surface(ask, surface_id, epoch, *, audio_ref, opener, host):
    """The sub-surface for ``ask`` (an ``Open`` of a cast flow); ``opener`` is ``(FlowSessions, the WebFlow)``."""
    sessions, web_flow = opener
    ctl = web_flow.surface.ctl
    what, args = ask.what, ask.args
    row = ctl.row(args["voice_id"]) if args.get("voice_id") else None
    common = {"title": ask.title, "audio_ref": audio_ref}
    if what == "effects":
        return EffectsEditor(surface_id, epoch, ctl, row, args["draft"], **common)
    if what == "tuning":
        return TuningEditor(surface_id, epoch, ctl, row, args["draft"], **common)
    if what in {"sample_text", "scripts"}:
        return SampleEditor(surface_id, epoch, ctl, row, args["draft"], scripts=what == "scripts", **common)
    if what == "recording":
        return RecordingEditor(surface_id, epoch, ctl, args["recording"], opener=opener, **common)
    if what == "trial":
        return TrialEditor(surface_id, epoch, ctl, args["trial"], opener=opener, **common)
    if what == "revision":
        return RevisionEditor(surface_id, epoch, ctl, args, **common)
    if what == "murmur_takes":
        from .takes_surface import TakesSurface

        class _Audio:
            url = staticmethod(audio_ref)
        return TakesSurface(surface_id, epoch, review=args["review"], retired=None, title=ask.title, audio=_Audio,
                            safe=host.safe, opener=opener)
    if what == "pronounce":
        from .pronounce_surface import PronounceSurface
        argv = ctl.pronounce_command(row, args["word"])[3:]  # after "python -m epub_tts_narrator.renderer"
        surface = PronounceSurface(surface_id, epoch, None, title=ask.title, audio_ref=audio_ref)
        run = PronounceFromCast(surface, ctl, row, args["word"], argv)
        surface.dispose = run.dispose
        surface.result_of_open = lambda answer: None
        run.start()
        return surface
    raise ValueError("The web page has no editor for " + what)
