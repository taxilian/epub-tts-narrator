"""A book's cast on the web: the cast screen hosted inside its job's worker (stdlib).

``cast BOOK`` runs as a job; when it reaches its screen it hands its ``CastController`` to the
front end (``tui_support.active_surface_host``), and the worker serves it here. Every action is a
``renderer/cast_flows`` flow, the same the terminal's ``CastApp`` runs; the rows, statuses, details
and takes come from the controller, as the terminal draws them. Takes play in the browser (a flow's
``Play``, or a take's audio reference the server turns into a token).
"""

from __future__ import annotations

import re
import threading
from contextlib import contextmanager

from .audio import references
from .flows import ending_result
from .library import SHARED_VOICES
from .surfaces import Surface


def work_result(ending, value):
    """A flow's ending; a ``Run`` whose work returned a ``Done`` says its notice and names the flow it leads to
    (``value={"next": FLOW_ID}``) as ``then``, which the page starts on the same target."""
    from ..ui_flows import Done
    if isinstance(value, Done):
        result = ending_result(ending, None, value.notice or "")
        follow = value.value if isinstance(value.value, dict) else {}
        result["then"] = follow.get("next")
        if value.detail is not None:
            result.update(detail=value.detail, detail_title=value.detail_title)
        return result
    return ending_result(ending, None)


def job_rows(controller):
    """A controller's jobs (``tui_jobs``), as the page's jobs table shows them."""
    return [{"job_id": str(job.job_id), "label": job.label, "state": job.state, "lane": job.lane or "",
             "error": job.error or job.waiting or "", "error_type": job.error_type or "",
             "voice_id": (job.scope or {}).get("voice")} for job in controller.jobs.jobs()]


def log_rows(controller, limit=300):
    """A controller's log (``LoggedJobs.messages``), newest last."""
    return [{"seq": index, "severity": severity, "text": text}
            for index, (_, severity, text) in enumerate(list(controller.messages))][-limit:]


# What the cast's words call what is no action's button here (``ui_flows.act``).
BUTTONS = {"Tab to listen": "listen to them", "Tab to its takes": "go to its takes", "d (Share)": "“Use another voice”"}
# What a voice's page shows first, by the key of its action: what it should sound like, what it reads, its accent, what
# a person knows about it, a group's voices. The rest is under "More about this voice".
MAIN_DETAILS = {"e", "s", "A", "n", "C"}
MAIN_TITLES = {"Check", "Shared", "Recording from", "Derived from"}


class CastSurface(Surface):
    kind = "cast"

    def __init__(self, surface_id, epoch, controller, *, title="", audio_ref=str, open_sub=None):
        super().__init__(surface_id, epoch)
        self.ctl = controller
        self.title = title
        self.audio_ref = audio_ref        # a take's path as the server turns it into a token
        self.opener_of = open_sub         # open_sub(ask, sessions, web_flow) for the flows' editors
        self.closed = threading.Event()
        self.flows = controller.flows     # a book's actions, or the shared voices'
        self.files = None                 # what the book's voice files looked like when last read (``outside``)
        self.undecided = []               # the voices whose accent nobody has decided, by name

    @contextmanager
    def focused(self, target):
        voice_id = (target or {}).get("voice_id")
        with self.lock:
            if voice_id is not None and self.ctl.row(voice_id) is None:
                raise LookupError("That voice is no longer in the cast")
            yield self.ctl

    def flow_arguments(self, spec, model, target):
        target = dict(target or {})
        return (model, {"voice_id": target.get("voice_id"), "take": target.get("take"), "job": target.get("job"),
                        "segments": self._segments(target.get("segments"))})

    @staticmethod
    def _segments(value):
        """The lines chosen on the Read page to hear in another voice (the ``try`` flow), or None."""
        if value is None:
            return None
        if not isinstance(value, list) or not value or not all(isinstance(item, str) for item in value):
            raise ValueError("The lines to hear are a list of the book's lines")
        return value

    def opening(self):
        """The cast is read here: a ``CastController`` lists nothing until it is. Takes play in the browser from
        their own files, so no playback copies are made for this machine's player."""
        self.ctl.startup(playback_copies=False)
        self.ctl.watch_speech_model()
        self._read_accents()
        self.files = self._files()

    # The accent plan beside the cast, and what else changes the book's voices ---------------------

    def accent_controller(self):
        """The book's accent plan as it is saved now (the terminal's ``v``)."""
        return (self.ctl.accent_factory or self.ctl._accent_controller)()

    def _read_accents(self):
        try:
            self.undecided = self.ctl.undecided_accents(self.ctl.rows)
        except (ValueError, OSError):
            self.undecided = []           # generating says what is wrong; the list is still of use

    def _files(self):
        """The book-local files that decide how its voices sound, as they are now (``voice-*.json``, the notes)."""
        from pathlib import Path
        from .watch import signature
        if not self.ctl.in_book:
            return signature(self.ctl.watched_files())
        directory = (getattr(self.ctl.session, "bundle", None) or {}).get("directory")
        if not directory:
            return None
        found = sorted(Path(directory).glob("voice-*.json"))
        return signature([*found, *(Path(directory) / name for name in ("character-notes.json", "series-notes.json"))])

    def outside(self):
        """Whether something else changed the book's voices since they were last read here: the notes page, another
        command, a terminal. An untouched accent plan is then read again too."""
        now = self._files()
        if now == self.files:
            return False
        self.files = now
        self.ctl.voice_changes += 1
        if not self.ctl.in_book:
            self.ctl.changed_elsewhere()  # a book published a voice, or another program changed one
            self.files = self._files()
        return True

    def accents_saved(self):
        """The accent plan beside this cast was saved: its voices use the new accents."""
        self.ctl.log("Saved the accent plan; voices now use its accents.")
        self.files = self._files()        # the plan's own save is no news to it
        self.refreshed()

    def voice_mark(self, voice_id):
        """A character's voice as the accent plan shows it: its address, state and recording; None when not cast."""
        row = self.ctl.row(voice_id)
        if row is None:
            return None
        return {"slug": self.slugs()[voice_id], "status": self.ctl.status(row)[0],
                "audio": references(self._sample(row), self.audio_ref)}

    def result(self, flow_id, ending, value):
        from ..ui_flows import Done
        result = work_result(ending, value)
        if isinstance(ending, Done) and isinstance(ending.value, dict) and ending.value.get("cast") == "shared":
            result.update(value=None, page=SHARED_VOICES)   # the page goes there; this cast stays open
        return result

    def open_sub(self, ask, sessions, web_flow):
        if self.opener_of is None:
            raise ValueError("This view cannot open " + ask.what)
        return self.opener_of(ask, sessions, web_flow)

    def refreshed(self):
        """The controller reported a change (a job moved on, a line logged): read the cast again, then draw. A
        merge or rename that is saved closes this surface instead, as the terminal's screen exits: the command
        (``audition.casting_command``) opens the changed cast as a new one."""
        if self.ctl.ready_to_reopen():
            self.closed.set()
            return
        with self.lock:
            try:
                self.ctl.refresh()
            except Exception as error:  # noqa: BLE001 - as the terminal: said in the log, the page stays
                from ..tui_jobs import described
                self.ctl.log(f"Could not reread the cast: {described(error)}", "error")
            self._read_accents()
        self.redraw()

    def close(self):
        """What still runs (the cast's queued and running jobs)."""
        return [job.label for job in self.ctl.jobs.jobs() if job.active]

    def request_close(self, *, now=False):
        self.ctl.stop_watching()
        self.ctl.jobs.cancel_waiting()
        self.closed.set()

    # What the page draws ------------------------------------------------------------------------

    def snapshot(self):
        from ..renderer.cast_tui_model import SHARED_MARK, label, no_voice_words, share_note
        ctl = self.ctl
        with self.lock:
            counts = ctl.counts()
            rows = []
            for row, status, note in ctl.visible():
                rows.append({"voice_id": row["voice_id"], "label": label(row),
                             "shared": bool(share_note(row, ctl.rows)), "mark": SHARED_MARK.strip(),
                             "member": bool(row.get("member_of")) and not ctl.filter.by_status,
                             "status": status, "note": note.splitlines()[0].removesuffix(no_voice_words()).rstrip("; ") if note else "",
                             "earlier_book": row.get("earlier_book") or None})
            summary = [f"{ctl.ready()}/{len(ctl.rows)} ready"]
            if counts.get("missing"):
                summary.append(f"{counts['missing']} missing")
            if counts.get("failed"):
                summary.append(f"{counts['failed']} failed")
            if ctl.show_all:
                summary.append("all voices of the series")
            if ctl.speech_model:
                summary.append("speech model: " + ctl.speech_model)
            jobs = job_rows(ctl)
            slugs = self.slugs()
            for shown, (row, _, _) in zip(rows, ctl.visible()):
                shown["slug"] = slugs[row["voice_id"]]
                shown["audio"] = references(self._sample(row), self.audio_ref)
            return {"surface_id": self.surface_id, "kind": self.kind, "version": self.version(),
                    "drawn": getattr(self, "drawn", 0), "title": self.title, "summary": " · ".join(summary),
                    "filter": {"status": ctl.filter.status, "text": ctl.filter.text, "by_status": ctl.filter.by_status,
                               "show_all": ctl.show_all},
                    "rows": rows, "jobs": jobs, "slugs": {slug: voice_id for voice_id, slug in slugs.items()},
                    "statuses": [{"status": status, "count": count} for status, count in ctl.status_counts()],
                    "empty": None if rows else {"text": ctl.empty_words(), "filtered": ctl.hidden() > 0},
                    "log": log_rows(ctl),
                    "busy": [job["label"] for job in jobs if job["lane"] == "ask" and job["state"] in ("queued", "running")],
                    "in_book": ctl.in_book, "undecided": self.undecided, "accents_unsaved": bool(ctl.accents_unsaved()),
                    "compare": list(ctl.compare) if ctl.compare else None,
                    "flows": self.flow_rows(ctl)}

    def slugs(self):
        """Every voice's name in this page's address (``/book/cast/Mara``): what it is called, told apart by number."""
        from ..renderer.cast_tui_model import label
        slugs, taken = {}, set()
        for row in [*self.ctl.rows, *self.ctl.unused]:
            name = re.sub(r"[^\w~]+", "-", label(row)).strip("-").casefold() or "voice"
            slug, number = name, 2
            while slug in taken:
                slug, number = f"{name}-{number}", number + 1
            taken.add(slug)
            slugs[row["voice_id"]] = slug
        return slugs

    def _sample(self, row):
        """The accepted take's recording(s), or nothing."""
        try:
            return self.ctl.sample(row)
        except ValueError:
            return None

    def voice(self, voice_id):
        """One voice's details and takes, as the terminal's right-hand side shows them."""
        from ..renderer.cast_tui_model import candidate_rows, label
        with self.focused({"voice_id": voice_id}) as ctl:
            row = ctl.row(voice_id)
            status, note = ctl.status(row)
            takes = candidate_rows(row)
            actions = {item["candidate_id"]: self.flow_rows(ctl, scope="take", target={
                "scope": "take", "voice_id": voice_id, "take": item["candidate_id"]}) for item in takes}
            return {"voice_id": voice_id, "label": label(row), "earlier_book": row.get("earlier_book") or None,
                    "status": status, "note": note, "ready": bool(self._sample(row)),
                    "details": [{"title": title, "text": str(value), "key": key or "",
                                 "main": key in MAIN_DETAILS or title in MAIN_TITLES}
                                for title, value, key in ctl.details(row)],
                    "takes": [{"take": item["candidate_id"], "accepted": item["accepted"], "created": item["created"],
                               "designer": item["designer"], "clips": item["clips"], "verified": item["verified"],
                               "audio": references(item.get("audio"), self.audio_ref),
                               "marked": ctl.compare == (voice_id, item["candidate_id"]),
                               "actions": [flow["id"] for flow in actions[item["candidate_id"]] if flow["available"]]}
                              for item in takes],
                    "flows": [*(flow for flow in self.flow_rows(ctl, target={"scope": "voice", "voice_id": voice_id})
                                if flow["scope"] != "take"),
                              # Offered when any take can use it; each take names its own (``actions``).
                              *({**flow, "available": any(flow["id"] == one["id"] and one["available"]
                                                          for rows in actions.values() for one in rows)}
                                for flow in self.flow_rows(ctl, scope="take"))]}

    def view(self, change):
        """A list setting (not saved): status filter, text filter, sort by status, show every series voice."""
        from ..renderer.cast_tui_model import next_status_filter
        ctl = self.ctl
        with self.lock:
            if "status" in change:
                ctl.filter.status = next_status_filter(ctl.filter.status) if change["status"] == "next" else (
                    change["status"] or None)
            if "text" in change:
                ctl.filter.text = str(change["text"] or "")[:200]
            if "by_status" in change:
                ctl.filter.by_status = bool(change["by_status"])
            if "show_all" in change and bool(change["show_all"]) != ctl.show_all:
                ctl.toggle_all()
        self.changed()
