"""The web driver of flows (``ui_flows``): one protocol for every surface (stdlib; WEB_DESIGN.md §3).

``POST /api/surfaces/{sid}/flows`` starts a flow on a target; ``POST /api/flows/{id}`` answers its
question; ``DELETE`` cancels. Each step is one call under the surface's lock with its focus set
(``surface.focused(target)``), after checking the surface has not changed since the flow began.
Option IDs are minted per question and the answer is looked up in that question's own options:
a value from the browser is never used as data. ``Run`` on a lane, and ``Wait``, finish on the
surface's lane thread and reach the page as ``flow_result``/``flow_ask`` events.
"""

from __future__ import annotations

import secrets
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

from .. import ui_flows
from .audio import references

IDLE_SECONDS = 30 * 60
REQUESTS_KEPT = 500


class Refresh(Exception):
    """The surface changed since the flow began: nothing changed; open it again."""


class Lanes:
    """One worker thread per lane name, so a lane's work runs in order and apart from requests."""

    def __init__(self):
        self._lock = threading.Lock()
        self._lanes: dict[str, ThreadPoolExecutor] = {}
        self._active: dict[str, list[str]] = {}

    def submit(self, lane, work, busy=""):
        with self._lock:
            executor = self._lanes.get(lane)
            if executor is None:
                executor = self._lanes[lane] = ThreadPoolExecutor(1, thread_name_prefix=f"lane-{lane}")
            self._active.setdefault(lane, []).append(busy or lane)

        def run():
            try:
                return work()
            finally:
                with self._lock:
                    self._active[lane].pop(0)
        return executor.submit(run)

    def busy(self) -> list[str]:
        """What the lanes are doing or about to do (``quit_when_idle``'s ``describe``)."""
        with self._lock:
            return [what for queued in self._active.values() for what in queued]

    def shutdown(self):
        with self._lock:
            for executor in self._lanes.values():
                executor.shutdown(wait=False, cancel_futures=True)


class WebFlow:
    def __init__(self, flow_id, surface, spec_id, target, flow):
        self.id = flow_id
        self.surface, self.spec_id, self.target, self.flow = surface, spec_id, target, flow
        self.counter = surface.counter
        self.ask_id = None
        self.option_ids: dict[str, object] = {}
        self.sub = None
        self.used = time.monotonic()
        self.waiting = False


class FlowSessions:
    def __init__(self, hub, audio, surfaces, *, clock=time.monotonic):
        self.hub, self.audio, self.surfaces, self.clock = hub, audio, surfaces, clock
        self._lock = threading.Lock()
        self._flows: dict[str, WebFlow] = {}
        self._started: OrderedDict[str, dict] = OrderedDict()
        self._answered: OrderedDict[str, dict] = OrderedDict()   # "flow:request" → the response it got

    # Requests ---------------------------------------------------------------------------------

    def start(self, surface, flow_id, target, version, request_id=None) -> dict:
        self._expire()
        if request_id and (earlier := self._remembered(self._started, request_id)) is not None:
            return earlier
        spec = surface.flows.get(flow_id)
        if spec is None:
            raise LookupError("No such action here")
        if version is not None and version != surface.version():
            raise Refresh()
        flow_key = secrets.token_urlsafe(12)
        with surface.focused(target) as model:
            flow, item = ui_flows.begin(spec.flow, *surface.flow_arguments(spec, model, target))
            web_flow = WebFlow(flow_key, surface, flow_id, target, flow)
            with self._lock:
                self._flows[flow_key] = web_flow
            response = self._respond(web_flow, item)
        if request_id:
            self._remember(self._started, request_id, response)
        self._forward(surface, response)
        return response

    def answer(self, flow_key, ask_id, answer, request_id=None) -> dict:
        self._expire()
        if request_id and (earlier := self._answered.get(f"{flow_key}:{request_id}")) is not None:
            return earlier
        web_flow = self._flow(flow_key)
        surface = web_flow.surface
        with surface.focused(web_flow.target) as _model:
            if surface.counter != web_flow.counter:
                self._end(web_flow)
                raise Refresh()
            if web_flow.ask_id is None or ask_id != web_flow.ask_id:
                raise ValueError("This question was already answered")
            ask = web_flow.flow.ask
            try:
                item = web_flow.flow.answer(self._value(web_flow, ask, answer))
            except ValueError as error:
                return _response(web_flow, ask=self._ask(web_flow, ask, error=str(error)))
            response = self._respond(web_flow, item)
        if request_id:
            with self._lock:
                self._remember(self._answered, f"{flow_key}:{request_id}", response)
        self._forward(surface, response)
        return response

    def cancel(self, flow_key) -> dict:
        web_flow = self._flow(flow_key)
        with web_flow.surface.lock:
            web_flow.flow.cancel()
        self._end(web_flow)
        return _response(web_flow, result=_result(ui_flows.Cancelled()))

    # Steps ------------------------------------------------------------------------------------

    def _respond(self, web_flow, item) -> dict:
        """The answer for one step: a question, waiting on a lane, or the ending (held under the surface lock)."""
        web_flow.used = self.clock()
        if isinstance(item, ui_flows.Wait):
            self._wait(web_flow, item)
            return _response(web_flow, waiting=item.lane, busy=item.title)
        if isinstance(item, ui_flows.Ask):
            return _response(web_flow, ask=self._ask(web_flow, item))
        if isinstance(item, ui_flows.Run) and item.lane != "now":
            self._run_on_lane(web_flow, item)
            return _response(web_flow, waiting=item.lane, busy=item.busy)
        result = self._finish(web_flow, item)
        return _response(web_flow, result=result)

    def _finish(self, web_flow, ending) -> dict:
        surface = web_flow.surface
        value = None
        if isinstance(ending, ui_flows.Run):
            value = ending.work()
        result = surface.result(web_flow.spec_id, ending, value)
        self._end(web_flow)
        if isinstance(ending, ui_flows.Run):
            surface.changed()
        return result

    def _run_on_lane(self, web_flow, ending):
        surface = web_flow.surface
        web_flow.waiting = True

        def work():
            try:
                with surface.focused(web_flow.target):
                    result = self._finish(web_flow, ending)
            except Exception as error:  # noqa: BLE001 — every failure reaches the page as the flow's result
                self._end(web_flow)
                result = _error_result(surface, error)
            self.hub.publish("flow_result", {**_response(web_flow, result=result), "surface_id": surface.surface_id})
        surface.lanes.submit(ending.lane, work, ending.busy)

    def _wait(self, web_flow, ask):
        surface = web_flow.surface
        web_flow.waiting = True

        def work():
            try:
                value = ask.compute()
                with surface.focused(web_flow.target):
                    web_flow.waiting = False
                    response = self._respond(web_flow, web_flow.flow.answer(value))
            except Exception as error:  # noqa: BLE001
                self._end(web_flow)
                response = _response(web_flow, result=_error_result(surface, error))
            if response["waiting"] is None:
                kind = "flow_ask" if response["ask"] is not None else "flow_result"
                self.hub.publish(kind, {**response, "surface_id": surface.surface_id})
        surface.lanes.submit(ask.lane, work, ask.title)

    def _ask(self, web_flow, ask, *, error=None) -> dict:
        if web_flow.ask_id is None or error is None:
            web_flow.ask_id = secrets.token_urlsafe(8)
            web_flow.option_ids = {}
        shape = {"ask_id": web_flow.ask_id, "kind": ask.kind, "title": ask.title, "help": ask.help,
                 "error": error}

        def option_rows(choices):
            rows = []
            for index, option in enumerate(choices):
                option_id = f"o{index}"
                web_flow.option_ids[option_id] = option.value
                rows.append({"id": option_id, "label": option.label, "detail": option.detail,
                             "disabled": option.disabled})
            return rows

        if isinstance(ask, ui_flows.Choice):
            shape.update(options=option_rows(ask.choices), filterable=ask.filterable, filter=ask.filter)
        elif isinstance(ask, ui_flows.Multi):
            rows = option_rows(ask.choices)
            selected = [row["id"] for row, option in zip(rows, ask.choices) if option.value in ask.selected
                        and option.value is not None]
            shape.update(options=rows, selected=selected, minimum=ask.minimum, order=ask.order,
                         too_few=ask.too_few, none=[row["id"] for row, option in zip(rows, ask.choices)
                                                    if option.value is None])
        elif isinstance(ask, ui_flows.Text):
            shape.update(initial=ask.initial, limit=ask.limit, single_line=ask.single_line, send=ask.send)
        elif isinstance(ask, ui_flows.Confirm):
            shape.update(message=ask.message, yes=ask.yes, no=ask.no, danger=ask.danger)
        elif isinstance(ask, ui_flows.Speaker):
            shape.update(speaker_shape(ask.view, ask.actions, ask.note))
        elif isinstance(ask, ui_flows.NewCharacter):
            from ..speaker_decisions import SPEAKER_WORDS
            shape.update(words=dict(SPEAKER_WORDS))
        elif isinstance(ask, ui_flows.Play):
            shape.update(audio=references(ask.audio, self.audio.url))
        elif isinstance(ask, ui_flows.Open):
            if web_flow.sub is None:
                web_flow.sub = web_flow.surface.open_sub(ask, self, web_flow)
            shape.update(what=ask.what, surface_id=web_flow.sub.surface_id)
        return shape

    def _value(self, web_flow, ask, answer):
        """The flow's answer for the browser's: options looked up by their IDs, the rest checked by the question."""
        if isinstance(ask, ui_flows.Choice):
            if answer not in web_flow.option_ids:
                raise ValueError("Choose one of the options")
            return web_flow.option_ids[answer]
        if isinstance(ask, ui_flows.Multi):
            if not isinstance(answer, list) or any(item not in web_flow.option_ids for item in answer):
                raise ValueError("Choose from the options")
            values = [web_flow.option_ids[item] for item in answer]
            return [] if None in values else values
        if isinstance(ask, ui_flows.Open):
            return None if answer is None else web_flow.sub.result_of_open(answer)
        return answer

    # Sub-surfaces answering their opener ------------------------------------------------------

    def _forward(self, surface, response):
        """A sub-surface's flow that chose a value (a take to use) answers the flow that opened it."""
        result = response["result"] or {}
        opener = getattr(surface, "opener", None)
        if opener is None or result.get("kind") != "done" or result.get("value") is None:
            return
        sessions, web_flow = opener
        sessions.answer_open(web_flow, result["value"])

    def answer_open(self, web_flow, value):
        """A sub-surface's own flow chose its result: answer the flow that opened it (on that flow's surface)."""
        surface = web_flow.surface
        with surface.focused(web_flow.target):
            if web_flow.id not in self._flows:
                return
            response = self._respond(web_flow, web_flow.flow.answer(value))
        if response["waiting"] is None:
            kind = "flow_ask" if response["ask"] is not None else "flow_result"
            self.hub.publish(kind, {**response, "surface_id": surface.surface_id})

    # Book-keeping -----------------------------------------------------------------------------

    def _flow(self, flow_key) -> WebFlow:
        with self._lock:
            web_flow = self._flows.get(flow_key)
        if web_flow is None:
            raise LookupError("This action has ended; start it again")
        return web_flow

    def _end(self, web_flow):
        with self._lock:
            self._flows.pop(web_flow.id, None)
        if web_flow.sub is not None:
            self.surfaces.drop(web_flow.sub.surface_id)

    def _expire(self):
        now = self.clock()
        with self._lock:
            idle = [web_flow for web_flow in self._flows.values()
                    if not web_flow.waiting and now - web_flow.used > IDLE_SECONDS]
        for web_flow in idle:
            try:
                web_flow.flow.cancel()
            finally:
                self._end(web_flow)

    def open_flows(self):
        with self._lock:
            return list(self._flows.values())

    @staticmethod
    def _remembered(store, request_id):
        return store.get(request_id)

    @staticmethod
    def _remember(store, request_id, response):
        store[request_id] = response
        while len(store) > REQUESTS_KEPT:
            store.popitem(last=False)


MENU_ROW = {"kind": "", "text": "", "role_id": None, "roles": [], "label": "", "number": None, "note": "",
            "best": False, "action": None, "detail": ""}


def speaker_shape(view, actions, note="") -> dict:
    """What the speaker dialog draws (``SpeakerAsk``), for a flow's question and a job's alike."""
    from ..review_tui_model import role_slots, web_palette
    from ..speaker_decisions import SPEAKER_WORDS, speaker_menu, together_choices
    palette = web_palette()
    slots = role_slots(view.get("roles", []))
    colours = {role_id: palette[slot % len(palette)] for role_id, slot in slots.items() if slot is not None}
    return {"view": view, "actions": list(actions), "note": note, "words": dict(SPEAKER_WORDS), "colours": colours,
            "menu": [_menu_row(row) for row in speaker_menu(view, actions)],
            "together": [role["role_id"] for role in together_choices(view)]}


def _menu_row(row) -> dict:
    """A speaker menu row with every field (``schema.SpeakerMenuRow``); a group's index is not needed here."""
    return {**MENU_ROW, **{key: value for key, value in row.items() if key in MENU_ROW}}


def _response(web_flow, *, ask=None, waiting=None, busy=None, result=None) -> dict:
    """A step's reply, every key always there (``schema.FlowResponse``)."""
    return {"flow_id": web_flow.id, "ask": ask, "waiting": waiting, "busy": busy or None, "result": result}


def _error_result(surface, error) -> dict:
    return {"kind": "error", "ok": False, "notice": surface.safe(error), "detail": None, "detail_title": "",
            "value": None, "then": None, "page": None}


def _result(ending, value=None, notice="") -> dict:
    kind = {ui_flows.Run: "run", ui_flows.Done: "done", ui_flows.Refused: "refused",
            ui_flows.Cancelled: "cancelled"}[type(ending)]
    ok = kind in {"run", "done"} and value is not False
    if isinstance(ending, ui_flows.Refused):
        notice = ending.reason
    elif isinstance(ending, ui_flows.Done) and ending.notice:
        notice = ending.notice
    return {"kind": kind, "ok": ok, "notice": notice,
            "detail": getattr(ending, "detail", None), "detail_title": getattr(ending, "detail_title", ""),
            "value": getattr(ending, "value", None) if isinstance(ending, ui_flows.Done) else None, "then": None,
            "page": None}


ending_result = _result
