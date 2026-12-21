"""A render run's actions as flows (stdlib; ``ui_flows``), over ``run_controller.RunController``.

The run shell binds these to its keys (``tui_widgets.run_flow``) and the web page offers them as
buttons (``web/run_surface.py``): the same questions, words and refusals. Each flow asks first and
acts last; the work is the controller's.
"""

from __future__ import annotations

from .attribution_edits import direction_question
from .ui_flows import Choice, Confirm, Done, FlowSpec, Multi, Refused, Run, Text, Wait, registry


def retry(ctl, item, why_not=None):
    """Retry a failed chapter or book (``RunController.retry``)."""
    if item is None:
        return Refused(why_not or "Highlight a failure first.")
    return Run(lambda: ctl.retry(item), lane="now")


def add_book(ctl, *, books=None, path_of=None):
    """Add books to the running queue: typed folders on the terminal, ``books`` (``[(ID, label)]``) on the web,
    each ID's folder given by ``path_of`` (the page never sees a folder)."""
    if (why := ctl.add_refusal()):
        return Refused(why)
    if books is not None:
        if not books:
            return Refused("No other analyzed book is in the library.")
        chosen = yield Multi("Add books to this render", list(books), minimum=1, order="options",
                             help="Space marks · Enter adds the marked books · Escape cancels",
                             too_few="Mark a book to add")
        paths = [path_of(item) for item in chosen] if path_of is not None else chosen
    else:
        text = yield Text("Add a book to this render", "", single_line=True, validate=ctl.check_book_paths,
                          help="The folder of an analyzed book (drop it from Finder; several, quoted, are fine). "
                               "Enter adds · Escape cancels")
        paths = ctl.check_book_paths(text)
    return Run(lambda: ctl.add_books(list(paths)), lane="add-book")


def _change_book(ctl, book, state, why_not, action):
    if why_not is None:
        why_not = ctl.book_refusal(book, state, action)
    if why_not is not None:
        return Refused(why_not)
    question = ctl.book_question(book, state, action)
    if question is not None:
        message, title, yes, no = question
        yield Confirm(message, title=title, yes=yes, no=no, danger=True)
    return Run(lambda: ctl.change_book(book, action), lane="change-book")


def cancel_book(ctl, book, state=None, why_not=None):
    """Take a book out of the running queue, or stop it at safe boundaries."""
    return (yield from _change_book(ctl, book, state, why_not, "cancel"))


def refresh_book(ctl, book, state=None, why_not=None):
    """Read a book again and start it over in its place."""
    return (yield from _change_book(ctl, book, state, why_not, "refresh"))


def dismiss_done(ctl):
    return Run(ctl.dismiss_done, lane="now")


def finish(ctl):
    """End the wait for retries (or close a queue whose books all finished)."""
    refusal, message, title, yes, danger = ctl.finish_question()
    if refusal:
        return Refused(refusal)
    yield Confirm(message, title=title, yes=yes, danger=danger)
    return Run(ctl.finish, lane="now")


def switch_node(ctl):
    """Turn a speech node off or on."""
    choices = ctl.node_choices()
    if not choices:
        return Refused("No speech node can be turned on or off now (only while a render on a worker pool runs)")
    value = yield Choice("Turn a speech node off or on", choices, filterable=False,
                         help="Enter chooses · Escape cancels")
    name, on = value
    if on is None:
        return Refused(f"{name} is changing; try again in a moment")
    return Run(lambda: ctl.switch_node(name, on), lane="switch-node")


def pause(ctl):
    return Run(ctl.pause, lane="now")


def stop(ctl):
    """Stop at safe boundaries, after confirming; while stopping, stop at once."""
    if not ctl.model.running:
        return Refused("The run has ended; nothing is running to stop.")
    message, title, yes = ctl.stop_question()
    yield Confirm(message, title=title, yes=yes, danger=True)
    return Run(ctl.stop, lane="now", starting="" if ctl.model.stopping else "Stopping at safe boundaries…")


def export_feedback(ctl):
    return Run(ctl.export_feedback, lane="feedback")


def resume(ctl, books=None):
    """Run the command again (only the given books of a queue); completed work is reused."""
    if (why := ctl.resume_refusal()):
        return Refused(why)
    return Run(lambda: ctl.resume(books), lane="now")


def edit_direction(ctl, item, passage):
    """Change a failed passage's direction, saved to the book; its next render uses it."""
    review = item.get("repair")
    if passage is None or review is None or getattr(review, "book", None) is None:
        return Refused("This failure has no single passage whose direction can be changed here.")
    if len(passage["segment_ids"]) != 1:
        return Refused(f"This passage joins {len(passage['segment_ids'])} lines of one paragraph; change a line's "
                       "direction with review-ui for this book, then render it again.")
    current = passage["directions"][0] if passage["directions"] else ""
    text = yield direction_question(current, where=f"Chapter {item['scope'].get('chapter')}",
                                    note="saved to the book at once · the words are the book's; for a word said "
                                         "wrong, use pronounce")
    return Run(lambda: ctl.save_direction(item, review, passage, text), lane="edit-direction")


def stream_again(ctl, item, history, start, key):
    """Render a voice's stream again from ``start``: its later takes in the chapter are set aside."""
    def rows_from():
        try:
            return history.stream_from(start, key)
        except (ValueError, OSError) as error:
            return error
    rows = yield Wait(rows_from, title="Reading the stream", lane="history-stream")
    if isinstance(rows, Exception):
        return Refused(f"Could not read the stream: {rows}")
    message = ctl.stream_question(start, rows)
    if message is None:
        return Refused("No take of this voice from there on is saved; retry the chapter instead.")
    yield Confirm(message, title="Render the stream again?", danger=True, yes="Render again")

    def work():
        ctl.set_aside_stream(item, history, rows)
        ctl.retry(item, fresh=True)
    return Run(work, lane="history-stream")


def avoid_history(ctl, item, history, rows):
    """The failed passage stops hearing ``rows``, then is retried with fresh takes."""
    def work():
        if ctl.avoid_history(item, history, rows):
            ctl.retry(item, fresh=True)
    return Run(work, lane="history-avoid")


def failure_action(ctl, view, action):
    """A repair of a failure's view that has no flow of its own (``takes``, ``heard``, ``log``…): its ID."""
    ids = [entry if isinstance(entry, str) else entry[0] for entry in view["actions"]]
    if action not in ids:
        return Refused("That repair does not apply to this failure now.")
    return Done(value=action)


# The run's own actions, as the run shell binds them and the web page lists them (scope "run": the
# whole run; "book": the highlighted book; "failure": the highlighted failure).
RUN_FLOWS = registry(
    FlowSpec("retry", "Retry", retry, scope="failure", keys="r",
             help="Retry the failed chapter or book first; verified takes are reused"),
    FlowSpec("add_book", "Add books", add_book, scope="run", keys="a", help="Add books to this render"),
    FlowSpec("cancel_book", "Cancel book", cancel_book, scope="book", keys="C",
             help="Take the book out of this render, or stop it at safe boundaries"),
    FlowSpec("refresh_book", "Refresh book", refresh_book, scope="book", keys="U",
             help="Read the book again and start it over in its place"),
    FlowSpec("dismiss_done", "Clear finished", dismiss_done, scope="run", keys="X",
             help="Clear finished and cancelled books from the list"),
    FlowSpec("finish", "Finish", finish, scope="run", keys="F", help="Stop waiting for retries"),
    FlowSpec("switch_node", "Speech nodes", switch_node, scope="run", keys="o",
             help="Turn a speech node off (freeing its memory) or on"),
    FlowSpec("pause", "Pause / resume", pause, scope="run", keys="p",
             help="Pause new speech and model requests; running ones finish"),
    FlowSpec("stop", "Stop", stop, scope="run", keys="ctrl+c",
             help="Stop at safe boundaries (again: stop immediately)"),
    FlowSpec("export_feedback", "Export feedback", export_feedback, scope="run", keys="e",
             help="Write the takes you judged differently from verification to take-feedback-review.json"),
    FlowSpec("resume", "Run again", resume, scope="run", keys="R",
             help="Run the command again; completed work is reused"),
    FlowSpec("edit_direction", "Change direction", edit_direction, scope="failure", menu=False,
             help="Change the failed passage's direction, saved to the book"),
)
