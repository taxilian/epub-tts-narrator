"""Every action of the published-book review, written once as a flow (``ui_flows``) over ``ReviewApp``.

The full-screen review (``review_tui_app``) and the web page (``web/review_surface``) both run these.
A flow acts on the passage or chapter the app is focused on (``info_segment_id``,
``chapter_index``); its driver sets that focus before each step. The words are the review's own.
"""

from __future__ import annotations

from .attribution_edits import DIRECTION_LIMIT
from .ui_flows import (Cancelled, Choice, Confirm, Done, FlowSpec, Multi, Open, Play, Refused, Run,
                       Speaker, Text, registry)


def _flat(value):
    from .review_tui import _flat as flat
    return flat(value)


def _rule_choice(title, words, current):
    """A person's choice among a text rule's values for the passage (``line_rules``), the current one marked."""
    return Choice(title, [(choice, label + ("  (now)" if choice == current else "")) for choice, label in words.items()],
                  filterable=False)


# Passage flows ------------------------------------------------------------------------------------


def speaker(app):
    """Who speaks the passage, on the shared speaker screen (as in resolve-speakers and verify-attribution)."""
    paragraphs = 6
    # A new character is offered only when the save that adds it would be allowed now.
    blocked = app.new_character_blocked()
    actions = ("more", "together", "unresolved") if blocked else ("more", "together", "new", "unresolved")
    while True:
        answer = yield Speaker(app.speaker_view(paragraphs), actions, note=blocked or "")
        if answer["action"] != "more":
            return Run(lambda: app.choose_speaker(answer))
        paragraphs += 6


def direction(app):
    from .attribution_edits import direction_question
    text = yield direction_question(app.direction(), note="saved with the other edits (S)")
    return Run(lambda: app.set_direction(text))


def spoken_text(app):
    segment_id = app.info_segment_id

    def check(text):
        from .text_edits import edit_spoken_text
        edit_spoken_text(app._segment(segment_id), text)

    book = app.book_text()
    text = yield Text(
        "Text read aloud", app.spoken_text(), validate=check,
        help=("Fix a typo; the book's text is kept and only this passage renders again · empty restores "
              "the book's words" + (f" (“{_flat(book)}”)" if book is not None else "")
              + " · Ctrl+S saves · Escape cancels"))
    return Run(lambda: app.set_spoken_text(text))


def space(app):
    if not app.can_set_space():
        return Refused("Only a spoken line can be heard in a space of its own; a voice's own space is set in the "
                       "cast screen (E).")
    choice = yield _rule_choice("Where is this line heard?", app.SPACE_WORDS, app.space_choice()[0])
    return Run(lambda: app.set_space(choice))


def controls(app):
    choices = app.control_choices()
    if not choices:
        return Refused("This line has no delivery changes, pauses or sounds to take off (a word's pronunciation is "
                       "chosen with pronounce).")
    kept = yield Multi("Which of this line's performance controls stay? Space marks, Enter keeps the marked ones",
                       choices, selected=[index for index, _ in choices], minimum=0, order="options")
    return Run(lambda: app.set_controls(kept))


def voices(app):
    kind = app.voices_kind()
    if kind is None and app.can_overlap():
        choice = yield _rule_choice("How is this line heard against the line before it?", app.OVERLAP_WORDS,
                                    app.overlap_choice()[0])
        return Run(lambda: app.set_overlap(choice))
    if kind is None:
        return Refused("This line has one voice. A group's voices are set up in the cast screen (C); "
                       "Speaker (e) marks named characters saying it together.")
    if kind == "simultaneous":
        from .ensembles import MODE_WORDS, SIMULTANEOUS_MODES
        mode = yield Choice("How do they say it together?", [(mode, f"{mode}: {MODE_WORDS[mode]}")
                                                             for mode in SIMULTANEOUS_MODES], filterable=False)
        return Run(lambda: app.set_simultaneous_mode(mode))
    choice = app.group_choices()
    from .renderer.cast_tui_model import MODE_WORDS
    mode = yield Choice("How do this line's voices speak?", [("default", f"The group's default ({choice['mode']})")]
                        + [(mode, f"{mode}: {MODE_WORDS[mode]}") for mode in MODE_WORDS], filterable=False)
    if mode == "default":
        return Run(lambda: app.set_line_voices())
    if mode in {"unison", "staggered", "layered", "split"}:
        members = yield Multi("Which voices say this line? Space marks several",
                              [(None, "All of the group's voices")] + choice["voices"])
        return Run(lambda: app.set_line_voices(mode=mode, members=members or None))
    if mode in {"pool", "alternate"}:
        voice = yield Choice("Which voice speaks this line?", [("auto", "Chosen by the plan")] + choice["voices"],
                             filterable=False)
        return Run(lambda: app.set_line_voices(mode=mode, members=None if voice == "auto" else [voice]))
    return Run(lambda: app.set_line_voices(mode=mode))


MURMUR_SHAPES = [("steady", "steady"), ("swell", "swell: it grows"), ("fade", "fade: it dies away"),
                 ("swell_fade", "swell, then fade")]
MURMUR_LEVELS = [("low", "low (about 24 dB under speech)"), ("medium", "medium (about 18 dB under speech)")]


def murmur(app):
    current = app.murmur_here()
    groups = app.murmur_groups()
    if not groups:
        return Refused("No character is a group yet; a group is proposed by analysis or set up in the cast screen.")
    if current is None:
        group = yield Choice("Whose murmur is heard from this passage?", groups, filterable=False)
        until = yield Choice("Where does the murmur end?", app.murmur_ends())
        shape = yield Choice("How does it sound over the span?", MURMUR_SHAPES, filterable=False)
        return Run(lambda: app.set_murmur(group=group, until=until, shape=shape))
    action = yield Choice(app.murmur_text(), [("end", "Change where it ends"), ("shape", "Change how it sounds"),
                                              ("level", "Change its level"), ("remove", "Remove it")],
                          filterable=False)
    if action == "remove":
        return Run(lambda: app.set_murmur(remove=True))
    if action == "end":
        until = yield Choice("Where does the murmur end?", app.murmur_ends())
        shape = yield Choice("How does it sound over the span?", MURMUR_SHAPES, filterable=False)
        return Run(lambda: app.set_murmur(group=current["group"], until=until, shape=shape))
    if action == "shape":
        shape = yield Choice("How does it sound?", MURMUR_SHAPES, filterable=False)
        return Run(lambda: app.set_murmur(shape=shape))
    level = yield Choice("How loud is it?", MURMUR_LEVELS, filterable=False)
    return Run(lambda: app.set_murmur(level=level))


def review_flag(app):
    return Run(app.toggle_review)


def ignore_line(app):
    return Run(app.set_line_ignored)


def play(app):
    row = app.accepted_take()
    if row is None:
        return Refused(app.notice)
    if not row.get("audio_path"):
        return Refused(f"Take {row.get('attempt', '?')} has no playable audio file.")
    yield Play(row["audio_path"], f"take {row.get('attempt', '?')}")
    return Done()


def sent(app):
    lines = app.sent_to_drama3()
    if lines is None:
        return Refused(app.notice)
    return Done(detail="\n".join(lines), detail_title="Sent to Drama 3 (audio shown as «…»)")


def takes(app):
    """Every take of the passage: listen, mark, and choose the one used (``Open("takes")``)."""
    chapter, clips = app.passage_clips()
    if not clips:
        return Refused(app.notice)
    index, part = 0, ""
    if len(clips) > 1:
        def name(position, clip):
            # A line several voices say together lists each voice's own takes.
            if clip.get("voice_id"):
                return f"{app.voice_label(clip['voice_id'])}'s takes"
            return f"Chunk {position + 1}/{len(clips)}  {clip['chunk_id']}"
        voiced = all(clip.get("voice_id") for clip in clips)
        index = yield Choice("Several voices say this line. Whose takes?" if voiced else
                             "This passage was rendered in several chunks. Which one?",
                             [(position, name(position, clip)) for position, clip in enumerate(clips)],
                             filterable=False)
        part = (f" — {app.voice_label(clips[index]['voice_id'])}" if clips[index].get("voice_id")
                else f" — chunk {index + 1}/{len(clips)}")
    clip = clips[index]
    review = app.take_review(chapter, clip)
    choice = yield Open("takes", {"review": review, "retired": lambda attempt: app.rerender_notice(chapter, attempt)},
                        title=f"Takes — chapter {app.chapter_index + 1}{part}")
    if not choice:
        return Cancelled()
    # As in the run shell: the take is judged good, and the recognizer learns when the person asked.
    return Run(lambda: app.use_take(chapter, clip, choice["attempt"], learn=choice.get("learn", False), review=review),
               lane="takes", busy="Switching the accepted take")


# Chapter and book flows ----------------------------------------------------------------------------


def ignore_chapter(app):
    index = app.chapter_index
    ignore = index not in app.ignored_chapters
    action = "Ignore" if ignore else "Restore"
    yield Confirm(f"{action} chapter {index + 1}? This saves now and applies to the next render and assemble; "
                  "unsaved attribution edits are unchanged.", title=f"{action} chapter {index + 1}", yes=action)

    def work():
        ok = app.set_ignored(index, ignore)
        if ok:
            app._sync_toc_selection()
        return ok
    return Run(work)


def rename_chapter(app):
    index = app.chapter_index
    current, original = app.chapter_title(index)

    def check(text):
        if text.strip():
            from .chapter_titles import check_title
            check_title(text)

    text = yield Text(f"Chapter {index + 1}'s title", current, validate=check, single_line=True,
                      help=f"Saved at once · empty: the title its file gives it (“{_flat(original)}”) · the next render "
                           "or assemble retags its audio, nothing rerenders · Escape cancels")
    return Run(lambda: app.set_chapter_title(index, text))


def book_details(app):
    book = app.book()
    field = yield Choice("Book title and author",
                         [("title", "Title: " + _flat(book["title"])),
                          ("authors", "Author(s): " + (_flat("; ".join(book["authors"])) or "(unknown)"))],
                         filterable=False)

    def check(text):
        from .book_details import check_title, split_authors
        check_title(text) if field == "title" else split_authors(text)

    if field == "title":
        text = yield Text("The book's title", book["title"], validate=check, single_line=True,
                          help="Saved at once · the next render or assemble uses it (spoken ending, tags, file name) · "
                               "Escape cancels")
    else:
        text = yield Text("The book's author(s)", "; ".join(book["authors"]), validate=check, single_line=True,
                          help="Separate several with ; · empty: no named author · saved at once · the next render "
                               "or assemble uses it · Escape cancels")
    return Run(lambda: app.set_book_details(**{field: text}))


def save(app):
    return Run(app.save, lane="save", busy="Saving your edits", starting="Saving…")


def discard(app):
    count = app.unsaved_count()
    if not count:
        return Refused("Nothing to discard.")
    yield Confirm(f"Discard {count} unsaved edit(s)? The book stays as it was saved.", title="Discard edits",
                  yes="Discard", danger=True)

    def work():
        app.discard()
        app.notice = f"{count} unsaved edit(s) discarded."
        return True
    return Run(work)


def drop_stale_lines(app):
    count = len(app.stale_lines)
    if not count:
        return Refused("No ignored line has changed.")
    yield Confirm(f"{count} ignored line(s) no longer match this book's words: their paragraphs changed since they "
                  "were ignored. The next render refuses until they are dropped. Drop them? Their passages are then "
                  "read again; ignore them again if you still want them left out.",
                  title="Ignored lines that changed", yes="Drop", no="Keep")
    return Run(app.drop_stale_lines)


def _voices_label(app):
    if app.voices_kind():
        return "How this line's several voices speak"
    return "Said over the line before it (cuts in, or at the same moment)"


FLOWS = registry(
    FlowSpec("speaker", "Speaker", speaker, keys="e,f2", label_for=lambda app: "Change the speaker (existing cast only)",
             help="Reassign the passage to existing cast members"),
    FlowSpec("direction", "Direction", direction, keys="d,f3",
             label_for=lambda app: "Edit the delivery direction",
             help=f"Edit the delivery direction (at most {DIRECTION_LIMIT} characters)"),
    FlowSpec("text", "Text", spoken_text, keys="x,f5", label_for=lambda app: "Correct the text read aloud (a typo)",
             help="Correct the words read aloud for the passage (a typo); empty restores the book's words"),
    FlowSpec("voices", "Voices", voices, keys="v", label_for=_voices_label,
             available=lambda app: bool(app.voices_kind() or app.can_overlap()),
             help="For a group's line or a line said together: how its several voices speak"),
    FlowSpec("space", "Space", space, keys="a", show=False,
             label_for=lambda app: "The space it is heard in (a room, a hall, a vast space, or none)",
             available=lambda app: app.can_set_space(),
             help="The room a spoken line is heard in (the text's choice, a room, a hall, a vast space, or none)"),
    FlowSpec("review", "Review flag", review_flag, keys="r,f4", label_for=lambda app: "Turn the review flag on or off",
             help="Turn the passage's review flag on or off"),
    FlowSpec("ignore_line", "Ignore line", ignore_line, menu=True, show=False,
             label_for=lambda app: "Restore this line" if app.line_ignored()
             else "Leave this line out of the audiobook (ignore it)",
             help="Leave the line out of the next render and assemble, or restore it (saved at once)"),
    FlowSpec("play", "Play", play, keys="p", label_for=lambda app: "Play the accepted take",
             help="Play the passage's accepted take"),
    FlowSpec("takes", "Takes", takes, keys="t", label_for=lambda app: "Listen to every take; change which one is used",
             help="Listen to every take of the passage and change which one is used"),
    FlowSpec("sent", "Sent", sent, keys="o", label_for=lambda app: "Show exactly what Drama 3 was given",
             help="Show exactly what Drama 3 was given for the passage's accepted take"),
    FlowSpec("controls", "Controls", controls, keys="u", show=False, menu=False,
             help="The line's in-line performance: keep or take off its delivery changes, pauses and sounds"),
    FlowSpec("murmur", "Murmur", murmur, keys="m", menu=False,
             help="Add, change or remove a group's murmur under passages from here"),
    FlowSpec("save", "Save", save, scope="book", keys="S,ctrl+s",
             help="Publish the edits (backups kept; series books rebound)"),
    FlowSpec("discard", "Discard", discard, scope="book", help="Throw away the unsaved edits"),
    FlowSpec("ignore_chapter", "Ignore chapter", ignore_chapter, scope="chapter", keys="I", show=False,
             label_for=lambda app: ("Restore this chapter" if app.chapter_index in app.ignored_chapters
                                    else "Leave this chapter out of the audiobook"),
             help="Ignore the highlighted chapter in the next render and assemble, or restore it"),
    FlowSpec("rename_chapter", "Rename chapter", rename_chapter, scope="chapter", keys="c",
             label_for=lambda app: "Rename this chapter",
             help="Rename the highlighted chapter (empty: its file's title); saved at once"),
    FlowSpec("book", "Title/author", book_details, scope="book", keys="b,B",
             help="Change the book's title or author (saved at once; used by the next render or assemble)"),
    FlowSpec("drop_stale_lines", "Drop changed ignores", drop_stale_lines, scope="book", menu=False,
             available=lambda app: bool(app.stale_lines),
             help="Drop ignored lines whose words changed since they were ignored"),
)
