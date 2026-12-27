"""What the questions ``analyze BOOK`` reruns ask look like on screen (stdlib only, no Textual).

Inside the run shell each review's question opens its own screen
(``rerun_review_tui``) instead of the generic line-prompt dialog: the cast
review's "are these one character?" (M/K/L), the gender check's "use the new
description?" (F/L), and the narrator check's "use the new voices?" (A/L/K).
A change of voice is always drawn as OLD and NEW side by side (``_old_new``).
The functions here turn what the review already worked out into a plain
``view`` dict the screen draws, so they can be tested offline. The answer
comes back as the same letter the line prompt takes and goes through the same
code; on a plain terminal the line prompt is unchanged.
"""

from __future__ import annotations

NO_SCREEN = object()

# Each question's lettered answers ([(letter, label, variant)]), drawn as buttons by every front end.
CHOICES = {
    "merge": (("m", "Merge them", "primary"), ("k", "Keep them apart", "default"), ("l", "Decide later", "default")),
    "gender": (("f", "Use the new description", "primary"), ("l", "Keep the old one", "default")),
    "narrator": (("a", "Use the new voices", "primary"), ("l", "Keep the old voices", "default"),
               ("k", "Keep the old voices and stop checking this book", "default")),
    "joint": (("j", "Say it together", "primary"), ("k", "Keep it as it is", "default"),
               ("l", "Decide later", "default")),
    "split": (("s", "Split them", "primary"), ("k", "Keep them together", "default"),
               ("l", "Decide later", "default")),
}


def ask_on_screen(screen_name, view):
    """The letter answered on the open full-screen UI's ``rerun_review_tui.<screen_name>``.

    ``NO_SCREEN`` when no full-screen UI is open (ask on the line instead).
    """
    from .question_channel import SCREEN_KINDS, Question, active_host
    ask = active_host()
    if ask is None:
        return NO_SCREEN
    return ask(Question(SCREEN_KINDS[screen_name], view))


def ask_line(question, letters, *, default="l"):
    """One of ``letters`` typed on the line after ``question`` (asked again until it is one); ``default`` at
    the end of input. The terminal form of every rerun question."""
    import sys
    letters = tuple(letters)
    choices = ", ".join(letter.upper() for letter in letters[:-1]) + f" or {letters[-1].upper()}"
    while True:
        print(question, end="", flush=True)
        try:
            answer = sys.stdin.readline()
        except (EOFError, KeyboardInterrupt, OSError):
            answer = ""
        if answer == "":
            print()
            return default
        answer = answer.strip().casefold()[:1]
        if answer in letters:
            return answer
        print(f"Please enter {choices}.")


def decide(screen_name, view, question, letters, *, default="l", show=None):
    """A rerun question's answer, one of ``letters``: on the run shell's ``screen_name`` screen when one is
    open (anything else it returns is ``default``), else on the line after ``show()`` prints the view."""
    answer = ask_on_screen(screen_name, view)
    if answer is NO_SCREEN:
        if show is not None:
            show()
        return ask_line(question, letters, default=default)
    return answer if answer in letters else default


def _capital(text):
    return text[:1].upper() + text[1:]


def _lines(count):
    return f"{count} line" + ("" if count == 1 else "s")


def merge_view(plan, why):
    """The cast review's question about one pair, from ``character_merge_command.plan_merge``'s plan."""
    from .character_merge import name_key
    kept, absorbed = plan.kept, plan.absorbed
    same = name_key(kept["name"]) == name_key(absorbed["name"])
    kept_label = f"{kept['name']} on the left" if same else kept["name"]
    absorbed_label = f"{absorbed['name']} on the right" if same else absorbed["name"]
    this_book = plan.books[0]

    def card(entry, heading, voice, lines, first):
        return {"heading": heading, "name": entry["name"], "aliases": list(entry.get("aliases", [])),
                "description": " ".join(entry.get("description", "").split()), "first_line": first or "",
                "lines": lines, "voice": _capital(voice),
                "from": (f"From an earlier book: {plan.origins[entry['id']]}" if entry["id"] in plan.origins
                         else f"New in {this_book.title}")}

    moved = this_book.moved_lines
    # The cards name the earlier book; an entry from one always stays.
    reason = "an entry from an earlier book always stays" if plan.fixed else plan.reason
    summary = f"Merging keeps {kept_label}, because {reason}. " + (
        f"{_capital(absorbed_label)}'s {_lines(moved)} {'moves' if moved == 1 else 'move'} to {kept_label}'s voice "
        f"and will be rendered again."
        if moved else f"{_capital(absorbed_label)} has no lines in this book, so nothing is rendered again.")
    later = plan.books[1:]
    notes = []
    if this_book.joined_lines:
        notes.append(f"{this_book.joined_lines} passage(s) they speak together become one voice.")
    if plan.absorbed_voice.startswith("accepted"):
        notes.append(f"The recording accepted for {absorbed_label} will no longer be used.")
    if later:
        notes.append(f"Later books follow: {sum(book.moved_lines for book in later)} more line(s) in "
                     + ", ".join(book.title for book in later) + ".")
    if plan.earlier:
        notes.append(f"Earlier books keep {absorbed['name']} as a separate entry: " + ", ".join(plan.earlier) + ".")
    others = [name for name in plan.names if name_key(name) != name_key(plan.name)]
    return {"title": "Are these the same character?", "book": this_book.title, "why": _capital(why) + ".",
            "entries": [card(kept, "KEPT: its voice speaks all their lines", plan.kept_voice, plan.kept_lines, plan.kept_first),
                        card(absorbed, "MERGED INTO IT: its voice is no longer used", plan.absorbed_voice, plan.absorbed_lines,
                             plan.absorbed_first)],
            "summary": summary,
            "afterwards": f"Afterwards: {plan.name}" + (", also called " + ", ".join(others) if others else ""),
            "notes": notes, "details": plan.text}


def gender_view(row, description, current, wanted, why, fixed):
    """The gender check's question about one character whose voice already exists."""
    aliases = [name for name in row.get("aliases", []) if name.strip()]
    return {"title": f"Is {row['name']}'s voice the right gender?", "name": row["name"], "aliases": aliases,
            "current": current or "no gender", "wanted": wanted, "why": _capital(why) + ".",
            "description": " ".join(description.split()), "fixed": " ".join(fixed.split()),
            "voice": "Only the description changes. The recording made from the old one stays in use until you "
                     "recast the voice (cast BOOK)."}


def _passages(count):
    return f"{count} passage" + ("" if count == 1 else "s")


def _same_speaker(old, new):
    """Whether the passages stay with one character, only on another narration voice of theirs."""
    return old["character"] is not None and old["character"] == new["character"]


def voice_moves(rows):
    """``narrator_review.span_rows`` as one entry per change of voice, wherever in the book it happens.

    ``[{"old", "new", "same", "count", "places": [(where, count)], "example", "quote"}]``, the largest first
    and those that stay with their speaker (``same``) last.
    """
    moves = {}
    for row in rows:
        for change in row["changes"]:
            key = (change["old"]["voice_id"], change["new"]["voice_id"])
            move = moves.setdefault(key, {"old": change["old"], "new": change["new"], "count": 0, "places": [],
                                          "same": _same_speaker(change["old"], change["new"]),
                                          "example": change["example"], "quote": ""})
            move["count"] += change["count"]
            move["places"].append((row["label"], change["count"]))
            move["quote"] = move["quote"] or row["quote"]
    return sorted(moves.values(), key=lambda move: (move["same"], -move["count"]))


def _sounds(voice):
    return f"{voice['name']}: {voice['description']}" if voice["description"] else voice["name"]


def voice_move_lines(rows, *, asked):
    """``voice_moves`` for a plain terminal or the log. ``asked``: a person still decides whether they happen."""
    lines = []
    for move in voice_moves(rows):
        count = _passages(move["count"])
        if move["same"]:
            lines.append(f"  {count} {'would stay' if asked else 'stay'} with {move['new']['name']}, as narration of "
                         "their own.")
            continue
        lines += [f"  {count} {'would change' if asked else 'change'} voice:",
                  f"    OLD voice: {_sounds(move['old'])}", f"    NEW voice: {_sounds(move['new'])}"]
    return lines


def narrator_view(rows, notes, *, own_voices, main=None):
    """The narrator check's question: which narration passages change voice, from which voice to which.

    ``rows`` are ``narrator_review.span_rows``; ``main`` is ``(old name, new name)`` when the
    book's main narrator changes (new name None: part of the narration is told by no character).
    """
    moves = voice_moves(rows)
    moved = sum(move["count"] for move in moves if not move["same"])
    summary = (f"{_passages(moved)} of narration would change from an old voice to a new one."
               if moved else "No narration passage would be heard in someone else's voice.")
    if moves:
        summary += " The change is heard after the next render."
    if main is not None and main[1] is None:
        summary = (f"{main[0]} would no longer be the main narrator: part of the book's narration is told by none "
                   "of its characters, so a separate narrator voice reads that. " + summary)
    elif main is not None:
        summary = (f"The main narrator would become {main[1]} (it is {main[0] or 'none of the characters'} now), "
                   "because they tell more of the narration than anyone else. " + summary)
    if own_voices:
        summary += (" Each character's narration gets its own voice, linked to the character's recording and "
                    "accent.")
    return {"title": "Change the voice of these narration passages?", "notes": " ".join(notes.split()),
            "moves": moves, "moved": moved, "summary": summary,
            "kept": sum(not row["changed"] for row in rows)}


def joint_view(document, row, speakers, quote):
    """The joint-line check's question about a line a person gave to one speaker."""
    roles = {role["id"]: role for role in document["cast"]["roles"]}
    names = {character["id"]: character["name"] for character in document["cast"]["characters"]}

    def name(role_id):
        return names.get(roles.get(role_id, {}).get("character_id"), role_id)
    paragraph = next(block["text"] for block in document["source"]["blocks"] if block["id"] == row["block_id"])
    together = [name(role_id) for role_id in speakers]
    return {"title": "Do they say this together?", "line": row["text"], "paragraph": " ".join(paragraph.split()),
            "now": f"{name(row['role_id'])} alone (you chose)", "together": ", ".join(together),
            "speakers": together, "why": f"The book: “{quote}”.",
            "afterwards": "Saying it together renders the line in every one of these voices at once; only this "
                          "line changes. Keeping it is remembered and not asked again."}


def split_view(document, character_id, split, target, created, moved, held):
    """The character split's question: which of an entry's lines go to which other character."""
    characters = {row["id"]: row for row in document["cast"]["characters"]}
    source = characters[character_id]
    texts = {row["id"]: row["text"] for row in document["segments"]}
    lines = [" ".join(texts[segment_id].split())[:120] for segment_id in moved[:12]]
    if len(moved) > 12:
        lines.append(f"…and {len(moved) - 12} more")
    goes = f"a new character, {target['name']}" if created else target["name"]
    notes = []
    if created:
        notes.append(f"{target['name']}: {split['description']} A new voice is cast for it (cast BOOK).")
    if held:
        notes.append(f"{_lines(len(held))} you chose for {source['name']} {'stays' if len(held) == 1 else 'stay'} "
                     "(add --reconsider-choices to move them too).")
    notes.append(f"{source['name']} keeps its other lines and its voice. Keeping them together is remembered.")
    return {"title": f"Are some of {source['name']}'s lines someone else's?",
            "summary": f"{_capital(_lines(len(moved)))} of {source['name']} would go to {goes}.",
            "why": f"The book: “{split['evidence']['quote']}”.", "from": source["name"], "to": target["name"],
            "lines": lines, "notes": notes}


# What each question shows, as plain blocks every front end draws ------------------------------
#
# A block is {"style", "parts"}: ``parts`` are [text, emphasis] pairs (emphasis "", "bold", "quiet",
# "italic", "warn"); ``style`` is "why", "summary", "note", "box", "plain", "details" (shown on request) or
# "cards" (``cards``: one list of blocks per card, side by side).


def _block(style, *parts):
    return {"style": style, "parts": [[text, emphasis] for text, emphasis in parts]}


def _card_blocks(entry):
    count = entry["lines"]
    parts = [(f" {entry['heading']} ", "bold"), ("\n", ""), (entry["name"], "bold")]
    if entry["aliases"]:
        parts.append(("  also " + ", ".join(entry["aliases"]), "quiet"))
    parts.append(("\n", ""))
    if entry["description"]:
        parts.append((entry["description"] + "\n", ""))
    parts += [("\nFirst line: ", "quiet"), ((entry["first_line"] or "none in this book") + "\n", "italic"),
              (f"\n{count} line{'' if count == 1 else 's'} in this book · {entry['voice']}\n", ""),
              (entry["from"], "quiet")]
    return [_block("plain", *parts)]


def _old_new(old, new):
    """Two cards side by side, the old on the left: ``old`` and ``new`` are ``(heading, name, text, when)``."""
    def card(heading, name, text, when):
        parts = [(heading, "bold"), ("\n" + when + "\n", "quiet")]
        if name:
            parts.append(("\n" + name, "bold"))
        if text:
            parts.append(("\n" + text, ""))
        return [_block("plain", *parts)]
    return {"style": "cards", "parts": [], "cards": [card(*old), card(*new)]}


# Places listed for one change of voice; the rest are counted.
PLACES = 6


def _narrator_blocks(view):
    blocks = []
    if view["notes"]:
        blocks.append(_block("why", ("Your notes: " + view["notes"], "")))
    blocks.append(_block("summary", (view["summary"], "")))
    for move in view["moves"]:
        old, new, count = move["old"], move["new"], _passages(move["count"])
        if move["same"]:
            blocks.append(_block("summary", (f"{count}: still {new['name']}", "")))
            blocks.append(_block("plain", ("The speaker stays the same; these passages only move to another narration "
                                           "voice of theirs.", "")))
        else:
            blocks.append(_block("summary", (f"{count}: {old['name']} → {new['name']}", "")))
            blocks.append(_old_new(("OLD VOICE", old["name"], old["description"], "reads these passages now"),
                                   ("NEW VOICE", new["name"], new["description"], "reads them if you say yes")))
        parts = [("Where: ", "quiet")]
        shown = PLACES if len(move["places"]) > PLACES + 1 else PLACES + 1  # never "1 more place"
        for index, (where, number) in enumerate(move["places"][:shown]):
            parts.append((("\n" if index else "") + f"from {where}: {_passages(number)}", ""))
        more = move["places"][shown:]
        if more:
            parts.append((f"\nand {_passages(sum(number for _, number in more))} in {len(more)} more places", ""))
        if move["example"]:
            parts += [("\nFor example: ", "quiet"), (f"“{move['example']}”", "italic")]
        if move["quote"]:
            parts += [("\nWhy: the book says ", "quiet"), (f"“{move['quote']}”", "italic")]
        blocks.append(_block("box", *parts))
    if view["kept"]:
        blocks.append(_block("plain", (f"{view['kept']} other part{'' if view['kept'] == 1 else 's'} of the "
                                       f"narration keep{'s its' if view['kept'] == 1 else ' their'} voice.", "quiet")))
    return blocks


def question_blocks(kind, view):
    """What the ``kind`` question (merge, gender, narrator, joint, split) shows of its ``view``."""
    if kind == "merge":
        return [_block("why", (view["why"], "")),
                {"style": "cards", "parts": [], "cards": [_card_blocks(entry) for entry in view["entries"]]},
                _block("summary", (view["summary"], "")), _block("note", (view["afterwards"], "")),
                *(_block("note", (note, "")) for note in view["notes"]),
                _block("details", (view["details"], ""))]
    if kind == "gender":
        heading = [(view["name"], "bold")] + ([("  also " + ", ".join(view["aliases"]), "quiet")] if view["aliases"] else [])
        return [_block("plain", *heading),
                _block("plain", ("The old description says ", ""), (view["current"], "bold"),
                       ("; the new one says ", ""), (view["wanted"], "bold"), (".", "")),
                _block("why", (view["why"], "")),
                _old_new(("OLD DESCRIPTION", "", view["description"], "saved now"),
                         ("NEW DESCRIPTION", "", view["fixed"], "saved if you say yes")),
                _block("summary", (view["voice"], ""))]
    if kind == "narrator":
        return _narrator_blocks(view)
    if kind == "joint":
        return [_block("box", (view["line"], "bold")), _block("why", (view["paragraph"], "")),
                _block("plain", ("Now: ", "quiet"), (view["now"], "")),
                _block("plain", ("Together: ", "quiet"), (view["together"], "bold")),
                _block("why", (view["why"], "")), _block("note", (view["afterwards"], ""))]
    if kind == "split":
        return [_block("plain", (view["summary"], "bold")), _block("why", (view["why"], "")),
                _block("box", *((line + "\n", "italic") for line in view["lines"])),
                *(_block("note", (note, "")) for note in view["notes"])]
    raise ValueError(f"No such question: {kind}")


# What Escape (or closing the question) answers, and its words.
LATER = {"merge": ("l", "Escape decides later"), "gender": ("l", "Escape keeps the old one"),
         "narrator": ("l", "Escape keeps the old voices"), "joint": ("l", "Escape decides later"),
         "split": ("l", "Escape decides later")}
HELP = {"merge": "D shows or hides the details"}

