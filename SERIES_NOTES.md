# Series notes — design

Status: **phases 1–6 implemented (2026-12-01)**. Phase 1: the notes file, notes in effect, the `epub-tts-narrator notes BOOK` screen and the opening line (`series_notes.py`, `notes_tui.py`). Phase 2: `--instructions` sorted into notes (`notes_from_instructions.py`, `series_notes_prompts.SUGGEST`). Phase 3: notes reach the rerun checks by topic (`series_notes.STEP_TOPICS`, `series_notes_prompts.with_notes`), and paragraph checks made under other notes are offered again (`series-notes-checks.json`). Phase 4: the narrator read of a new book, new chapters and re-read paragraphs sends them by request (`narrator_read.SERIES_NOTE_TOPICS`, `series_notes.for_read`). Phase 5: old accent guidance and narrator notes are offered to move into notes (`old_notes.py`), and accent plans read the `voices` notes once a book's guidance moved (`renderer/accent_assignment.guidance_parts`). Phase 6: the narration style and keep-apart answers carry to later books (`narrator_review.inherits_point_of_view`, `narration-style.json`; `cast_review.kept_apart_records`/`apart_by_name`, the fresh read's `kept_apart`). The §7 tool fixes are separate changes. §9 is the implementation plan; §10 lists the questions still open. The accent-guidance truncation found while writing this (§2) is already fixed (e93b439).

A person often knows things about a book that the text alone does not settle: who reads which kind of passage, how a recurring speaker is recognised, which groups share a kind of voice, what a world's accents are. Today that knowledge is typed again for each book, and sometimes again for each command. This document surveys what has been typed, what the project keeps of it, and proposes *series notes*: a person's notes saved with the book where they are written, each with a scope, inherited by later books in the series, and routed by topic to the steps that need them.

## 1. What people have had to explain

A survey of the 36 analyzed books (`runs/*`: saved narrator notes, accent guidance, character notes, voice clones and aliases), the shell history and earlier sessions. Quotes are short.

| Kind | Examples | Lasts for |
|---|---|---|
| **Series rule about who speaks** | message labels and system text are read by the ship AI; log reports by the people who wrote them, with a plain narrator voice around them (Challenger's Call 1). Two twins alternate unlabeled half-lines (Eddings; typed for three books in a row) | the whole series |
| **Series rule about voices** | "all horde should have the same type of hissing / monstrous voice" (Challenger's Call 2); the whispering voices "should all have a separate sinister hissing accent" (Soulship 1) | the whole series |
| **Series rule about accents** | Earth characters get real-world accents, other worlds borrow from a real place (Challenger's Call); the kinds of Arends, every Angarak nation distinct (Eddings); one accent per sect (Soulship) | the whole series |
| **Rule that starts partway** | a monitoring system introduced in Challenger's Call 3 "should not be Avalon voicing those", narrowing book 1's rule; "the new world is the same one Merada is from" (book 3) | from that book on |
| **Fact about one book** | a character "only appears in the prologue" (Belgariad 4); the prologue follows Iris, numbered chapters follow Echo, the interlude follows Revek (Echo); tournament officials belong to one sect (Soulship 7, probably) | that book |
| **Explicitly not to carry over** | the "little light" freed in book 1 is Stell's sister, "but other little lights that are freed in later books will be other people" | stops being true later |
| **A decision** | "you have two Belgarath voices, they are the same person"; a speaker is "not actually named Cess"; two entries "should be the same voice" | saved as a merge, rename or voice choice, not a note |
| **One-off request** | "fix accent-less voices", "nothing should be left out of the plan", "Nestor has lost his accent when I renamed him, fix it" | this run |
| **A tool failure typed as an instruction** | "follow patterns from previous books" in six wordings in one book's accent guidance; "if you can't tell which is which then you should have asked" | never: the tool should do it unasked |

One incident shows that a book's convention must never become a global behaviour: point-of-view narration made for Echo spread to Mallorean 4 ("trying to change the narrations all over … which is not at all desired for this book"). Narration style is a per-series choice. (Since 2026-12-19 who reads the narration is no style at all but one set of rules every book follows, `voice_rules.NARRATION_RULES`: all third-person narration, a chapter following one character included, is the book's narrator's (since 2026-12-19, after research into audiobook practice), and `[K]` on the narrator question keeps one narrator for a book.)

## 2. What the project keeps today

| Knowledge | Where it goes | Later runs of the book | Later books |
|---|---|---|---|
| `analyze BOOK --instructions` | Used by that run's checks; the text is saved only in `provenance.narrator_review.notes` | Only the narrator check reads the saved text; the speaker, cast, split and gender checks get nothing unless typed again | Nothing (a fresh read starts with `notes: ""`) |
| `verify-attribution --instructions`, `refresh-directions --instructions` | That run | Nothing | Nothing |
| `[analysis]` `cast_review_notes`, `attribution_review_notes`, `cast_reconciliation_notes` (TOML) | Every request of the matching modes, fresh read included | Yes | Yes, but also every other series: wrong scope |
| Accent guidance (`voice-accent-guidance.json`) | Accent plans | Yes | Yes, nearest book first; each book appends every instruction typed while planning |
| Character notes (cast `n`, `character-notes.json`) | Accents, description revision, cast review's later names, the fresh read's earlier characters | Yes | Yes, per voice, nearest book first |
| Voices, clones, aliases, accent assignments and origin groups, ensembles, earlier merges | Casting and render | Yes | Yes |
| Keep-apart answers (`cast-review.json`), joint lines, character splits | That book's reviews | Yes | No |
| Narration style (single narrator, first-person tellers, point-of-view) | Decided per book | Yes | No |

The accent guidance shows what happens when everything is kept: it reached 1,681 of its 2,000 characters in Mallorean 5, mostly repeats and one-off requests, and saving kept only the last 2,000 characters, so the oldest notes (the series' founding rules) would have been the first cut. Typed instructions also replaced the inherited guidance when given on the command line before a first plan. Both are fixed; the guidance is now kept whole, refused when full, and editable with `e`.

## 3. Goals and non-goals

Goals:

- A person writes a piece of knowledge once, with the scope it has, and every later book in the series uses it where it applies.
- The first read of a new book uses it, not only the reviews that repair that read.
- What is in effect is always visible, with the book each note came from, so a note with the wrong scope is found quickly.
- Notes are never silently cut, merged or rewritten.
- A book without notes sends byte-identical requests (the existing convention).

Non-goals:

- Replacing structured choices. A merge, a rename, a voice, an accent, an ensemble stay what they are; notes never stand in for them (§7).
- Global (all-series) notes. The TOML notes remain for compatibility, but are not extended.
- Letting book text act as instructions. Notes are the person's words; book passages stay untrusted data in every prompt.

## 4. Representation

Each book directory may hold `series-notes.json`, written only by the person's actions (and the migration in §8):

```json
{
  "format": "audiobook-series-notes",
  "version": 1,
  "series_id": "…",
  "book_id": "…",
  "notes": [
    {"id": "note_…", "text": "Message labels such as 'Pre-recorded message:' and other system text are read by Avalon.",
     "topics": ["speakers"], "scope": "series", "narrows": null, "written": "2026-12-01T…Z"}
  ],
  "retired": [{"note": "note_…", "reason": "Later little lights are other people."}]
}
```

- **`scope`**: `"series"` (this book and later ones) or `"book"` (this book only). Run-only instructions are never saved.
- **`narrows`**: the ID of an inherited note this one refines from here on (the monitoring-system rule narrows the ship-AI rule). Both stay in effect; the narrower one is listed right after the one it narrows, so a model reads them together.
- **`retired`**: inherited notes that stop applying from this book on. Earlier books keep them.
- **`topics`**: one or more of `narration`, `speakers`, `cast`, `voices`, `delivery` (§5).

**Notes in effect for book B**: walk the series chain from the first book to B (`_voice_parents`, the same chain character notes and voice settings use). Each book contributes its `series` notes; B also contributes its `book` notes; each book's `retired` removes notes from then on. Order: book order, then order written.

**Changing a note** that an earlier book wrote, from a later book, asks where the change belongs. Either it applies from here on (the old note is retired here and a new one written here), or it corrects the note where it was written (every book from there on is affected; earlier books' analyses are not rewritten until they are rerun). This is the same choice the cast's `A` makes for an earlier book's accent.

**Limits**: each note at most 1,000 characters; the notes in effect for one topic at most 4,000. A note past the limit is refused with a pointer to editing, never cut.

## 5. Topics and where each is used

| Topic | Steps that receive it |
|---|---|
| `narration` | fresh read's narration rows (`nar`), narrator check (`narrator_review`), the choice of narration style (§7) |
| `speakers` | fresh read's quote markup and targeted verify, attribution recheck, joint lines, known speakers, `verify-attribution`, speaker completion before `prompt_speaker_decisions` |
| `cast` | fresh read's ledger prep, merge and duplicate checks, returning-series check, cast review, name review, character splits, gender review, group checks |
| `voices` | voice design (`terse voice design`, description revision and refresh), accent planning (the accent guidance becomes this topic, §8), ensemble setup |
| `delivery` | delivery in quote markup, direction review, `refresh-directions` |

A note's topics are suggested by one cached model request when it is written ("which steps does this note concern?") and confirmed by the person. A step that receives notes gets only its topics' notes, as a `series_notes` field next to the existing `hints`. A step with no notes for its topics sends exactly what it sends today.

How the notes are framed differs by topic, following the existing prompts:

- `speakers` and `cast`: the person's knowledge about this series, to apply where this book's text fits it; the text still decides an explicit speech tag. This is how `review_notes` work today.
- `narration`, `voices`, `delivery`: followed as written. They concern how the book is performed, which the text does not decide.

## 6. How a person writes, sees and changes notes

**Writing.** Every command that takes `--instructions` (`analyze`, `verify-attribution`, `refresh-directions`, `accents`) asks, on a terminal, what the instructions are:

- *for this series from this book on* (saved),
- *for this book only* (saved),
- *for this run only* (today's behaviour).

One cached model request suggests the answer with a reason ("names a prologue: this book only?"; "says 'fix': this run only?") and splits instructions that mix several kinds into separate notes for the person to accept, edit or drop. Outside a terminal, `--save-notes series|book` says it; without that flag nothing is saved, as today. In the run shell, the same question is a dialog.

**Seeing.** Each of those commands, `cast` and `render` opens with one line: "Series notes in effect: 5 (Book 1: 3, Book 3: 2); epub-tts-narrator notes BOOK lists and edits them." (Implemented for `analyze`, `verify-attribution`, `refresh-directions`, `resolve-speakers`, `cast`, `accents` and `render`.) The run shell shows the same line in its task layout.

**Changing.** `epub-tts-narrator notes BOOK` (and `just notes`) opens a screen listing the notes in effect: text, topics, scope, the book that wrote it, and what it narrows. Its keys add, edit (with the where-does-it-belong question of §4), retire, narrow, and change topics or scope. Following the convention that a dialog is never opened when its save would be refused, it checks book locks before opening an edit.

**Cost of a change.** Each step records the digest of its topic's notes in effect when it ran (as `attribution_checks` already records the notes digest). After a note changes, the screen lists which checks of which books would run again on their next `analyze BOOK` and how many paragraphs that is, and asks before marking them. Without that confirmation a changed note applies only to work not yet done; nothing reruns silently, and nothing is presented as checked under notes it never saw.

## 7. Decisions that should not be notes

Several things people explained are decisions with an obvious structured home, and should be saved and inherited there:

- **Narration style per series**: one narrator, first-person tellers, or point-of-view narration. The nearest earlier book's choice applies to a new book, with the read still finding the tellers or point-of-view characters for that book's sections. A point-of-view mapping (which section follows whom) stays per book. This prevents the Echo → Mallorean spread.
- **Keep-apart answers** (`cast-review.json`): a pair a person kept apart stays apart in later books where both appear.
- **A group sharing a kind of voice** ("all horde hiss"): already an ensemble or a voice-family question; a `voices` note is the fallback until it is.

And some instructions point at tool behaviour to fix instead of notes to keep:

- New characters whose origin matches an earlier book's origin group should join it without being told to follow series patterns.
- A rename must keep the character's accent (reported in Soulship 7). *Fixed (2026-12-01): the rename itself kept it; the character notes the person saved right after renaming made the accent assignment stale, and a stale assignment gave no cue until accents were assigned again. A stale assignment now stays the voice's accent until it is reassigned (`speech_traits.accent_cues`); the cast shows it as due for reassignment.*
- A chorus that the text attributes to known party members should be split among them, or asked about, instead of becoming a group character. *Implemented (2026-12-01): `COLLECTIVE_VOICES.md` §10, the joint-line check runs first and a group waits for it.*

## 8. Moving existing notes over

Existing notes are the person's data, so moving them is proposed, never automatic:

- `analyze BOOK` on a book with saved `narrator_review.notes` but no `series-notes.json`, and `notes BOOK` on any book with them, offer to turn them into series notes. The model splits them into notes with suggested topics and scopes; the person confirms each. Four books have such notes today.
- Accent guidance (24 books) is offered the same way, as `voices` notes, dropping exact repeats and suggesting "this run only" for one-off requests. Until a book's guidance is moved, the accent planner keeps reading `voice-accent-guidance.json` as it does now; once moved, it reads the `voices` notes instead and the old file is left untouched.
- The TOML notes are listed alongside, marked "from your configuration, all series", so a person can move them into a series and remove them from the TOML.

## 9. Phases

1. **Store and visibility**: `series-notes.json`, notes in effect for a book, `notes BOOK` screen (list, add, edit, retire, narrow), the opening line on every command. Tests for inheritance, scope, retirement and narrowing.
2. **Writing from commands**: the scope question for `--instructions`, the suggestion request, `--save-notes`, run-shell dialog. *Implemented for `analyze`, `verify-attribution` and `refresh-directions`; `accents --instructions` keeps joining the accent guidance until phase 5. The suggestion's pieces must be the person's exact words covering every instruction, or the instructions are offered whole.*
3. **Reruns of a book**: the topic's notes reach every rerun check and `verify-attribution` / `refresh-directions`; per-topic digests recorded; change impact shown and confirmed. *Implemented. Only the paragraph checks (speakers, directions) record digests (`series-notes-checks.json`, with the checks a person asked for again, `due`): the whole-cast checks reconsider the whole cast each run, so they use changed notes on their next run without asking. The narrator check reads the narration again when its notes change and asks before saving, as it did for typed instructions. Impact is offered after each change in the screen (once per visit), by `c`, and after instructions are kept; a yes starts a recheck of just those steps on that book's next `analyze`. Paragraph counts are not shown: a recheck covers every paragraph.*
4. **A new book's first read**: notes reach the prep read, quote markup, verify and voice design by topic. This is where most of the saving is. *Implemented for the narrator read (new books with `--continue-from`, serial updates and re-read paragraphs); the consensus strategy and the voices designed for a known speaker taken into the cast on a rerun do not read them.*
5. **Accent guidance as `voices` notes**, and the migration of §8. *Implemented. While a series still uses old guidance, the `voices` notes are sent with it and typed instructions still join it; once moved (or in a series without it) plans read the notes alone and instructions typed while reviewing shape that plan only. Accent guidance pieces always get the `voices` topic. The offer is remembered per text digest (`series-notes.json` `moved`), so a "no" is not asked again by `analyze` or `accents`; `m` on the notes screen offers it again. TOML notes are listed, not moved.*
6. **Structured decisions** of §7: inherited narration style, inherited keep-apart; the tool fixes listed there as their own changes. *Implemented, then replaced for narration (2026-12-19): who reads the narration follows the narration rules in every book (`voice_rules.NARRATION_RULES`), so nothing is inherited; `[K]` on the narrator question keeps one narrator for a book (`narration-style.json`). Keep-apart answers apply in later books by character ID or by the names they were kept apart under, in cast review and in the fresh read's prep-merge and duplicate checks. The three tool fixes remain open.*

Each phase is usable on its own; phases 1–3 already end the retyping for reruns, and phase 4 for new books.

## 10. Open questions

- Should a `book` note be able to name a later book ("from book 5 on") without being written in it, so a person who knows the series can write ahead? Proposed: no; write it when that book is analyzed.
- Should notes reach the renderer directly (for example, per-line delivery at render time)? Proposed: no; they reach the analysis and voice design, whose saved results the renderer uses.
- A series that branches (two later books both continuing one earlier book): notes follow each chain separately, as voices do. Confirm no book has two parents.
- Whether the topic suggestion should be a model request or a fixed set of keyword rules. A model request handles free text better; it is cached and its suggestion is always confirmed.
