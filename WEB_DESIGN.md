# Web interface design

Status: approved v7, 2026-12-20 (every decision taken as recommended); reworked around the open book on 2026-12-26 ([A book first](#a-book-first-2026-12-26)). Built phase by phase; see the phases table.

## A book first (2026-12-26)

The page was built around commands: a list of books, and jobs with pages of their own. This turns it round. **A person
picks a book once, and everything else is a view of that book.** Where this section and an older one differ, this one
holds.

### What the audit found

Every page and flow, walked at 1280 and 375 px with throwaway books:

| Found | Now |
|---|---|
| Every visit started at the list of books; Cast, Accents, Pronounce and Notes were buttons in each of its rows | `/` returns to the last book and view; the list is `/books`, and a switcher under the book's name |
| Opening Cast started a job and led to `#/jobs/<id>`: a link that died with the job and said nothing | `/<book>/cast`, at any time |
| From a job there was no way to the book or its other views | tabs on every page of a book, with what is running, waiting or failed |
| Commands opened from a book asked for the book | the form has it |
| An open cast blocked notes, a render and a second cast | an idle view is in nobody's way |
| No page about rendering without a running render | `/<book>/render` shows what is saved |
| Accents were a second program that knew nothing of the open cast | one plan beside the cast, each linked to the other |
| The cast was a terminal table in a fixed width; sentences named keys (`press a`) | a responsive list and voice page; sentences name buttons |
| On a phone: tables ran off the side, small targets, hover-only facts | nothing scrolls sideways at 375 px; tap for everything |

### Addresses

`/<book>/<view>[/<item>]`, real paths: `read` (also `/<book>`), `cast`, `accents`, `pronunciations`, `notes`, `render`,
`commands[/<command>]`, `activity[/<job>]`. `/commands` and `/activity` are for no single book.
- `<book>` is the folder's name (`library.add_slugs`): letters, digits and hyphens as written, made longer with the folders above only when
  two books, or a book and a page of the app, would share it. A voice's is its name (`CastSurface.slugs`).
- The server answers every path with the page; `webui/src/route.ts` is the only code that reads or makes one.
- `?login=TOKEN` logs in on any page. Locally it is taken out of the address at once; at the shared address it stays, so
  a copied link works for whoever gets it.
- `#/…` addresses from before are translated once (`route.oldAddress`).

### Views, not jobs

Cast, Accents and Notes are still the real commands in worker processes, so they stay the terminal's code. The page
never says so. `POST /api/views {view, book}` (`Jobs.open_view`) returns the open one or opens it.

**An open view is not a writer.** Every action in it already takes its own locks, as it does beside a second terminal.
So the server counts a view only for what it is doing:
- opening one is never refused
- a command that changes the series is refused only while something in a view *runs*, naming it
- before a view's work loads a speech model it claims the one model place (`tui_support.claim_speech_model` →
  `Worker.claim_model` → `Jobs._claim`), and is told what holds it. Work on the shared speech server claims nothing
  (`tui_support.shares_speech_server`): the server gives its one model to each in turn, so it waits instead
- a render that needs the place closes a view that holds it, when that view is idle with nothing unsaved. Its page
  opens again on the next visit
- a render held open after its end is not in the way, and claims again before it goes on
- a view whose book was saved elsewhere is opened again on the saved book, when nothing would be lost
- a view no page shows for `idle_render_minutes` closes when idle

No lock is weaker: the commands' own locks still decide. Every refusal carries what is in the way (`InTheWay.blocker`),
and the page's button goes there.

**Cast and accents are one.** The cast's worker hosts one accent plan beside the cast (`Worker.accents_beside`),
kept while the person goes between the two pages. Saving it redraws the cast. While it has unsaved changes the
cast says so, and refuses what would reopen it (merge, rename) before asking anything.

**Opening costs nothing.** A cast opened as a page asks the model for no missing sample script; the first generation of
that voice does (`CastingSession.write_missing_script`).

### Render without a render

`renderer/saved_render.py` reads what is saved, changing nothing. `run_saved.SavedRunModel` gives it the shapes of
`RunModel`, so `run_views` draws the same tables and `RunSurface` the same failures and takes. The server hosts it
(`web/render_surface.py`); when a render runs, the page shows its job's surface instead. **Pronunciations** works the
same way (`renderer/saved_words.py`, `web/words_surface.py`).

### Wording without keys

Shared sentences name an action through `ui_flows.act(key, screen)`: the key on the terminal, the button's label on the
web, from the same `FlowSpec`. What the terminal prints about keys alone is hidden on touch screens.

## Goals

1. **Read the whole book, colour-coded by speaker.** Hovering a passage shows its basic facts. Clicking it offers every change `review-ui` can make.
2. **The same view while rendering.** Passages change state as their takes are accepted. Any take can be heard and rejected, and its chapter is then rebuilt.
3. **Casting and analysis on the web**: a new book from an EPUB, rerun checks, and every question they ask.
4. **Full parity with both CLIs**. This covers:
   - `analyze`, `cast`, `accents`, `review-ui`, `pronounce` and the pronunciation queue
   - `notes`, `verify-attribution`, `refresh-directions`, `resolve-speakers`
   - `render` with its run shell, and every other subcommand
5. **DRY.** A behaviour lives in one place. Wording, refusals, colours, filters, choices and multi-step flows come from the same Textual-free code the terminal uses. The browser never keeps its own copy.

**Non-goals**:
- several people at once (one person, on their own machine)
- reaching the server from another machine, other than through an SSH tunnel or a temporary `--share` link
- editing the TOML's secrets from the browser

## The idea

The terminal UIs already sit on Textual-free models:
- `ReviewApp`
- `CastController`/`CastingSession`
- `AccentPlanner`
- `NameTool`
- `FindingReview`
- `RunModel`
- `TakeReview`
- the `series_notes` functions

The web becomes their third front end, after curses and Textual.

- **Commands are not re-implemented.** The web runs the real command in a child process, which hosts the run-shell machinery with the browser where the screen was. Every command therefore behaves as it does on the terminal: checkpoints, resume, locks, questions, exit codes.
- **What a screen can do** moves into Textual-free **flows**. Each action is written once, as a small Python generator that yields its questions and returns its result. Its refusals, branches, confirmations and wording live there. The Textual screens and the browser drive the same flows.
- **Logic is moved before it is reused.** Where the logic lives in a Textual app or a CLI branch today, it moves into Textual-free code first, and the terminal then calls the moved code. This is most of the work, and it is what keeps the web a front end rather than a second copy.

```
 browser (TypeScript) ──HTTP + Server-Sent Events──► web server (FastAPI, .venv-renderer, loopback only)
                                                       │ library · login · audio tokens · change watch · flows
                         in-process surfaces ◄─────────┤ review, notes, library (no ML models)
                                                       │
                       child worker processes ◄────────┘ inherited socketpair · JSON lines
                         • jobs: analyze, render, assemble, verify-attribution, … (RunHost + RunController)
                         • heavy surfaces: cast (+ accents) per series chain, pronounce + pronunciation queue
```

### Where everything runs

| Surface or flow | Process | Created when | Addressed as |
|---|---|---|---|
| Library, catalog, forms | server | at start | `/api/library`, `/api/catalog` |
| Review of a book, and its takes sub-surface outside renders | server | the Read page opens | `review:<book>` |
| Notes of a book: model requests on its ask lane, questions through its own channel (`old_notes.move` already takes `input_fn`) | server | the Notes page opens | `notes:<book>` |
| A job (any command), its questions, and its findings surface (`verify-attribution`) | job worker | *Start* on a form or page | `job:<id>`, `job:<id>/findings` |
| The run surface of a render job, and the takes sub-surface of every book that job renders | that render's job worker | the render job starts | `job:<id>/run`, `job:<id>/takes/<book>` |
| Cast + accents of a series chain, with per-voice takes, sample text, effects, scripts and revisions | cast worker, one per chain | the Cast page opens | `cast:<chain>` |
| Pronounce and the pronunciation queue of a book | pronounce worker | either page opens | `pronounce:<book>` |

- **The server process** may make model requests over HTTP (on a lane), but never loads an ML model and never sets a process-wide singleton.
- **Anything that loads a model, or needs process-wide state**, runs in a worker. That state is `prompt_streams`, `playback_speed`, the shell bus and board, the interrupt controller and the std streams.
- **A takes request for a book** goes to the render job's worker while a web render of that book runs, and to the review surface otherwise (§7).
- **The browser audio backend** (§4) is installed in the server and in every worker, so no path plays audio on the host machine.

## Layers

### 1. Moving logic out of the terminal front ends (Textual-free, test-guarded)

#### Run shell → `run_controller.py` (stdlib)

`RunModel` holds the state, but many of the shell's decisions are `RunApp` methods that end in `notify()`/`call_from_thread`. They move to a `RunController` that returns notice text and is called by `RunApp` and the worker alike:

- after the command ends: auto-resume `wanted_books`, hold or finish (`_command_done`)
- `_retry` routing (chapter → book → later, "run ended → resume")
- `_use_take` → retry or `request_rebuild`; `_render_again`
- `_stop` with holds/`only_waiting`, and the double stop
- `action_finish`, pause (`render_pause.PAUSE` + `set_paused`), `_switch_node`
- the history repairs (`_avoid_history`, `_plan_stream`, `_set_aside_stream`); `_save_direction`
- node polling (`node_activity.ACTIVITY.probe_nodes`/`snapshot`, `render_schedule_status.scheduling_status`)

A `RunPolicy` decides:
- `auto_resume`: books the person chose to retry "later" resume when the run ends. This is the terminal's behaviour, and on the web it is the same, except that it is never done for a `--remote` run.
- `idle_finish_minutes`:
  - terminal: off
  - web: `[web] idle_render_minutes`, default 10

`RunModel.pop_notices` (read once) becomes notices published as events, so every viewer sees them.

#### Per-command shell settings → `shell_spec(args)` in each CLI

These sit today in the not-in-shell branches:

- `interactive_input`
- the analyzer's `_RUN_ID` resume
- `graceful_render_stop`
- `resumable=False` for `regenerate-all`
- `_resume_books` (which also reads `sys.argv`)
- layout (render or task)

It also gains:
- **What each exit code means for this command.**
  - For the analyzer, status 2 is "needs your decision" (unassigned speakers, unsure word uses).
  - For the renderer it is "Renderer stopped" (provider, value, runtime, OS and key errors), `doctor` not ready, a `plan` error, or `import-voices` with unmatched voices.
- **Whether the command may load a Drama 3 model outside the shared local server**, from its arguments and the config. The web's one-model rule (§7) reads it.
- **Where the parsed arguments lead**: `route(args)` answers "job", or "page P with this opening state":
  - `cast --action interactive` → Cast
  - `pronounce BOOK [WORD …]` and `--review-tags` → Pronounce, with the word, reading, `--as`/`--say-as`/`--phonemes`/`--voice-id` as its opening state. `--list`/`--export`/`--import`/`--remove` stay jobs.
  - `accents BOOK` without `--apply` → Accents
  - `notes BOOK` without `--plain` → Notes
  - `review-ui` → Read
  - `pronunciations --action review` → the queue

  Exemptions are this predicate, not a list of names.

Both `run_in_shell` and the worker read `shell_spec`.

#### Questions → `question_channel.py` (stdlib)

It replaces `PromptBridge`'s logic, and Textual keeps a thin adapter. It has:

- one pending text buffer per asking thread (today one shared buffer mixes two askers' context)
- `prompt_choices`/`letter_of`, reused
- a "host gone" state. In a worker, a lost server raises the command's interrupt in the asking thread; it never answers end of input. Answers already given stay journaled, and the next run asks the rest. The terminal keeps its behaviour.
- surfaces as users, not only jobs: notes `m` and cast's `ModelSetup` download question ask through it

`screen_host(show)`, which hands over a Textual screen factory, becomes `question_host(ask)`, where `ask(Question(kind, view, live=None))` returns the answer:

| Kind | View (exists today) | Answer |
|---|---|---|
| `speaker` | `speaker_decisions.passage_view` | `{"action": …}` |
| `merge`, `gender`, `narrator`, `joint`, `split` | `rerun_questions.*_view` | one letter |
| `findings` | `FindingReview`, served as `job:<id>/findings` while open | `"save"` or `"leave"` |
| `prompt` | the asking thread's pending text + `prompt_choices` | a typed line |

- `tui_questions.SCREENS` maps each kind to its existing screen.
- The callers ask with a kind: `speaker_decisions`, `rerun_questions`, `character_split`, `joint_lines`, `attribution_verification_command`.
- Questions queue with IDs, since a multi-book render's threads may each ask.
- Text sent to the browser goes through `diagnostics.safe_error_text`/`configured_secrets`, as the log already does.

#### Cast opening → `open_cast(bundle_dir, config, …) -> CastController`

It comes out of `audition.casting_command`: `ensure_bundle_scripts`, the `SampleNormalizer`, the `AudioPlayer` and the `CastingSession`.

- Reopening after a merge or rename is a call to `open_cast` again.
- The "decide accents first" opening and refusal move from `CastApp` into the controller.
- `w` (pronounce a word) becomes an action that opens the Pronounce surface. The terminal keeps its suspend-and-run path through the same action.
- **Listeners**: `LoggedJobs.on_change` and `session.notify` become listener lists.
- **Per-view state**: `filter` and `show_all` are passed per request, and compare marks live in the browser.

#### Review

- **Focus**: `ReviewApp` keeps its implicit focus (about 40 actions use `info_segment_id`/`chapter_index`). Each surface call first sets the focus, then acts, under the surface lock, for reads too. The per-request view settings (voice filter, show ignored, search) are applied the same way. No wide refactor of `ReviewApp` is needed.
- **Additions**:
  - `discard()`
  - `reload()`, which keeps pending edits whose base segment is unchanged and reports the rest
  - structured detail fields beside `detail_rows`
  - the effective document, cached per pending-edits version
- **`ReviewApp.search`** gains `scope`. It defaults to chapter, which keeps the curses view unchanged; the web passes book.

#### Existing bugs (phase 0; the terminal gains every fix)

1. `review_tui.ReviewApp.book_text` is defined twice. The book version shadows the passage version that `x`'s help uses.
2. `rerender_notice` prints `render BOOK --chapters-only N && assemble BOOK`, which does not parse, because `--chapters-only` takes no value.
   - The correct form is `render BOOK --chapters N --chapters-only`, then `assemble BOOK`.
   - It becomes two argvs that the notice prints and the web runs.
3. `sent_to_drama3` reads `clips/<hash>` and misses split passages' `parts/`. It should use `take_feedback.clip_folder`.
4. `use_take` archives a chapter checkpoint and writes `accepted.json` without excluding a render of the book.
   - Take actions now run inside `workflow.exclusive_book_locks(work, bundle)`.
   - A running render makes them refuse, saying so, and a starting render waits.
5. **Receipt race.** After a save, `ReviewApp._saved` stores the candidate document and then re-reads the manifest hash.
   - If another process publishes in that gap, the receipt covers its change but the document does not, so the next save silently writes the older document over it.
   - Fix: the receipt becomes the hashes `_revise_directories` actually wrote (`journal["books"][i]["after_sha256"]`), and `reload()` goes through `read_for_revision`.
6. **Edits lost during a save.** The Textual review saves on a worker thread while the person can keep staging edits, and `_after_save` clears every pending edit.
   - Fix: a save snapshots the pending edits and new characters, publishes, then clears only the entries still equal to what it published.
7. **Exit status 2 mislabelled.** `RunModel._command_failure` calls a renderer command's exit status 2 "needs your decision", where the renderer means "stopped".
   - In phase 0 the run shell gets a meaning per CLI.
   - In phase 3 the meanings move into `shell_spec` per command.

### 2. Render events for the live view

`RenderIndex` knows a chapter only once its checkpoint exists (`checkpoint_missing` before), so the live view needs events.

- **`take_accepted`** is reported where a chunk's transaction completes in `workflow`'s chapter loop, after `_render_chunk` returns. This is the point where `ChapterProgress` counts the block done, and where saved and reused takes complete too.
  - It carries:
    - the book directory and chapter
    - the chunk ID and segment IDs
    - the request hash
    - the clip folder of the take actually used. With tolerant history reuse this is an earlier request's.
    - the attempt and acceptance basis, read from that folder's acceptance file (`take_selection.ACCEPTANCE_FILES`). Acceptance records carry no attempt.
  - It is keyed by segment ID and idempotent, so a chunk reported twice changes nothing.
- **`chapter_superseded`**: when paragraph-split recovery re-plans a chapter (new chunk IDs), the chapter's live overlay is reset before its chunks report again.
- **`take_retired`** comes from `take_selection.retire_files`, the one place every retirement goes through:
  - judged-bad and misread sweeps
  - `steady_tone.retire_tonal`
  - history echoes
  - `reset_for_fresh_takes`
  - manual marks
- **Out of date**: overlay entries carry the request hash. When the current plan's hash differs, the passage shows as out of date, not accepted. This happens after an attribution save during a render, which `RENDER_ALLOWED_SCOPES` allows.
- **Manual uses**: `TakeReview` gains a `notify` hook, so manual uses (run shell, review-ui, web) report `take_accepted` with basis `manual`.
- **Chapter state**: chunks accepted before a sibling fails show "accepted, chapter not finished", with the chapter state beside them.
- **Overlay snapshot**: the worker keeps the overlay per book. A page opened mid-render asks for it rather than replaying events.
- **Book identity**: `chapters` events carry the resolved book directory. `RunModel` keys books by folder name, so same-named books in two roots collide; the worker and the web key by directory.

### 3. Flows and surfaces (new, stdlib: `epub_tts_narrator/ui_flows.py`)

Real actions branch on earlier answers, so a fixed parameter list can't hold them:

- cast `g`: a refusal, a pitch only for a derived voice without one, the designer, then a confirmation only when `regenerate_warning` has one
- cast `C`: a whole menu tree whose leaves play, open takes or confirm a computed plan
- review `v`: three different actions depending on the line
- review `m`: depends on whether a murmur exists

So each action is a **flow**, written once as a generator:

```python
def generate(ctx, row):                              # cast g
    if (why := ctx.controller.generation_refused(row)):
        return Refused(why)                          # refusal first: "never open a dialog whose save would be refused"
    pitch = None
    if row.derived and row.pitch is None:
        pitch = yield Text("Pitch in semitones", initial="0", validate=check_pitch)
    designer = yield Choice("Designer", ctx.controller.designers(row))
    if (warning := ctx.controller.regenerate_warning(row, designer)):
        if not (yield Confirm(warning, danger=True)):
            return Cancelled()
    return Run(lambda: ctx.controller.regenerate(row, designer, pitch), lane="main")
```

**Asks**:
- `Choice` (options, optional none)
- `Multi` (`minimum`, `order`)
- `Text` (limit, multiline, validator)
- `Confirm` (danger)
- `Wait(lane, compute)`: slow options are computed on a lane
- `Play(audio)`
- `Open(surface_kind, …)`: opens a sub-surface and returns its result

**Endings**:
- `Run(work, lane)`, the only step that changes anything
- `Done(notice)`
- `Refused(reason)`
- `Cancelled()`

**Rules**:
- Nothing changes before `Run`.
- Anything slow is a `Wait` or a `Run` on a lane.
- A flow's wording comes from the model's existing text.

**Each step is atomic.** One step of a flow is one call under the surface lock:
1. Set the focus from the flow's target.
2. Check that the target's version is still the one the flow started from. If it isn't, the flow ends with "this changed; open it again", and nothing has changed.
3. Advance the generator to its next Ask or ending.
4. Release the lock.

`Wait` releases the lock while its compute runs on the lane, then takes it again for the next step. No dialog state other than the suspended generator carries over between steps.

**Drivers**:
- **Textual** (`tui_widgets.run_flow`) answers each Ask with the existing dialogs (`ChoiceScreen`, `MultiChoiceScreen`, `TextEditScreen`, `ConfirmScreen`) and runs `Run` on its lane.
- **Web**: the protocol below.
- **Line**: one prompt per Ask, for new flows.

**Web flow protocol** (one for every surface, in the server or proxied to a worker):

| Request | Answer |
|---|---|
| `POST /api/surfaces/{sid}/flows {flow, target, version, request_id}` | `{flow_id, ask}` · `{flow_id, waiting: lane}` · `{result}` · 409 `{refresh}` |
| `POST /api/flows/{flow_id} {ask_id, answer, request_id}` | the same shapes; a failed validator returns the same Ask with `error` |
| `DELETE /api/flows/{flow_id}` | cancelled; nothing had changed |
| SSE `flow_ask {flow_id, ask}` | the next Ask after a `Wait` |
| SSE `flow_result {flow_id, result}` | the end of a `Run` on a lane: notice, or error |

- **Ask shapes**:
  - every Ask: `{ask_id, kind, title, help}`
  - `choice`: `options: [{id, label, detail, disabled}]`, `none_label`
  - `multi`: also `minimum`, `order`
  - `text`: `initial`, `limit`, `multiline`
  - `confirm`: `message`, `danger`
  - `play`: an audio token and label
  - `open`: the sub-surface ID
- **Option IDs** are minted by the server per Ask, and the answer is looked up in that Ask's own options. A value from the browser is never used as data.
- **Lifetime**:
  - A flow has one open Ask at a time.
  - An idle flow expires after 30 minutes.
  - A server restart drops open flows, which have changed nothing.
- **Duplicates**: a repeated `request_id` returns the earlier answer, and an answer to an Ask already answered is refused.

**Registry**: each surface registers its flows with ID, label, keys and scope (passage, chapter, book, voice, take, failure, row).
- It includes the opening hooks:
  - cast's accents-first
  - the model-free `sample_scripts.review_book` repair
  - review's stale-ignore question
  - `old_notes.offer`
- It includes row activation (Enter on a failed book or a take row) and closing (`quit_when_idle`, `ask_unsaved`).
- Textual `BINDINGS` and `KeysScreen` rows are generated from the registry.
- Navigation keys (vim keys, scrolling) form one shared class, exempt from parity.

**Sub-surfaces**: screens that stay open with actions of their own are nested surfaces with their own flows:
- `TakesScreen`/`_TakesDialog`, `HistoryTakesScreen`, `FailureScreen`
- `SampleTextScreen`, `EffectsScreen` (live preview), `ScriptsScreen`, `RevisionScreen`
- the speaker screen, the findings screen

Their presentation is built in Textual today: columns, `VERDICT_CELLS`, the `word_differences` "Heard/Differs" text, `MARK_HELP`, `failure_text`. It moves first into stdlib view builders (`takes_view`, `failure_view`, `history_view`, …), which return rows and wording that both front ends draw.

**Surfaces** (`*_surface.py`) bind a model to its flows, and give JSON snapshots and paged queries:
- `review_surface`, `notes_surface`, `findings_surface`
- `cast_surface` and `accent_surface`
- `pronounce_surface`, over the `NameTool` driver. The driver moves out of `pronounce_tui` into a stdlib module that `PronounceApp` uses too.
- `pronunciation_queue_surface`
- `run_surface`, over `RunController`
- the sub-surfaces above

A surface's `close()` says what still runs, like `quit_when_idle`'s `describe()`.

**Curses and the line menus are frozen.** They are the fallback without Textual:
- `review-ui --plain`'s `handle_key`
- cast `--plain`'s `run_casting`
- `accents --plain`
- `pronounce --plain`

New behaviour lands in flows only. The line driver can replace them later, one at a time.

Each Textual app moves onto its surface in the phase its web page is built, and its pilot and PTY tests prove the terminal unchanged.

### 4. Run host (`run_host.py`, stdlib, out of `run_shell.run_in_shell`)

`RunHost(argv, spec=shell_spec(args))` owns:

- the bus, `RunModel` + `RunController` with its `RunPolicy`
- the question channel and `question_host`
- `sys.stdin` → the channel, for every command (not only the analyzer's)
- stdout/stderr captured into the bus, reporting a TTY
- `shell_board(bus)` for every command, so `live_board` is the `BusBoard` and never the ANSI board
- `BusStreamConsole` through `active_bus()`
- `prompt_streams`
- the interrupt scope
- a process flag that makes `tui_support.wants_tui` false, so a command never opens a full-screen app inside a worker. Anything `route` sends to a page never reaches a worker anyway.
- the **browser audio backend**:
  - `AudioPlayer.start` mints an audio token and publishes a play event.
  - `wait`/`poll`/`stop` follow the browser's reply: ended, stopped or interrupted.
  - Every playback path goes through `AudioPlayer` (`cast --action play`, `pronunciations --action play`, the queue's `terminal.play_sample`, the surfaces' `Playback`). This one backend therefore keeps audio from playing on the host machine.

**Thread rule**: the command always runs on a non-main thread, because `RenderInterrupts` replaces the active controller on enter. A second stop's `force_exit` writes the result record before `hard_exit`.

**Shared by both front ends**: `run_in_shell` becomes `RunHost` + `RunApp`/`TaskApp`, and the job worker becomes `RunHost` + its socket. The process-wide singletons (`_ACTIVE_BUS`, `_SHELL_BOARD`, `_SCREEN_HOST`, `interrupts._active`, the std streams) are why each command gets its own process.

**Ending a render**: on the terminal, a shell render queue holds when all books are done ("a adds another book; q closes") and keeps its models loaded, by design. On the web:
- The job page offers *Finish* (frees the models) and *Add a book*.
- With `idle_finish_minutes`, the host finishes by itself when no book failed and no browser has had the job's event stream open for that long. Finishing only frees memory; it starts nothing.
- A hold with failures waits for the person.

### 5. Web server (`epub_tts_narrator/web/`, flat subpackage with its own `AGENTS.md`)

**Start**:
- `audiobook-render web [--port] [--config] [--dev]` binds `127.0.0.1` only.
- **`just web`**:
  1. When the front end's recorded source digest is stale, it runs `npm ci && npm run build`.
  2. It starts the server.
  3. It opens the one-time login URL.
- **Dev mode**: `--dev` serves the API to Vite's dev server and accepts Vite's loopback Origin. Vite proxies `/api`.
- **Another machine**: an SSH tunnel (`ssh -L`), documented in `WEB.md`.
- **Someone else**: `--share` (added after P7) opens a Cloudflare Quick Tunnel with `cloudflared` and prints a second login link at its public address. It gives full access, for short uses, until the server stops. The server still binds `127.0.0.1`; the public host is admitted by exact name and origin. Quick Tunnels deliver an event stream only when it ends, so there each `/api/events` response ends with its first events and the browser asks again.

**`[web]` config**:
- `port`
- `library`: book roots, default `["runs"]`, relative to the config file
- `state_dir`: default `.web-state` beside the config, gitignored. It holds book text (§8).
- `idle_render_minutes`

**Dependencies**:
- FastAPI and uvicorn, already pinned for `chapter-server`, as extra `web`.
- Added to `renderer.requirements.txt` so normal setup installs them, as with Textual.
- Imported lazily, and the core keeps `dependencies = []`.
- The worker, the hosts and the surfaces are stdlib-only.

**Book IDs**: `<root index>:<path relative to the root>`. A book ID never carries an absolute path.

**API** (generic, shared by every page):
- **`GET /api/library`**: books by series chain, each with:
  - analysis state (manifest, `.analysis-pending` stage)
  - cast and accent readiness (the checks `doctor` and `accent_readiness` use)
  - render state (`render-work/status.json`, published M4B)
  - jobs of the book, and any question waiting
  - locks held by another process, read from owner records only. Never the `flock` probe (`directory_lock_status`): its `LOCK_NB` attempt can make a render or cast starting at that moment fail.
- **`GET /api/catalog`**: every subcommand of both CLIs, from `cli.parser()` and `renderer.cli.parser()`.
- **Jobs**:
  - `POST /api/jobs {cli, command, fields: {dest: value}, request_id}`; the server builds the argv (§8)
  - `GET /api/jobs[/{id}]`
  - `POST /api/jobs/{id}/stop` and `/stop_now`
  - `POST /api/jobs/{id}/questions/{qid} {answer, request_id}`
- **Surfaces**:
  - `POST /api/surfaces {kind, book}`: get-or-create. There is one per book and kind (cast: per chain), shared by tabs.
  - `GET /api/surfaces/{sid}`: the snapshot and its version.
  - `GET /api/surfaces/{sid}/query/{name}`: paged data, such as one chapter's passages.
  - Flows: §3.
  - `DELETE /api/surfaces/{sid}`: close. While work runs, the browser is told what runs and asked to confirm.
- **`GET /api/audio/{token}`**: a Starlette `FileResponse`, whose range requests let the browser seek. The file is the playback copy from the normalizer `AudioPlayer` uses; FLAC is played as stored.
- **`GET /api/events`**: Server-Sent Events.
  - `Last-Event-ID` replays from a bounded ring; after a gap the client fetches snapshots again.
  - Events:
    - surface versions and job view changes
    - log lines and notices
    - questions
    - `flow_ask`/`flow_result`
    - play requests
    - render overlay changes
    - book files changed

**Data shapes** (`web/schema.py`, `TypedDict`s; the one source for the TypeScript types):

```python
class RenderMark(TypedDict):
    state: Literal["none", "rendering", "accepted", "accepted_unfinished",
                   "out_of_date", "rejected", "failed"]
    attempt: int | None
    duration: float | None          # seconds
    request_hash: str | None
    basis: str | None               # the acceptance basis as recorded (ordinary, heard variant, exhaustion choice, manual)

class PassageRow(TypedDict):
    segment_id: str
    block_id: str
    start: int; end: int            # character offsets within the block's text
    text: str                       # the words read aloud
    book_text: str | None           # the book's words, when a person corrected them
    kind: str                       # contracts segment kind
    role_ids: list[str]
    labels: list[str]               # speaker_tui.speaker_names, JOINER included
    colour_slot: int | None         # index into the book view's palette; None = the book's narrator
    reader: Literal["main", "other"] | None   # narration only: the book's narrator or another reader
    direction: str
    cues: list[dict]                # [{kind, label}]: group, overlap, space, murmur, controls
    flags: list[str]                # review, unassigned, failed, …
    ignored: bool
    pending: bool                   # an unsaved edit
    render: RenderMark
    time_range: list[float] | None  # within the assembled chapter, from chapter_cache._timings

class ChapterPage(TypedDict):
    chapter: int                    # the partition number, as review-ui and render use it
    title: str
    state: str                      # not rendered · rendering · assembled · failed · ignored
    version: list[int]              # [server epoch, counter] of the review surface
    overlay_version: list[int]
    rows: list[PassageRow]

class BookView(TypedDict):
    chapters: list[dict]            # chapter_rows: passages, unassigned, flags, failures, ignored
    legend: list[dict]              # roles: [{role_id, label, colour_slot, lines}]
    palette: list[str]              # hex, by slot
    pending: int
    version: list[int]
```

**Threading**:
- Endpoints are sync, on FastAPI's thread pool.
- Each surface serializes its calls under one lock, as on the terminal. Every request is one atomic call that sets focus, loads what the action needs and acts.
  - For a speaker change, that load is `_load_speaker_options` for the passage, since `set_speakers` saves `speaker_candidates`.
  - A test interleaves two tabs' focuses.
- Slow work runs on the surface's lanes, so the lock is held only for quick calls and the page shows what runs. That includes every save (staged and immediate: ignores, titles, takes), each of which may wait up to 60 s on a book lock, and every model request.
- Callbacks from other threads reach SSE through `loop.call_soon_threadsafe`.

**Unsaved review edits**:
- They survive a closed tab, since they live in the surface.
- They are journaled to `state_dir`, keyed by book ID and manifest hash, so a server restart offers them back.
- The journal is offered, never applied by itself. It is purged on *Discard*, or when the book leaves the library.

**The web creates no audio of its own.** Playback copies and previews come from the existing normalizer and casting code, under their existing descriptive names.

### 6. Job and surface workers (`web/worker.py`, stdlib)

**Start**:
- `subprocess.Popen([python, "-m", "epub_tts_narrator.web.worker"], pass_fds=(sock,), stdin=DEVNULL, start_new_session=True)`, over one end of a `socket.socketpair()`.
- There is no socket path, so no path can be squatted or found. The other end is only ever the server that made it.
- The argv and the job's settings arrive as the first message, never on the command line or in the environment, which `ps` shows.
- stdout/stderr go to a 0600 file in the job's folder, only for crashes before the host captures them.

**Records**:
- `state_dir/jobs/<id>/job.json` holds the argv, pid, book directories, start time and code version.
- `result.json` holds the exit code and the closing lines the terminal prints, including the resume hint. It is written on every ending, the forced one included.
- The Library shows a book's last run from these.

**Protocol**: JSON lines.
- Worker → server: throttled view changes (about 2/s; overlay events never coalesced), log lines, questions, surface snapshots, flow Asks and results, notices, play requests, the result.
- Server → worker: flow steps, answers, stop, stop now, snapshot requests.
- **Backpressure**: `EventBus.publish` calls subscribers on the render's own thread. The socket subscriber therefore only puts events into a bounded queue that a writer thread drains. On overflow it marks a gap, and the server fetches snapshots again.

**Commands**:
- A command job runs `main(argv, in_shell=True)` in `RunHost` with `shell_spec(args)`, as `run_in_shell` does.
- A heavy surface (cast, pronounce) runs its controller, with the same question channel and audio backend.

**Lifetime**:
- **Jobs end with the server.** A worker that reads end of file on its socket treats it as the run shell's stop at safe boundaries. A waiting question is interrupted, never answered. The worker writes `result.json` and exits, and the command resumes on its next run, like every non-fast command.
- **Quitting the server** (Ctrl-C in its terminal, or *Quit* in the page) while workers run lists what runs, as `quit_when_idle` does:
  - The first stop asks each worker to stop at safe boundaries and waits.
  - A second stops them now.
- **A heavy surface's worker** exits a while after its last viewer left, once nothing runs. Its model memory leaves with the process, and its crash can't take the server down.
- **Stop** is the run shell's stop through `RunController`, as two separate requests:
  - `stop` stops at safe boundaries. It is a no-op while already stopping, so a double click or a retried request never becomes an immediate stop.
  - `stop_now` is confirmed in the page.
- **The code changed**: the job page says when the checkout's code changed after the worker started (`renderer.code_freshness.changed_since`).

### 7. One book, many processes

The same book may be touched by in-process surfaces, a cast worker, job workers and the person's own terminal. The existing receipts and locks keep a book from being corrupted. These rules keep decisions from being lost and the page honest.

**One writer job per book chain**:
- The server refuses a second job that writes a book of the same chain, naming the running one. Two `analyze BOOK` runs would double the model cost and race `recheck.json`.
- Surface saves that would move the manifest are refused at once, naming the job, while a job of the book has an open question or holds `.analysis-update.lock`. For example: "verify-attribution is waiting for your answers". This is quicker than waiting 60 s for `BookBusy`. `verify-attribution` holds that lock through its findings screen.
- **Terminal runs** are not in the registry, but receipts and locks still protect them: a save fails with "the book changed; open it again" instead of overwriting.

**One cast per chain**: the series voice store is shared by the chain, and a second `CastingSession` can't take its lock. Opening Cast for another book of a chain whose cast is open offers to switch that cast to this book.

**Speaker answers survive a receipt change.**
- The speaker journal is keyed by the state before prompting. Today, if another save lands while questions wait, the rerun computes a new key and the answers are lost.
- An entry is carried onto the new key only when its paragraph, text hash, chosen character IDs and offered set all still validate.
- If a chosen character was merged away, or the offered choices changed, the answer is dropped and asked again. Carrying it would be a speaker choice the person didn't make.
- This is shared code, so the terminal gains it too.

**Locks**:
- Display reads owner records only. Probes happen only when an action is taken.
- Some acquisitions take the `BRIEF_WAITS` retry that `holding` already offers: the render's `_lock_book_audio` and `_start_run`'s `.render.lock`, and the cast's `VoiceStore.lock`. A probe from anywhere then never makes them fail, at the cost of a refusal coming about 1.5 s later.
- Paths that skip when a lock is held (`reference_levels.review_book`) keep skipping.
- Before a render job starts, a series voice store held by an open cast is named, with an offer to wait. Today this fails in preflight with a raw `FileExistsError`.

**Abandoned locks**: a worker that ended by `hard_exit`, out of memory or a kill may leave `.analysis-update.lock`, whose mere presence makes every render refuse. When a worker exits without `result.json`, or by a signal:
1. The server first looks for unfinished journals of its books: an unfinished `.analysis-revisions/*`, a book update, `.analysis-pending` or `.analysis-publish`.
2. If there are any, the lock stays, and the book shows "an interrupted save needs attention", with its backup path. A half-installed chain must not render.
3. Otherwise, one non-waiting acquire-and-release of the update lock runs off the request thread, only where the lock directory exists. This is `run_locks`' own sanctioned reclaim of a lock proven abandoned; nothing is deleted.

Render locks are left to the next render's own acquire.

**Requests**:
- Every POST carries a client request ID, deduplicated per job and surface.
- Answers carry their question or Ask ID, and are refused once it is answered.
- Flows and actions carry the version they started from (§3).
- Versions and event IDs are `[server epoch, counter]`, so after a server restart the browser fetches everything again instead of treating old state as current.

**One Drama 3 model at a time** (a second model beside a render once crashed the Mac):
- The server runs at most one of its own workers whose `shell_spec` says it may load Drama 3 outside the shared local server, and refuses a second, naming the first.
- Workers that use the shared local server (a local render's auto-serve, cast's `served_engine`, pronounce's auditions) share its one model.
- Starting any model-loading worker beside a running render asks first, naming the render and the memory both use.
- Runs from the person's terminal are outside this rule. A machine-wide lease is decision 8.

**Change watch**: a stdlib poll of file modification times every second, by kind:
- `render-work` files (`status.json`, checkpoints, take feedback) refresh only that chapter's index, debounced. Today `RenderIndex.reset()` drops the whole book.
- `manifest.json` and the sidecars the surfaces read (ignores, notes, pronunciations, voice/accent/cast sidecars) reload the surface.
- A surface's own writes are recognised by hash and not echoed back.
- A cast reload waits until `LoggedJobs.busy()` is false, with a banner, because a second `CastingSession` can't take the voice store an open generation lane holds.
- A surface with pending edits offers to reload, keeping the edits whose passage is unchanged and listing the rest, or to discard.

**Memory**:
- In-process surfaces without pending edits are evicted least recently used.
- The process-wide caches of `stored_audio` and casting get bounds.

### 8. Security and privacy

**The browser session** (loopback only):
- **Login**: the launch URL's one-time token is exchanged for a cookie, then a 303 redirect drops it from the address bar and history. `Referrer-Policy: no-referrer`.
- **The cookie** holds a per-server-epoch secret with an expiry, and is HttpOnly and SameSite=Strict. Cookies are not port-scoped, so other localhost servers receive it. That is why it is useless without the per-epoch secret, and why the checks below don't rely on it.
- **Request checks**:
  - the exact `Host` on every request, against DNS rebinding
  - on every non-GET, `Sec-Fetch-Site: same-origin`/`none` and the exact `Origin`. With `--dev`, Vite's loopback Origin is accepted too.
  - GETs never change anything, so slow or costly computations are POSTs or flow steps
- **Headers**: CSP `default-src 'self'; frame-ancestors 'none'`. FastAPI's `/docs`, `/redoc` and `/openapi.json` are off at runtime, and the schema is generated offline.

**Commands from the browser**:
- **Structured fields**: the API takes `{cli, command, fields}`, never argv, and the server builds the argv itself.
  - Commands are checked against the catalog's allowlist. The servers (`serve`, `serve-chapters`, `web`) are never on it.
  - `--config` is always the server's own config. `--override-config` and `--work-dir` are never fields.
  - Every `Path` dest is a book ID, an upload ID or a `state_dir` output slot. An uploaded file is never usable as a config, a prompt file or anything outside its own argument.
  - Without these rules, an uploaded TOML could run any executable (`[render] ffmpeg`) or send book text to any host (`[provider] base_url`).
- **No argument injection**:
  - Options are emitted as `--opt=value`, with `--` before positionals.
  - After `parse_args`, a round-trip compare asserts that every dest was set only by its own field. Values from book text or model output (a character named `--yes`) can then never become flags.
  - `--yes`, `--force` and `--remote` only ever come from their own checkbox.
- **New book**:
  - The name must not exist, checked case-insensitively (APFS) under a creation lock; otherwise the job would turn into a book update. Updating a book from a new EPUB is its own explicit action.
  - Names starting with `.` or `-`, or containing a separator or `..`, are refused.
  - The upload is streamed to a temporary file in the same directory, limited to `epub.MAX_ARCHIVE_BYTES`.
  - It is then linked as `ROOT/epubs/<book name>.epub` with `O_EXCL`, so it never replaces another book's remembered EPUB (`source-epub.json` records the path).
  - It is opened only inside the job worker.
- **Symlinks**: the library scan uses lstat, and skips symlinks and anything resolving outside its root ("no symlinks in bundle inputs").

**Files served**:
- **Audio only**: files with audio suffixes, resolved and checked to be inside the book's audio roots, with symlinks refused. The roots are:
  - the book, its work and voice directories
  - the voice-store chain and earlier stores
  - earlier books' work directories, for history views

  `stored_audio.locate` returns symlinks as they are, so containment is checked after it.
- **Headers**: a fixed `audio/*` type, `X-Content-Type-Options: nosniff`, `Cache-Control: no-store`.
- **Never served**:
  - the `index.html` files that experiment scripts leave beside takes
  - SVG covers. Book images are served only re-encoded as raster.
- **Rendering**: book text, model output and file names are rendered only as text, and no `href` is built from data.

**Secrets and book text**:
- **Scrubbing** happens twice:
  - in the worker, where events enter its bus, with that process's own secrets: its config, `runpod.local.toml`, and runtime-registered keys such as the managed service's
  - on the server, whose own list adds the session and login secrets
- **Errors**: a custom exception handler (`diagnostics.format_fatal` + scrubbing), and minimal uvicorn logging with access logs off.
- **Tests**: the DO-NOT-ECHO fixtures extend to SSE payloads, job records and error responses.
- **Configuration** is shown as field names and `config_warnings` only.
- **`state_dir` holds book text** (unsaved edits, `--instructions` in job argv, closing lines):
  - files are 0600 in a 0700 directory
  - gitignored, never committed
  - bus and log history are never persisted

**Nothing starts without the person**:
- A job starts only from a click.
- `RunPolicy.auto_resume` resumes only books the person asked to retry later, and never in a `--remote` run.
- The re-render bar offers a job and never starts one.
- **Paid Pods**: this covers `render --remote` (the managed chapter service) and the `runpod` subcommands that create or start Pods. Before such a job starts, the server finds the price:
  - a running service: `runpod.probe_service` joins it without the deployment lock and writes nothing
  - no running service: the read-only `Deployment.quote`, which reads the live catalogue and changes nothing
  - With a price, the job page shows the hourly price and asks for this job, every time.
  - Without one, the web refuses ("Runpod Pods are a paid resource; start this from the terminal").

**The pronunciation queue's silence**: on the terminal, a gap that passes without a key accepts the word. On the web, a word is accepted only when all of these hold:
- the browser reports that both plays of that exact preview ended
- its event stream stayed connected through both gaps
- the time the server measured between each play request and its `ended` is at least the duration divided by the playback rate

A disconnect, a hidden tab or a missing acknowledgement is an interruption.

## Pages

**Shared rules**: each rule has one owner, applied on the server:
- List filters use `tui_support.matches`.
- Review search uses `ReviewApp.search`: smartcase, never hides rows, `scope` book on the web. The jump to a failed passage uses the same scope.
- The render filters use `RunModel`'s.
- Shortcuts are the terminal keys, from the flow registry, vim keys included.

### Library

- **Rows**: books by series chain, each with:
  - analysis state
  - cast ready, accents decided
  - render progress (chapters done of total, failed), published M4B
  - last run and its closing lines
  - "in use by another process", "an interrupted save needs attention", "a job needs your answer"
- **Buttons**: *New book from EPUB*, *Open*.

### Book → Read & review (the main view)

**Layout**: the whole book as one continuous reading view, virtualized. Each chapter's `ChapterPage` is fetched as it scrolls into view. Beside it is the chapter list (`chapter_rows`: passages, unassigned, review flags, failures, ignored).

**Colour**:
- Paragraphs are drawn from their passages, and spoken spans are tinted with the speaker's slot colour.
- **Slots are shared code** in `review_tui_model`, so the terminal and the web give each speaker the same slot:
  - Roles are ranked by line count from the saved document when the surface opens, so the most-heard speakers get the most distinct colours.
  - The ranking is frozen until a save or reload, so colours never shift while the person reads. Staged new characters are appended.
  - A speaker keeps one slot through the whole book.
- **Each medium draws a slot from its own palette**:
  - The terminal keeps its xterm colours under the 3:1 contrast rule, now ordered by perceptual distance. Today the colours after the 21 preferred ones run in xterm index order, so 31, 32 and 33 look alike.
  - The web gets a larger perceptual palette of hex colours from the server (`BookView.palette`), checked for contrast against both page themes.
- **Narration** is italic.
  - The book's narrator is uncoloured.
  - Other narration readers (a viewpoint narrator, a first-person teller) get a muted tint of their slot and a margin rule, so a change of teller is visible.
- **Labels**: a small speaker label opens each change of speaker, so the page reads without hovering.
- **Special marks**: unassigned speech is bold red, and joint lines use `JOINER`.
- **The legend** lists roles (not voices) with line counts (`voice_line_counts`). Clicking one filters the book to it.

**Marks**:
- corrected words ✎ · review flag · ignored (hidden unless "show ignored") · unsaved edit
- render state: not rendered · rendering · accepted · accepted, chapter unfinished · out of date · rejected · failed. Where these come from:
  - *rendering*: the node-activity job start (`node_activity.current_job`)
  - *rejected*: the existing `rejected` bus event
  - the others: §2's events, or `RenderIndex` for a book no web job renders

**Hover card**: comes from the `PassageRow` itself, with no extra request:
- speaker(s) and voice, kind, direction
- group, overlap, space and murmur cues
- flags, ignored
- render state with attempt and duration

On touch, a tap shows the card and a second tap opens the panel.

**Click** opens the passage panel. It shows the text (the book's words beside corrected ones), the details and a play button, and offers every passage flow:
- speaker: several together, a new character, earlier books' characters, unresolved, more context
- direction
- spoken-text correction
- review flag
- voices, overlap, said-together mode
- space
- controls
- murmur
- line ignore
- what Drama 3 was sent
- takes

**Menus**:
- The chapter header has ignore/restore and rename.
- The book menu has:
  - title/authors
  - show ignored
  - search (`/`, `n`, `N`, matches highlighted)
  - jump to a failed passage

**Saving**:
- On opening, stale line ignores are offered for dropping, as `review-ui` asks.
- Staged edits show a count, with *Save* and *Discard*.
- Immediate saves (ignores, titles, takes) save at once, as in `review-ui`.

**Listening through**: the player follows the text.
- **An assembled chapter** plays its chapter audio, which has the effects, overlaps and murmur in it.
  - Each `PassageRow` carries its `time_range` from the checkpoint's timings (`chapter_cache._timings`).
  - The playing passage is highlighted and scrolled into view.
  - Clicking a passage seeks there.
  - *Reject what's playing* opens that passage's takes.
- **Before assembly**, *play from here* plays the accepted takes in order (dry), with the same highlighting.

### Book → Render (the run shell in the browser)

**Same views as `RunApp`**:
- Summary glance with books
- Chapters (done groups collapsed, expandable)
- Nodes (switch on and off)
- Log, with the run shell's filters
- Errors: the full error, the failed passage, every attempt, and the repairs:
  - fresh takes, retry the chapter, takes, a direction edit, resume, log
  - heard / word / stream, for a passage blocked on a name
- Rejected: compare, mark, use; rebuild now or after the chapter
- Pause/resume, the voice filter (`V`), the take-feedback export (`e`)
- The local speech server's status, and stopping or restarting it to free memory (with the command's own `--force` confirmation)

**Queue**:
- start, with `--chapters` checked by `renderer.cli.chapter_numbers`, `--no-local`, …
- add a book, cancel, refresh, dismiss, finish
- A missing voice is named before models load, with a link to Cast, where voices are made.

**Live book view**: while a web job renders this book, the Read page shows the run's state over the review marks, and §2's events update the affected passages as they arrive.

**Judging takes**: *Takes* on a passage opens the takes sub-surface, with the same flows as the run shell's takes dialog.
- It lists every attempt: verdict, reasons, the transcript with its "Heard/Differs" words, and duration.
- It plays any of them.
- It offers *use*, and these marks on any take, in use or not:
  - *good*, with "teach the recognizer" when it can learn
  - *bad*: on the take in use, it retires that take
  - *truncated*: the take is finished from its kept start on the next render
  - *clear*

  The marks feed take feedback and verification as on the terminal.

Where a take action runs (§7):
- **A web render of this book is running**: the action runs inside that worker through `RunController`. It uses or marks the take, then asks for the chapter to be rebuilt, now or after the chapter, as the Rejected tab does. Nothing races the render.
- **A render runs from the terminal**: the action is refused with that reason (bug fix 4).
- **Otherwise**: it runs in the review surface, as in `review-ui`.

**Re-rendering, batched**: every changed take adds its chapter to the book's *awaiting re-render* set, shown as a bar ("3 chapters changed: 3, 5, 9 · Re-render").
- One job covers them all: `render BOOK --chapters 3,5,9 --chapters-only`, then `assemble BOOK`.
- A chapter that a running web render will still reach is rebuilt by that render, through `RunController`'s rebuild request.
- Any other chapter stays in the set, offered as one click when the running job ends (one writer at a time, §7).

**Limits**:
- A render started from the terminal shows chapter states from `render-work`, not per-take progress.
- A remote chapter service (`[remote_chapters]`) reports chapters, not takes, so the book view updates per chapter.

### Book → Cast and Accents

**Cast**: the `CastApp` list and details (status filter, sort, show all, per-voice takes), with every cast flow:
- generate with designer and pitch, accept, compare A/B
- edit description, script, traits, accent and pitch; per-clip scripts; sample words; effects and pitch
- notes, share/stop sharing, from another book, clone, merge, rename, clips
- ensemble and murmur, revise descriptions, refresh prompt, bulk
- pronounce a word, retry and cancel jobs

The jobs table and busy banner come from `LoggedJobs`. After a merge or rename, the page opens the saved cast again by itself (built: the cast's surface closes and `casting_command` opens a new one).

**Accents**: the `AccentScreen` plan (propose, revise with instructions, hand edits, guidance, save) shares the cast's worker. While accents are undecided, Cast opens on it, as the terminal does.

### Book → Pronunciations

- **Pronounce a word**: the `NameTool` states (define and tag), with complete commands as `PronounceApp` sends them.
- **Pronunciation queue**: the queue walk with interruptible gaps. Silence never accepts a word (§8).
- **Export/import**: YAML as a download and an upload.

### Book → Notes

The notes surface's flows are `NotesApp`'s bindings:
- add, edit, retire, restore, remove
- topics (`t`), scope (`s`), narrow (`n`)
- from here on / where written
- check again (`c`)
- moving old notes (`m`): model requests on the ask lane, questions through the surface's channel

The recheck-impact question follows a change.

### Book → Analysis, and Commands

**One form per command**: every subcommand's form is generated from its argparse parser. The "wizards" are those same forms with widget hints, not separate pages.

- **New book**: the `analyze` form with an EPUB upload (§8), `-o` as a name within a library root (one path component), and `--continue-from` as a book picker.
- **The other analysis commands**: *Run checks again* (`analyze BOOK`), `verify-attribution`, `refresh-directions`, `resolve-speakers` and `refresh-voice-profiles`.
  - Each is its own form.
  - Each opens a job page in the task layout: health, step, model requests, warnings, errors, elapsed, latest output, Log, Errors.
  - Its questions appear as dialogs.
- **Start a render** is the `render` form.
- **A pending analysis** shows in the Library at its stage.

**Hints only classify widgets**, keyed by `(cli, command, dest)`:
- path kind: book, EPUB, input file (upload), output file (download after the run), directory within a root
- a voice or character picker, for `--voice-id`, SOURCE, TARGET and the names given to merge or rename
- a chapter picker, for `--chapters`
- danger flags

Every word comes from the parser's `help=`. The renderer's loop-built subcommands gain help text in the parser itself, so the terminal's `--help` improves too. A test checks that every `Path` dest is classified.

**Handled argparse features**:
- nested subparsers (`runpod`)
- `BooleanOptionalAction`
- `nargs`/append
- choices
- mutually exclusive groups
- `set_defaults`

Cross-argument checks stay the parser's: the form runs `parse_args` on the server and shows argparse's own error.

**Routing** is `shell_spec`'s `route(args)`: a page with its opening state, or a job.

**A command a surface already does** links to that flow, with its pickers and previews, instead of offering a second form:
- `merge-characters` → cast `J`
- `rename-character` → cast `N`
- `voice-aliases` → cast `d`/`D`
- `cast --action edit/accept/generate` → the cast flows
- `pronunciations --action set/ignore/reset` → the queue's flows

**Exit status** is worded from `shell_spec`'s per-command meaning.

**Paid compute** follows §8.

**Not offered**: `serve`, `serve-chapters` and `web`, since servers belong in a terminal. `local-server` is on the Render page.

## Front end

**Stack**:
- TypeScript (strict; no `any`: eslint `no-explicit-any`, and raw HTML refused by a `no-restricted-syntax` rule, since `eslint-plugin-react` does not support ESLint 10), React + Vite
- TanStack Query for server state, TanStack Virtual for the book
- Source in `webui/`, with `package-lock.json` committed and installed by `npm ci`
- It builds into `epub_tts_narrator/web/static/`, which is gitignored.

**The build check**: the server refuses to start without a build matching the recorded source digest (`web/frontend.py`: `just web-build` records it in `web/static/build.json`), and says how to build. Tests give the server their own static folder, so Python tests never need Node.

**Types**: `web/schema.py` is the one source. `web/typescript.py` (stdlib) writes `webui/src/api.gen.ts` from its `TypedDict`s, and a Python test checks the file is current, so stale types fail the suite without Node. (Built instead of `openapi-typescript`, which would need FastAPI's OpenAPI schema and Node to check.)

**Components** (one each, as in the terminal):
- `FlowDialog`, which draws every Ask kind
- `ChoiceList` + `FilterBox`, `SpeakerPicker`, `StoryPane`, `TakesPanel`
- `AudioPlayer`: `>` toggles 1x/2x with `playbackRate` + `preservesPitch`, a browser mechanism with the wording from `playback_speed`
- `LogView`, `JobTiles`, `ConfirmDanger`, `UnsavedBar`, and one component per custom question kind

**Words**: there is no domain wording in TypeScript. Labels, refusals, notices and help come from the surfaces.

## Testing

**Python** (offline unittest, as today):
- **Surfaces** over the existing fixtures: `test_review_tui.py`'s published books, `cast_tui_fixtures`, `test_run_shell`'s fake commands. `shared_fixtures.ScreenHost` grows into the stand-in for `question_host`.
- **Flows**:
  - every flow through the line driver with scripted answers
  - the step atomicity rule (a target changed between steps ends the flow and changes nothing)
  - `Wait` releasing the lock
  - expired and duplicate steps
- **`RunController`** through the existing run-shell tests, then the same cases through a worker.
- **API** through FastAPI's `TestClient` (httpx is already in `test.requirements.txt`).
- **Worker**: a fake command in a real child process over a real socketpair:
  - questions
  - stop and stop now, with `result.json`
  - resume after a run that was stopped
  - the server's end of the socket closing while a question waits (interrupted, never answered)
  - a held render and the idle finish
  - a full send queue
  - a killed worker's lock reclaimed, and kept when a journal is unfinished
  - The child installs `local_server_guard` when the test asks.
- **Coordination**:
  - a second writer job refused
  - a save during an open question refused
  - the receipt race and save-during-save
  - interleaved focuses
  - duplicate POSTs and replayed answers
  - epochs after a restart
  - a speaker journal carried after a receipt change, and dropped when its choices changed
  - a second Drama 3 worker refused
  - the pronunciation queue's disconnect and short-elapsed cases are interruptions
- **Render events** through a real `render()` with the existing fakes: reused, saved, split-recovered, retired and manual takes.
- **Security**:
  - cookie, token, Host/Origin
  - argument injection, path dests, uploads
  - no path leaves through audio tokens
  - text scrubbing
  - the paid-Pod quote: refusal without a price, no quote call writes state

**Parity** (`test_web_parity.py`):
- Every subcommand of both CLIs routes somewhere: `route` over representative argument sets, `--action` choices and `pronounce` modes included.
- Every Textual binding outside the navigation class is generated from a registered flow, and so are the opening, row-activation and closing hooks.
- Every registered flow has a web path.
- **The allowlist only shrinks**. Bindings not yet converted to flows are listed by app and key. The list holds a count that a test checks: a new unconverted binding fails the suite, and so does a listed one that has since been converted.
- **Permanent exemptions**, with their reasons: the frozen curses review and line menus, the servers, and the navigation keys.

**The terminal stays unchanged**: the existing Textual pilot and PTY tests run as each app moves onto its surface.

**Front end**: `tsc --noEmit`, eslint, and vitest for pure logic (`just web-check`).

**Browser checks** are done by hand in the built-in browser at each phase.
- Agents use a fixture config whose library is a temporary directory of synthetic books, never `runs/`, whose books and pending speaker choices are the person's.
- An agent-started `just web` runs in the `ordered-render:0.0` pane like any long command.

## Phases

Each phase is a vertical slice that is useful on its own: a commit or a few, with its tests, its `AGENTS.md` rows and its `web/AGENTS.md` changes (the MAINTENANCE rule).

| Phase | Size | Content |
|---|---|---|
| **P0 Bug fixes** | S | The seven existing bugs of §1, in the terminal, with regression tests. Useful whatever is decided about the web. |
| **P1 The colour-coded book, read-only** (done) | M | `web/` skeleton, `[web]` config, login and request checks, library scan, static serving; `just web` with the build check; front-end scaffold and generated types; `review_surface` snapshots and `ChapterPage` queries; shared colour slots (terminal included); the whole book, chapter list, hover cards, legend filter, book-wide search. |
| **P2 Review actions and listening** (done) | L | `ui_flows` with the Textual and line drivers; every review flow and the web flow protocol; `ReviewTuiApp` onto the flows; SSE; change watch; audio tokens and the browser `AudioPlayer`; play a passage, listen through a chapter; the takes sub-surface outside renders, with the take/failure/history view builders; staged saves, reload, the edits journal. |
| **P3 Jobs and analysis** (done) | L | `shell_spec` and `route`; `question_channel`/`question_host`; `RunHost` and `TaskApp` onto it; child workers and their protocol; catalog, hints and generated forms; job pages in the task layout; every question kind and the findings surface; new book from an EPUB upload; the writer registry, request IDs, epochs, lock reclaim, speaker-journal carry-over. Every analysis command runs from the web from here on. |
| **P4 Render** (done) | XL (riskiest) | `RunController` with `RunPolicy`, `RunApp` onto it; the render events; the run surface and all its views; the live book view; take actions inside the render worker; batched re-rendering; failure repairs; ending a render; `BRIEF_WAITS` on render and voice-store locks; the paid-Pod quote; the one-Drama-3-worker rule. |
| **P5 Cast and accents** (done) | L | The cast worker per chain; `open_cast` and listener lists; every cast and accent flow and sub-surface; `CastApp`/`AccentScreen` onto the flows. |
| **P6 Pronunciations and notes** (done) | M | The pronounce worker with the `NameTool` driver moved out of Textual; the pronunciation queue and its silence rule; notes and its old-notes move; their apps onto the flows. |
| **P7 Parity and manual** (done) | S | The parity allowlist down to its permanent exemptions; the `WEB.md` manual (SSH tunnel included); final `AGENTS.md` pass. |

## Decisions for you

1. **Front-end stack**: React + TypeScript + Vite (recommended), or a no-build page with plain scripts.
2. **Built assets**: built locally by `just web` when stale and gitignored (recommended; Node needed once), or committed to the repo.
3. **Move the Textual apps onto the shared flows** as each page is built (recommended; it is what makes each flow exist once), or leave the terminal code alone and accept two copies of every flow.
4. **Jobs end with the web server** (recommended): children over a socketpair; a lost server stops them at safe boundaries and they resume on their next run. The alternative is detached workers that keep running and reconnect, at the cost of socket paths, worker identity checks and reattachment.
5. **Loopback only**, with an SSH tunnel for another machine (recommended), or LAN access with TLS and a key.
6. **Ship P0's bug fixes first**, on their own, before any web work (recommended).
7. **Terminal colours change too**: the line-count ranking, the perceptual colour order and the tint for narration readers other than the narrator, in `review-ui` as on the web (recommended; one colour rule), or web only.
8. **A machine-wide model lease**, as its own later CLI change: a file lock that makes any second in-process Drama 3 load refuse, terminal runs included, and keeps the shared local server up while another process uses it. Recommended as a follow-up after P5; until then the web's own one-worker rule (§7) covers what the web starts.
9. **Auto-resume on the web** behaves as in the run shell for books the person chose to retry later, never for `--remote` runs (recommended), or never auto-resumes on the web.
10. **Terminal behaviour this plan changes** (each with its tests):
    - P0's fixes
    - about 1.5 s more before a held render or voice-store lock is refused (`BRIEF_WAITS`)
    - speaker answers carried over a receipt change when they still validate
    - `ReviewApp.search`'s `scope` (unchanged default)
    - exit-status wording per command
    - the generated key help

    Recommended to accept as listed.

## Revision log

- Build: P0 and P1 done. Types generated by a stdlib generator, not `openapi-typescript` (see Front end).
- Build: P2 done.
  - The takes dialog's words, columns, marks and "use" are `take_flows`, shared by the run shell, review-ui and the web.
  - The speaker screen's rows and words are `speaker_decisions.speaker_menu`/`SPEAKER_WORDS`, shared by `speaker_tui` and the web.
  - "Listen through a chapter" plays the chapter's accepted takes in reading order (`chapter_takes`). The assembled chapter's audio with each passage's `time_range` comes with the render view (P4), which reads the chapter timings.

- v1: architecture: surfaces, workers, specs, pages.
- v2: view state per request; the book view moved earlier; no answer on disconnect.
- v3 (adversarial round 1, code claims):
  - `RunController` and `shell_spec`
  - worker stdio and threads
  - idempotent render events with attempt and clip folder; superseded and retired events
  - `ReviewApp` focus set per call
  - `open_cast`
  - a stdlib question channel
  - sidecar change watch
  - four existing bugs
- v4 (adversarial round 2, concurrency):
  - one writer job per chain; no `flock` probes for display; brief lock waits; abandoned-lock reclaim
  - idempotent requests and epochs; socket backpressure
  - the speaker-journal rebase
  - two more existing bugs
  - silence never accepts a pronunciation
- v5 (adversarial round 3, parity and DRY):
  - generator flows with three drivers and a registry
  - sub-surfaces with stdlib view builders
  - curses and line menus frozen
  - every take verdict; batched re-render; listening through
  - colours for large casts
  - `route(args)` and exit-code meanings
  - the browser audio backend
  - one form per command
- v6 (adversarial round 4, security):
  - structured job fields and server-built argv
  - upload and new-book rules
  - session hardening
  - audio-only serving
  - scrubbing in the worker
  - `state_dir` privacy
  - paid Pods quoted
  - CLI changes listed
- v7 (adversarial round 5, holistic):
  - a process placement table
  - one explicit flow protocol, each step atomic, `Wait` releasing the lock; the old options/actions endpoints removed
  - `PassageRow`/`ChapterPage`/`BookView` shapes
  - colours as shared slots with a palette per medium, ranked at open and frozen until save; the legend by role
  - child workers over a socketpair instead of detached ones (socket paths and identity checks dropped)
  - loopback only
  - the paid-Pod rule made consistent (quote via `probe_service` or `Deployment.quote`, refuse without a price)
  - `RunPolicy` for auto-resume and idle finish
  - the model lease split out as decision 8, with a web-only rule meanwhile
  - one cast per chain; book IDs; `just web` build and dev mode; one-second polling
  - the pronunciation byte-range check dropped
  - the parity allowlist that only shrinks
  - re-phased into vertical slices with sizes, bug fixes first
  - a seventh existing bug (exit status 2)
- P3 built (2026-12-20):
  - analyzer commands that read an `analysis.json` file (validate, review, apply, export, review-attribution, series-import) take a book and get its `analysis.json` (path kind `book_analysis`)
  - run again: `shell_spec.resume_argv` returns an argv (inserted before `--`, `--resume=RUN_ID` as one token), shared by the run shell's R and the web's Run again, which checks it differs only by the resume option or fewer books
  - the run model names the front end's controls through `RunModel(keys=)` (`TERMINAL_KEYS`, `WEB_KEYS`), so the web never says "R resumes"
  - lock reclaim needs nothing of the web: commands hold `flock`s that end with their process; speaker answers carry over through the command's own journal (`HostGone` is an interrupt)
  - pickers: character, voice and chapter fields are typed text for now; P5 fills them from the cast surface
- P4 built (2026-12-20):
  - `run_views` (cells with tones), `run_controller` (`RunController`, `RunPolicy`) and `run_flows` hold every render decision and word; `RunApp` and the web's `run_surface` only draw them
  - a render job is held open after failures or unjudged takes; Stop closes it, Run again resumes inside the same job, `[web] idle_render_minutes` closes an idle one
  - the live book view reads takes as the render accepts them (run event `take`) and chapter states; a chapter's render marks refresh through the change watch once its checkpoint is written
  - the Re-render bar: chapters whose takes changed on the Read page wait in `ReviewApp.awaiting_rerender` (in memory; after a restart they show as not rendered); one job renders them, then `assemble` follows when it finishes cleanly (`Jobs.start(then=)`)
  - take actions from the Read page while a web render of the book runs are refused like a terminal render's (the run view's Errors and Rejected tabs act inside the render); routing them into the worker is left for later
  - history repairs (heard, word, stream) stay in the terminal's run shell for now; the web's failure view says so
  - `BRIEF_WAITS` on the render's book-audio and render locks and the voice store (`run_locks.acquire_briefly`)
  - the paid-Pod quote is not built: `--remote` and the Pod-starting `runpod` commands stay refused on the web, the plan's rule without a price
  - no folder of this machine reaches the page: worker audio becomes tokens on the server, job words pass `Jobs.shown`
- P5 and P6 built (2026-12-20):
  - the cast, the accent plan, pronounce, the pronunciation queue and the notes run as jobs (layout `surface`) whose command hands its Textual-free controller to the worker (`tui_support.surface_host`); no cast worker of its own per chain: the job system's one-writer-per-chain and one-model rules cover it
  - every cast, accent and notes action is a flow (`cast_flows`, `accent_flows`, `notes_flows`), run by `CastApp`, `AccentScreen` and `NotesApp` and by the page; the editors they open are sub-surfaces with their words in `renderer/cast_editors` (effects, sample words, scripts, revisions)
  - pronounce opened from the cast (`w`) runs inside the cast's worker as its own screen (the terminal suspends the cast and runs it as a subprocess)
  - the pronounce tool's and the queue's actions, needs and words are `renderer/pronounce_words`, shared with `pronounce_tui`; a word plays in the browser and the tool waits for the page to say it ended
  - a confirm's No ends a flow as Escape does, in every driver
  - the cast's accent view is opened afresh on `v` (the terminal keeps it while the cast is shown); leaving it asks save/discard/stay as the terminal does
  - not checked live: opening the cast needs model-written audition scripts and a voice store, which the scratch fixture lacks; the cast's web side is covered by tests over the cast fixtures
- P7 built (2026-12-20):
  - `test_web_parity`: the only unconverted keys left are the render's history repairs (4 keys of `HistoryTakesScreen`); the cast's Mark A became the flow `mark`, since the page could not mark a take to compare
  - a renderer command given `--plain` is a task job, not a screen (`shell_spec`), as `notes --plain` already was
  - `WEB.md` is the manual; the example TOML has a commented `[web]` table
- Book-first rework (2026-12-26), on the person's words: one choice of book, every view under it by address, the render view without a render, cast and accents together and made for the web, phones. Design and audit in "A book first". It replaces the per-book job rules of §7 for views and the Library's per-book buttons.
