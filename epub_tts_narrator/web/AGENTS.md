# web/ — the web interface's server

Plan: `WEB_DESIGN.md` (normative; its phases table says what is built). The page's source is `webui/`.
Root `AGENTS.md` owns the map; this file owns the web server's details.

## Rules

- **A book first** (`WEB_DESIGN.md` "A book first"). Every page is `/<book slug>/<view>`; never add one a person reaches
  by picking a book again, or one addressed by a job. A view (`jobs.VIEWS`) is opened by `POST /api/views`
  (`Jobs.open_view`) and is the open one when there is one.
- **An open view is only in the way while it works.** `_check_beside`/`_make_room` decide what may start; a view's
  or held render's work claims the one model place first (`tui_support.claim_speech_model` → `Worker.claim_model` →
  `Jobs._claim`). A new path that loads a speech or recognition model must call `claim_speech_model`, inside `tui_support.shares_speech_server` when its speech is made on the shared server (then it claims nothing: the server gives its one model to each in turn, `renderer/model_seat.py`). A refusal is `InTheWay`,
  whose `blocker` the page turns into a button (409).
- **Opening a view starts nothing paid and loads no model.** What a screen would ask a model for on opening waits for an
  action (`audition._leave_scripts_missing`).
- **Sentences name buttons.** `Worker` calls `ui_flows.name_actions` with `button_names`; shared text uses
  `ui_flows.act(key, screen)` instead of writing a key.
- **A third front end, never a third implementation.** Rows, wording, refusals and decisions come from the
  Textual-free models (`review_tui.ReviewApp`, `review_tui_model`, …). A surface only shapes them into
  `schema.py` shapes. No domain words in TypeScript.
- **FastAPI and uvicorn only inside functions** (`app.create_app`, `command.run`): the core stays stdlib.
  `app.py` has no `from __future__ import annotations`, because FastAPI reads route annotations at runtime.
- **`schema.py` is the one source of the data shapes.** After changing one, run
  `python -m epub_tts_narrator.web.typescript`; `test_web.GeneratedTypesTests` fails until `webui/src/api.gen.ts`
  matches.
- **Loopback only**, plus the one public host `--share` admits (`Guard.share`); there the token stays in every page's address (`/<book>/<view>?login=…`, put back by `app.page` and `route.withLogin`), so any copied link opens that page for anyone: never drop it. At the loopback address `?login=` is exchanged and redirected away. `auth.Guard`: exact `Host`, a launch token exchanged at `?login=` (or `/login`) for a signed,
  HttpOnly cookie (SameSite=Strict, Lax at the shared host so a link followed from elsewhere stays logged in) (secret per server process), `Origin` + `Sec-Fetch-Site` on every change.
  Never log the login URL's token or a book passage; errors go through `WebServer.safe`
  (`diagnostics.safe_error_text` with the config's and the guard's secrets).
- **Book IDs** are `<root index>:<path within root>` (`library.book_id`/`resolve_book`): no absolute path ever
  reaches the page; `resolve_book` refuses `..`, links and non-books. An address uses the book's `slug`
  (`library.add_slugs`; a new top-level page goes into `library.RESERVED`).
- **"In use" means a running program holds the lock** (`library.LOCKS` through `run_locks.directory_lock_status`); an owner record alone may be a killed program's. The probe is momentary and shared, and every taker retries past it (`run_locks.PROBE_WAITS`), so a scan never makes a render or cast fail.
- **Every view setting is per request.** `ReviewSurface._view` sets the chapter, ignored/voice filter and search
  on the one `ReviewApp` under the surface lock, and puts them back afterwards.
- **No audio plays on the server.** `ReviewSurface` gives `ReviewApp` a `BrowserPlayback` that refuses. The browser
  plays files by token (`audio.AudioTokens`), never by path. What a flow, a cast take or an editor plays is a list
  (`audio.references`): one recording, or a voice's clips one after another; one clip outside the library → `[]`.
  A command that plays a file itself (`cast --action play`, `pronunciations --action play`, `play_sample`) plays it
  in the page too: `Worker.run` sets `tui_support.playback_host`, `AudioPlayer` starts no player under one, and
  `worker._PagePlayback` asks a `listen` question the page answers `finished`/`stopped`/`failed`.
  Audio is served from `Jobs.audio_roots`: the library roots and `WebSettings.shared_voices` (the shared voices' folder).
- **Every action is a flow** (`ui_flows`; the review's in `review_flows`, a take's in `take_flows`). The web drives
  them through `flows.FlowSessions`; a surface lists them (`flow_list`) and gives their arguments
  (`flow_arguments`). Never write an action as a route of its own.
- **Option IDs are the server's.** A choice is answered by the ID `_ask` minted for that question; the value never
  comes from the browser. Every reply has every key (`_response`), so the page never tests for one.
- **A job's argv is built by the server, never taken from the page** (`catalog.build_argv`: `--opt=value`, `--`
  before positionals, the server's `--config`; `round_trip` re-parses it with the whole CLI and checks each dest was
  set only by its own field). Paths come from book IDs, upload IDs, a new book's name or an output slot; a field
  the catalog cannot classify fails `catalog()`. Runpod commands that start Pods (`PAID`) and `--remote` are refused.
- **A render in a terminal is followed, never owned** (`render_link.py`; `Job.outside`). The render's threads only append
  a line; everything else is on the viewer's own threads, no send waits (`Connection(wait=False)` cuts a reader that
  stops), and a fault ends the view, not the render. One `RunModel`, shown through `RunModelView` (own words, filters,
  redraw signal), so both front ends act on the same run. It refuses nothing here (`has_model`, `writes` false: the
  book's locks decide), is not stopped with the server, and is never run again from the page when it is `--remote`.
  "Running" is the `flock` on `ID.lock`; `running()` removes a killed one's files. Modules are loaded in `open`, since a
  render outlives updates of the source. `PROTOCOL` changes when the messages do.
- **A job runs its command exactly as the run shell does**: `worker.py` = `RunHost` + `main(argv, in_shell=True)`,
  with `tui_support.HEADLESS` so nothing opens a terminal UI. Everything it sends is scrubbed in the worker
  (`Worker.safe`). When the server goes, the socket closes: questions raise `HostGone`, a render stops at safe
  boundaries, and the next run resumes (journals, checkpoints). Locks are the command's own `flock`s, freed with
  its process; nothing here deletes or reclaims a lock.
- **A render job is the run shell in the page** (`run_surface.RunSurface` in the worker): the same
  `RunController`, `run_flows` and `run_views` as `RunApp`, `WEB_KEYS` for every control named. A render that ends
  with failures or unjudged takes stays open (Stop closes it; Run again resumes inside the same job; after
  `[web] idle_render_minutes` with nothing asked it closes). Auto-resume never runs for `--remote`, which is refused
  anyway with the paid commands.
- **An interactive command's own screen is a surface in its job's worker.** `cast BOOK`, `accents BOOK`,
  `pronounce`, `pronunciations BOOK` (the queue) and `notes BOOK` run as jobs of layout `surface`; under
  `tui_support.surface_host` they hand their Textual-free controller (`CastController`, `AccentController`,
  `NotesModel`, the pronounce/queue command) to `Worker._show_screen` instead of opening Textual
  (`tui_support.wants_screen` decides; `--plain` keeps the line interface), and everything after (saving,
  reopening after a merge) runs as on the terminal. A screen that reads its data on opening does it in
  `Surface.opening` (the cast's `CastController.startup`; without it the list stays empty). A saved merge or
  rename closes the cast's surface (`CastController.ready_to_reopen`, the terminal's rule too) and the command opens
  the changed cast as a new surface; `Cast.tsx` keeps the chosen voice by its ID and follows its new address. Surfaces opened from another
  (`host_surface(parent=)`) are dropped with it. The screen's actions are the terminal's flows (`cast_flows`,
  `accent_flows`, `notes_flows`); the editors those flows open (`Open`) are sub-surfaces
  (`editor_surfaces`: effects, sample words, scripts, revisions, murmur takes, the accent plan and its picker,
  and pronounce, which runs inside the cast's worker on its own thread with a thread-local `surface_host`).
  Their words and rules are Textual-free modules shared with the terminal (`renderer/cast_editors`,
  `accent_review`'s views, `renderer/pronounce_words`). Background changes redraw (`Surface.redraw`: listeners told,
  version kept), so an open dialog stays answerable; only the surface's own changes bump its version. A flow's
  result can name the flow to start next (`then`: notes' check-again question, the cast's notes →
  description revision).
- **No folder of this machine reaches the page.** A worker's audio goes as `worker.AUDIO` + path and becomes a token
  on the server (`Jobs.audio_urls`, library files only); every word a job shows passes `Jobs.shown` (library roots
  by name, this program's source by package path, the home as `~`).
- **A surface's own writes are not news.** `changed()` rebaselines the change watch; another program's save reloads
  the book when nothing is unsaved, else sets `stale` and a banner offers to read it again.

## Modules

| Module | Role |
|---|---|
| `command.py` | `audiobook-render web [--config] [--port] [--dev] [--open] [--share]` (opens no browser unless `--open`; with `--share` the public link is the one printed first and opened): settings, build check, private state folder, uvicorn on 127.0.0.1 |
| `settings.py` | `[web]` (`library`, `port`, `state_dir`, `idle_render_minutes`) and `[voices] shared_directory`, resolved against the config file's folder |
| `library.py` | `SHARED_VOICES` (`"shared-voices"`: ID and address of the shared voices' cast, accepted only for `renderer:cast`, never a book's slug; the page's `SHARED_BOOK` in `route.ts`). Books under the roots (saved or pending), series chains by `continuation`, render status, in-use marks |
| `auth.py` | Login token → cookie, Host and Origin checks |
| `share.py` | `Tunnel`: `cloudflared` Quick Tunnel for `--share` (address read from its output, `close` with the server, `on_lost`; never filter what it says: it gives up without an error marker, so failures show all of it and `state_dir/cloudflared.log` keeps it, secrets removed). Quick Tunnels hold an SSE response back until it ends, so at the shared host `/api/events` ends after its first events or `KEEPALIVE_SECONDS`, and `EventSource` reconnects with its last ID |
| `app.py` | `WebServer` (what requests reach) + `create_app` routes, security headers, error bodies `{"error"}`, the page (`static/index.html` for every non-API path) |
| `render_surface.py` | The Render page without a render (`RenderSurface`, kind `render`, hosted by the server): `RunSurface` over `run_saved.SavedRunModel`/`renderer/saved_render`; `resume` starts the job; the audiobook to play or download |
| `words_surface.py` | The Pronunciations page (`WordsSurface`, kind `words`, hosted by the server) over `renderer/saved_words`; `choose` (asks only which word) and `change` (**Edit**) start the `pronounce` job; under any screen a word opens with nothing asked, guessed, labelled or played (`NameTool.report`: `saved`, or no reading → `pronounce_words.FIRST_ACTIONS`) |
| `surfaces.py` | `Surface` (lock + version) and `SurfaceRegistry` (one per kind and book, opaque IDs, LRU drop of idle ones) |
| `review_surface.py` | `BookView` (banners, unsaved count), `ChapterPage` (passage rows, cues, render marks from `RenderIndex`), book-wide search; flows focused per target (`focused`); unsaved edits journaled (`journal`); `check_files` for the change watch; `chapter_takes` (play from here) |
| `flows.py` | `FlowSessions`: start/answer/cancel, version check (`Refresh` → 409), minted option IDs, request-ID replay, 30-min idle expiry; `Run`/`Wait` on the surface's `Lanes` (one thread per lane), their end an event; an `Open` makes a sub-surface whose chosen value answers its opener (`_forward`/`answer_open`) |
| `takes_surface.py` | One passage's takes (`TakeReview`) with `take_flows.mark`/`use` |
| `events.py` | `EventHub`: SSE ring with `Last-Event-ID` replay, `resync` after a gap; events `surface_changed`, `flow_ask`, `flow_result` |
| `audio.py` | `references` (what to play, in order), `AudioTokens`: random tokens for kept audio files (`stored_audio.locate`), LRU |
| `journal.py` | Unsaved review edits in `state_dir/review-edits/` (0600), keyed by book ID and manifest hash; offered, never applied by themselves |
| `watch.py` | `ChangeWatch`: 1 s poll of each surface's `check_files` (mtimes and sizes only) |
| `schema.py` / `typescript.py` | Data shapes and their TypeScript |
| `catalog.py` | Every offered CLI command as a `CommandSpec` of `FieldSpec`s (kind, path kind, picker, danger, exclusive group); `build_argv`, `round_trip`; `NOT_OFFERED`, `PAID`, `NEVER` |
| `jobs.py` | `Jobs`: start (form → argv → `shell_spec`: a `route` returns the page instead), views (`open_view`, `close_unseen`), what may run beside what (`_check_beside`, `_make_room`, `_claim`, `InTheWay`), `Uploads` (0600, one file per ID; an EPUB for a new book is linked as `ROOT/epubs/<name>.epub`), questions (`_question` shapes each kind (`choice` → a flow `ChoiceAsk` as `ask`, option IDs its indexes, drawn by `Questions.tsx` with `FlowDialog`), `_check_answer`), `again`, stop/stop now, `JobSurface` relaying flow calls to the worker; records `state_dir/jobs/<id>/job.json`, `result.json`, `worker.log` |
| `hosting.py` | `SurfaceHost`: what serves surfaces from another process: hosted surfaces and their `FlowSessions` (`host_surface`, `open_run`, `_operation`), logs, task view and live book view (`_tick`), secrets masked (`safe`); base of `worker.Worker` and `render_link._Viewer` |
| `render_link.py` | A terminal's render followed here: `offer`/`RenderLink` (private socket in `~/.cache/epub-tts-narrator/live`, opened by `run_shell.run_in_shell` for renders), `_Viewer` per web server, `running`/`connect` for `Jobs.follow_renders` (looked for when a page asks for jobs or live, at most every 2 s; only renders with a book of the library) |
| `worker.py` | The job process (a `SurfaceHost`): start message, `RunHost` with `WEB_KEYS`, logs in batches (with book and chapter) and the task view twice a second, questions, hosted surfaces (`host_surface`: findings, the run view, takes) with their own `FlowSessions`, a render's hold/resume loop (`_render_ended`, `_restart`), the live book view (`live`: new takes, chapter states, `working` = the passages being made with stage/node/rejected (`RunModel.working_passages` over `node_activity.ACTIVITY`, sampled every tick), `failed` = segment → failure ID), notices, the result with `again`; the accent plan beside a cast (`accents_beside`, one kept, read again when an accent was saved elsewhere), what a view is doing (`standing`, `close_idle`), `claim_model` |
| `run_surface.py` | A render's run view (`RunSurface`): snapshot of every run-shell view as cells, `failure(id)` and `chapter(key)` details, `RUN_FLOWS` targeted by failure/book/rejection, `takes` opening a takes view in the worker |
| `wire.py` | `Connection`: JSON lines, a bounded send queue (views and logs dropped when full, the next message marked `gap`), shutdown on close; `wait=False` cuts the connection instead of ever waiting |
| `findings_surface.py` | verify-attribution's findings (`finding_flows`) as a surface inside the worker |
| `cast_surface.py` | The cast screen (`CastSurface` over `CastController`, `cast_flows`): rows, why there are none (`empty`), jobs, log, list settings (`view`), one voice's details and takes (`voice`); `flows` = `controller.flows` (a book's or the shared voices', `in_book` false: no accent plan, no "Whole series"); `Done(value={"cast": "shared"})` → `FlowResult.page`, the page goes there; `outside` also rereads the shared voices when another program changed them; `work_result` turns a work's `Done` into notice + `then`; `job_rows`/`log_rows` shared with the accent plan |
| `accent_surface.py` | The accent plan (`AccentSurface` over `AccentController`, `accent_flows`): groups and a group's words as tone pieces (`accent_review` views), `first` = the flow asked on opening (`accent_review.opening`), `leave` result `ok` closes the view; beside a cast also `places` (voice slug → group), each member's voice, and `discard`; `AccentPickerSurface` (the picker sub-surface) |
| `editor_surfaces.py` | The cast flows' `Open` editors: `EffectsEditor`, `TuningEditor` (a changed voice's ZONOS3-Mini dials), `SampleEditor` (sample words or scripts), `RevisionEditor`, `RecordingEditor` (a person's clips for a shared voice; `put(position, path)` only from the upload route, never an `edit` action), `TrialEditor` (a voice tried on lines of the book, `voice_trial.Trial`; `dispose` stops it), murmur takes (`TakesSurface`), the accent plan, `PronounceFromCast`; `edit(action, values)` changes a draft or listens, `result_of_open` turns the page's answer into the flow's; `dispose` when dropped |
| `pronounce_surface.py` | `pronounce` and the pronunciation queue (`PronounceSurface`): runs the tool's command on its thread with line input from the page, plays words in the browser and waits for the page to say they ended; actions and needs from `renderer/pronounce_words` |
| `notes_surface.py` | The series notes screen (`NotesSurface` over `notes_flows.NotesModel`); a saved change's result names `check_after` as `then` when the book offers it |
| `frontend.py` | Build check: `static/build.json` source digest vs `webui/` (`--record` after `npm run build`) |

## Routes

`GET /{any path}` (the page; `?login=`) · `GET /login?token=` · `GET /api/link` (origin and login for Copy link) · `GET /api/library` · `POST /api/surfaces {kind, book}` ·
`GET /api/surfaces/{id}/book` · `GET /api/surfaces/{id}/chapters/{n}?q=` · `GET /api/surfaces/{id}/search?q=`
(view options `show_ignored`, `voice` on each).

Flows: `GET /api/surfaces/{id}/flows?segment_id=|chapter=` · `POST /api/surfaces/{id}/flows {flow, target, version,
request_id}` · `POST /api/flows/{flow_id} {ask_id, answer, request_id}` · `DELETE /api/flows/{flow_id}`.
Others: `GET /api/events` (SSE) · `GET /api/audio/{token}` · `GET /api/surfaces/{id}/takes` ·
`GET /api/surfaces/{id}/chapters/{n}/listen?start=` · `POST /api/surfaces/{id}/reload` ·
`POST /api/surfaces/{id}/journal {action: restore|drop}`.

Views: `POST /api/views {view, book}` (the open view's job, opened when there is none; 409 `{error, blocker}`) ·
`POST /api/surfaces {kind: render|words, book}` · `POST /api/job-surfaces/{id}/accents` (the plan beside a cast) ·
`GET /api/surfaces/{id}/words` · `GET /api/audio/{token}?download`.

Hearing chosen lines in another voice: `webui/src/tryLines.ts` finds the selected passages on the Read page and hands them to
the book's Cast page once, which starts the `try` flow with them (`CastTarget.segments` → `CastSurface.flow_arguments`).

Recording a voice: `POST /api/job-surfaces/{id}/recording?position=` (raw body, the audio itself: at most `recorded_voices.MAX_FILE_BYTES`, put in a private file of the server's, handed to `RecordingEditor.put`, then deleted). The page records raw samples (`webui/src/recorder.ts` + `recorder.worklet.js`, an AudioWorklet, never `MediaRecorder`: it is lossy) and sends a 32-bit-float WAV at the context's own rate; the worklet is a built asset of its own because the CSP allows no inline script; `Permissions-Policy` gives the microphone to this page alone. What did not arrive is kept in `recorder.waiting`, with `beforeunload` asked only meanwhile.

Jobs: `GET /api/catalog` · `POST /api/uploads?name=` (raw body) · `POST /api/jobs {key, fields, request_id}` (a job, or
`{route}`) · `GET /api/jobs` · `GET /api/jobs/{id}` · `POST /api/jobs/{id}/stop|stop_now|again` ·
`POST /api/jobs/{id}/questions/{qid} {answer, request_id}` · `GET /api/jobs/{id}/outputs/{name}` ·
`GET /api/job-surfaces/{id}` · `GET /api/job-surfaces/{id}/findings/{n}` · `GET /api/job-surfaces/{id}/failures/{n}` ·
`GET /api/job-surfaces/{id}/chapter?key=` · `POST /api/job-surfaces/{id}/expand {expanded}` ·
`GET /api/job-surfaces/{id}/voice?voice=` (cast) · `POST /api/job-surfaces/{id}/view` (cast list settings) ·
`GET /api/job-surfaces/{id}/group?group=` (accents) · `GET /api/job-surfaces/{id}/note?note=` (notes) ·
`POST /api/job-surfaces/{id}/editor {action, values}` · `POST /api/job-surfaces/{id}/pronounce {action, values}` ·
`POST /api/job-surfaces/{id}/close {now}` (a hosted screen: `{closed, running}`); a job surface's flows
and takes views use the ordinary routes (relayed). `GET /api/live?book=&job=&after=` (a web render of the book; only takes newer than `after` of that job, merged by `webui/src/live.ts`; drawn by `Watch.tsx` (Render's Book tab), `Read.tsx`, `MakingNow.tsx`) ·
`POST /api/surfaces/{id}/rerender` (the Re-render bar's job; `then` starts assemble once it finishes cleanly).
Events add `job_changed`, `live_changed`.

## Checks

- Python: `tests/run_detached.py -p "test_web*.py"` (FastAPI `TestClient`; no Node; `test_web_jobs` starts one
  real worker process on `validate`).
- Parity: `test_web_parity` classifies every Textual binding of every screen: a registered flow, an answer from a
  shared word list, navigation/view (the page has its own), a question driver, or `UNCONVERTED` (screen, action)
  with its reason and `UNCONVERTED_COUNT`, which only shrinks. A new key that is none of these fails; make it a flow.
  It also checks every subcommand is offered or in `catalog.NOT_OFFERED`, and the interactive commands' layouts.
- Page: `just web-check` (`tsc`, ESLint, Vitest). `just web-build` rebuilds `static/` when stale.
