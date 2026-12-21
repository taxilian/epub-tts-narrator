# web/ — the web interface's server

Plan: `WEB_DESIGN.md` (normative; its phases table says what is built). The page's source is `webui/`.
Root `AGENTS.md` owns the map; this file owns the web server's details.

## Rules

- **A third front end, never a third implementation.** Rows, wording, refusals and decisions come from the
  Textual-free models (`review_tui.ReviewApp`, `review_tui_model`, …). A surface only shapes them into
  `schema.py` shapes. No domain words in TypeScript.
- **FastAPI and uvicorn only inside functions** (`app.create_app`, `command.run`): the core stays stdlib.
  `app.py` has no `from __future__ import annotations`, because FastAPI reads route annotations at runtime.
- **`schema.py` is the one source of the data shapes.** After changing one, run
  `python -m epub_tts_narrator.web.typescript`; `test_web.GeneratedTypesTests` fails until `webui/src/api.gen.ts`
  matches.
- **Loopback only.** `auth.Guard`: exact `Host`, a one-time launch token exchanged at `/login` for a signed,
  HttpOnly, SameSite=Strict cookie (secret per server process), `Origin` + `Sec-Fetch-Site` on every change.
  Never log the login URL's token or a book passage; errors go through `WebServer.safe`
  (`diagnostics.safe_error_text` with the config's and the guard's secrets).
- **Book IDs** are `<root index>:<path within root>` (`library.book_id`/`resolve_book`): no absolute path ever
  reaches the page; `resolve_book` refuses `..`, links and non-books.
- **The library scan never takes or probes a lock.** "In use" comes from lock owner records alone (`library.LOCKS`).
- **Every view setting is per request.** `ReviewSurface._view` sets the chapter, ignored/voice filter and search
  on the one `ReviewApp` under the surface lock, and puts them back afterwards.
- **No audio plays on the server.** `ReviewSurface` gives `ReviewApp` a `BrowserPlayback` that refuses. The browser
  plays files by token (`audio.AudioTokens`), never by path.
- **Every action is a flow** (`ui_flows`; the review's in `review_flows`, a take's in `take_flows`). The web drives
  them through `flows.FlowSessions`; a surface lists them (`flow_list`) and gives their arguments
  (`flow_arguments`). Never write an action as a route of its own.
- **Option IDs are the server's.** A choice is answered by the ID `_ask` minted for that question; the value never
  comes from the browser. Every reply has every key (`_response`), so the page never tests for one.
- **A surface's own writes are not news.** `changed()` rebaselines the change watch; another program's save reloads
  the book when nothing is unsaved, else sets `stale` and a banner offers to read it again.

## Modules

| Module | Role |
|---|---|
| `command.py` | `audiobook-render web [--config] [--port] [--dev] [--no-browser]`: settings, build check, private state folder, uvicorn on 127.0.0.1 |
| `settings.py` | `[web]` (`library`, `port`, `state_dir`, `idle_render_minutes`) resolved against the config file's folder |
| `library.py` | Books under the roots (saved or pending), series chains by `continuation`, render status, in-use marks |
| `auth.py` | Login token → cookie, Host and Origin checks |
| `app.py` | `WebServer` (what requests reach) + `create_app` routes, security headers, error bodies `{"error"}`, the page (`static/index.html` for every non-API path) |
| `surfaces.py` | `Surface` (lock + version) and `SurfaceRegistry` (one per kind and book, opaque IDs, LRU drop of idle ones) |
| `review_surface.py` | `BookView` (banners, unsaved count), `ChapterPage` (passage rows, cues, render marks from `RenderIndex`), book-wide search; flows focused per target (`focused`); unsaved edits journaled (`journal`); `check_files` for the change watch; `chapter_takes` (play from here) |
| `flows.py` | `FlowSessions`: start/answer/cancel, version check (`Refresh` → 409), minted option IDs, request-ID replay, 30-min idle expiry; `Run`/`Wait` on the surface's `Lanes` (one thread per lane), their end an event; an `Open` makes a sub-surface whose chosen value answers its opener (`_forward`/`answer_open`) |
| `takes_surface.py` | One passage's takes (`TakeReview`) with `take_flows.mark`/`use` |
| `events.py` | `EventHub`: SSE ring with `Last-Event-ID` replay, `resync` after a gap; events `surface_changed`, `flow_ask`, `flow_result` |
| `audio.py` | `AudioTokens`: random tokens for kept audio files (`stored_audio.locate`), LRU |
| `journal.py` | Unsaved review edits in `state_dir/review-edits/` (0600), keyed by book ID and manifest hash; offered, never applied by themselves |
| `watch.py` | `ChangeWatch`: 1 s poll of each surface's `check_files` (mtimes and sizes only) |
| `schema.py` / `typescript.py` | Data shapes and their TypeScript |
| `frontend.py` | Build check: `static/build.json` source digest vs `webui/` (`--record` after `npm run build`) |

## Routes

`GET /login?token=` · `GET /api/library` · `POST /api/surfaces {kind, book}` ·
`GET /api/surfaces/{id}/book` · `GET /api/surfaces/{id}/chapters/{n}?q=` · `GET /api/surfaces/{id}/search?q=`
(view options `show_ignored`, `voice` on each).

Flows: `GET /api/surfaces/{id}/flows?segment_id=|chapter=` · `POST /api/surfaces/{id}/flows {flow, target, version,
request_id}` · `POST /api/flows/{flow_id} {ask_id, answer, request_id}` · `DELETE /api/flows/{flow_id}`.
Others: `GET /api/events` (SSE) · `GET /api/audio/{token}` · `GET /api/surfaces/{id}/takes` ·
`GET /api/surfaces/{id}/chapters/{n}/listen?start=` · `POST /api/surfaces/{id}/reload` ·
`POST /api/surfaces/{id}/journal {action: restore|drop}`.

## Checks

- Python: `tests/run_detached.py -p "test_web.py"` (FastAPI `TestClient`; no Node).
- Page: `just web-check` (`tsc`, ESLint, Vitest). `just web-build` rebuilds `static/` when stale.
