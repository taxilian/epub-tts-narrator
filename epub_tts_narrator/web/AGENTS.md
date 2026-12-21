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
- **No audio plays on the server.** `ReviewSurface` gives `ReviewApp` a `BrowserPlayback` that refuses.

## Modules

| Module | Role |
|---|---|
| `command.py` | `audiobook-render web [--config] [--port] [--dev] [--no-browser]`: settings, build check, private state folder, uvicorn on 127.0.0.1 |
| `settings.py` | `[web]` (`library`, `port`, `state_dir`, `idle_render_minutes`) resolved against the config file's folder |
| `library.py` | Books under the roots (saved or pending), series chains by `continuation`, render status, in-use marks |
| `auth.py` | Login token → cookie, Host and Origin checks |
| `app.py` | `WebServer` (what requests reach) + `create_app` routes, security headers, error bodies `{"error"}`, the page (`static/index.html` for every non-API path) |
| `surfaces.py` | `Surface` (lock + version) and `SurfaceRegistry` (one per kind and book, opaque IDs, LRU drop of idle ones) |
| `review_surface.py` | `BookView`, `ChapterPage` (passage rows, cues, render marks from `RenderIndex`), book-wide search |
| `schema.py` / `typescript.py` | Data shapes and their TypeScript |
| `frontend.py` | Build check: `static/build.json` source digest vs `webui/` (`--record` after `npm run build`) |

## Routes (P1)

`GET /login?token=` · `GET /api/library` · `POST /api/surfaces {kind, book}` ·
`GET /api/surfaces/{id}/book` · `GET /api/surfaces/{id}/chapters/{n}?q=` · `GET /api/surfaces/{id}/search?q=`
(view options `show_ignored`, `voice` on each).

## Checks

- Python: `tests/run_detached.py -p "test_web.py"` (FastAPI `TestClient`; no Node).
- Page: `just web-check` (`tsc`, ESLint, Vitest). `just web-build` rebuilds `static/` when stale.
