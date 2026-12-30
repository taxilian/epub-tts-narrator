# epub-tts-narrator

Turn an EPUB into a **verified multi-voice audiobook**. The analyzer reads a book, casts characters to voices, and writes a text-preserving performance script; the renderer synthesizes, verifies, and assembles the audio into a chapterized `.m4b`. Analysis output is independent of the TTS engine.

## Requirements

- **Analysis:** Python 3.11+, no third-party dependencies. An OpenAI-compatible model endpoint for the LLM stages (local or hosted).
- **Rendering:** Python 3.12 (via uv), FFmpeg + FFprobe, and the renderer dependency set — see [RENDERER.md](RENDERER.md#install). Local synthesis uses a vendored Drama 3 MLX port (Apple Silicon); remote rendering uses a Runpod GPU worker.

## Install

```sh
git clone https://github.com/taxilian/epub-tts-narrator.git
cd epub-tts-narrator

# Analyzer (core has zero runtime deps; the tui extra adds the full-screen interface)
python3.11 -m venv .venv
.venv/bin/pip install -e ".[tui]"

# Renderer (separate environment; details in RENDERER.md)
uv venv --python 3.12 .venv-renderer
uv pip install --python .venv-renderer/bin/python -r renderer.requirements.txt
uv pip install --python .venv-renderer/bin/python -e .
```

Both environments include [Textual](https://textual.textualize.io/) for the full-screen interfaces (casting and the run shell). An environment created before it was added gets it by rerunning the same install commands. Without it, or with `--plain`, or when output is redirected, every command prints plain lines as before. Quitting any full-screen interface while it is still working (a voice generating, a save, a model request, a render stopping) opens a dialog that says what is still running and how long it has waited; it closes and quits by itself when that finishes, Escape keeps working, and Quit now (`Q`) ends at once, losing only the work in progress: everything already saved stays and locks are released.

Two commands come from one package: `epub-tts-narrator` (analysis; `epub-audiobook` remains a legacy alias) and `audiobook-render` (rendering). The module forms `python -m epub_tts_narrator` and `python -m epub_tts_narrator.renderer` work without installing.

## Configure

```sh
cp epub-tts-narrator.example.toml epub-tts-narrator.toml
```

Set `provider.model` (and `provider.api_key` if the endpoint requires one) in that file. Keys are read from the file, never from environment variables, and never written into analysis files or caches. The template is tracked; the real config is git-ignored. Both CLIs load `epub-tts-narrator.toml` from the current directory, or `--config PATH`; the legacy filename `epub-audiobook.toml` still works when the new one is absent — the two files are never merged.

For a local OpenAI-compatible server:

```toml
[provider]
model = "YOUR_LOCAL_MODEL"
base_url = "http://127.0.0.1:8000/v1"
json_mode = false
```

Remote endpoints require HTTPS; HTTP is loopback-only; redirects are refused.

## Use

From this checkout, `just` provides short commands without activating a virtual environment or remembering binary paths. Install it once with `brew install just` if needed; the recipes use the existing `.venv-renderer` environment described above.

```sh
just                         # list available commands
just analyze "path/to/book.epub"
just plan "path/to/book.epub"
just cast runs/book-01
just cast runs/book-01 --prune   # optional: delete voices that started in this book and are not used
just render runs/book-01 --chapters 3 --chapters-only
just render runs/book-01 runs/book-02   # queue several books through one process
just assemble runs/book-01
just resolve-speakers runs/book-01   # find speakers for unassigned lines (model first, then you)
just notes runs/book-02     # your series notes: what this and later books should know
just runpod-cleanup          # delete every Runpod Pod this deployment created (asks first)
just import-hambook ../hambook-print/aud-tech2026 -o runs/tech2026   # a HamStudy HamBook (HAMBOOKS.md)
just test
just test -p test_epub.py     # optional unittest discovery arguments
```

Arguments are forwarded unchanged, including quoted paths containing spaces. Recipes do not install dependencies automatically. The underlying commands remain available directly:

```sh
# Estimate batches and baseline model requests; no model calls, no writes.
epub-tts-narrator plan book.epub

# Analyze into ./book.audiobook/ — a renderer-ready bundle.
epub-tts-narrator analyze book.epub

# Continue a series; the earlier output directory supplies the cast.
epub-tts-narrator analyze book-two.epub -o runs/book-02 --continue-from runs/book-01

# A serial got new chapters or revisions: analyze only the new and edited text
# into the same book, report new characters, and keep unchanged audio reusable.
epub-tts-narrator analyze serial-latest.epub -o runs/serial

# Import a HamStudy HamBook prepared by hambook-print (no model calls; see HAMBOOKS.md).
epub-tts-narrator import-hambook ../hambook-print/aud-tech2026 -o runs/tech2026

# Refresh existing voice profiles in a completed book directory under the
# current profile guidance; only each voice's description, traits, and
# speechTraits change, atomically with its series continuation metadata.
epub-tts-narrator refresh-voice-profiles runs/book-01 --workers 1
```

New analyses use narrator read by default. Pass `--strategy consensus` to select the consensus pipeline instead. A completed book keeps its saved strategy when resumed or updated from a new EPUB.

Re-check a finished book's riskiest speaker assignments (context-based dialogue in
multi-speaker scenes) with the semantic review engine, then decide what to save. It first
checks every paragraph's speech/narration split against its quotation marks and, unless the
run is report-only, offers to read misread paragraphs again (`--apply` does it without asking):

```sh
# Fresh audit; a terminal offers Accept all, Edit-review, or Leave unchanged.
epub-tts-narrator verify-attribution runs/book-01

# Explicit noninteractive modes: report only, apply all, or select each finding.
epub-tts-narrator verify-attribution runs/book-01 --chapter 5 \
  --instructions "the twins finish each other's sentences: alternate them, tags win" \
  --interactive
epub-tts-narrator verify-attribution runs/book-01 --apply
```

Every ordinary invocation performs a fresh audit in a new run-local request cache; a completed earlier audit is never silently replayed. After an interruption, the printed `Fresh verification run: RUN_ID` can be used as `--resume RUN_ID` to reuse compatible validated responses from that explicitly selected run. Without `--resume`, even an unchanged book is checked again. Non-TTY invocation without `--apply` or `--interactive` remains report-only and never applies findings.

Edit-review redisplays each finding's text, original/proposed speakers, and evidence at its decision point. You can accept the proposal, leave it unchanged, finish, or open a staged manual edit. Manual editing can choose any existing-cast speaker (including one outside both proposals), change the delivery direction within 240 characters, and set the review flag; explicit confirmation is required, and cancel or EOF discards the unconfirmed staged edit. Publication preserves source text, performance controls, cast/voice assets, and descendant bindings. The final summary distinguishes applied findings from those left unchanged, breaks down accepted proposals versus manual edits, and names the backup/revision journal whenever publication occurs.

Give a finished book new performance directions — how each line is spoken, mid-line changes of feeling, the book's italics as emphasis — without touching its speakers, cast or voices (or use `just refresh-directions`):

```sh
# Try one chapter first; it shows examples and asks before saving.
epub-tts-narrator refresh-directions runs/book-01 --chapter 3
epub-tts-narrator refresh-directions runs/book-01 --apply
```

It works on consensus and narrator-read books alike, so an older book gets the current direction guide without a new analysis or new speaker choices. It replaces the selected chapters' directions, including any typed in `review-ui`; the originals are backed up. Every run asks the model afresh, so you can run it again until you like the result; `--apply` saves without asking, and a run without a terminal or `--apply` only reports. After an interruption, `--resume RUN_ID` (printed at the start) finishes that run without repeating its requests. Lines whose directions change are rendered again on the next render.

Browse and correct a finished book by hand with `review-ui` (or `just review-ui`):

```sh
epub-tts-narrator review-ui runs/book-01
```

It opens full screen: the book's rendered chapters on the left — the same chapters the exported scripts and final M4B use, so one EPUB file holding several story chapters splits at its chapter headings — with what each needs (unassigned or flagged passages, a failed render, ignored); the highlighted chapter's passages on the right, each character in a distinct color (the same one the speaker screen gives it; narration in plain italics, several voices saying a line together joined by &); and the highlighted passage's full metadata below them. Tab moves between the lists; Enter on a chapter opens its passages, Enter on a passage offers what you can do with it, and `?` lists every key. The edits:

- `e` (or F2) chooses who speaks the passage on the same speaker screen `resolve-speakers` and `verify-attribution` use: the story around it, the likely speakers first (an earlier book's character named nearby, then the cast's), every voice, groups heard together earlier in the chapter, `t` for several said together (simultaneous speech), `n` for a new character, `u` to clear the assignment and `m` for more of the story. An earlier book's character joins this book's cast with that book's character and voice when you save (not while the book is rendering). A new character (name and voice description) is shown as "Name (new)", can be chosen for further passages, and joins the cast when you save, through the same speaker decisions `resolve-speakers` records; `n` is not offered while a render of the book would refuse that save. Design its voice in the cast screen. The plain (`--plain`) view keeps its list: Space marks two or more for a line said together; "Unresolved" clears the assignment.
- `d` (or F3) edits its delivery direction (at most 240 characters), and `r` (or F4) turns its review flag on or off.
- `x` (or F5) corrects the words read aloud for the passage, mainly a typo in the book: the editor opens with the words as they are read; change them and save (Ctrl+S, or Enter in `--plain`, which also has the arrows, Home/End and Ctrl+U to empty it). The book's text stays as it is and only this passage renders again. A corrected passage has a small `✎` in the passage list, which shows the corrected words, and its details show them with the book's own words beside them. Empty text puts the book's words back. Each change keeps words on both sides (deleting a doubled "the" becomes "the the" → "the"), and a passage cannot be left without words. Rerunning `analyze BOOK` and its checks, `--recheck`, `verify-attribution`, `refresh-directions` and updating the book from a new EPUB all keep your corrections; one whose words are gone from an edited paragraph is reported by paragraph ID.
- `o` shows exactly what Drama 3 was given for the passage's accepted take: the literal prompt, with the voice's reference transcript, the chapter's earlier takes it heard (their tagged text, and which passage each recording is), and the passage's own tagged line (accent cue and direction tags as sent); recordings appear as `«audio: …»`. It is rebuilt from the take's own records and says whether its history matches the digest the take recorded; a joined, repaired or chosen take says it has no single prompt.
- `w` lists only one voice's lines, across every chapter: choose a voice (each shows how many lines it has; type to filter), and the chapter list keeps only chapters where it reads, with its line count, and the passages only its lines. `w` then "All passages" lists everything again. Useful for finding why a character who should be silent has lines (full-screen view only; `--plain` has no filter).
- `/` searches the current chapter, vim-style: type a word and Enter, and the cursor jumps to the next passage whose text, speaker name or direction contains it (case-insensitive unless you type a capital). Every passage stays listed and matches are highlighted; `n` and `N` go to the next and previous match, wrapping around the chapter, and the log says "match 3 of 12" or "not found". An empty search repeats the last one. Pressed in the chapter list, it searches the highlighted chapter from its top. `--plain` has the same keys and `?` for a backward search (in the full-screen view `?` lists the keys).
- `c` renames the highlighted chapter (empty puts back its file's title). It saves at once; the next `render` or `assemble` uses the name without rendering anything again. `analyze BOOK` also has the model name the chapters when their titles are the book's title or a file name.
- `b` changes the book's title or author (several authors separated by `;`). It saves at once and is used by the next `render` or `assemble`: the spoken opening and ending, the M4B's tags and its file name.
- `S` (or Ctrl+S) saves. `q` asks before throwing unsaved edits away: `s` saves and quits, `d` discards them, Escape keeps reviewing (every full-screen tool asks this way).

Saving publishes the same receipt-bound attribution revisions as `verify-attribution --apply`, with backups and series descendant rebinding; the published cast never changes and no model calls are made. Saving is never refused because a render is running — not even a render of this same book or a series descendant: the active render finishes the analysis snapshot it loaded, a render starting during the save retries after the save's brief publication window, and the next render re-renders the chapters whose saved attribution changed. `--plain` opens the older, simpler curses screen instead (also used when Textual is missing); it does the same things with the keys it lists at the bottom.

For a passage that has been rendered, `p` plays its audio (Space stops; `>` switches between 1x and 2x, here and in every other listening screen) and `t` opens every render take of it, the same takes dialog `render` uses: play any take, mark takes good or bad for later detection work, and use any eligible one (using a take also marks it good, in the full-screen and the `--plain` review alike) — including a failed take, which publishes under the audited `manual_take_selection` basis with the original failure report retained and the previous acceptance archived. Using a different take (or marking the used one bad) supersedes the chapter checkpoint; rerun `audiobook-render render BOOK --chapters-only N` and `audiobook-render assemble BOOK` to rebuild the chapter and audiobook from cached clips. Playback uses `[casting] player` (default `/usr/bin/afplay`). `F` goes to the first passage of a failed chapter that its render failure names.

Chapters with no passages are hidden from the review list, matching their omission from M4B chapter navigation. The source chapters and cached audio keep their original numbering, so playback and saved failure links still refer to the same chapters. A chapter with passages remains visible even if it has not rendered or its render failed.

To omit a chapter such as the table of contents, select it in the chapter list and press `I`, then confirm. This saves a book-local ignore choice immediately, separately from any unsaved passage edits. `H` shows ignored chapters; select one and press `I` again to restore it. The next `render` or `assemble` omits ignored chapters from the audiobook, while a render already running finishes with its loaded selection. Source text and cached speech are retained. Ignoring a chapter does not ignore the same chapter number in another book.

To leave out a single passage (a repeated heading, a stray line), highlight it in the passage list and press `i`: it is saved at once and hidden, and the next `render` composes only that chapter again from its saved takes without the line. `H` shows ignored passages too (marked `IGNORED`); press `i` on one to restore it. In the full-screen view `i` follows the focus (passage list: the line; chapter list: the chapter), and `I` always means the chapter.

Chapters whose render failed (`ChaptersRenderFailed`) are marked `FAILED` in the chapter list with the saved error; `F` jumps to the first failed passage when the renderer recorded exact segment linkage, and failed passages say no audio exists instead of offering playback. Editing a failed chapter still saves the usual attribution revision, but the recorded failure remains until a successful rerender.

If two cast entries are really one person (a stranger later named, a nickname read as someone else), merge them so every line of one becomes the other's and only one character is cast and rendered. The cast screen's `J` does the same and is easiest when both have the same name. A character from an earlier book in the series is always the one kept:

```sh
just merge-characters runs/book-01 "the old man" Arlen
```

It shows what changes (which entry is kept, with its voice, description and accent; later books in the series that change too) and asks before saving. See [RENDERER.md](RENDERER.md#merging-two-cast-entries-into-one-character).

To fix a misspelled name, or give a character another name, rename it (`cast` `N` does the same); nothing is rendered again:

```sh
just rename-character runs/book-01 Tmo Tom
```

Analysis is resumable: after a failure, rerun the same command. Validated model responses and journaled interactive speaker choices are reused. The output directory contains a `.analysis-pending/` workspace until publication, so an interrupted run resumes completed stages rather than starting over. Unassigned speech requires an explicit speaker choice and blocks rendering; advisory notes do not.

If the internet connection drops during a run, nothing fails: every model request pauses, says it is waiting for the connection, and continues by itself when the API answers again (on a terminal for as long as it takes, without one for up to 30 minutes). Ctrl-C stops the wait; completed requests stay cached, so rerunning the same command (for `verify-attribution` and `refresh-directions`: with the `--resume RUN_ID` the closing lines print) continues from where it stopped.

`refresh-voice-profiles` never touches source text, segments, attribution, characters, roles, voice identity or order, audition scripts, reference recordings, or render caches. It rebinds the hidden `cast_fingerprint` records (analysis provenance and the book-local `audition-scripts.json`) so casting keeps working, also in a book whose record an older version left naming an earlier cast (each script stays with its own voice), backs up the originals, and refreshes descendant continuation links in the same transaction. The next render picks up the new profiles automatically; rerunning after everything is current makes no changes.

Before model work, refresh durably marks all profiles invalid and checkpoints each prepared proposal. Rendering is blocked for that book and its descendants until publication completes. Rerun the same command after a failure to resume prepared work without repeating completed model calls; reference recordings stay intact. Pending state is cleared only after the published profiles and bindings are complete.

Cast and render (see [RENDERER.md](RENDERER.md) for the full workflow):

```sh
audiobook-render cast book.audiobook        # create/audition voices
audiobook-render render book.audiobook      # synthesize + verify chapters
audiobook-render assemble book.audiobook    # package the .m4b
```

`render` also queues several books through one process — `audiobook-render render runs/book-01 runs/book-02`. Books use the configured worker pool, admitting the next book when earlier books leave synthesis slots free, including during final assembly. One shared pool bounds concurrency and loads models once. A configured `[remote_chapters].url` instead uses that chapter service with the same ordered admission policy. See [multi-book render queue](RENDERER.md#multi-book-render-queue).

`audiobook-render doctor` checks the local setup (models, FFmpeg, verification stack) before a long render.

`audiobook-render compare-performance BOOK --chapter N --directory COMPARISON --local` renders an isolated legacy/expressive chapter comparison using frozen copies of the same selected voices. Open its `index.html` to listen and inspect changed controls. Existing rendering remains unchanged; see [chapter comparison](RENDERER.md#compare-legacy-and-expressive-chapter-generation).

Optional [audio censorship](RENDERER.md#optional-audio-censorship) preserves a short opening sound and silences the rest of configured vulgar words without changing the dialogue's timing. Use `render BOOK --censor` for new output, or `assemble BOOK --censor --chapters 13 --chapters-only` to rebuild a saved chapter from its original verified clips. `--no-censor` overrides the global setting for an uncensored output. The feature is off by default; saved speech and voices remain unchanged.

Analysis designs the whole voice cast and assigns speakers using compact, source-linked annotations rather than copying the book into model responses. Attribution can propose targeted spoken-spelling edits and local delivery, emotion, or vocalization controls where the passage calls for them. Canonical text remains unchanged; semantic changes receive a focused review. There is no separate whole-book spelling scan, pronunciation discovery, phoneme suggestion, or name-annotation stage. General pronunciation overrides remain optional explicit edits afterward; see [manual pronunciation overrides](RENDERER.md#pronunciation-review). To fix how a name or invented word is read throughout a book (and its series continuations), run `just pronounce BOOK WORD`, optionally limited to some parts of speech with `--as`; see [names and invented words](RENDERER.md#names-and-invented-words-pronounce).

Casting adapts automatically to the book. It groups source into bounded 60,000-character regions, runs those independent regions concurrently up to `analysis.attribution_workers`, subdivides only when request or response capacity requires it, resolves independent evidence-backed candidates, and separately checks the source for overlooked speakers. Work bounds grow with the actual source units and distinct findings; there is no partition quota to tune for longer books. Exact evidence and independent identity review remain mandatory when identity consensus is enabled. `plan` reports source-derived bounds and conditional work, not a promise of an exact model-call count.

## What analysis produces

The output directory is the renderer bundle: `manifest.json`, `cast.json`, `source.json`, `review.json`, per-chapter scripts in `scripts/chapter-NNNN.jsonl`, plus the full `analysis.json` and a cumulative `series-cast.json` for continuations. The exact contract is [FORMAT.md](FORMAT.md). Every character, role, voice, and passage attribution carries source evidence; unknown speakers stay explicitly unassigned rather than being guessed.

## Verification

Ordinary speech verification checks written-content equality ignoring case, spacing, and punctuation; sound-alike equivalence; optional JEV judgment; and acoustic quality. With analysis-model recovery enabled, broader clip-local repairs can alter phonetic input, delivery, traits, and splitting after two parallel independent approvals. If ordinary recovery is exhausted, an LLM chooses the best physically usable retained full-clip take under an explicit best-effort policy. Its selection is decisive, including when ordinary lexical checks failed; reports preserve the original failure and identify `llm_exhaustion_selection` rather than claim verbatim verification. Corrupt, empty, and effectively silent audio is excluded. Reference creation retains its separate verification requirements. Details and tuning: [RENDERER.md](RENDERER.md).

## Status

A first working implementation: extraction, validation, caching, corrections, and export have offline tests; live-model runs have covered complete books and focused regression cases. Ambiguities surface as review items — structural validation does not prove a speaker assignment is semantically correct.

## Offline example and tests

`examples/last-lantern/` is an original fictional EPUB with hand-authored annotations (not model output); `examples/identity-consensus/` holds the identity-regression fixtures used by `scripts/validate_identity.py --check-fixtures`.

```sh
epub-tts-narrator review examples/last-lantern/analysis.json
epub-tts-narrator validate examples/last-lantern/reviewed.json --ready
python3.11 examples/build_example.py /tmp/new-audiobook-example   # rebuilds the bundle offline
```

Run the full offline unittest suite in `.venv-renderer`. Its test requirements include the renderer runtime, server/storage SDKs, and the worker's real audio decoder; no model downloads or cloud credentials are needed:

```sh
uv venv --python 3.12 .venv-renderer  # first setup only
uv pip install --python .venv-renderer/bin/python -r test.requirements.txt
.venv-renderer/bin/python tests/run_detached.py  # unittest discovery without a terminal
```

For an existing environment, rerun only the install command to update missing dependencies. The full suite should finish without skips on this supported environment. Tests use tracked fixtures or create their own temporary bundles, never saved books under `runs/`.

## Documentation

| Document | Contents |
|---|---|
| [WEB.md](WEB.md) | The web interface: start it, share it by link (`--share`), reach it over SSH, what each page does |
| [RENDERER.md](RENDERER.md) | Renderer install, config, casting, rendering, verification, caching |
| [REMOTE_RENDERING.md](REMOTE_RENDERING.md) | Chapter servers, remote workers, Runpod deployment |
| [ANALYSIS.md](ANALYSIS.md) | How analysis works: stages, consensus passes, corrections, cost controls |
| [FORMAT.md](FORMAT.md) | The analysis/bundle/script JSON contract (normative) |
| [deploy/runpod/README.md](deploy/runpod/README.md) | Managed GPU pod lifecycle |
| [AGENTS.md](AGENTS.md) | Project knowledge base for agentic work |

## Notes

- Run directories (`runs/`, `dist-runs/`, `*.audiobook/`) and their in-output `.analysis-cache/` can contain full book text; keep them out of version control.
- Exit codes: `0` success; `1` invalid input, contract, I/O, or API failure; `2` saved analysis with unassigned spoken passages (after `analyze`, `resolve-speakers`, or `export`, or when `validate --ready` finds missing speakers), or after `analyze` when the model was unsure about some uses of a word whose pronunciation you defined; `130` interrupted.
