# The web interface

Read a whole book colour-coded by speaker, review and change it, render it and listen as takes are accepted,
cast its voices, and run every other command, all in a browser on the machine that holds the books. It does
what the terminal tools do (`analyze`, `review-ui`, `cast`, `accents`, `pronounce`, `notes`, `render` and the
rest), with the same words, checks and refusals, because it runs the same code.

The plan and its decisions are in [WEB_DESIGN.md](WEB_DESIGN.md).

## Start it

```bash
just web
```

`just web` builds the page first when its source changed (this needs Node once), then runs
`audiobook-render web`. It prints a login link and opens it in your browser. Options:

| Option | Meaning |
|---|---|
| `--config FILE` | The global TOML (default `./epub-tts-narrator.toml`) |
| `--port N` | Port on 127.0.0.1 (default `web.port`, normally 8765) |
| `--no-browser` | Print the login link without opening a browser |
| `--share` | Also give it a temporary public web address, to send to someone ([below](#share-it-with-someone---share)) |
| `--dev` | Serve only the API, for `npm run dev` in `webui/` while working on the page |

Settings in the TOML (all optional):

```toml
[web]
library = ["runs"]          # folders whose books are listed, relative to the TOML
port = 8765
idle_render_minutes = 10    # a finished render left waiting closes after this; 0 keeps it open
state_dir = ".web-state"    # jobs, uploads and unsaved review edits, private to you
```

Stop the server with Ctrl+C. Jobs running in it stop at their next safe point and resume when you run them
again: analysis resumes from its request cache, a render from its checkpoints, speaker answers from their
journal.

## Share it with someone: `--share`

```bash
just web --share
```

This asks Cloudflare for a temporary public address, a random `https://….trycloudflare.com`, and prints a
**Link to share** beside your own link. Send that link: it opens the interface in their browser, and takes play
there. It needs Cloudflare's `cloudflared` (`brew install cloudflared`), and no Cloudflare account.

- Whoever has the link can do everything you can: change books, start analyses and renders, and spend on the paid
  services your TOML names.
- To send someone to one page, open that page at the shared address and copy the address bar. The login is part
  of the address, so the link opens that book or page for them.
- The link works until you stop the server. The next start gives a new address and a new link.
- You both see the same books and the same open edits, so agree on who changes what.
- Your computer must stay awake: Cloudflare only passes the pages on. Cloudflare promises no uptime for these
  addresses. If the tunnel ends by itself, the terminal says so.
- When no address comes, everything `cloudflared` printed is shown and it is tried once more. All of its output is
  kept in `cloudflared.log` in the state folder (`.web-state`).

## From another machine: an SSH tunnel

Without `--share`, the server listens on 127.0.0.1 only and checks the `Host` header, so it is never reachable
over the network.
To use it from a laptop, forward the port over SSH and open the login link with `localhost` kept as it is:

```bash
ssh -N -L 8765:127.0.0.1:8765 you@book-machine
```

Then open the printed `http://127.0.0.1:8765/login?token=…` link on the laptop. Each server start prints a new
token; opening the link turns it into a cookie in that browser.

## What is where

**Books** lists every book under the library folders: saved or pending analysis, chapters, whether audio
exists, and whether a program is using it. Each book has buttons for its cast, accent plan, pronunciations and
series notes, and **Commands** for anything else. **Add a book** uploads an EPUB and analyzes it.

**Read** (Open) is the book, colour-coded by speaker. The colours are the terminal's, ranked by how much each
voice speaks.
- Hover over a passage to see who reads it, its direction and its render state. Click it for every review-ui
  action: speakers, direction, spoken words, review flag, voices together, space, controls, ignore, takes.
- The legend filters to one voice, and search covers the whole book.
- Changes wait until you save, as in review-ui. They also survive a closed tab: you are offered them again
  next time.
- While a render of the book runs, passages change as their takes are accepted. Listen to any take and judge
  it. Chapters whose takes you changed collect in the **Re-render** bar, which renders them in one job and
  then assembles the book.

**Jobs** are commands running in their own process, one page each.
- An analysis shows its progress, its questions (speakers, merges, genders, narrators, joint lines, splits)
  and its log.
- A render shows the run shell's views: summary, chapters, nodes, log, errors and rejected takes, with
  retry, takes, direction and the book controls.
- The interactive commands show their own screen:
  - **Cast**: voices, takes, jobs, every cast action and its editors. **Publish** copies a voice to the shared
    voices, where any book can use it; **Import** gives a character one of them, after you have listened to its
    clips in your browser; **Shared voices** lists them to listen to, rename, describe or remove
    ([RENDERER.md](RENDERER.md#shared-voices)). Everyone using this server sees the same shared voices.
  - **Accents**: the accent plan.
  - **Pronounce** and **Pronunciations**: the listening queue.
  - **Notes**: series notes.
- **Run again** resumes a job as the terminal's R does.

**Commands** has a form for every command of both programs. Paths are chosen from the library, never typed.

## What stays in the terminal

- The servers (`serve`, `serve-chapters`, `local-server`) and `web` itself.
- Runpod commands that start paid Pods, and `--remote`: start those from the terminal.
- A render's history repairs (what a passage hears, the voice's takes of a word, its chapter stream). The
  failure view says so.
- `--plain` line menus are the terminal's own. Under the web, a command given `--plain` runs as a plain job
  with its questions.

## Safety

- One person, on their own machine, and whoever they give a `--share` link to.
- The login token becomes a signed, HttpOnly cookie. Every change must come from the page itself (the
  `Origin` and `Sec-Fetch-Site` checks).
- No folder of this machine, book passage or key appears in the page's URLs or job words. Audio plays through
  short-lived tokens.
- A job's command line is built by the server from the form, and the server's own TOML is the only config.
- At most one job loads a speech model at a time. At most one job writes to a series chain at a time.
