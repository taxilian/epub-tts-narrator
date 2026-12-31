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
`audiobook-render web`. It prints a login link for you to open; no browser opens by itself. Options:

| Option | Meaning |
|---|---|
| `--config FILE` | The global TOML (default `./epub-tts-narrator.toml`) |
| `--port N` | Port on 127.0.0.1 (default `web.port`, normally 8765) |
| `--open` | Open the link in this machine's browser too; with `--share`, the public one |
| `--share` | Also give it a temporary public web address, to send to someone ([below](#share-it-with-someone---share)) |
| `--dev` | Serve only the API, for `npm run dev` in `webui/` while working on the page |

Settings in the TOML (all optional):

```toml
[web]
library = ["runs"]          # folders whose books are listed, relative to the TOML
port = 8765
idle_render_minutes = 10    # a finished render left waiting, or a page nobody has open, closes after this; 0 keeps it
state_dir = ".web-state"    # jobs, uploads and unsaved review edits, private to you
```

Stop the server with Ctrl+C. Jobs running in it stop at their next safe point and resume when you run them
again: analysis resumes from its request cache, a render from its checkpoints, speaker answers from their
journal.

## Share it with someone: `--share`

```bash
just web --share
```

This asks Cloudflare for a temporary public address, a random `https://….trycloudflare.com`, and prints it as
the web interface's link, with the one that works only on this machine below it. Send the first: it opens the interface in their browser, and takes play
there. It needs Cloudflare's `cloudflared` (`brew install cloudflared`), and no Cloudflare account.

- Whoever has the link can do everything you can: change books, start analyses and renders, and spend on the paid
  services your TOML names.
- To send someone to one page, use **Copy link** on it, or open it at the shared address and copy the
  address bar (`https://….trycloudflare.com/worm/cast?login=…`). The login is part of the address, so the link
  opens that page for them.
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

You pick a book once. Everything after that is a page of that book, with its own address:

| Page | Address |
|---|---|
| **Read**: the book, colour-coded by speaker | `/worm` or `/worm/read` |
| **Cast**: its voices | `/worm/cast`, one voice `/worm/cast/mara` |
| **Shared voices**: those any book can use | `/shared-voices/cast`, one voice `/shared-voices/cast/old-innkeeper` |
| **Accents**: who speaks with which accent | `/worm/accents` |
| **Pronunciations**: how its names are said | `/worm/pronunciations` |
| **Notes**: what later books should know | `/worm/notes` |
| **Render**: its audio | `/worm/render` |
| **Commands**: everything else, for this book | `/worm/commands` |
| **Activity**: what ran for this book | `/worm/activity` |

- The first part is the book's folder name. When two books share one, the address also has the folder above it.
- The tabs at the top (at the bottom on a phone) go between the pages. A tab shows when something there is running,
  waits for an answer or failed.
- Reload stays on the page and Back goes back. **Copy link** gives a link to the page you are on.
- `/` returns to the book and page you used last. The book's name at the top switches book or adds one; `/books`
  lists them all.
- Links from before (`#/book/…`, `#/jobs/…`) lead to the page they meant.

Any page opens at any time. Going to Cast opens it, or returns to the open one with whatever you left unfinished.
An open page that is doing nothing is in nobody's way. When something is, the page says what and takes you there:
for example, two renders cannot run at once. A voice or preview that needs the speech model while a render uses it
waits its turn, says so, and can be cancelled. Opening a page never loads a speech model and never starts paid work.

**Read** is the book, coloured as in the terminal: the most-heard voices get the most distinct colours.
- Point at a passage to see who reads it, its direction and its render state. Click or tap it for every review-ui
  action: speakers, direction, spoken words, review flag, voices together, space, controls, ignore, takes.
- **Hear lines in another voice**: select the text of one or more passages, and a button at the bottom offers to
  hear them in another voice (a clicked passage offers it too). It opens Cast, asks which voice, and speaks them.
- The legend filters to one voice, and search covers the whole book.
- Changes wait until you save, as in review-ui. They also survive a closed tab: you are offered them again
  next time.
- While a render of the book runs, the line being spoken or checked is marked in the text and named at the top;
  press it there to go to it. A line whose take is ready is underlined in green. **Listen so far** plays what a
  chapter has, in order, and goes on with takes made while you listen; **Listen from here** on a passage starts there.
  These marks need a render started here or in a terminal on this machine, not one on a remote chapter service.
- Listen to any take and judge it. Chapters whose takes you changed collect in the **Re-render** bar, which renders them in one job and
  then assembles the book.

**Cast** lists every voice with its state, its recording and its accent. Open one to listen to its takes, use one,
generate more, and change how it is described and sounds.
- **Generate** asks which designer makes the voice: Drama 3, Gemini, ElevenLabs, or one of four others that run on this
  machine ([RENDERER.md](RENDERER.md#local-voice-designers)). The speech server downloads those by itself, so one may
  be marked "downloading, 12 of 40 GB". One whose download failed says why, and one can be "turned off in the
  configuration". Only one speech model fits in memory, so one of those waits until Drama 3 has not been used for a
  minute; the voice says what it waits for, and **Cancel** ends the wait. The top of the page says which model is
  loaded, and **Unload the speech model** frees its memory at once when nothing uses it.
- A voice without a sample script gets one from the analysis model when you generate that voice, not when the page
  opens.
- **Try on the book**, beside a take or in "More to do with this voice", speaks lines of the book in that take, a
  shared voice or any other voice before you choose it, beside the book's own audio where there is some. Closing it
  changes nothing; **Use this voice** gives it to the character
  ([RENDERER.md](RENDERER.md#trying-a-voice-on-the-book-cast-y)).
- **Publish** copies a voice to the shared voices, where any book can use it. **Import a shared voice** gives a
  character one of them, after you have listened to its clips. **Shared voices** lists them to listen to, rename,
  describe or remove ([RENDERER.md](RENDERER.md#shared-voices)). Everyone using this server sees the same ones.
- **Shared voices**, at the top of the Books, Commands and Activity pages and first in that list, opens them in this
  same page without a book. There you can make a new voice, from a description, from another shared voice or by
  [recording somebody](#record-a-voice), and work on the takes, accent and words of those there are
  ([RENDERER.md](RENDERER.md#working-on-the-shared-voices-in-cast)). "Back to the book" returns to where you were.
- **Trying until a shared voice is right.** Every take you make there is only a try, listed under **Takes** with how
  it was made. For a voice made from another, **Try again from Barnes** starts from Barnes's own recording each time,
  **▶ The original** plays Barnes to compare, and **Change and try again** on a take starts from that take's settings.
  **Modify this take**, on any take of any voice (in a book's cast too), makes a new take from that take's own
  recording, with Drama 3 or either ZONOS3 ([RENDERER.md](RENDERER.md#modifying-a-take)); you use it or ignore it.
  **Use this one** makes a take the shared voice and offers to discard the others. **Discard** deletes one take,
  **Discard the other takes** all but the one in use, and **Remove this voice** the whole voice.
- When a filter hides every voice, the page says which and offers to clear it.
- **Level the voice samples** brings the samples the voices are cloned from to one loudness, so no reader is quieter
  than the others. You choose which; every line in a changed voice is rendered again.
- **Delete unused voices** deletes the voices that started in this book and that no line of it is said in: all of them,
  or the ones you choose. Voices from an earlier book, or that a later book uses, stay.
  With **Whole series** ticked, the cast's list shows them too, each with **Delete this voice** on its own page. What
  the book still needs stays, and the page says why.
- **What was done here**, at the foot, holds the log and the jobs. Both scroll to what is new, unless you scrolled
  back in the last minute.
- After a merge, a rename or another change to the cast itself, the page shows the changed cast by itself.

### Record a voice

Anybody can record their own version of a voice in the browser, also on a phone and through a `--share` link: open
**Shared voices**, **Make a new voice**, **From recordings of a person**. Give it a name, say how it sounds and, if you
like, its accent. Then read three short texts aloud, one recording each. You can change a text before you read it.

- **Record** asks for the microphone, then shows the time and the level. Wait a second before you speak and after the
  last word. **Stop** sends the recording; then **Listen**, **Record again**, or go on with the next one. Nothing is
  compressed on the way. **Use a file** takes a lossless recording made elsewhere instead.
- The page says when a recording is too loud, very quiet, noisy or too short, and when it does not seem to fit its words.
  You decide whether to keep it.
- It asks the browser not to change the sound (echo cancellation, noise suppression, automatic volume). It says so when
  the browser keeps one on, or does not tell; Safari does not tell about the last two.
- Each recording is kept on the server as soon as it arrives. One that did not get through stays on the page: **Send
  again**, or save it on your device. The browser asks before you leave a page that still holds one; an iPhone does not
  ask. Close the page and come back later, and the same choice offers to go on.
- **Save the voice** makes it a shared voice, which any book can import. No model is used, and what is saved, and which
  files are taken, is in [RENDERER.md](RENDERER.md#a-voice-recorded-by-a-person).
- Browsers give a page the microphone only over https or on the computer the server runs on. A `--share` link is https,
  so it works; a plain `http://` address of another computer would not.

**Accents** is the plan for the whole cast, beside the open cast. Each character there links to its voice, and each
voice to its accent. Instructions for the plan are optional: left blank, the model uses what you already have, which the
question names (your guidance or notes, and the accents earlier books of the series settled). Changes wait until you save the plan; Cast says so meanwhile, and shows the new accents at once
after.

**Pronunciations** lists the words with a chosen reading, how many uses each has, and what is left to do. **Choose how
a word is said** asks only which word; **Edit** opens a word already chosen with its saved reading. Neither asks how it
should sound or plays anything first: let the model guess, describe the sound, type another spelling or phonemes, or
listen, in any order. Nothing changes until you accept a reading.

**Render** works whether or not a render runs.
- With none running it shows every chapter as saved, changed since, failed or not rendered, the failed passages with
  their takes, and the audiobook to play or download. **Render** starts or resumes it.
- While one runs, it opens on **Book**: the text of the chapter being made, following the render. It names the lines
  being spoken and checked, lines still to be made are dim, and a failed line is underlined; press it to see why.
  Press a ready line, or **Listen so far**, to hear what there is. Scroll or choose another chapter to stop
  following; **Follow the render** starts it again.
- The other tabs are the run shell: summary, chapters, nodes, log, errors and rejected takes, with
  retry, takes, direction and the book controls.
- A finished render with failures or unjudged takes waits there. It does not block other work, and **Run again**
  resumes it.
- A render started in a terminal on this machine shows here too, within about ten seconds, with everything it has done
  so far; Read marks its lines the same way. You can work with it from either place, and both show the result. The
  terminal stays in charge: closing the page or stopping the web server leaves the render running, stopping it here
  leaves its terminal open, and only the terminal closes it. If the page falls behind or fails, the render drops it and
  goes on. Not followed: a render with `--plain` or without a terminal, and one started before this was added (the
  page then shows what is saved). One on the paid remote service can be followed, but not run again from here.

**Commands** has a form for every command of both programs. Opened from a book, it is already filled in with that
book. Paths are chosen from the library, never typed. Commands for no book in particular are at `/commands`.

**Activity** shows each run with its progress, questions (speakers, merges, genders, narrators, joint lines, splits)
and log. Runs of several books or none are at `/activity`. **Run again** resumes one as the terminal's R does.

Everything a page or command plays is heard in the browser, never on the machine the server runs on. If the browser
refuses to start a sound by itself, the page shows a Play button.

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
- No key, book passage or folder path of this machine appears in the page's URLs or job words; a book's address is
  its own folder's name. Audio plays through
  short-lived tokens.
- A job's command line is built by the server from the form, and the server's own TOML is the only config.
- At most one job loads a speech model of its own at a time, and at most one command changes a series at a time. Cast
  and pronunciation use the shared speech server beside a render, which gives its one model to each in turn. An open page
  counts only while something in it runs; one left with a loaded model gives it up to a render when it is idle.
