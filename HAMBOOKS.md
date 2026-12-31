# HamBooks

`import-hambook` makes a narratable book from a HamStudy HamBook, using the folder `hambook-print` prepares for its own audiobooks. The result is an ordinary book directory: `cast`, `pronounce`, `review-ui`, `render` and `assemble` work on it as on any other book.

No model is asked anything during the import. What a passage is (a paragraph, a table, an exam question) decides who reads it and how it is worded.

## Make an audiobook

1. In hambook-print, prepare the book. The import also uses hambook-print's Markdown parser, which the first command builds (once is enough):

   ```sh
   npm run tts:prep:go
   npm run tts:prep:tech2026
   ```

2. Import the folder it made:

   ```sh
   just import-hambook ~/code/hambook-print/aud-tech2026 -o runs/tech2026
   ```

3. Give each job a voice in `just cast runs/tech2026` (`d` lets one use another's), then `just render runs/tech2026`.

For the next HamBook, bring the voices along instead of casting again: `just import-voices runs/general2023 --from runs/tech2026`. Chosen pronunciations move with `just export-pronunciations` and `just import-pronunciations`.

`import-hambook` finds the parser when the prepared folder is inside hambook-print. Otherwise name it with `--parser PATH`, or in the configuration file (below). The import reads the prepared folder and never writes in it.

## Who reads what

Every kind of passage is a job, and every job is a member of the cast:

| Cast member | Reads | Kind |
|------|------------|--------|
| Narrator | ordinary paragraphs, the opening and the credits | `text` |
| Chapter Titles | the heading that opens a chapter | `chapter_title` |
| Headings | every other heading | `heading` |
| Lists | lists | `list` |
| Tables | tables | `table` |
| Formulas | formulas on a line of their own | `equation` |
| Captions | captions | `caption` |
| Key Information | boxes that open with "Key Information" | `key_information` |
| Side Notes | every other box | `note` |
| Pictures | picture descriptions | `image` |
| Questions | exam questions | `question` |
| Question Introductions | the line before a section's questions | `question_intro` |
| Answers | exam answers | `answer` |

Only the jobs a book has join its cast; when a later version of the book brings a new kind, its job joins then. Everything inside a box keeps the box's reader, except pictures. A formula inside a paragraph is read by whoever reads the paragraph.

**Readers at different volumes.** Recordings you bring yourself can be much quieter than made voices, and a reader is about as loud as their recording. In cast, press `=` to bring the voices to one loudness; the lines of each voice you mark are rendered again.

**One voice for several jobs.** In cast, press `d` on a job and choose the one whose voice it should use. This works before any voice is made, so set up the sharing first and then give voices only to the jobs that keep their own. `D` stops sharing. Every job needs a voice of its own or a shared one before `render`.

A job renamed in cast (`N`) keeps its work, and one passage can be given to someone else in `review-ui`; importing again leaves both alone. A book imported when readers still had names is changed by the next import: Richard becomes Narrator, Ray becomes Key Information and Ben becomes Questions, each with its voice.

How a kind is read can be chosen too:

```sh
just import-hambook PREPARED -o runs/tech2026 --direction "answer=confident"
```

Directions are kept with the book. `answer` and `question_intro` follow `question`, `note` follows `key_information` and `chapter_title` follows `heading`, unless they have their own. To use the same ones for every HamBook, put them in the configuration file; an option on the command line wins over it, and it wins over what the book has saved:

```toml
[hambook]
parser = "/path/to/hambook-print/md-to-speech/md-to-json/parser"

[hambook.directions]
answer = "confident"

[hambook.descriptions]   # for designing a job's voice in cast
chapter_title = "A woman in her forties, warm and precise."
```

## How things are worded

The words are hambook-print's own: `md-to-speech/src/json2speech.js`, `normalizeLatexSpeech.js` and `blocks2speech.js`. When one of them changes, this import has to follow.

- **Special cases** come from hambook-print's `md-to-speech/config/tts-special-cases.json`, read at every import: "VHF and UHF", "on or off", "and or", "A R R L". Add wording there and both programs say it. A case that spells a word by its sound ("raydio") is not applied, because a script here keeps the real word: the import names those words, and `pronounce` is where to change how one is said.
- **Formulas:** `$X_C = \frac{1}{2\pi fC}$` is "X sub C equals 1 over 2 pi f C". A fraction is "over", a slash "slash", a power "to the power of 6" ("squared" for 2), a negative number "negative 6". Lines set under each other are "Equation block: Equation 1: … Equation 2: … End equation".
- **Inside formulas:** every subscript has its "sub" ("R sub total"), except "peak to peak" and units ("f in megahertz"). Brackets are "the quantity 1 plus 2", a root is "the square root of", and units are said in full. hambook-print says the same since its `mathSpeech.js`; older copies read out the math engine's own marks ("Subscript", "left-parenthesis"). A command the import does not know is left out and reported.
- **Units, signs, ranges and ratios** are written out: "146.52 megahertz", "15 amps" (hambook-print says "amperes"), "minus 6 decibels", "144 to 148 megahertz", "2 to 1". Where the text explains an abbreviation, the abbreviation is spelled. 0.000001 is "0 point 0 zero 0 zero 0 one".
- **Fractions** are "one half", "three quarters", "one eighth", and otherwise "5 over 16".
- **Slashes** are said: "RTTY slash data", "80 slash 75 meters". "Per" ("bits per second") and scores ("9 out of 10") are said as what they mean.
- **Square and angle brackets** are silent and what they hold is said: "this is your callsign". Several in a row are a list: "Prefix, Number, Suffix". Drama 3 takes brackets for its own commands, so they never stay in a passage (hambook-print leaves them in). A `<` or `>` between two things is "less than" or "more than".
- **Web addresses** written with `https://` are read out in full ("https hamstudy dot org slash sessions"); others stay as written.
- **Question IDs, call signs and grid squares** are spelled one character at a time.
- **Tables** give every value after its column's name: "Band: 2 meters, Offset: plus or minus 600 kilohertz." A list set in two columns side by side is read down, not across. Columns of binary codes are read digit by digit.
- **Different from hambook-print,** where its wording could be heard as something else: a column holding both "m" and "M" says "capital M"; a fraction inside a power is "10 to the power of the quantity 2 over 10"; and bare numbers in a table take the unit the paragraph before it states ("privileges …, in MHz": "3.525 to 3.600, and 3.800 to 4.000 megahertz").
- **Lists:** the last item starts with "and", and numbered items with their number ("1: … And 2: …"). A few bare words become one sentence. Short items share a passage, because a take of two words is hard to say well.
- **Pictures** are read from their description, after "Image:". A picture with the class `hide-audio` is silent; one with no description is reported.
- **Questions** come at the end of each section with the correct answer. `questionReadAs` and `answerReadAs` are used where the pool has them. For "all of these are correct", that answer comes first, then the choices, then "So on the exam you will choose …".
- **Shortcodes:** `audiobook-only`, `qid`, `captioned` and `web-skip` are read; `link`, `web-only`, `print-only`, `audiobook-never`, `questionList` and `get-app` are not. An unknown one is left out and reported.

A word the voices say wrong belongs in `just pronounce`, and one passage's wording, reader or direction in `just review-ui`.

## When the book changes

Prepare it again and import it into the same directory. Unchanged passages keep their audio; new and changed ones are recorded on the next `render`. Changes you made in `review-ui` or `cast` stay, unless the passage's own text changed. New sections may be added anywhere. A section that was removed or moved needs a new directory.

`analyze`, `verify-attribution`, `refresh-directions`, `resolve-speakers` and `refresh-voice-profiles` look for the characters of a story, so they refuse an imported HamBook and say what to run instead.

## Limits

- English only: numbers, units and formulas have no other language's words yet.
- The web interface can open, cast, review and render an imported book, but the import itself runs in the terminal.
- The cover must be a JPEG or PNG named by `coverImage` in `book.json`. The import keeps it, with the book's title, authors and publisher, in `publication-details.epub` in the book directory, where `render` finds it.
