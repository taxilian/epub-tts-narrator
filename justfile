set positional-arguments

python := ".venv-renderer/bin/python"

default:
    @just --list

analyze *args:
    @"{{ python }}" -m epub_tts_narrator analyze "$@"

# PREPARED_FOLDER -o BOOK [--reader KIND=NAME] [--direction KIND=WORDS]: import a HamBook, or update one (HAMBOOKS.md).
import-hambook *args:
    @"{{ python }}" -m epub_tts_narrator import-hambook "$@"

verify-attribution *args:
    @"{{ python }}" -m epub_tts_narrator verify-attribution "$@"

refresh-directions *args:
    @"{{ python }}" -m epub_tts_narrator refresh-directions "$@"

# BOOK...: the model looks again at lines without a speaker (incl. ones marked Unresolved in review-ui), then asks you the rest.
resolve-speakers *args:
    @"{{ python }}" -m epub_tts_narrator resolve-speakers "$@"

# BOOK: your series notes for a book (what later books should know); --plain prints them.
notes *args:
    @"{{ python }}" -m epub_tts_narrator notes "$@"

review-ui *args:
    @"{{ python }}" -m epub_tts_narrator review-ui "$@"

plan *args:
    @"{{ python }}" -m epub_tts_narrator plan "$@"

cast *args:
    @"{{ python }}" -m epub_tts_narrator.renderer cast "$@"

render *args:
    @"{{ python }}" -m epub_tts_narrator.renderer render "$@"

assemble *args:
    @"{{ python }}" -m epub_tts_narrator.renderer assemble "$@"

# BOOK... [--only voices,chapters,clips] [--dry-run] [--yes]: delete superseded voices, chapters and takes.
cleanup *args:
    @"{{ python }}" -m epub_tts_narrator.renderer prune "$@"

# BOOK... [--only clips,chapters,mixes,previews,casting,voices,other] [--dry-run] [--yes]: keep every kept WAV as an exact FLAC copy.
convert-flac *args:
    @"{{ python }}" -m epub_tts_narrator.renderer convert-flac "$@"

runpod-cleanup *args:
    @"{{ python }}" -m epub_tts_narrator.renderer runpod cleanup "$@"

test *args:
    @"{{ python }}" tests/run_detached.py "$@"

# The web interface: builds the page when its source changed, then serves it on 127.0.0.1
web *args: web-build
    @"{{ python }}" -m epub_tts_narrator.renderer web "$@"

# Build the web page (webui/ -> epub_tts_narrator/web/static) only when it is older than its source
web-build:
    @"{{ python }}" -m epub_tts_narrator.web.frontend >/dev/null || (cd webui && { if command -v sfw >/dev/null; then sfw npm ci --no-audit --no-fund; else npm ci --no-audit --no-fund; fi; } && npm run build && cd .. && "{{ python }}" -m epub_tts_narrator.web.frontend --record)

# The web page's own checks: types, lint and its unit tests
web-check:
    cd webui && npm run check

# Local speech server shared by render, cast and pronounce: status (default), unload, stop or restart
server *args:
    @"{{ python }}" -m epub_tts_narrator.renderer local-server "$@"

pronounce *args:
    @"{{ python }}" -m epub_tts_narrator.renderer pronounce "$@"

pronounce-name *args:
    @"{{ python }}" -m epub_tts_narrator.renderer pronounce "$@"

# BOOK [--instructions TEXT] [--apply]: group the cast by origin and give each group a distinct real accent.
accents *args:
    @"{{ python }}" -m epub_tts_narrator.renderer accents "$@"

# BOOK CHARACTER OTHER [--keep CHARACTER] [--name NAME] [--dry-run] [--yes]: say two cast entries are one character.
merge-characters *args:
    @"{{ python }}" -m epub_tts_narrator.renderer merge-characters "$@"

# BOOK CHARACTER NEW_NAME [--dry-run] [--yes]: give a cast character a new name (a misspelling fixed, say).
rename-character *args:
    @"{{ python }}" -m epub_tts_narrator.renderer rename-character "$@"

# --name NAME --description TEXT --clip FILE "WORDS" (up to 3): a shared voice from recordings of a person.
add-shared-voice *args:
    @"{{ python }}" -m epub_tts_narrator.renderer add-shared-voice "$@"

# BOOK --from OTHER_BOOK: reuse OTHER_BOOK's chosen voices for the same characters.
import-voices *args:
    @"{{ python }}" -m epub_tts_narrator.renderer import-voices "$@"

# BOOK: write the takes you judged differently from verification, for detection work.
take-feedback *args:
    @"{{ python }}" -m epub_tts_narrator.renderer take-feedback "$@"

# BOOK FILE: write BOOK's confirmed pronunciations to a YAML file.
export-pronunciations book file *args:
    @book="$1"; file="$2"; shift 2; "{{ python }}" -m epub_tts_narrator.renderer pronounce "$book" --export "$file" "$@"

# BOOK FILE: confirm a YAML file's pronunciations in BOOK, then tag their uses.
import-pronunciations book file *args:
    @book="$1"; file="$2"; shift 2; "{{ python }}" -m epub_tts_narrator.renderer pronounce "$book" --import "$file" "$@"
