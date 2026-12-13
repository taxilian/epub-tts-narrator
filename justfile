set positional-arguments

python := ".venv-renderer/bin/python"

default:
    @just --list

analyze *args:
    @"{{ python }}" -m epub_tts_narrator analyze "$@"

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

# Local speech server shared by render and pronounce: status (default), stop or restart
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
