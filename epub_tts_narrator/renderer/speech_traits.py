from copy import deepcopy
import re
from pathlib import Path

from ..spoken_text import MAX_DELIVERY_CHARACTERS, effective_delivery
from .bundle import chunk_speakers


TRAITS_FILENAME = "voice-traits.json"


def _validate(value):
    # An explicit empty value disables traits and shadows ancestor choices.
    if value != "":
        from ..speech_traits import validate_speech_traits
        validate_speech_traits(value)


ACCENTS_FILENAME = "voice-accents.json"
MAX_ACCENT_CHARACTERS = 80


def validate_accent(value):
    """A short accent cue Drama 3 hears before every line in that voice, e.g. "heavy Brooklyn accent"."""
    from ..speech_traits import validate_speech_traits
    try:
        validate_speech_traits(value)
    except ValueError as exc:
        raise ValueError(str(exc).replace("speechTraits", "Accent cue")) from None
    if len(value) > MAX_ACCENT_CHARACTERS:
        raise ValueError(f"Accent cue must be at most {MAX_ACCENT_CHARACTERS} characters; "
                         "name the accent briefly (e.g. heavy Brooklyn accent)")
    return value


def _validate_accent_choice(value):
    # An explicit empty value clears an inherited cue.
    if value != "":
        validate_accent(value)


# Book-local per-voice choices: field -> (sidecar file, record format, validation).
_SIDECARS = {
    "speech_traits": (TRAITS_FILENAME, "audiobook-book-voice-traits", _validate),
    "accents": (ACCENTS_FILENAME, "audiobook-book-voice-accents", _validate_accent_choice),
}


def _setting(field="speech_traits"):
    from .book_voice_settings import VoiceSetting
    filename, record_format, validate = _SIDECARS[field]
    label = field.replace("_", " ")
    return VoiceSetting(
        filename=filename, record_format=record_format, field=field, validate=validate,
        invalid_message=f"Invalid book voice {label} or {label} belong to another book/series",
        unknown_voice_message=f"Book voice {label} must use voice IDs from this book",
        busy_message=f"Book voice {label} are being edited; retry after the current edit")


def speech_trait_overrides(bundle, config):
    """Resolve deliberate book-local choices nearest first, independent of audio aliases."""
    from .book_voice_settings import nearest_book_settings
    return nearest_book_settings(_setting("speech_traits"), bundle, config)


def effective_speech_traits(bundle, config):
    """Each cast voice's speech traits: a person's choice (nearest book first), else the analysis's.

    An empty choice is kept: a person cleared the traits, so the analysed ones
    are not used either. ``config=None`` (no book settings) gives the analysis's.
    """
    from ..speech_traits import speech_traits
    chosen = speech_trait_overrides(bundle, config) if config is not None else {}
    return {profile["id"]: chosen[profile["id"]] if profile["id"] in chosen else speech_traits(profile)
            for profile in bundle["cast"]["voices"]}


def accent_overrides(bundle, config, *, include_cleared=False):
    """Each voice's accent cue, nearest book first; an empty value clears an inherited cue."""
    from .book_voice_settings import nearest_book_settings
    values = nearest_book_settings(_setting("accents"), bundle, config)
    return values if include_cleared else {voice_id: value for voice_id, value in values.items() if value}


def save_speech_traits(bundle, config, voice_id, value):
    """Save an explicit performance choice without rewriting analyzed profiles or audio."""
    from .book_voice_settings import save_book_setting
    save_book_setting(_setting("speech_traits"), bundle, config, voice_id, value)


def save_accent(bundle, config, voice_id, value):
    """Save a voice's accent cue for this book (and books continuing it); empty text clears it here.

    A voice an earlier book of the series has keeps that book's accent: it is changed only in
    that book (``save_earlier_accent``), never by a later book's own choice.
    """
    from .book_voice_settings import save_book_setting
    earlier = earlier_book(bundle, config, voice_id)
    if earlier is not None:
        raise ValueError(f"Voice {voice_id} is from an earlier book ({earlier['title']}), so its accent is that "
                         "book's: change it there (A in the cast screen saves it in that book)")
    save_book_setting(_setting("accents"), bundle, config, voice_id, value)


def earlier_book(bundle, config, voice_id, *, store=None):
    """The earlier book whose recording this book uses for ``voice_id``: {"directory", "title"}, or None.

    None when this book has its own recording (or is recording one), when no book has one yet,
    or when the recording is another voice's that book does not have.
    """
    return earlier_books(bundle, config, store=store).get(voice_id)


def earlier_books(bundle, config, *, store=None):
    """Every voice of this book that uses an earlier book's recording: {voice_id: that book's {"directory", "title"}}.

    That book (the nearest one with its own recording) owns the voice's accent.
    """
    from .book_context import resolve_book_config, voice_store
    from .book_voice_settings import _parent_context
    config = resolve_book_config(bundle, config)
    if not config.get("_voice_parents"):
        return {}
    store = store if store is not None else voice_store(bundle, config)
    books = {(Path(directory) / "voices").resolve(): str(directory) for directory in config["_voice_parents"]}
    found, contexts = {}, {}
    for voice in bundle["cast"]["voices"]:
        canonical = store.canonical_id(voice["id"])
        owner = None
        for candidate in (store, *store.parents):
            binding, marker = candidate._resolve_local(canonical)
            if binding is not None or marker is not None:
                owner = candidate
                break
        if owner is None or owner is store:
            continue
        # A book's store lives in BOOK/voices/<series key>.
        directory = books.get(Path(owner.directory).parent.resolve())
        if directory is None:
            continue
        if directory not in contexts:
            contexts[directory] = _parent_context(directory)
        context = contexts[directory]
        if voice["id"] in {item["id"] for item in context["cast"]["voices"]}:
            found[voice["id"]] = {"directory": directory,
                                  "title": context["source"]["book"].get("title") or Path(directory).name}
    return found


def save_earlier_accent(bundle, config, voice_id, value):
    """Change the accent of a voice from an earlier book in that book; returns that book's title.

    This book and the books between (which use the same recording) follow it: their own choices
    for the voice are removed.
    """
    from .book_context import resolve_book_config
    from .book_voice_settings import _parent_context, read_book_setting, save_book_setting
    earlier = earlier_book(bundle, config, voice_id)
    if earlier is None:
        raise ValueError(f"Voice {voice_id} is not from an earlier book; its accent is this book's own")
    config = resolve_book_config(bundle, config)
    setting = _setting("accents")
    save_book_setting(setting, _parent_context(earlier["directory"]), config, voice_id, value)
    later = [bundle]
    for directory in config.get("_voice_parents", []):
        if Path(directory).resolve() == Path(earlier["directory"]).resolve():
            break
        later.append(_parent_context(directory))
    for book in later:
        if voice_id in read_book_setting(setting, book, config["voices"]["series_id"]):
            save_book_setting(setting, book, config, voice_id, None)
    return earlier["title"]



# Words that join an accent phrase to the rest of a description ("voice with
# a thick Welsh accent"); the cue starts after the last of them.
_JOINING = frozenset("""a an the with and in of its his her their has having into to from for or but like by on at
as any some voice speaks speaking spoken""".split())
_NEGATING = frozenset({"no", "not", "without", "never", "lacking", "free", "none"})
# Real-world words that do not name a place or people on their own ("neutral accent").
_NOT_PLACES = frozenset({"general", "standard", "neutral", "east", "west", "north", "south", "central"})


# Phonetics terms a voice actor (and the speech model) would not say, in the plain words they would.
_JARGON = (("received pronunciation", "upper-class English"), ("rp", "upper-class English"))


def plain_accent(text):
    """An accent name in a voice actor's words ("plummy Received Pronunciation" -> "plummy upper-class English")."""
    if not isinstance(text, str):
        return text
    for term, plain in _JARGON:
        text = re.sub(rf"(?<![\w-]){re.escape(term)}(?![\w-])", plain, text, flags=re.IGNORECASE)
    return " ".join(text.split())


def accent_jargon(text):
    """The phonetics term ``text`` uses for an accent, or None."""
    if not isinstance(text, str):
        return None
    return next((term for term, _ in _JARGON
                 if re.search(rf"(?<![\w-]){re.escape(term)}(?![\w-])", text, re.IGNORECASE)), None)


def _sentence_start(text, position):
    before = text[:position].rstrip()
    return not before or before[-1] in ".!?:;"


def suggest_accent(description, terms=frozenset()):
    """The cue a voice description names, e.g. "heavy Brooklyn accent", else "".

    The last "<words> accent" phrase, from after its last joining word. It must
    name a real place or people: a capitalized word not starting a sentence, a
    known real-world accent word, or an -ian/-ese word ("italian").
    A negated phrase ("no accent"), a bare manner ("heavy accent"), and one
    naming a book's own term (``terms``, e.g. "Valdorian accent", which a speech
    model cannot know) give no cue.
    """
    import re
    from ..narrator_read import _REAL_WORLD
    text = description or ""
    found = list(re.finditer(r"\baccent\b", text, re.IGNORECASE))
    if not found:
        return ""
    end = found[-1].start()
    words = []
    for match in reversed(list(re.finditer(r"[^\W\d_][\w'’-]*", text[:end]))):
        if text[match.end():end].strip():
            break  # Punctuation ends the phrase.
        words.insert(0, match)
        end = match.start()
    if any(word.group().casefold() in _NEGATING for word in words):
        return ""
    joins = [index for index, word in enumerate(words) if word.group().casefold() in _JOINING]
    words = words[joins[-1] + 1 if joins else 0:][-5:]
    places = _REAL_WORLD - _NOT_PLACES
    named = False
    for word in words:
        for part in re.split(r"[-'’]", word.group()):
            if part.casefold() in terms:
                return ""
            named = named or (part[:1].isupper() and not _sentence_start(text, word.start())
                              or part.casefold() in places or part.casefold().endswith(("ian", "ese")))
    phrase = plain_accent(" ".join([*(word.group() for word in words), "accent"]))
    return phrase if named and len(phrase) <= MAX_ACCENT_CHARACTERS else ""


def trait_accent(traits, terms=frozenset()):
    """The accent a person's vocal traits name, else "".

    Their first clause when it is an accent ("General American; clipped
    consonants", "Heavy Russian accent, slow"): it ends in "accent" or in a
    place or people word. Otherwise a "… accent" phrase anywhere in them.
    """
    import re
    from ..narrator_read import _REAL_WORLD
    if not isinstance(traits, str) or not traits.strip():
        return ""
    first = re.split(r"[;,.\n]", traits.strip(), maxsplit=1)[0].strip()
    words = first.split()
    last = words[-1].casefold() if words else ""
    if 0 < len(words) <= 5 and (last == "accent" or last in _REAL_WORLD - _NOT_PLACES
                                 or last.endswith(("ian", "ese")) or words[-1][:1].isupper() and len(words) > 1):
        from .accent_assignment import accent_cue
        try:
            return accent_cue(first, terms)
        except ValueError:
            pass
    return suggest_accent(traits, terms)


# Words saying how strong an accent is; a hosted design is asked for a strong one instead.
_ACCENT_STRENGTH = re.compile(
    r"^(?:(?:a\s+)?(?:hint|trace|touch|suggestion)\s+of\s+(?:an?\s+)?|(?:very|quite|rather|slightly|somewhat)\s+"
    r"|(?:light|slight|faint|mild|soft|subtle|gentle|heavy|thick|broad|strong|pronounced|marked|noticeable|"
    r"unmistakable|distinct)\s+)+", re.IGNORECASE)


def strong_accent(cue):
    """The cue as a strong accent ("light Dublin accent" -> "strong Dublin accent").

    Gemini designs a voice that Drama 3 then clones; a subtle accent in the design is lost in
    the cloning, so a designed voice is always asked for a strong one.
    """
    if not cue:
        return cue
    rest = _ACCENT_STRENGTH.sub("", cue.strip()).strip()
    return f"strong {rest or cue.strip()}"


def with_accent(description, cue, terms=frozenset(), *, strong=False):
    """A voice description that names ``cue`` as its accent, for designing the voice.

    An accent the description already names is replaced by the cue, so the
    designer never hears two accents. The accent is in the first sentence:
    voice designers read the opening as the voice's language and dialect and
    often drop an accent named only at the end (ElevenLabs' guide: state it
    "in the first sentence to prevent drift"), so "Speaks with a … accent."
    opens a description whose first sentence does not name it. The cue itself
    already passed the real-accent rules. ``strong``: asked as a strong accent (``strong_accent``).
    """
    if not cue or not isinstance(description, str):
        return description
    if strong:
        cue = strong_accent(cue)
    named = suggest_accent(description, terms)
    if named and named.casefold() != cue.casefold():
        index = description.casefold().rfind(named.casefold())
        if index >= 0:
            description = description[:index] + cue + description[index + len(named):]
    text = description.strip()
    end = re.search(r"[.!?](?:\s|$)", text)
    if cue.casefold() in (text[:end.end()] if end else text).casefold():
        return description
    article = "an" if cue[:1].casefold() in "aeiou" else "a"
    return f"Speaks with {article} {cue}. {text}".rstrip()


_TERMS = {}


def _book_terms(bundle):
    """The book's own proper nouns (``narrator_read.book_terms``), once per bundle."""
    key = bundle.get("bundle_hash") or id(bundle)
    if key not in _TERMS:
        from ..narrator_read import book_terms
        characters = [{"name": character.get("name", ""), "aliases": character.get("aliases", [])}
                      for character in bundle["cast"]["characters"]]
        _TERMS.clear()  # One book at a time is enough; a queue renders books in turn.
        _TERMS[key] = frozenset(book_terms(bundle.get("source") or {"blocks": []}, {"characters": characters}))
    return _TERMS[key]


def designed_description(store, profile):
    """The description that designed a voice's saved recording, else the one that will."""
    load = getattr(store, "load", None)
    saved = load(profile["id"]) if callable(load) else None
    requested = ((saved or {}).get("creation") or {}).get("requested_description")
    return requested if isinstance(requested, str) and requested else profile.get("description", "")


def accent_cues(bundle, config, *, store=None):
    """Every voice's accent cue for a render.

    A person's choice (``voice-accents.json``, nearest book first; an empty
    choice means no cue) wins, then an accent named in vocal traits a person
    set (``voice-traits.json``, ``trait_accent``). Otherwise the book-wide accent assignment
    (``accent_assignment.py``: the cast grouped by origin, one real accent per
    group). An assignment made with other character notes than the voice
    has now (``character_notes.stale_assignments``, e.g. notes a person
    edits after renaming the character) is still the voice's accent until it
    is reassigned (``accents BOOK``, or ``prepare_accents`` before a render):
    the voice never loses its accent in between. A voice with neither uses
    the accent its description names (``suggest_accent``): the description
    that designed its saved recording, or, before it is made, the one that
    will. A derived voice (a character's later state) or a linked one
    (``voice_bindings.linked_voices``, such as a point-of-view narrator's)
    without its own choice keeps its character's cue.
    """
    from .accent_assignment import assigned_accents
    chosen = accent_overrides(bundle, config, include_cleared=True)
    chosen_traits = speech_trait_overrides(bundle, config)
    assigned = assigned_accents(bundle, config, current=False)
    if store is None and (config.get("voices") or {}).get("directory"):
        from .book_context import voice_store
        store = voice_store(bundle, config)
    # Without a voice directory there are no saved recordings: descriptions are the profiles'.
    from .voice_bindings import linked_voices
    linked = linked_voices(bundle["cast"])
    cues = {}
    derived = {}
    from .voice_clones import cast_voices
    for profile in cast_voices(bundle, config):
        voice_id = profile["id"]
        if voice_id in chosen:
            cue = chosen[voice_id]
        elif isinstance(profile.get("derived_from"), dict):
            derived[voice_id] = profile["derived_from"].get("voice_id")
            continue
        elif voice_id in linked:
            derived[voice_id] = linked[voice_id]
            continue
        elif trait_accent(chosen_traits.get(voice_id), _book_terms(bundle) if chosen_traits.get(voice_id) else ()):
            cue = trait_accent(chosen_traits[voice_id], _book_terms(bundle))
        elif assigned.get(voice_id):
            cue = assigned[voice_id]
        elif profile.get("member_of"):
            # A pool voice speaks with its group's accent unless a person chose its own.
            derived[voice_id] = profile["member_of"]
            continue
        else:
            cue = suggest_accent(designed_description(store, profile))
            if cue:
                cue = suggest_accent(designed_description(store, profile), _book_terms(bundle))
        if cue:
            cues[voice_id] = cue
    for voice_id, base in derived.items():
        if cues.get(base):
            cues[voice_id] = cues[base]
    # Saved before plain wording was required (e.g. "Received Pronunciation"): said plainly.
    return {voice_id: plain_accent(cue) for voice_id, cue in cues.items()}


def performance_direction(chunk, voice_id, *, scene_direction=None):
    if scene_direction is None:
        scene_direction = effective_delivery(chunk["segment"])
    traits_by_voice = chunk.get("speech_traits")
    if traits_by_voice is None:
        return scene_direction
    if not isinstance(traits_by_voice, dict):
        raise ValueError("Speech traits bound to a passage must be a voice mapping")
    traits = traits_by_voice.get(voice_id, "")
    if traits:
        from ..speech_traits import validate_speech_traits

        traits = validate_speech_traits(traits)
    direction = "; ".join(value for value in (traits, scene_direction) if value)
    if len(direction) > MAX_DELIVERY_CHARACTERS:
        raise ValueError(
            f"Combined speech traits and delivery exceeds {MAX_DELIVERY_CHARACTERS} characters; "
            "shorten the stable traits or passage direction"
        )
    return direction


def bind_plan_speech_traits(plan, cast, *, overrides=None, profile_traits=True):
    """Bind each speaker's per-line prefix into every chunk (``speech_traits`` voice mapping).

    With ``profile_traits=False`` only ``overrides`` bind (renders bind accent
    cues this way); otherwise a voice without an override uses its profile's
    ``speechTraits``.
    """
    from ..speech_traits import speech_traits

    result = deepcopy(plan)
    profiles = {profile["id"]: profile for profile in cast["voices"]}

    def bind(chunk):
        chunk.pop("speech_traits", None)
        turns = chunk.get("paragraph_turns")
        if turns is not None:
            for turn in turns:
                bind(turn)
            return
        bound = {}
        for speaker in chunk_speakers(chunk):
            voice_id = speaker["voice_id"]
            profile = profiles.get(voice_id)
            if profile is None:
                raise ValueError(f"Voice ID is not in the bundle cast: {voice_id}")
            traits = (overrides[voice_id] if overrides is not None and voice_id in overrides
                      else speech_traits(profile) if profile_traits else "")
            if traits:
                from ..speech_traits import validate_speech_traits
                validate_speech_traits(traits)
            if traits:
                bound[voice_id] = traits
        if bound:
            chunk["speech_traits"] = bound

    for chapter in result["chapters"]:
        for chunk in chapter["chunks"]:
            bind(chunk)
    return result
