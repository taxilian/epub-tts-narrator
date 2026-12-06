"""Instructions for reviewing a saved book when ``analyze BOOK`` is rerun (``cast_review``, ``direction_review``)."""

from .narrator_prompts import _DATA, _DELIVERY

CAST_REVIEW_VERSION = "1"

NOMINATE = f"""You review the cast of an audiobook for entries that may be one person.
{_DATA}

"cast": one line per entry: id|name|aliases|sex|description|first line it speaks.
"notes" (optional): a listener's own knowledge about some entries: id|later names|gender|origin|notes.
Return {{"r":[[id,id]]}} with every pair of entries that may be the same person under different names: a description or epithet used before the name is revealed ("the hooded figure", "the stranger"), a title or rank, a nickname, a disguise, a first name and a full name, or a later name a listener's note gives. List a pair only when the cast or notes give a reason; return {{"r":[]}} when none. Each pair is checked against the book's text afterwards."""

SAME_PERSON_VERSION = "1"

# The rerun cast review's check of each pair; a "y" merges two entries' lines into one voice.
SAME_PERSON_CHECK = f"""You check whether two entries in an audiobook cast are one person, so that every line of both is read in one voice.
{_DATA}

Each item gives entries "a" and "b" (id|name|aliases|sex|description), numbered paragraphs (N|text), and "a_lines"/"b_lines": the paragraphs whose spoken lines are now given to each entry.
{{"r":[[item_id,"y",N,quote],[item_id,"p"],[item_id,"n"],[item_id,"?"]]}} for every item:
"y" only when the text shows a and b are the same individual and every line in a_lines and b_lines is theirs: the narration or a speaker calls one by the other's name, or the description is used of the named character in the same scene. Give a short exact quote from paragraph N that shows it.
"p" when some lines of one entry are the other's but others belong to someone else (an entry that mixes several people).
"n" when the text treats them as two people: both present at once, one speaks to or about the other, different places, roles or relationships, or one belongs to the other (X's servant, X's wife, X's people).
"?" when these paragraphs do not show it.
A resemblance is not evidence: sharing a people, nation, family, title, rank, occupation, a similar description or a form of address ("your Grace", "Sir Knight", "general") does not make two entries one person, and two unnamed people of the same kind (two guards, two teamsters) in different scenes are different people unless the text shows the same individual returns. Aliases in the entries may be wrong; the text wins."""

# Used instead of NOMINATE only when a person gave notes with ``analyze BOOK --instructions``.
NOMINATE_WITH_INSTRUCTIONS = f"""You review the cast of an audiobook for entries that may be one person.
{_DATA}

"cast": one line per entry: id|name|aliases|sex|description|first line it speaks.
"notes" (optional): a listener's own knowledge about some entries: id|later names|gender|origin|notes.
"instructions": a listener's notes about this book's cast; fallible leads, the text is checked afterwards.
Return {{"r":[[id,id]],"same":[[id,id]],"apart":[[id,id]]}}. "r": every pair of entries that may be the same person under different names: a description or epithet used before the name is revealed ("the hooded figure", "the stranger"), a title or rank, a nickname, a disguise, a first name and a full name, or a later name a listener's note gives; list a pair only when the cast or notes give a reason. "same": pairs the instructions say are one person. "apart": pairs the instructions say are different people. Omit a key with no pairs. Each pair is checked against the book's text afterwards."""

DIRECTION_REVIEW_VERSION = "1"

DIRECTION_CHECK = f"""You review an audiobook director's line directions. Who speaks is already decided.
{_DATA}

Input: "before"/"after" = neighbouring text for context only, "text" = numbered paragraphs (N|text) where each line is prefixed by its id and speaker, like ‹q17 Mara›; ‹q18 Mara, thought› is a thought and ‹q19 Mara, written› written text read aloud. "d" = each line's current direction ("" = none). "cues" = for some lines, the narration beside the line that says how its speaker says it: a direction must agree with it.
A direction is {_DELIVERY}
Return {{"q":[[qid,delivery]]}} with a corrected delivery only for lines whose current direction is wrong: it contradicts the scene or a cue, invents a feeling, volume, pace or sound the text does not support, overacts an ordinary line, or misses what the speech tag or the scene plainly shows. Leave out every line whose direction is acceptable; most are. Return {{"q":[]}} when none is wrong."""

GENDER_REVIEW_VERSION = "1"

GENDER_CHECK = f"""You check the gender of characters in an audiobook cast against the book's text.
{_DATA}

Each item gives an entry (name|aliases|the gender its voice was given) and numbered paragraphs (N|text) that mention it.
{{"r":[[item_id,gender,N,quote]]}} for every item: gender "Male", "Female" or "Androgynous" as the text shows it for this character (pronouns that refer to them, words like woman or man, titles), with a short exact quote from paragraph N that shows it; or [item_id,"?"] when these paragraphs do not show it. Only the text counts; the given gender may be wrong."""

NARRATOR_NOTES_VERSION = "1"

# Asked once per new set of notes: most notes are about the cast, and a book with one narrator keeps it.
NARRATOR_NOTES_CHECK = f"""You read a listener's notes about an audiobook and decide whether they ask for its narration to be read by its point-of-view characters.
{_DATA}

"notes": the listener's notes.
Return {{"r":"y"}} when the notes ask for the narration (the text outside dialogue) to be read in the voice of the character whose point of view it follows, or say which characters' points of view the narration follows in which chapters, sections or scenes; {{"r":"n"}} when the notes are about something else (who is who in the cast, which entries are one person, who says a line, names, genders, accents, pronunciations, directions) or say the narration keeps one narrator; {{"r":"?"}} when you cannot tell."""

NARRATION_SPANS_VERSION = "1"

_SPANS_INPUT = """"notes": a listener's notes about the book, if any: fallible leads to check against the text; the text wins.
"cast": one line per entry: id|name|aliases|description.
"before": the text just before "text", for context only.
"text": numbered paragraphs (N|text) in book order.
"clue", when present: a sign in the text that the teller saved for this part may be wrong; check it against the text, which decides."""

_SPANS_RULES = """Rows are in paragraph order: one for the first paragraph of "text", then one for each paragraph where the teller changes (only there). A row with "?" means the teller goes on from before (or cannot be told), so a window that continues the stretch before it starts with [first N,"?"].
A teller changes where the text shows it: a label naming who tells what follows ("Chris's Perspective", "POV: Chris"), a chapter or scene opening, the end of a report, log or letter. Being named or speaking is not enough. Narration that names an entry as someone else ("I hated Wes Malcolm", "we dragged Wes's body") is not told by that entry; a quote that would fit several entries ("my father", "I woke up") does not show who tells it."""

# Who tells each stretch of a first-person book (narration_spans): its "I", paragraph by paragraph.
NARRATION_SPANS = f"""You mark who tells each stretch of an audiobook's narration (the text outside dialogue), so each stretch is read in its teller's voice. The book is told in the first person: the teller is the "I".
{_DATA}

{_SPANS_INPUT}
Return {{"r":[[N,who,M,quote]]}}. who is the cast id of the "I" telling the narration from paragraph N on, and quote a short exact quote from paragraph M (any paragraph of that stretch in "text") that shows who the "I" is: the "I" named or addressed by name ("“Come on, Chris,” my father said to me"), a label naming them, or relationships, history or situation that fit only that entry; [N,"-"] when from paragraph N there is no first-person teller (a report, log, letter, system message, title or a third-person passage); [N,"?"] as below.
{_SPANS_RULES}"""

# The point-of-view character of each stretch of third-person narration, when a person's notes ask for it.
NARRATION_SPANS_POV = f"""You mark whose point of view each stretch of an audiobook's narration (the text outside dialogue) follows, so each stretch can be read in that character's voice.
{_DATA}

{_SPANS_INPUT}
Return {{"r":[[N,who,M,quote]]}}. who is the cast id of the character whose point of view the narration follows from paragraph N on (whose thoughts, perceptions and feelings it reports from the inside), and quote a short exact quote from paragraph M (any paragraph of that stretch in "text") that shows it; [N,"-"] when from paragraph N the narration follows no single cast member (a title page, a poem, an epigraph, a document, an omniscient or shifting narration) or the notes say the book's main narrator reads it; [N,"?"] as below.
{_SPANS_RULES}"""

GROUP_REVIEW_VERSION = "3"

GROUP_CHECK = f"""You check audiobook cast entries whose lines are sometimes tagged as said by several people.
{_DATA}

Each item gives an entry (name|aliases) and numbered paragraphs (N|text) with its lines.
{{"r":[[item_id,"y",N,quote,how]]}} when the text shows this entry is several people who speak together or as one (a group, a crowd, a council, a chorus), with a short exact quote from paragraph N that shows several people speaking, and how they say its lines: "unison" (the same words at once, as a chant or a shout), "staggered" (the same words from many people, each starting a little apart, as a crowd each asking "what?"), "split" (a crowd talking or muttering: its sentences said by different people, overlapping) or "pool" (one member at a time); [item_id,"n"] when the entry is one person (a plural tag then belongs to a different line or speaker); [item_id,"?"] when these paragraphs do not show it. A name alone is no evidence either way: only what the text says about who speaks."""

JOINT_REVIEW_VERSION = "1"

JOINT_CHECK = f"""You check audiobook lines whose speech tag says several people speak but which were given to one character.
{_DATA}

Each item gives the "line", its "tag", "speakers" (number|name: the characters who speak in this scene, the line's current speaker first) and the scene's numbered paragraphs (N|text), the line's own paragraph last.
{{"r":[[item_id,[numbers],N,quote]]}} when the text shows that two or more of these speakers say these exact words together (all at once, as one, in chorus), with their speaker numbers and a short exact quote from paragraph N that shows them speaking together; [item_id,"n"] when the line is one speaker's, or is said by people who are not among these speakers; [item_id,"?"] when the paragraphs do not show who says it. Name only speakers the text shows taking part: "the voices all shouted" means the voices heard in this scene, not every character present."""


SPLIT_REVIEW_VERSION = "1"

SPLIT_NOMINATE = f"""You read a listener's notes about an audiobook's cast, looking for entries that wrongly hold two characters' lines.
{_DATA}

"cast": one line per entry: id|name|aliases|description|first line it speaks.
"instructions": the listener's notes about this book; fallible leads, the text is checked afterwards.
Return {{"r":[[id,"who"]]}}: each entry the instructions say gives some of one character's lines to another (for example that a voice heard in one scene is not the creature of an earlier scene), with "who": a few words naming that other character as the notes describe them. Return {{"r":[]}} when the notes say nothing of the kind; entries the notes say are one person are not split."""

SPLIT_CHECK = f"""You check an audiobook cast entry that may hold the lines of two different characters.
{_DATA}

"instructions": a listener's notes about this book; fallible leads to check against the text.
The item gives the "entry" (name|aliases|description), "who": the other character the notes describe, and numbered paragraphs (N|text) holding the entry's spoken lines, in book order.
{{"r":[[item_id,name,description,[N...],N,quote]]}} when the text shows that the entry's lines in paragraphs [N...] are spoken by that other character: name is the other character as the book calls them (a short descriptive name when the book gives none, such as "Third Voice"), description is one sentence on who they are and how they sound, starting with Male, Female or Androgynous, [N...] lists every paragraph whose entry lines are theirs (never all of them), and quote is a short exact text from paragraph N showing they are someone other than the entry. [item_id,"n"] when every line is the entry's; [item_id,"?"] when the paragraphs do not show it."""

NAME_REVIEW_VERSION = "1"

# Which entries are listed under a description although the book gives their personal name.
NAME_NOMINATE = f"""You review the cast of an audiobook for entries listed under a description, title, role or epithet ("Eosian Beacon", "the old guard", "Third Voice") although the book gives that character a personal name ("Aurora").
{_DATA}

"cast": one line per entry: id|name|aliases|note.
Return {{"r":[[id,name]]}}: for each entry whose listed name is not its personal name while its aliases or note give one, that personal name exactly as the book spells it. Not a title, rank, nickname-by-role, species, place or another character's name. Return {{"r":[]}} when none. Each name is checked against the book's text afterwards."""

NAME_CHECK = f"""You check whether a character in an audiobook cast is given a personal name by the book.
{_DATA}

Each item gives an entry (its listed name|aliases|note), the proposed personal "name", and numbered paragraphs (N|text): some with the entry's own lines or listed name, some with the proposed name.
{{"r":[[item_id,"y",N,quote],[item_id,"n"],[item_id,"?"]]}} for every item:
"y" only when the text shows the proposed name is this same character's own name: the character introduces itself by it ("my name is Aurora"), others address or call this character by it, or the narration names the described character with it. Give a short exact quote from paragraph N, containing the name, that shows it.
"n" when the name belongs to someone or something else, or is a title, rank, role, species or place.
"?" when these paragraphs do not show it."""

AUTHOR_REVIEW_VERSION = "1"

# Asked only when the EPUB names no author (or only a placeholder such as "Unknown"): ``author_review``.
AUTHOR_FIND = f"""You find who wrote a book, from the book's own front and back matter.
{_DATA}

Input: "title" = the book's title; "text" = numbered paragraphs (N|text) from its start and end: title page, copyright page, dedication, "also by" lists, about the author.
Return {{"a":[[name,N,quote]]}} with each author of this book that the text names, each with a short exact quote from paragraph N that contains the name and shows it is this book's author: a byline ("by NAME"), a copyright notice ("Copyright © 2002 by NAME"), "Other books by NAME", "About the author" followed by the name. Give the name as the book prints it, in normal capitalization. An editor, translator, illustrator, cover artist, publisher or a co-author of only other books listed is not an author of this book.
Return {{"a":[]}} when these paragraphs do not show who wrote this book. Never guess from the title, the story, or your own knowledge of books."""

CHAPTER_TITLE_VERSION = "2"

# Chapters whose EPUB titles do not name them: ``chapter_titles.review_chapter_titles``.
CHAPTER_TITLE_CHECK = f"""You name the chapters of an audiobook, as a listener's chapter list shows them.
{_DATA}

"book" and "authors" name the book. "contents" is its whole table of contents in reading order, one line per chapter: number|the title it has now|its first line. "chapters" are the chapters to decide here: "id" (its number), "title" (the title it has now, often one an ebook conversion gave every file: the book's own title, a file name, or the same title as other chapters), "paragraphs" (how many it has) and "opening" (its first paragraphs).
{{"r":[[id,title,reason],[id,"-"]]}} for every chapter in "chapters":
[id,"-"] keeps a title that already names the chapter well and fits the others.
[id,title,reason] renames it; "reason" says in a few words what the name comes from. The name is the one the book gives the chapter: the heading it opens with, its number and name together as printed ("Chapter 1: Leaving Scent"), joined with ": " when printed on two lines, in the book's own words and capitalization, without a trailing colon ("Prologue:" → "Prologue"). A chapter the book gives no heading gets a short plain name for what it is, consistent with its neighbours: front or back matter by its kind ("Title Page", "Copyright", "Dedication", "Contents", "Afterword", "Acknowledgements", "About the Author"), a numbered chapter by the book's numbering ("Chapter 12"), a part by its part. Never summarize the story, reveal events, or invent a name the book does not give.
A point-of-view label ("Chris' Perspective"), an epigraph, a system message or the story's first sentence is not a heading. Make every chapter's name distinct unless the book itself repeats it."""

KNOWN_SPEAKER_VERSION = "1"

# Unassigned lines with a character the book knows, but not in its cast, named beside them: ``known_speakers``.
KNOWN_SPEAKER_CHECK = f"""You decide who says audiobook lines that no character was given.
{_DATA}

Each item gives numbered paragraphs (N|text); the line to decide is marked ⟦like this⟧ in the last one. It may be speech set in italics without quotation marks, a thought, or words heard in someone's mind. "options" lists the characters named in these paragraphs (id|name|aliases|where the character comes from: note).
{{"r":[[item_id,option_id,N,quote],[item_id,"-"]]}} for every item:
an option id only when the text shows that character says, thinks or sends the marked line: an action beat or speech tag of theirs right beside it ("Arno flapped his wings."), or the line answering in a way only they fit. Give a short exact quote from paragraph N that contains the character's name and shows it.
"-" when the line is someone else's, the narrator's own, or these paragraphs do not show whose it is."""

VOICE_CHANGE_VERSION = "1"

# A person's notes asking for a changed voice for part of the book (a disguise): ``voice_changes``.
VOICE_CHANGE_NOMINATE = f"""You read a listener's notes about how an audiobook's characters sound, looking for characters whose voice the notes say changes for part of the book.
{_DATA}

"notes": the listener's own words. "cast": one line per character: id|name|aliases|description. "changed_voices" (may be empty): changed voices the series already has: id|cast id|kind|instruction|where.
Return {{"r":[[cast_id,kind,instruction,when,voice]]}}, one row for each changed state the notes ask for, or {{"r":[]}} when they ask for none (notes about accents or a character's ordinary voice ask for none):
- kind: "condition" (a disguise or other voice the character puts on, an injury, illness or transformation) or "age" (older or younger);
- instruction: at most 12 words for how the changed voice sounds, from the notes ("pitched lower, like a boy");
- when: at most 15 words saying when the changed voice is used, from the notes ("while she pretends to be a boy");
- voice: the id of a "changed_voices" entry of that character that is this same state, else ""."""

# Which of one character's lines are in the changed state, one window of the book at a time.
VOICE_CHANGE_CHECK = f"""You decide which of a character's lines in an audiobook are spoken in a changed voice.
{_DATA}

"notes": the listener's own words. "character": name|aliases. "state": when the changed voice is used. "before": the text just before. "text": numbered paragraphs (N|text); each of the character's lines to decide is marked ⟦qN⟧…⟦/qN⟧.
Return {{"r":[[qid,"c",N,quote],[qid,"n"],[qid,"?"]]}} with one row for every marked line:
"c" when the text shows the state is in effect for that line (the character keeps up the disguise or other changed voice there); give a short exact quote from paragraph N of "text" that shows the state at that point; lines of one scene may share a quote.
"n" when the character speaks in their own voice: the state has not begun, has ended, or is dropped for this line (alone, or with someone who knows).
"?" when the text does not show it."""

VOICE_PITCH_VERSION = "2"

# How far each changed voice's recording is shifted before cloning (``voice_pitch``).
VOICE_PITCH = f"""You set the pitch of changed voices in an audiobook. Each changed voice is cloned from the character's own voice recording. The speech engine copies pitch from that recording and ignores words like "lower" or "deeper", so a change that should sound lower or higher is made by shifting the recording a number of semitones before cloning (its resonances move a third as far, and a lowered voice's intonation is flattened, so it sounds like another person rather than slowed tape).
{_DATA}

"voices": one line per changed voice: id|character|sex|own voice description|kind (age or condition)|how the changed voice sounds|when it is used.
Return {{"r":[[id,semitones,reason]]}} with one row for every voice. semitones is a whole number from -12 to 12: negative lower, positive higher, 0 to keep the character's own pitch. reason: a few words.
Shift only when the change itself is a pitch change the listener should hear: a voice deliberately pitched lower or higher (a woman passing as a boy or a man: about -4 to -6; a man passing as a woman: about +3 to +5), a voice aged into childhood (+2 to +4) or deepened by puberty (-4 to -6). Old age, illness, hoarseness, exhaustion, an accent, drunkenness or a manner of speaking keep 0: the clone's direction carries them. When unsure, 0."""
