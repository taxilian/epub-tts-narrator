"""The rules for which voice reads each part of a book, shared by every request that decides it.

One definition, so the fresh read and every later check (the ``analyze BOOK``
rerun checks, ``verify-attribution``) apply the same rules: a later pass looks
again for mistakes, never with rules of its own. A person's notes are leads to
check against the text, never a way to switch a rule on.

These are prompt text: their bytes are part of each request's cache identity.
"""

NARRATION_RULES = """Who reads the narration (the text outside dialogue). The narration's voice tells the listener whose telling they hear. A voice that does not match the text confuses the listener, which is worse than the book's narrator (a voice that belongs to no character). So a character reads narration only where the text makes them its teller; when in doubt, the book's narrator reads it. Dialogue is decided separately and is always its speaker's.
1. The teller reads it. "I": that "I", hero or observer, named or not. An "I" outside the story (an author's note, a storyteller who only addresses the reader) is a teller of its own. "We": the group's own entry, or its member who tells it when the text shows which. True second person (the listener is the one in the scene): a guide of its own. Third person that follows one character from the inside (their thoughts, perceptions and feelings; close or deep point of view): that character. Third person told from outside or from everywhere, or whose point of view moves between characters within a scene: the book's narrator.
2. Follow the teller. Tellers change: alternating chapters, interludes, a new "I", a story told within the story. The teller changes only where the text shows it: a label naming the teller ("Chris's Perspective", "POV: Chris"), a chapter or scene opening, the start or end of a letter, document or interlude. A character being named, speaking, or having thoughts described in the third person does not make them the narration's teller. Words the teller reports or quotes inside the narration stay the teller's. When you cannot be sure who tells a stretch, the book's narrator reads it.
3. Words from elsewhere sound like where they come from. A letter, note or document read aloud: the character reading it aloud. One read silently (a letter, a text message, a diary): its writer when the text shows who wrote it, else the book's narrator. Words that appear or are heard (a System, a sign, a magical voice): a reader of its own for each source; a source that converses is a character. A character's thoughts: in their own voice only when written in the first person.
4. The book's framing (titles, headings, chapter labels, epigraphs, dedications): the book's narrator. A footnote: whoever wrote the text it comments on.
5. Otherwise: whatever makes it clearest to a listener who is telling this part.
Evidence of a teller: the "I" named or addressed by name, a label naming them, or relationships, history or situation that fit only that entry. Narration that names an entry as someone else ("I hated Wes Malcolm") is not told by that entry; a quote that would fit several entries ("my father", "I woke up") shows no one."""
