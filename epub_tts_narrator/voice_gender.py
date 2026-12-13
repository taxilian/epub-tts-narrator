"""The gender a voice description gives, read one way everywhere.

Voice descriptions begin with "Male", "Female" or "Androgynous" (the narrator
read's voice design asks for it and leads every description with it,
``with_gender``); an older or hand-written one may say it later ("A weathered
woman's voice"). ``voice_gender`` takes the first gender word anywhere in the
description, so the fresh read, the rerun's gender check, the same-person
check and the speech cues all read the same gender from one description.
"""

import re

GENDERS = ("Male", "Female", "Androgynous")

_WORDS = (("Male", r"male|man|men|masculine|gentleman|boy"),
          ("Female", r"female|woman|women|feminine|lady|girl"),
          ("Androgynous", r"androgynous|non-binary|nonbinary|gender-?neutral"))
_GENDER_WORD = re.compile(r"\b(?:" + "|".join(f"(?P<{name}>{words})" for name, words in _WORDS) + r")\b", re.I)
_LEADING = re.compile(r"^\s*(male|female|androgynous)\b", re.I)


def voice_gender(description):
    """"Male", "Female" or "Androgynous": the first gender word in ``description``; "" when it names none."""
    match = _GENDER_WORD.search(description or "")
    return match.lastgroup if match else ""


def with_gender(description, gender):
    """``description`` led by ``gender``: its leading gender word replaced, else ``gender`` put first."""
    description = description or ""
    match = _LEADING.match(description)
    if match:
        return description[:match.start(1)] + gender + description[match.end(1):]
    if not description:
        return gender
    word = re.match(r"\S*", description).group()
    # An ordinary capitalized first word ("A", "Deep") follows in lowercase; "I", "VR" stay as written.
    first = description[:1].lower() if word != "I" and (word[1:] == "" or word[1:].islower()) else description[:1]
    return f"{gender}, {first}{description[1:]}"
