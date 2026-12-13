"""Character names in the book's text: one answer for every check that asks.

Every check that looks for a character's name in a paragraph, compares two
entries' names, or asks whether a name is a person's own uses these, so the
fresh narrator read and the ``analyze BOOK`` rerun checks decide alike.

- ``names_of``: a cast or ledger row's name and aliases.
- ``name_pattern`` / ``names_in`` / ``mentions``: a name as a whole word,
  case-sensitive by default (so "Will", "Hope" or "Grace" never match the
  ordinary words), with boundaries that also hold for names ending in
  punctuation ("Dr."); a name right after a word's apostrophe ("O'Neil" for
  "Neil") is not that name, one after an opening single quotation mark is.
- ``beyond_names``: whether a quote says more than the names.
- ``form_of_address`` / ``personal_name`` / ``describes_another`` /
  ``names_overlap``: whether a name is a person's own, and whether two names
  may be one person's.
"""

import re
import unicodedata


def name_key(name):
    """A name compared by its words: case, width and spacing ignored."""
    return " ".join(unicodedata.normalize("NFKC", name).casefold().split())


def names_of(row):
    """``row``'s name and aliases (cast or ledger row), without blanks or repeats, in order."""
    values = [row.get("name", ""), *row.get("aliases", [])]
    return list(dict.fromkeys(value for value in values if isinstance(value, str) and value.strip()))


# Not after a word character, nor after an apostrophe inside a word ("O'Neil", "d’Arc").
_START = r"(?<!\w)(?<!\w['’])"
_END = r"(?!\w)"


def name_pattern(names, *, case=True):
    """A pattern matching any of ``names`` as a whole word (longest first); None without names.

    Case-sensitive unless ``case`` is False: a name written in lowercase is an
    ordinary word ("will", "hope")."""
    names = sorted({name.strip() for name in names if isinstance(name, str) and name.strip()},
                   key=lambda name: (-len(name), name))
    if not names:
        return None
    return re.compile(_START + "(?:" + "|".join(map(re.escape, names)) + ")" + _END, 0 if case else re.I)


def names_in(text, names, *, case=True):
    """Whether ``text`` uses one of ``names`` as a whole word."""
    pattern = name_pattern(names, case=case)
    return bool(pattern and pattern.search(text))


def mentions(blocks, names, *, case=True, limit=None):
    """The ``blocks`` (paragraphs) that use one of ``names``, in order, at most ``limit``."""
    pattern = name_pattern(names, case=case)
    if pattern is None:
        return []
    found = [block for block in blocks if pattern.search(block["text"])]
    return found if limit is None else found[:limit]


def words(text):
    """``text``'s words, casefolded."""
    return re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())


def beyond_names(quote, names):
    """Whether ``quote`` has a word that is none of ``names``' words (it says more than a bare name)."""
    own = {word for name in names for word in words(name)}
    return bool(set(words(quote)) - own)


# Words before a description or a form of address, never the first word of a person's name.
DETERMINERS = frozenset({"the", "a", "an", "one", "another", "each", "some", "this", "that", "these", "those",
                         "its", "their", "his", "her", "our", "my", "your", "thy", "thine"})
# A form of address ("your Grace", "my Lord") is said to many people; it never names one.
_ADDRESS = re.compile(r"^(?:your|her|his|my|our|their|thy|thine)\b", re.I)


def form_of_address(name):
    return bool(_ADDRESS.match(name.strip()))


def lowercase_words(text):
    """Every word ``text`` writes starting in lowercase."""
    return set(re.findall(r"\b[a-z][\w'’-]*", text))


_NAME_WORD = re.compile(r"[^\W\d_][\w'’-]*")


def personal_name(name, lowercase=None):
    """Whether ``name`` is written as a person's own name: every word capitalized, not a form of
    address and not opening with a determiner ("The Stag", "My Lord", "the captain").

    ``lowercase`` (``lowercase_words`` of the book): a word the book also writes in lowercase is an
    ordinary word ("Army" where the book says "the army"), not a name."""
    found = _NAME_WORD.findall(name)
    return (bool(found) and all(word[:1].isupper() for word in found) and found[0].casefold() not in DETERMINERS
            and not form_of_address(name)
            and (lowercase is None or not any(word.casefold() in lowercase for word in found)))


def describes_another(longer, shorter):
    """True when ``shorter`` (a name) stands in ``longer`` only as a word describing someone else.

    A possessive ("Silk's servant", "Actas' wife") or a name followed by a lowercase noun ("Cherek sleigh
    driver", "Temple guard") names another person: one belonging to, or from, the named one."""
    found = re.findall(r"\w+", shorter)
    if not found:
        return False
    match = re.search(r"\b" + r"\W+".join(map(re.escape, found)) + r"\b(['’]s?(?!\w))?", longer, re.I)
    if match is None:
        return False
    if match.group(1):
        return True
    following = re.match(r"\W*(\w+)", longer[match.end():])
    return bool(following and following.group(1)[:1].islower())


def _norm(name):
    return " ".join(words(name))


def names_overlap(x, y):
    """Whether two names may be one person's: the same name, or one name's words inside the other's
    ("Mara" and "Mara Venn", "General Varana"), unless the shorter stands in the longer only as a word
    about someone else (``describes_another``)."""
    nx, ny = _norm(x), _norm(y)
    if not nx or not ny:
        return False
    if nx == ny:
        return True
    small, large, large_raw = (nx, ny, y) if len(nx.split()) < len(ny.split()) else (ny, nx, x)
    return set(small.split()) < set(large.split()) and not describes_another(large_raw, small)


def entries_overlap(left, right):
    """Whether two cast or ledger entries share a name in the sense of ``names_overlap``; forms of
    address are said to many people and never count."""
    return any(names_overlap(x, y) for x in names_of(left) if not form_of_address(x)
               for y in names_of(right) if not form_of_address(y))
