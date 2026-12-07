"""Rerunning ``analyze BOOK`` asks the model about groups the speaker tags leave unclear.

``group_proposals`` proposes a group only when its own tags clearly say
several people speak. A character whose name does not name several people
("Arendish noble") and whose lines carry a single plural tag ("the nobles
asked") stays undecided: the tag may show a group, or the line may belong to
someone else (``group_cues`` flags it). For each such character this asks the
book's model, with the paragraphs of its tagged lines
(``rerun_review_prompts.GROUP_CHECK``): is this entry several people speaking
as one? A "y" needs an exact quote that shows it; the character is then
proposed as a group (``basis: "analysis"``, that quote as evidence) through
revision scope ``group-proposals``, and a person decides in the cast screen
(``C``). "n" and "?" change nothing. A person's name is never asked about,
and nothing is asked when no character is unclear. Answers are cached in the
book's request cache.

A character with an open line (``group_proposals.open_lines``: a plural tag in
a scene where other cast characters speak) is not asked about until the
joint-line check settles it: "the companions said together" is first a question
of which companions say it, never of whether "Companions" is a group.
"""

from __future__ import annotations

from .analysis_revision import BookBusy
import hashlib
import json
from pathlib import Path
import sys

BATCH = 25
HOW = ("unison", "staggered", "split", "pool")


def unclear(document, settled=(), solo=()):
    """``[(character, [block ids])]``: characters the tags leave undecided.

    A name of one person with a plural tag, or with an unnamed member's tag ("one of the waiters asked"),
    lines in more than one paragraph and no more tags naming one person, that did not qualify as a group,
    and a name that names several
    ("Crowd", "Onlookers") whose lines carry no tag saying who speaks ("“Hail!” came the shout", "asking
    “what?”"), so the tags never showed it. ``solo``: characters earlier books cast in one voice; never asked."""
    from .group_proposals import _effective, _own_words, _personal, _plural_name, _tags, book_text, open_lines
    from .speech_cues import SPOKEN
    tags = _tags(document)
    text = book_text(document)
    waiting = open_lines(document, tags) - set(settled)
    roles = {role["id"]: role.get("character_id") for role in document["cast"]["roles"]}
    voices = {voice["id"]: voice for voice in document["cast"]["voices"]}
    lines = {}
    for row in document["segments"]:
        character = roles.get(row.get("role_id") or "")
        if character and row.get("kind") in SPOKEN and not row.get("simultaneous_speakers"):
            lines.setdefault(character, []).append(row)
    result = []
    for character in document["cast"]["characters"]:
        if ("group" in character or "ensemble" in voices.get(character["voice_id"], {})
                or character["id"] in solo or _personal(character["name"], text)):
            continue
        rows = lines.get(character["id"], [])
        if any(row["id"] in waiting for row in rows):
            continue  # the joint-line check asks first whether the scene's speakers say it together
        if _plural_name(character["name"], text):
            own = _own_words(character)
            kinds = [_effective(kind, head, own) for row in rows for kind, head, _ in tags.get(row["id"], [])]
            if rows and "singular" not in kinds:
                result.append((character, list(dict.fromkeys(row["block_id"] for row in rows))[:4]))
            continue
        plural = [row["block_id"] for row in rows
                  if any(_effective(kind, head, set()) == "plural" for kind, head, _ in tags.get(row["id"], []))]
        # One unnamed member's tag ("one of the waiters asked") on an entry heard in more than one paragraph:
        # its other lines may be other members'. Not when tags naming one person outnumber it ("a voice
        # called", then "he said" three times: that one man).
        # Each tag once: one tag over two quotations is one occasion.
        kinds = list({(row["block_id"], clause): _effective(kind, head, set())
                      for row in rows for kind, head, clause in tags.get(row["id"], [])}.values())
        member = [row["block_id"] for row in rows
                  if any(_effective(kind, head, set()) == "member" for kind, head, _ in tags.get(row["id"], []))]
        if member and (len({row["block_id"] for row in rows}) < 2 or kinds.count("singular") > kinds.count("member")):
            member = []
        if plural or member:
            # For a member's tag the entry's other lines are shown too: they may be another member's.
            others = [row["block_id"] for row in rows] if member else []
            result.append((character, list(dict.fromkeys([*plural, *member, *others]))[:4]))
    return result


def check_groups(document, requests, candidates, *, workers=1):
    """``{character_id: (paragraph number, quote, block, how)}`` for entries the model says are groups."""
    from .narrator_read import _item_row, _numbers, _parallel, _render_blocks, _unwrap
    from .rerun_review_prompts import GROUP_CHECK, GROUP_REVIEW_VERSION
    numbers = _numbers(document["source"])
    blocks = {block["id"]: block for block in document["source"]["blocks"]}
    items = []
    for index, (character, block_ids) in enumerate(candidates, 1):
        found = [blocks[block_id] for block_id in block_ids]
        items.append({"id": f"k{index}", "who": "|".join([character["name"], ";".join(character.get("aliases", []))]),
                      "text": _render_blocks(found, numbers), "_row": character,
                      "_blocks": {numbers[block["id"]]: block for block in found}})
    batches = [items[start:start + BATCH] for start in range(0, len(items), BATCH)]

    def run(batch):
        payload = {"mode": "group_review", "v": GROUP_REVIEW_VERSION,
                   "items": [{key: value for key, value in item.items() if not key.startswith("_")} for item in batch]}
        by_id = {item["id"]: item for item in batch}
        # A quote may come from any paragraph the request showed.
        shown = {number: block for item in batch for number, block in item["_blocks"].items()}

        def validate(response):
            answers = _unwrap(response.get("r")) if isinstance(response, dict) else None
            if not isinstance(answers, list):
                raise ValueError('response must be {"r":[[item_id,"y",N,quote,how]|[item_id,"n"]|[item_id,"?"]]}')
            result = {}
            for answer in answers:
                answer = _item_row(answer, "k")
                if not (isinstance(answer, list) and answer and answer[0] in by_id):
                    raise ValueError("each answer must start with an item id from the request")
                if answer[1:2] in (["n"], ["?"]):
                    result[answer[0]] = None
                    continue
                if len(answer) < 4 or answer[1] != "y" or type(answer[2]) is not int:
                    raise ValueError(f'{answer[0]}: give [item_id,"y",N,quote,how], [item_id,"n"] or [item_id,"?"]')
                block = shown.get(answer[2])
                if block is None:
                    raise ValueError(f"{answer[0]}: paragraph {answer[2]} is not in this request; cite a paragraph shown here")
                if not isinstance(answer[3], str) or not answer[3].strip() or answer[3].strip() not in block["text"]:
                    raise ValueError(f"{answer[0]}: the quote must be exact text from paragraph {answer[2]}")
                how = answer[4] if len(answer) > 4 else "unison"
                if how not in HOW:
                    raise ValueError(f'{answer[0]}: how must be one of {", ".join(HOW)}')
                result[answer[0]] = (answer[2], answer[3].strip(), block, how)
            missing = sorted(set(by_id) - set(result))
            if missing:
                raise ValueError("missing answers for items: " + ", ".join(missing[:20]))
            return result
        return requests.run(GROUP_CHECK, payload, validate)
    answers = {}
    for result in _parallel(run, batches, workers):
        answers.update(result)
    return {item["_row"]["id"]: answers[item["id"]] for item in items if answers.get(item["id"])}


def review_group_tags(directory, config, client_factory, progress, *, recheck_cache=None, notes=None, settled=()):
    """``analyze BOOK``: propose groups the model confirms from the book's text; True when saved.

    ``settled``: open lines the joint-line check found said by none of their scene's speakers (``unclear``)."""
    from .analysis_directory import _completed_directory
    from .analysis_progress import analysis_cache_directory
    from .analysis_revision import related_directories, revise_directories
    from .ensembles import proposed_voices
    from .group_proposals import _scale, _size, add_line_cues
    from .pipeline import CachedRequests
    directory = Path(directory).resolve()
    original_manifest_hash = hashlib.sha256((directory / "manifest.json").read_bytes()).hexdigest()
    from .ensembles import solo_in_earlier_books
    from .pipeline import fingerprint
    document, registry, _ = _completed_directory(directory)
    candidates = unclear(document, settled, solo_in_earlier_books(registry["books"], fingerprint(document["source"])))
    if not candidates:
        return False
    if not config["provider"]["model"]:
        print(f"Group check: {len(candidates)} character(s) have a tag saying several people speak; set "
              "provider.model to ask whether they are groups.")
        return False
    settings = config["analysis"]
    client = client_factory(config["provider"])
    print(f"Checking whether {len(candidates)} character(s) are groups with {client.model} at {client.base_url}; "
          "passages with their lines will be sent to this endpoint.", file=sys.stderr)
    requests = CachedRequests(client, recheck_cache or analysis_cache_directory(directory, settings["cache_dir"]),
                              repair_attempts=settings["repair_attempts"],
                              max_request_chars=settings["max_request_chars"], progress=progress)
    from .series_notes_prompts import noted_requests
    confirmed = check_groups(document, noted_requests(requests, notes), candidates,
                             workers=min(5, settings["attribution_workers"]))
    if not confirmed:
        print("Group check: no unclear character is a group.")
        return False
    revised = json.loads(json.dumps(document))
    names = []
    for character in revised["cast"]["characters"]:
        if character["id"] not in confirmed:
            continue
        _, quote, block, how = confirmed[character["id"]]
        size = _size([quote])
        scale = _scale([quote], size)
        character["group"] = {"size": size, "scale": scale, "members": [],
                              "proposed_voices": proposed_voices(size, scale), "proposed_mode": how,
                              "basis": "analysis", "evidence": [{"block_id": block["id"], "quote": quote}]}
        names.append(character["name"])
    # Its lines' tags give a confirmed group's line cues: pool slots ("another added" opens a new individual).
    add_line_cues(revised, set(confirmed))
    directories = related_directories([directory])
    hashes = {str(path): hashlib.sha256((path / "manifest.json").read_bytes()).hexdigest() for path in directories}
    if hashes[str(directory)] != original_manifest_hash:
        raise ValueError(f"Analysis changed while groups were being checked: {directory}")
    try:
        revise_directories({directory: revised}, directories=directories, expected_manifest_hashes=hashes,
                           scope="group-proposals", progress=progress)
    except BookBusy:
        raise
    except (OSError, ValueError) as error:
        print(f"Group check: the proposals were not saved: {error} Rerun analyze to try again; its answers are cached.")
        return False
    print(f"Group check: {', '.join(names)} proposed as group(s); set them up in the cast screen (C).")
    return True
