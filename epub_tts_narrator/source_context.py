"""Which paragraphs around a line or a window a check shows, decided once.

``scene_window``: a line's paragraph and the paragraphs just before (and
after) it in its chapter, the scene the known-speaker and joint-line checks
read. ``before_blocks``: the paragraphs a windowed request shows as "text
before" (narration tellers, voice changes).
"""

BEFORE_CHARS = 2000


def scene_window(blocks, index, *, before, after=0):
    """``blocks[index]`` with up to ``before`` paragraphs before it and ``after`` after it, in its chapter."""
    chapter = blocks[index]["chapter_id"]
    return [block for block in blocks[max(0, index - before):index + after + 1] if block["chapter_id"] == chapter]


def before_blocks(blocks, start, *, chars=BEFORE_CHARS, most=40):
    """The paragraphs just before ``blocks[start]`` shown as text before (context only): up to ``most``
    paragraphs and ``chars`` characters, nearest kept first."""
    before, size = [], 0
    for block in reversed(blocks[max(0, start - most):start]):
        if size + len(block["text"]) > chars:
            break
        before.insert(0, block)
        size += len(block["text"])
    return before
