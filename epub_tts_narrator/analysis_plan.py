"""Read-only estimate of the model requests one analysis makes."""

from .narrator_read import MARKUP_CHARS, PREP_WINDOW_CHARS, chapter_groups
from .quote_spans import quote_spans
from .series import series_context


def plan_analysis(source, registry=None):
    context = series_context(registry, source) if registry is not None else None
    prep, markup = len(chapter_groups(source, PREP_WINDOW_CHARS)), len(chapter_groups(source, MARKUP_CHARS))
    series_checks = int(bool(context and context["prior_books"]))
    planned = {
        "book": source["book"], "blocks": len(source["blocks"]),
        "text_characters": sum(len(block["text"]) for block in source["blocks"]),
        "quotations": len(quote_spans(source)),
        "cast_reading_requests": prep, "line_labeling_requests": markup,
        "series_check_requests_minimum": series_checks,
        # The cast's voices are designed together; one request holds many.
        "voice_design_requests_minimum": 1,
        "baseline_model_requests": prep + markup + series_checks + 1,
        "request_count_is_estimate": True,
        "note": (
            "A planning estimate before cache reuse, repairs and retries. The cast is read in order in windows of whole "
            f"chapters (up to {PREP_WINDOW_CHARS} characters), then the lines are labeled in parallel groups (up to "
            f"{MARKUP_CHARS}; a group without quotations needs no request). Checks of merges, aliases, returning "
            "characters and uncertain lines, and the checks made after the book is saved, add requests that depend on "
            "the text. Characters are not tokens."
        ),
        "exclusions": source["exclusions"],
        # Every chapter's title in reading order: what --first-chapter / --last-chapter match.
        "chapters": [chapter["title"] for chapter in source["chapters"]],
    }
    if context is not None:
        planned["series"] = {"series_id": registry["series_id"], "books": len(context["prior_books"]),
                             "characters": len(context["characters"])}
    return planned
