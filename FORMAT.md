# Audiobook analysis version 1 and bundle version 2

The executable contract validator is `epub_tts_narrator/contracts.py`. Validate before consuming a file; a saved `readiness` value is informational and must be recomputed after edits. Fields may gain optional metadata, but incompatible changes require a new integer `version`.

## Analysis document

```text
format: "epub-audiobook-analysis"
version: 1
source: Source
cast: { characters: Character[], roles: Role[], voices: Voice[] }
segments: Segment[]
issues: Issue[]
provenance: object
readiness: { ready: boolean, errors: string[], review_count: integer }
```

`readiness.ready` means the document is valid and every spoken passage has a performer. `review_count` retains advisory notes for optional corrections and may be nonzero in a ready bundle. Older readiness flags remain readable; consumers validate current structure and speaker assignments.

`source` contains book metadata, ordered chapters and blocks, exclusions, warnings, and the extraction policy, and, for a book made from some chapters of its EPUB, `chapter_range`: `{first, last}`, the first and last chapter titles chosen (`--first-chapter`/`--last-chapter`), either null when that end is the EPUB's own; block and chapter IDs are then those of the whole EPUB. `book.id` is the SHA-256 of the input EPUB. Blocks contain `id`, `chapter_id`, exact canonical `text`, and `source: {href, element_id, tag}`. Chapters contain `id`, `title`, `source_href`, and ordered `block_ids`. EPUB source references identify a resource and nearest containing block element; they are not XML byte offsets. When an element has no ID, its `element_id` is null.

EPUB analyses may also contain a local `source-epub.json` sidecar with `{format: "epub-tts-narrator-source-epub", version: 1, book_id, path}`. The absolute path locates the original for cover/metadata publication; its bytes must still match `book_id` before use. This optional hint is outside the source fingerprint and bundle checksum inventory, so moving the original or updating its location does not invalidate analysis or speech caches. Re-export preserves the hint even if that local path is temporarily unavailable. Publication-only EPUB metadata is recorded in the audiobook manifest without changing canonical source text.

Blocks may contain `inline_spans: [{start, end, kind, origin}]`, with zero-based, end-exclusive codepoint offsets into canonical block text. `kind` is `emphasis` or `strong`; `origin` is `tag` or `style`. These are source cues from supported markup and simple local style rules, not a complete rendered CSS cascade or speaker labels. Optional `break_before: "blank_paragraph"` records an empty paragraph before the block within the same spine resource.

An `Evidence` record is `{block_id, quote}`. The quote must be a nonempty exact substring of that source block. A repeated quotation points to its block, not a uniquely selected occurrence; source spans on segments are precise.

| Record | Required fields and meaning |
| --- | --- |
| Character | `id`, `name`, `aliases` (strings), `description`, `evidence` (Evidence[]), `voice_id` |
| Role | `id`, `kind` (`narration` or `dialogue`), `character_id` (string or null), `voice_id`, `description` |
| Voice | `id`, `description`, `traits` (Trait[]); optional `speechTraits` (string), optional `derived_from` (DerivedFrom), optional `origin` (Origin) |
| Origin | where the voice came from: `kind`, `evidence` (Evidence[], the passage that made it; empty only when a book update removed that paragraph), optional `reason` (≤240 characters, e.g. "New character Wren.") |
| DerivedFrom | `voice_id` (the main voice it is cloned from, itself not derived), `kind` (`age` or `condition`), `instruction` (the clone direction, ≤240 characters), `evidence` (Evidence[], nonempty unless the voice has `series_origin`); optional `through_end` (boolean), `pitch` (whole semitones -12..12 the main voice's recording is shifted before cloning; 0 = decided unshifted; absent = not decided yet), `name` (≤80 characters, the name the book gives this changed voice) and `aliases` (≤20 further names of ≤80 characters, only with `name`; name and aliases distinct ignoring case) |
| Trait | `name`, `value`, `basis` (`text` or `casting`), `evidence` (Evidence[]) |
| Issue | `id`, `kind`, `target`, `reason`, `resolved` (boolean) |

`Voice.origin` records the passage that made a voice, so a person can find it in the book; it is descriptive and changes nothing rendered. `kind` is `narrator_read` (the narrator read found the character speaking: its first line, or a first-person teller's first narration), `casting` (consensus casting: the quotation it found the character by), `known_speaker` (a later check gave a line to a character the book knew but had no voice for: the line, then the words naming it), `split` (a check split the character off another entry's lines: the quotation that shows it), `person` (a person made it while choosing who says a passage: that passage), `changed_voice` (a character's changed voice: the quotation of the change), `group_voice` (one of a group's pool voices: the group's evidence) or `narration` (a teller's own narration voice: its first narration). A fresh analysis records it after its last model request, so no request carries it (the voice-ensemble audit's `cast_fingerprint_after` describes the cast without it); voice design requests leave it out. A voice with `series_origin` carries none: a copy of an earlier book's voice drops it, since its passage is in that book. A book update moves its citations like other `{block_id, quote}` citations. Older analyses have none.

Text-supported traits need at least one evidence quotation. Casting traits are proposals. `Voice.description` is a proposed synthesis/casting direction, not an independent claim that all its qualities appear verbatim in the book. Distinct characters must have distinct voice IDs. A dialogue role attached to a character uses that character's voice, or a voice `derived_from` it; a narrator role attached to a character may share it or select a separate profile. An external narrator has `character_id: null`. `provenance.character_renames` lists renames (`version`, `character_id`, `from`, `to`, `old_name_kept_as_alias`, and `basis: "analysis"` for one the analysis made because the book gives the character that name; a record without `basis` is a person's; a record with `voice_id` instead of `character_id` names a character's changed voice, below): a rename changes only the character's `name`, its `aliases` (the old name stays when the book's text uses it; the new name stops being an alias) and whole-word uses of the old name in its own description and its roles' descriptions. A book whose narration is told by several characters (first-person tellers, or third-person point-of-view characters a person asked for) may have one extra narration role per such character (`narrator_<character id>`, `character_id` set) beside `narrator_main`, each on a voice of its own that the renderer links to the character's voice (a role of a character on a voice that is neither the character's nor `derived_from` it shares the character's recording and, unless chosen otherwise, its accent); a first-person narrator's `narrator_main` likewise keeps its own voice, linked to the narrating character's, with that character's description; a `narrator_main` no character tells (most of the narration is told by no "I", around a character's first-person parts) has `character_id: null` and a designed voice of its own; A third-person book with several main point-of-view characters (`narration_spans.narration_style`) has a narration role per point-of-view character, `viewpoint_<character id>` with `character_id: null` and a designed voice of its own (`narrator_review.narrator_voice_id(document, role id)`), reading the third-person stretches that follow that character. `provenance.narrator_review` records who tells each stretch: `version` (`"spans-4"`), `kind` (`tellers`; older records `first_person` or `point_of_view`), the person's `notes`, `spans` (`[{start, narrator, view?, evidence, basis}]`: from block `start` until the next span the narration is told by character `narrator`, or null for the book's narrator; `view` for a null `narrator` is the character the third-person stretch follows from the inside, for a character `"~outside"` when that "I" is outside the story told; `evidence` exact quotes), `checked` (`{block_id: text hash}` of the paragraphs those spans cover) and `main_voices` (`{voice_id: character_id}`, the character a main narration voice belongs to). Records saved before spans (`sections` by section hash) are read again.

`Voice.speechTraits` is a persistent passage-performance instruction, separate from the description used to create a reference voice. New analysis requests one or two short phrases describing only mood-independent audible behavior: a specifically named accent or dialect, speech impediments, habitual pace and rhythm, or verbal habits. Always name the accent explicitly, using source evidence or a labeled casting choice; neutral General American is one production choice, not a universal default. Casting choices are not claims of source evidence. Avoid personality, emotions, and scene-dependent delivery. For example: `"Light Glaswegian Scottish accent; clipped consonants and brisk, even phrasing."`

When present, `speechTraits` must be nonempty single-line plain text of at most 400 characters, without square/angle control markup or control characters. Older profiles may omit it and retain their previous behavior. The renderer combines these stable traits with each passage's delivery instruction as nonspoken engine conditioning, never as spoken source text or as an addition to the reference-voice creation prompt. Changing traits changes the required performance, not the saved reference recording. Traits follow the logical cast voice ID: aliases select shared reference audio without substituting another character's speech traits.

When continuing a series, introducing `speechTraits` for an inherited voice whose originating definition omits it is an error. The error identifies the voice and defining book; update that definition first rather than making a descendant-only backfill. Once the origin defines the field, later books may refine it for that book and future continuations. The latest defined traits are supplied in series context; earlier book snapshots, voice IDs, and reference recordings remain unchanged. Reusing legacy profiles without requesting a new field remains compatible.

### Changing voices

A character whose own voice changes during the book (grows up, a lasting injury or transformation) has one voice per state. The character's main `voice_id` is the voice they have at the **end** of the book, so a later series book inherits it (a child who grows up keeps the grown voice for the rest of the series). Every other state, such as the young child before an age change, is a second dialogue role whose voice is `derived_from` the main voice. `kind` names the change, `instruction` is the short direction the renderer clones that state with ("Boyish, mid-high, clear, earnest, quick"), and `evidence` quotes the text of the change. A character inherited from an earlier book keeps its inherited main voice; that book's later states are derived from it, and the last one still in effect when the book ends has `through_end: true`, so the next book starts the character on it (inherited with `series_origin` and empty evidence). The renderer never designs a derived voice afresh and never aliases it to the main voice: it clones it from the main voice's selected reference recording, speaking with `instruction` as the direction (from the recording shifted `pitch` semitones when nonzero, since the engine copies pitch from the recording), and verifies it like any reference. A changed voice heard beside the character under a name of its own (an inner dragon called "Teeth") carries that `name` and its `aliases`; a later book's narrator read knows the voice by them and gives those lines to the character in that voice. Naming it is a `provenance.character_renames` record `{version, voice_id, from (the old name or null), to, old_name_kept_as_alias, aliases?, basis?}`: only `derived_from.name`/`aliases`, the voice's roles' descriptions (old name → new) and the character's aliases change (names the voice takes leave the character's aliases; `aliases` lists further names taken from merges made before voices had names, recorded with `basis: "analysis"`). A merge into a changed voice (`into_voice_id`) gives the absorbed entry's names the kept character does not already have to that voice (its `name` when it has none) instead of the kept character's aliases.

Equipment heard over an unchanged voice is not a new voice. A dialogue segment may carry `voice_effect: {preset, evidence}` with `preset` one of `helmet`, `radio`, `vocoder`, `pa`, `phone`, `underwater`. The renderer applies the preset to that line's accepted audio during chapter composition; verification, censorship and chapter continuity use the dry take, and the effected copy keeps the take's place in the chapter, with what the effect rings on mixed into the pause after it.

A dialogue segment may also carry `voice_space: {space, evidence}` with `space` one of `small_room`, `hall`, `vast`: the narration beside it says that line's own speaker's voice echoes, reverberates or rings out in a place (`speech_cues.line_space`, `line_spaces.py`), and the evidence quotes that clause. The renderer moves it off the line into its chapter plan (`line_spaces`), so the line's chunk, synthesis request and paragraph grouping are unchanged, and adds the space while the chapter is composed, in place of the voice's own space, before a line's equipment effect; its reverb rings on into the following pause. A person's choice in `review-ui` `a` is `voice_space: {space, basis: "user", evidence: []}`, where `space` may also be `none` (the voice's own sound); the text's rule never replaces it.

A segment may carry `person_choices`: the names (from `delivery`, `overlap`, `voice_space`, `ensemble`, `murmur`, `simultaneous_mode`, `speaker`, `performance_controls`) of fields a person chose or removed for that line where the field itself has no `basis: "user"` to say so (a removed murmur, a group line back on its group's default, a said-together mode, a speaker taken away: `speaker` keeps an unassigned line for a person to give a speaker, so no check fills it). Analysis never changes a field a person chose, and every save puts such choices back on a line a rerun rebuilt in the same words and place (`person_choices.py`).

A dialogue segment may carry `overlap: {mode, basis, evidence}`: different words said over the spoken line just before it. `mode` is `interrupt` (it cuts in before that line ends) or `together` (it starts with it); `basis` is `analysis` (the text's rule, `line_overlaps.py`, with the narration clause that says so as evidence) or `user` (a person's choice in `review-ui` `v`, evidence may be empty, and mode `none` keeps the two lines apart). The renderer moves it off the line into its chapter plan (`line_overlaps`), so chunks, requests and grouping are unchanged, and mixes the line over the one before it while the chapter is composed; timings carry `overlaps_previous`.

## Identity consensus provenance

Consensus analyses enable identity consensus by default through the TOML setting `analysis.identity_consensus`. The audit runs after cast discovery and before passage attribution. Proposed discovery merges are deferred, source scans seek both incorrectly combined identities and duplicated characters, and each concrete identity decision receives three independent verdict requests. Cases without enough evidence for a concrete decision remain unresolved. Any accepted split is judged as a concrete cast patch with distinct character and voice records. Proposed matches to prior-series characters also require this review before series canonicalization.

`provenance.identity_consensus` stores audit metadata with `version: 1` and `policy: "unanimous_3"`, the `source_fingerprint`, complete `original_cast`, `original_cast_fingerprint`, `final_cast_fingerprint`, `scans`, `cases`, and `series_cases`. Case records retain proposals, evidence, verdicts, and the resulting decision. Series votes additionally bind to `series_registry_fingerprint`. Fingerprints describe the source and cast states used by the audit; later series canonicalization or human corrections may change cast IDs or records. Consumers should preserve this provenance with the analysis (a bundle manifest leaves it out) rather than infer fresh approval from an unchanged voice ID.

Each review has three distinct reviewer slots, so an identical cached response cannot stand in for three independent calls. Reviewers receive the proposal and evidence without seeing peer verdicts. Only three approvals permit the proposed decision; uncertainty, disagreement, and conflicting changes remain reviewable. Evidence quotations and the proposed resulting cast must pass local validation. Invalid responses can be repaired within the configured bound. A patch or verdict that exhausts validation repairs leaves its case unresolved and its change withheld; a failed source scan or provider request aborts analysis. All requests use the configured model, whose errors can be correlated. Consensus is evidence of a completed procedure, not a calibrated probability of correctness or human approval.

When `identity_consensus = false`, the additional scans and verdicts are skipped. Discovery merges can then be applied with advisory uncertainty flags, as in earlier analyses. Older saved analyses and offline `series-import` results need not contain consensus provenance; importing an existing analysis does not run a new model audit. Export preserves advisory notes without requiring approval. `--allow-review` is a compatibility option; valid, fully assigned speech is ready even when notes remain.

## Whole-cast ensemble provenance

After identity consensus and any series canonicalization, and before attribution, `analyze` runs one whole-cast voice design request over the fully resolved cast. `provenance.voice_ensemble` records `version`, `contrast_version`, `status` (`applied`, `unchanged`, or `skipped` with a `reason`), `source_fingerprint`, `cast_fingerprint_before`, `cast_fingerprint_after`, `guidance_fingerprint`, `request_characters`, `updated` — a map from changed voice ID to the brief reason plus description and speechTraits fingerprints — and `contrast_findings_before` plus `contrast_findings_after`, the same audit computed before the pass and recomputed on the final cast so an already-resolved collision is not reported as unresolved. Upserts are complete (`description`, `traits`, `speechTraits` exactly) and may change only local voices; IDs, voice order, character and role ownership, series-inherited profiles, stored profile metadata beyond those fields, and `basis=text` traits (echoed with their evidence) are preserved or the response is rejected, and no new `basis=text` trait may be claimed. The full rebuilt cast is validated before the success cache entry is written, and cached replays revalidate it. The request carries the complete cast — records, traits, and role mappings are never dropped to fit, and each record carries its bounded exact evidence. When the request would exceed `analysis.max_request_chars`, analysis fails before any model call.

Voice-trait evidence is sent in full, rather than bounded, because accepted upserts must echo established text-supported traits exactly. Character evidence uses bounded exact source quotations. Skipped passes retain the same provenance fields, with unchanged cast fingerprints, `request_characters: 0`, and `updated: {}`.

`contrast_findings` come from a deterministic comparison of recognized trait dimensions between distinct canonical voices. A finding has `kind` (`identical_known_profile` or `insufficient_known_contrast`), `voice_ids`, `matching_dimensions`, and `differing_dimensions`. Missing or unrecognized dimensions are unknown, never differences. Findings are advisory text analysis of profile records — not measurements of synthesized audio — and do not block rendering or require recasting.

## Segments

```json
{
  "id": "b000003:0:7",
  "block_id": "b000003",
  "start": 0,
  "end": 7,
  "text": "“Wait,”",
  "kind": "dialogue",
  "role_id": "mara_dialogue",
  "voice_id": "voice_mara",
  "delivery": {"direction": "", "evidence": []},
  "attribution": {
    "basis": "explicit",
    "reason": "Attributed by the following first-person speech tag.",
    "evidence": [{"block_id": "b000003", "quote": "I said"}],
    "candidates": [],
    "review_required": false
  }
}
```

Offsets are zero-based **Unicode code points**, with exclusive `end`, relative to the canonical block text. They are not UTF-8 byte offsets or JavaScript UTF-16 code units. Consumers in JavaScript should use code-point iteration (`Array.from(text)`) when verifying ranges. The analyzer-generated ID derives from the block ID and range. Preserve IDs when applying local corrections; changing segmentation changes affected range IDs.

`kind` is one of `narration`, `dialogue`, `thought`, `letter`, `heading`, or `other`. `attribution.basis` is `explicit`, `context`, `unresolved`, or `user`; only the corrections path can create a `user` attribution. Reasons summarize evidence or uncertainty and are not model reasoning traces. There are no uncalibrated probability scores.

For unresolved text, `role_id` and `voice_id` are both null, `basis` is `unresolved`, `review_required` is true, and `candidates` lists possible role IDs (possibly empty). Unknown character identity is not automatically conflated with a narrator. A known role may also be flagged for review.

For identified people saying the same words together, the segment instead has an optional `simultaneous_speakers` field:

```json
{
  "role_id": null,
  "voice_id": null,
  "simultaneous_speakers": [
    {"role_id": "mara_dialogue", "voice_id": "voice_mara"},
    {"role_id": "lena_dialogue", "voice_id": "voice_lena"}
  ]
}
```

This fragment supplements the normal segment fields. It requires at least two distinct existing dialogue roles and distinct voice IDs, with each voice matching its role in the cast. The segment kind is `dialogue`, `thought`, or `letter`; attribution is resolved (`explicit` or `context`, or `user` through corrections), has no candidates, and has `review_required: false`. Model assignments require exact evidence for the shared delivery. Null single-performer IDs therefore do not by themselves mean an unassigned segment: consumers must also inspect `simultaneous_speakers`. Each listed performer says the complete segment text. The list represents actual performers, never alternative identities or an uncertain crowd. Staggered entrances of the same words are chosen with the optional `simultaneous_mode` (`unison`, the default and `tight` mix; `staggered`, mixed `babble`; `layered`, mixed `lead`, the first speaker clear and the others under it). Different words spoken over one another are separate segments, the later one with `overlap` (below).

### Collective voices

A group heard as several voices (a chorus, twins, a crowd) is one ordinary character, role and voice, plus optional fields (`epub_tts_narrator/ensembles.py`, design in `COLLECTIVE_VOICES.md`):

```json
{"id": "char_40", "name": "eunuch chorus", "voice_id": "voice_40",
 "group": {"size": 24, "scale": "crowd", "members": [], "proposed_voices": 8, "proposed_mode": "unison",
           "basis": "analysis", "evidence": [{"block_id": "b001780", "quote": "the two dozen shaven-headed men"}]}}
```

- `cast.characters[i].group` states that the character is a group. `size` is a number the source gives (≥2) or null; `scale` is `pair`, `few`, `several`, `many` or `crowd` from the source's words about the group (never its name); `members` are individual characters the source places in it; `proposed_voices` (2–8) and `proposed_mode` are proposals. With `basis: "analysis"` it requires source `evidence`; `basis: "user"` is a person's statement. Analysis then sets the group up as its voice's ensemble (below), which a person may change or decline.
- `cast.voices[i].ensemble` is the group's casting, made by analysis for the groups it proposes (`basis: "analysis"`) or by a person (`basis: "user"`; a person's replaces analysis's for good, and only a person records `single`): `{"members": [voice IDs], "mode", "mix"?}`. The voice itself (a character's ordinary designed voice, never the narration voice or a derived voice) is the *lead*, the first lane; `members` are up to 7 further distinct non-ensemble voices. `"lead": false` (only with two or more members, never with `single`) leaves the lead out: the group is heard only as its members, as when a person names as many cast characters as it has voices. `mode` is `single` (the lead alone, today's behaviour; the only mode with no members, recording a declined proposal), `unison`, `alternate`, `pool`, `staggered`, `layered` or `split` (a crowd talking: the renderer shares each line's sentences among the voices, each piece starting before the last ends; it takes no `mix`). `mix` is one of the renderer's lane recipes (`tight`, `loose`, `crowd`, `swell`, `babble`, `echo`, `lead`); unset, unison uses `loose`, staggered `babble`, layered `lead`.
- `cast.voices[i].member_of` names the ensemble voice a *pool voice* was designed for. That ensemble must list it, and a pool voice belongs to no character. Existing characters' voices (twins) can be members without it.
- `segments[i].ensemble` overrides one group line: `mode`, `members` (a subset of the ensemble's lanes; only once an ensemble exists), `lanes` (1–8 voices for this line), `slot` (the scene-local anonymous individual of a `pool` line). `basis` is `explicit` or `context` with source `evidence` from the line's own tag, or `user`.

- `segments[i].murmur` starts a crowd murmur under the passages from this segment through `until` (a segment of the same chapter, this one or later): `{"group": character ID, "until", "shape"?: steady|swell|fade|swell_fade, "level"?: low|medium, "from_line"?: a spoken segment the crowd repeats, "basis", "evidence"}`. `basis` is `explicit`/`context` with the narration's own words as evidence, or `user`. Only a group whose ensemble a person cast is heard; the renderer makes the bed from verified takes and mixes it without moving a frame.

Series registration remaps ensemble members, `member_of` and group members to series IDs.

The mandatory completion pass in `analyze` enumerates all remaining unassigned spoken spans and obtains three independent assignments using the final cast and source context. It updates only unanimous resolved decisions at common source boundaries, preserving source text, existing local delivery, protected human assignments, and unrelated review concerns. Up to three rounds supply wider context, including relevant cast evidence from other chapters in the final round, without exposing peer answers. `provenance.speaker_completion` retains input fingerprints, cases, reviewer results, decisions, and remaining unassigned counts. Unassigned speech requires an explicit speaker choice before generation; it is never filled with a fallback narrator.

The interactive CLI then offers a decision for each remaining passage. Explicit choices use `attribution.basis: "user"`; `provenance.speaker_decisions` binds those choices to source, cast, input/output script fingerprints, segment ranges, text fingerprints, previous attribution, and selected roles/voices. A decision that chose a character only earlier books of the series have (or one this book's reading matched to an earlier book) carries `taken_in`: that character's records from the nearest earlier book (`character`, its `voice` as series casting, and a dialogue `role` `role_known_<hash>`), appended to the cast exactly as `known_speakers.earlier_records` makes them. A decision that made a new character carries `defined_voice` with the created records; the voice's `origin` (kind `person`) cites the passage it was made for, which may be an answer since taken back, and a receipt saved before origins were kept has none. `provenance.known_speakers` lists lines a rerun gave to such a known character (`segment_id`, `character_id`, `name`, and the `block_id`/`quote` naming it beside the line). Earlier runs remain in `speaker_decision_history`. Blank input asks again; stopping retains earlier choices. Redirected input uses the controlling terminal when available. If input ends or no terminal is available, the CLI saves progress and returns status `2` while speakers remain unassigned. Saved directory analyses can be resumed with `analyze BOOK_DIRECTORY` without rediscovering the cast.

Local `delivery` is optional in meaning but always present structurally. Empty direction means no special instruction. Model-produced nonempty directions require evidence. User-authored block replacements can specify creative direction without textual evidence. Delivery never creates a new persistent voice by itself.

Composed engine-facing delivery converts balanced square-bracket references to parentheses. A simple angle-bracket word or space-separated word/hyphen label is likewise converted only when that exact bracketed token occurs in the same segment's canonical `text`. Stored direction, source text, and evidence remain unchanged. Unbound references, nested/unmatched angle brackets, attribute syntax, slash/pipe model controls, and control characters remain invalid. This source-bound composition does not permit markup in new spelling-edit replacements or directions. Each spelling-edit direction remains limited to 240 characters; combined delivery remains limited to 1200, and length failures identify the actual limit rather than misreporting a markup error.

At model ingestion only, empty partial delivery objects (`{}`, `{"direction":""}`, or `{"evidence":[]}`) are expanded to the complete empty default. Nonempty or malformed partial objects are rejected. This structural completion changes no source text, speaker, evidence, or delivery cue; the raw model response is retained in the cache. Published files and explicit user edits still require the complete delivery schema above.

### Inline attribution performance

Optional `performance_controls` contains `{"version":1,"text_sha256":"...","controls":[...]}`, using the performance-control grammar below. It is distinct from the reserved bracket-delivery `performance` object. Its hash binds exact UTF-8 `build_spoken(segment)` text; ranges and event offsets are Unicode-code-point positions in that derived spoken text, not canonical-source offsets. An empty base control list may bind new inline spelling edits so their delivery directions are scoped to the replacements rather than broadcast over the passage. Rows without controls or edit-bound delivery omit the record.

Delivery controls may target words or phrases inside a segment, including local emotion and whispering or chuckling while speaking. Vocalization and pause controls are positioned events; they do not insert invented lexical words. Model-produced controls require short reasons and source evidence. Only the renderer compiles validated metadata into backend control syntax. Scoped control ends restore baseline delivery, with model adherence remaining an acoustic limitation rather than a guarantee.

Initial attribution uses compact source anchors and sparse proposals on the wire. Locators, pending proposal IDs, and verdicts are not published as segment fields. Approved wording changes use the existing `speech_normalization` schema; `spoken_text` is derived locally. Subsequent attribution corrections and boundary repairs project approved edits/controls by source position. An edit split through its source span and controls dependent on that edit are withheld rather than given fictitious character-level alignment.

All source blocks must be covered exactly once and in order, without gaps or overlaps. For each segment:

```text
segment.text == source_block.text[segment.start:segment.end]
segment.voice_id == cast.roles[segment.role_id].voice_id   (when assigned)
speaker.voice_id == cast.roles[speaker.role_id].voice_id   (each simultaneous speaker)
```

Concatenating a block's segment texts reconstructs that canonical block exactly. Paragraph/chapter boundaries are structural; do not concatenate unrelated blocks without considering those boundaries. The renderer may create separate pronunciation or speakable-text transformations, but should retain the source text and offsets for auditing.

## Bracketed delivery

Balanced bracket passages are split at their source boundaries after speaker attribution. `provenance.bracket_delivery.version` 1 recognizes square brackets; version 2 (new analyses) also recognizes angle brackets and turns each unmatched bracket into a one-character group of its own, whose `spoken_text` is empty, so no bracket reaches synthesis. They keep the selected role and voice. Each resulting segment has optional `performance` metadata:

```json
{"kind":"bracketed","group_id":"bracket:b000099:381","direction":"Give this text a slight audible change in delivery.","delimiters":"omit","enter":true,"exit":true}
```

`text` always retains the exact brackets and source offsets. Without speech normalization, `spoken_text` supplies the same text with the version's bracket delimiters omitted; no words or other punctuation may change. Approved spelling edits below compose with bracket omission. The TTS consumer should synthesize `spoken_text` when present, otherwise `text`, and apply the delivery direction using its own engine settings. An empty `spoken_text` is a control-only segment and needs no audio. Do not speak the words “open bracket” or “close bracket.”

`group_id` joins pieces of one bracket passage across existing speaker segments or paragraphs. `enter` and `exit` identify its outer boundaries. Nested brackets form one delivery group. The cue does not create a new character, force a different voice, or impose fixed silence around a skill name inside a sentence. Under version 1, unbalanced brackets remain literal and create review issues (under version 2 they are omitted from speech and still create review issues); groups never cross chapter boundaries. Direction is configurable in `[performance_policy]` as `bracketed_text`.

## Spoken spelling normalization

This optional format supports both saved legacy edits and targeted edits proposed during compact attribution. There is no separate whole-book spelling-cleanup stage, and resuming an already published book does not generate new edits.

A segment may include `speech_normalization: {"version": 1, "edits": [...]}` together with `spoken_text`. Each edit has `start`, `end`, `original`, `replacement`, `direction`, and `reason`. Edit offsets are Unicode code points relative to the segment's exact `text`, ordered, nonoverlapping, and end-exclusive; `original` must equal that source slice. Replacements contain ordinary spelling, while `direction` contains a plain acoustic instruction. They cannot contain engine markup. The original `text`, source block, and segment offsets never change.

An edit with `basis: "user"` is a person's correction of the words (`review-ui` `x`, `text_edits.py`), such as a typo fix; it is the only edit that may have an empty `direction` (it adds no delivery instruction), and the only one that may change words rather than respell them. Each one still replaces words with words: an inserted or deleted word, a punctuation-only or whitespace change is widened to the neighbouring word, so no edit adds or removes all the words of its span, and a passage keeps at least one word. Every publication (`analysis_revision` revisions of any scope, book updates and split re-reads through `book_update.merge_update`) puts a person's corrections back where a rebuild of the passage lost them: in the same paragraph when its text is unchanged, in its piece of a divided paragraph, and in an edited paragraph only where the corrected words still occur once (or once with the same surrounding words); a model spelling proposal overlapping one is dropped (outcome `person_text`). A correction that no longer fits is reported by paragraph ID and, for a book update, counted in `provenance.book_updates[-1].text_corrections`.

The complete `spoken_text` must be exactly reproducible from approved edits and any bracket-delimiter omission. It cannot be an arbitrary rewritten passage. Compact attribution checks mechanical run-length edits locally and submits nonmechanical edits and scoped controls to a focused, batched independent review. Rejected or uncertain edits do not apply. Review outcomes and fingerprints remain in provenance. Legacy preparation may instead contain three verdicts per edit in `provenance.speech_normalization`; the following legacy word-review contract remains readable.

An unfamiliar spelling can pass structural validation without satisfying the local spelling heuristic. Its audit proposal then includes `word_preservation` with an ordered `pairs` array: each pair has `word_id`, exact `original` words, and exact `replacement` words. This establishes complete ordered word coverage, not semantic or pronunciation equivalence. Unknown correspondences are one-to-one and cannot absorb unchanged words; existing bounded spelling-equivalent joins/splits remain supported. Each of the three reviewers must provide ordered `word_verdicts` for all pairs. At least two complete reviews must approve both the whole edit and every pair; partial approvals from different reviewers cannot be combined. These fields remain in proposals/votes in provenance, never in applied `edits`. Unapproved contextual proposals retain source spelling and are counted as `unresolved_edits` in provenance.

Reviewers may also supply `word_verdicts` for ordinary, mechanically recognized edits. These unsolicited annotations are retained and checked for bounded, well-formed verdicts and unique labels, but are not treated as proof of a supplied pair mapping: none was provided for those edits. They cannot authorize anything beyond the existing local alignment and whole-edit review. Whenever supplied, every annotation must approve before that review counts as an approval. Missing required evidence for unfamiliar edits, incomplete required pair coverage, invalid supplied IDs, and malformed verdicts still fail validation.

For ordinary edits without supplied `word_preservation` pairs, optional `word_id` values are reviewer-assigned labels: they must be bounded, nonempty, and unique, but their names or grouping are not compared with an unpublished per-edit scheme. Optional arrays are bounded to 16 annotations, matching the eight-word-per-side edit limit; labels remain unchanged in the audit. For unfamiliar edits with supplied pairs, count and IDs must match those exact provided pairs in order; failures report the expected and received lists.

The renderer combines distinct edit directions with existing `delivery.direction`, supplies the derived words to both TTS and verification, and retains source ranges. Unchanged spoken characters map precisely to the original source. A replacement maps to its entire original source span, including when a speech chunk cuts through that replacement; it does not invent character-level alignment between spellings of different lengths. Synchronization retains both the normalized spoken text and original source ranges.

## Series continuity

The cumulative `series-cast.json` in each analysis directory, or a legacy explicitly selected registry, uses `format: "epub-audiobook-series"`, `version: 1`, a persistent UUID `series_id`, and a `books` array. Each book snapshot includes `source_fingerprint`, book metadata, a complete cast, review issues, computed readiness, and `series_provenance`. Quotations inside a snapshot belong only to that snapshot's source fingerprint. Loading a registry never interprets those quotations as evidence from the current book.

Series-linked analyses keep the normal version-1 analysis contract. Character IDs use `series_char_…` and voice IDs use `series_voice_…`; accepted recurring identities retain their prior IDs. Role IDs remain local to each analysis. A renderer can reuse its `voice_id → engine voice` mapping across books within the selected series. For directory analysis, a fresh series namespace derives from the final output directory; continuation retains it from the preceding book. Legacy registry identities derive from the explicitly selected registry path until its first save. Saved IDs persist when files move. An unrelated book starts a new history by omitting `--continue-from`.

Optional current character `series_identity` is a model proposal with an existing prior `character_id`, `basis` (`context` or `uncertain`), a brief `reason`, exact current-source `evidence`, and boolean `review_required`. A shared name alone cannot confirm a match. Conflicting or uncertain current proposals get separate identities and unresolved review issues. A unique current-source-supported match can retain established IDs despite prior casting or identity concerns. Relevant earlier issues carry forward unresolved with `series_origin.kind: "inherited_series_review"`, their original source fingerprint, book, issue ID, kind, target, and reason. Repeated inheritance retains that original provenance and does not duplicate the same concern. Stable IDs do not imply human approval; these issues remain advisory and do not block readiness. Registering the exact same analysis requires no model and preserves its existing mapping and review state.

Reused prior voice descriptions and traits are production casting references. In the current analysis, inherited traits use `basis: "casting"`, empty `evidence`, and `series_origin` containing the original source fingerprint, voice ID, trait index, and original basis. Current character evidence remains current-source evidence. Same-source profile corrections retain their own current evidence. Identified narrators can reuse a separate established narration voice; an unidentified main frame may reuse default narration casting without asserting a character identity. Distinct POV and afterword scopes remain separate, and casting conflicts produce review issues. Role-specific narration concerns carry only to the matching role scope; sharing a character and voice does not make an afterword concern apply to the main narrative frame.

`provenance.series` records the series ID, source and reference-context fingerprints, the input cast fingerprint, local-to-global character/voice mappings, accepted identity matches, unresolved candidates, inherited review origins, and `human_approved: false`. Identity matches record `prior_review_required` when their character or voice has inherited review issues. Every import refreshes applicable review history while retaining its selected cast; a changed review set records `review_context_fingerprint` separately from the original matching context. An explicitly resolved issue saved in a registry snapshot closes that exact original source-and-issue ID for future inheritance; a new concern needs a new issue ID. Matching never resolves issues itself. Registry persistence is atomic and rejects concurrent changes. Series provenance and matching do not resolve unrelated review flags or alter source text, offsets, segmentation, or bracketed performance metadata.

## Serial updates (new and edited chapters)

Rerunning `analyze NEW.epub -o BOOK` on a completed book directory updates that book from the new EPUB: new chapters (after the saved ones or between them) are added, edits inside saved chapters (changed, inserted or removed paragraphs) are applied, and saved chapters or paragraphs the EPUB now divides into several are divided. The extraction policy must be unchanged apart from the layout rules `toc-anchor-chapters=split`, `line-break-paragraphs=indent`, `heading-paragraph-chapters=split` and `run-in-heading-paragraphs=split`, and `author-notes=omit` (author's notes left out, so their paragraphs go as removed ones). A book with a `chapter_range` reads only those chapters of the new EPUB, unless the update's own `--first-chapter`/`--last-chapter` replace an end. A heading's level is not compared: a new conversion writing `h3` where the saved book had `h1` leaves the heading unchanged. A divided paragraph's pieces are its text joined by single spaces, except that a stray page number before a run-in chapter heading may be left out between them; its segments are divided among the pieces and a segment holding only that page number goes.

**Alignment.** The whole book's saved and new paragraphs, in reading order, are compared. Paragraphs are keyed by content — canonical text, `source.tag`, `inline_spans` and `break_before` — not by position or EPUB location, and the two sequences are aligned with Python's `difflib.SequenceMatcher` (junk heuristic off). A paragraph whose key is unchanged keeps its saved block ID even if it moved within the chapter's paragraph list or to a renamed EPUB file (its new `source` location is used). Edited, inserted and appended paragraphs normally get new block IDs numbered after the highest saved one (`b` plus six digits), so IDs are unique but no longer numerically ordered; order is defined only by `source.blocks` and each chapter's `block_ids`. A one-for-one replacement of a paragraph cited by the saved cast instead keeps its old block ID, leaving that cast record unchanged while the corrected text produces a different render chunk ID. Within a replaced run, a saved paragraph whose text equals consecutive new paragraphs' texts joined by single spaces was split (`split_blocks`: old block ID → new block IDs, all new). Each saved chapter keeps its ID on the first new chapter holding its kept or split paragraphs; later new chapters holding its paragraphs get new IDs (`split_chapters`: `{id, title, number, from, split_paragraphs}`, also listing the saved chapter they came from and saved chapters with split paragraphs). A new chapter of only new paragraphs, anywhere in the book, is a new chapter (`appended_chapters`) with an ID after the highest saved one; chapter IDs are therefore not numerically ordered, and order is defined only by `source.chapters`. A saved chapter without paragraphs (a cover) keeps its ID on an empty new chapter in the same place, preferring the same title. IDs of paragraphs deleted without such a cited replacement are never reused. A saved chapter with no paragraph left, whose paragraphs all joined another saved chapter, or that most resembles a new chapter out of order is refused with the chapter's number and title, and the saved book is not changed.

**Analysis.** Only new chapters and changed paragraphs reach the model; split paragraphs and re-divided chapters do not. Each run of changed paragraphs is analyzed with up to two unchanged paragraphs on each side as context, as its own section (`<chapter_id>~edit-N`, mapped back to the chapter on merge). The analysis uses the book's own `series-cast.json` as series context. When only paragraphs were removed, no model is used.

**Merge.** The saved `source.book` (including its ID, the original EPUB's SHA-256) is kept. Unchanged paragraphs keep their saved segments exactly, including speaker choices and spoken edits; changed paragraphs take the delta's segments; removed paragraphs' segments leave. A split paragraph's saved segments are cut at the new paragraph breaks: a segment inside one piece moves there with new offsets and ID (`<block>:<start>:<end>`); one spanning pieces becomes one segment per piece with the same fields. A part whose text changed keeps the `performance_controls` inside it (`performance_plan.slice_performance`). It drops controls cut through and any spoken respelling (`speech_normalization`, `spoken_text`, bracket `performance`) with its controls. Saved issues targeting such a segment move to its first part. Where the delta reads an unchanged context paragraph's speakers (segment ranges and roles) differently, the saved segments are kept and an unresolved issue of kind `update_context_attribution` targeting its first segment is added. Delta characters matched to the book's or an earlier series book's characters keep those IDs and voices; delta roles map onto the existing role for the same character and kind (the `narrator_main` role always maps to itself); only cast records the book lacks are appended, and existing cast records are kept. `{block_id, quote}` citations of a removed paragraph (cast evidence, kept segments' evidence, the book's own issues) move to the paragraph that replaced it when it still contains the quotation and are dropped otherwise; a voice trait with `basis: "text"` that loses all evidence becomes `basis: "casting"`. Saved issues targeting a removed paragraph or its segments are retired; issues inherited from an earlier book are kept unchanged. Delta issues are appended, except those about unchanged context paragraphs, and an ID collision with a different issue gets an `:update-N` suffix. Existing voices keep their saved audition scripts and samples. `provenance.bracket_delivery` is recomputed over the merged source. Unchanged chapters' script rows stay identical apart from their book-wide `sequence` numbers, which shift when an edit changes the segment count. The book's series snapshot is replaced, keeping the book count. A book that a later book continues from can be updated in place by an edit-only update, a re-division, or a re-read of misread paragraphs. Such an update may append cast records the book lacks, and it changes a saved one only where a quotation's `block_id` now cites the paragraph holding it (`analysis_revision.appended_cast` over `_uncited`). and its series snapshot and descendant continuation links are rebased atomically. Adding chapters to such a book still requires a separate output directory.

`provenance.chunk_identity_source_fingerprint` is set by the first update to the source fingerprint of the book's first publication and carried thereafter. The renderer derives chunk IDs and chapter-checkpoint source identity from it (falling back to `source_fingerprint`); since unchanged segments keep their IDs and text, they keep their exact render identity and verified audio. `provenance.source_fingerprint` is the merged source's.

`provenance.book_updates` lists updates in order. Each record has `version` (2; version 1 records, from appended-chapter-only updates, lack the edit fields), `previous_source_fingerprint`, `source_fingerprint`, `delta_source_fingerprint` (null when no model was needed), `epub_sha256` (the SHA-256 of the EPUB that supplied the update, or null for a non-EPUB input), `added_chapters` (`{id, title}`), `edited_chapters` (`{id, title, number, edited_paragraphs, inserted_paragraphs, removed_paragraphs}`), optional `split_chapters`, `split_paragraphs` (count) and `split_dropped_controls` (count) for a re-division, `new_characters`, `returning_series_characters` (from an earlier series book, with that book's voice), `existing_characters` (book characters seen in the analyzed text), `added_roles`, `added_voices`, `role_map` (delta role ID to the existing role it merged into, when different), `context_reviews` (block IDs of context paragraphs read differently), optional `reread_chapters` (`{id, title, number, reread_paragraphs}`) and `reread_paragraphs` (block ID → reason) for an update that read saved paragraphs again because their split contradicted their quotation marks, optional `reread_kept_for_cast` (re-read paragraphs that kept their saved split because the new one needed a speaker the book lacks while a later book continues from it), `dropped_citations` (count), `rebased_traits` (`{voice_id, trait}`), and `analysis`, the complete provenance of the delta analysis or null. `provenance.direction_refreshes` records include `policy` (the direction rules version, `direction_policy.VERSION`) and `kept_typed_directions`; a segment's optional `delivery.basis: "user"` marks a direction a person typed, which refreshes keep. `provenance.split_rereads` (`{version, blocks: {block_id: text_sha256}}`) records the paragraphs `analyze` has read again for a contradicting split; a paragraph listed with its current text hash at the current version is not flagged again. The renderer accepts either the original EPUB (`source.book.id`) or the latest update's `epub_sha256` for cover and metadata, and `source-epub.json` records the latest EPUB's location.

Chapter-name repairs also record `retitled_chapters` as `{id, number, previous_title, title}`; older update records may omit this field. A title-only repair has no added or edited paragraphs, a null `delta_source_fingerprint`, and null delta `analysis`. It retains the saved source except chapter titles, keeps the original chunk-identity fingerprint, and atomically rebinds source-bound sidecars and descendant continuation records. For a narrator-read book's exact accepted EPUB bytes, the title comparison preserves its explicitly recorded publisher-apparatus omissions; it does not rerun omission detection or apply those omitted block IDs to a different download.

Book-local sidecars bound to the source fingerprint (`pronunciations.json`, `scoped-pronunciations.json`, and the renderer's `audition-scripts.json`, which also binds the cast) are rebound atomically with the update and their entries revalidated. A pronunciation choice citing a removed paragraph cites its replacement, or another paragraph containing the whole word; a choice for a word no longer in the book is retired. A legacy `name-script.json` is left as it is and becomes stale. Originals and a journal are kept in `.analysis-revisions/<id>/`; progress is checkpointed in `.analysis-update/` until publication.

## Imported HamBooks

A book made by `import-hambook` ([HAMBOOKS.md](HAMBOOKS.md)) has `source.extraction_policy` `hambook-markdown-v1`. A block's text is the words read aloud, and `source.tag` says what it is: `h1`–`h6`, `p`, `li`, `tr`, `math`, `figcaption`, `key-information`, `blockquote`, `figure`, `question-intro`, `question` or `answer`. `source.href` names the section's Markdown file. Each block is one narration or heading segment with attribution basis `explicit`; the first reader has role `narrator_main`, others `reader_<name>`, each a narration role with a `character_id`. `provenance.hambook` holds `version`, `readers` (every kind's reader) and `directions` (kinds that have one). The book ID is the SHA-256 of the book's own `publication-details.epub`.

## Audition scripts

Fresh CLI analysis records `provenance.voice_samples` with version, source/cast fingerprints, a `scripts` map keyed by voice ID, and a `samples` map of selected audition text and provenance. Auditions contain 25–60 words and at most 650 characters. `scripts` holds only generated text with `{text, basis: "casting", reason}`. These invented lines are production casting material and never replace a source segment or claim textual evidence for a character trait.

When optional audition generation fails, `provenance.voice_samples.pending` maps each missing voice ID to `{name, error}`. These voices have no corresponding successful audition in `samples`; valid `scripts` and `samples` remain saved. This does not make the book's source coverage or speaker assignments incomplete. Analysis resume retries pending auditions, and casting requires a valid script before generating a reference. The `pending` field is omitted once preparation succeeds.

Each selected sample has `reference_text` and `source`. `source.kind: "book_excerpt"` identifies one exact selection using chapter, block, segment, spoken offsets, and canonical source ranges. `source.kind: "book_excerpts"` instead has a literal `separator`, `segment_ids`, and an `excerpts` array. Each excerpt contains its exact `text`, independent source coordinates, and `sample_start`/`sample_end` offsets into the assembled audition. Joining excerpt texts with the separator reconstructs the complete audition. There is no invented top-level contiguous source range. All excerpts belong to the same canonical voice, including explicit aliases; a resolved simultaneous passage may supply an excerpt for each actual participant.

`source.kind: "casting_script"` identifies original character-specific audition text, with `basis: "casting"`, voice identity, and rationale. It has no purported source segment or range. The renderer also accepts an optional voice-profile `sample_script` with the same creative-script shape for compatible producers; the included analyzer stores these scripts in provenance so cast identity fingerprints do not change.

For existing books, the renderer can save generated scripts in book-local `audition-scripts.json`, with version and exact source/cast fingerprints. An optional `extra_scripts` object (voice ID → list of `{text, basis: "casting", reason}`) holds invented scripts for a voice's further reference clips when the book has too little of that character's speech. This sidecar supplies `audition_scripts` and `audition_extra_scripts` at runtime and leaves immutable analysis, cast, continuation links, and saved voices unchanged. A mismatched sidecar is rejected. Full source provenance remains in persisted casting drafts and voice-creation metadata. Replacing an automatic draft does not change an existing reference recording or its verified transcript; regeneration creates a new candidate. Explicit user scripts retain `source.kind: "user"` and are not automatically replaced for length.

## Corrections

Every correction file requires `source_fingerprint` and `cast_fingerprint`, both printed by `review`. Fingerprints use SHA-256 over UTF-8 JSON with sorted keys, no insignificant separators, and literal Unicode. They bind corrections to the exact extracted source and input cast. Use the CLI to create/apply them instead of independently approximating canonicalization in another language.

Optional fields:

- `assignments`: `[{segment_id, role_id, kind?}]`. Resolve/confirm an existing segment with an existing role. Setting the same role confirms a flagged assignment.
- `blocks`: `[{block_id, segments:[{text, kind, role_id, delivery?, simultaneous_role_ids?}]}]`. Replace a complete block's segmentation, with exact text reconstruction. This supports adjusting dialogue boundaries. A simultaneous piece sets `role_id: null` and supplies the distinct existing dialogue roles; the application derives their voice IDs.
- `cast`: a complete replacement `{characters, roles, voices}` object. Supports corrected identities, names, narrator links, new missing characters, and voice descriptions. Keep existing referenced role IDs or reassign their segments in the same edit.
- `resolved_issues`: existing issue IDs explicitly accepted or resolved by the editor. This does not bypass unresolved segment checks.

Unknown correction keys fail. Edited documents retain all correction payloads in `provenance.corrections`. Reapplying the same correction file to an independently changed cast fails; inspect and refresh the edits rather than bypassing the check.

## Book title and authors

`source.book.title` and `source.book.authors` are the EPUB's `dc:title` and `dc:creator`. Extraction drops a placeholder author such as Calibre's `Unknown` (`book_details.real_authors`); every reader drops one saved earlier, so `["Unknown"]` means no author. A title or authors chosen later never rewrite `source.book` (its fingerprint binds chunk IDs, series history and source-bound sidecars). They are kept in `provenance.book_details`, which the bundle manifest carries:

```text
version: 1
title: optional {value: nonempty title, basis: "user" | "analysis"}
authors: optional {value: author names (no placeholders), basis: "user" | "analysis", evidence?: exact quotes}
```

`basis: "analysis"` is an author the book's own pages name (`author_review`, never an empty list), with the quotes that show it; `basis: "user"` is a person's choice from `review-ui` or the `analyze` question, and `authors.value: []` with it means the book has no named author. A present field replaces the EPUB's value for the spoken ending, the M4B tags and a fresh `.m4b` name (`book_details.effective_book`). It is published through `analysis_revision` scope `book-details`, which accepts a change to this record only.

## Character merges

A person can delete voices no line of the book is said in (`cast`, `W` or `Backspace`). The voices leave `cast` with the character, roles and other voices that exist only through them, and `provenance.voice_removals` gains `{version, voice_ids, basis: "user", removed_voices: [{id, name}], removed_characters, removed_roles, cast_fingerprint_before, cast_fingerprint_after}`; `voice_ids` are the ones chosen, and the rest follows from them.

A person can say two cast entries are one character (`audiobook-render merge-characters`). Each changed book appends a record to `provenance.character_merges`:

```text
version: 1
kept_character_id, absorbed_character_id: the two character IDs
name: the merged character's name, one of either entry's names or aliases
kept_records: optional {character, voice}; present only in a later book that had only the absorbed entry
kept_voice_id, absorbed_voice_id, absorbed_names
role_map: absorbed role ID -> the kept role it merged into
revoiced_segments: IDs of segments whose performers changed
source_fingerprint, cast_fingerprint_before, cast_fingerprint_after
basis: "user"
```

The analysis is exactly the previous analysis with that record applied (`character_merge.merge_document`), which publication recomputes and compares. A character an earlier book in the series already has is never absorbed into one new to this book; publication refuses that record. The kept character keeps its ID, voice ID, description and voice profile; the absorbed character's names join its `aliases` (minus the merged `name`) and its evidence joins its `evidence`. A role of the absorbed character on its main voice merges into the kept character's role of the same kind and voice when there is one; its other roles move to the kept character, and voices `derived_from` the absorbed voice are derived from the kept voice. The absorbed character and voice leave the cast. Segment performers, attribution candidates, issue targets and the series `character_id_map`/`voice_id_map` values follow; a simultaneous group left with one performer becomes that performer's ordinary assignment. `voice_samples` drops the absorbed voice and binds the new cast. In a later book that had only the absorbed entry, `kept_records` adds the kept character (with no evidence of its own; it takes the absorbed entry's) and its voice as series casting reuse (casting-only traits with `series_origin`). Earlier books are not changed.

The renderer adds a segment's current performer voice IDs to the chunk identity of every segment listed in any record's `revoiced_segments`, so those lines get new chunk IDs and are rendered again; all other chunk IDs are unchanged.

## Exported bundle

The directory has `manifest.json`, `cast.json`, `source.json`, `review.json`, and chapter scripts named `scripts/chapter-NNNN.jsonl`. The manifest has `format: "epub-audiobook-bundle"`, `version: 2`, `book`, `chapters`, `source_fingerprint`, `readiness`, `files`, `sha256`, `offsets`, and `provenance`. The manifest's `provenance` is the analysis's provenance without its audit-only sections (`identity_consensus`, `voice_ensemble`, `casting`; `contracts.AUDIT_ONLY_PROVENANCE`) and without each `book_updates` record's `analysis`: nothing reads those back, and the analysis document keeps them (`analysis.json` in an analysis directory). Manifests saved before this carry the complete provenance and remain valid. Analysis documents and series registries remain version 1.

```json
{
  "files": {
    "source": "source.json",
    "cast": "cast.json",
    "review": "review.json",
    "scripts": [
      {
        "chapter_id": "ch0001",
        "title": "Chapter 1",
        "heading_block_id": "b000001",
        "path": "scripts/chapter-0001.jsonl",
        "segment_count": 12,
        "sequence_start": 0,
        "sequence_end": 12
      }
    ]
  }
}
```

Directory analysis additionally saves `analysis.json` and cumulative `series-cast.json`. Its manifest has `analysis_directory: {"version": 1, "sha256": {"analysis.json": "…", "series-cast.json": "…"}}`, binding those two files to the bundle. The renderer files retain their separate checksums in `sha256`.

New directory outputs also have a top-level `continuation` field. It is `null` for the first book, or an object describing the preceding analysis directory:

```json
{
  "continuation": {
    "version": 1,
    "path": "../book-01",
    "series_id": "persistent-series-id",
    "source_fingerprint": "parent-source-fingerprint",
    "analysis_sha256": "parent-analysis-sha256",
    "series_cast_sha256": "parent-series-cast-sha256"
  }
}
```

`path` is relative to the current book's final directory, not its staging directory or the global configuration. The identity fields bind the link to the intended parent book and series; the hashes bind its analysis and cumulative cast. Runtime resolution validates the parent and follows its own continuation recursively. Broken links, cycles, changed analysis or history, and mismatched identities fail explicitly. Voice recordings are intentionally excluded from these immutable analysis hashes: an ancestor can acquire voices after a descendant was analyzed.

The renderer derives its voice namespace from `provenance.series.series_id` and stores new assets beneath the current book's `voices/<series-hash>/` directory. Lookup searches the current book, parent, grandparent, and so on; the nearest selected reference for the canonical voice ID wins. Current-book regeneration, imports, and selection changes create local overrides and never mutate ancestor stores. Descendants can inherit the override; earlier books and sibling branches cannot. Continuation preserves access to earlier references without copying them into every book. Older bundles without directory metadata retain their explicitly configured shared-store behavior.

Manual voice aliases are mutable rendering metadata in the book root, outside the immutable analysis checksums. The optional `voice-aliases.json` file has this shape:

```json
{
  "format": "audiobook-book-voice-aliases",
  "version": 1,
  "series_id": "persistent-series-id",
  "book_id": "current-source-book-id",
  "aliases": {
    "source-voice-id": "target-voice-id"
  }
}
```

The book and series fields bind the mappings to their intended analysis. Keys and values are exact known voice IDs, never character names. Automatic role sharing comes from explicit character identities in each cast. Manual aliases are resolved from the continuation chain at rendering time; the nearest explicit mapping overrides earlier mappings and automatic role sharing. Cycles and invalid IDs fail before a voice can be used. A child does not snapshot inherited manual mappings, so aliases added later in an ancestor remain available. Removing a local mapping restores inherited or automatic behavior. Version 2 adds `"own_voices": ["voice-id", ...]` (never empty, never also an `aliases` key): voices a person gave their own recording (casting `D`) although something ties them to another voice: the cast's automatic role sharing (a character's narration uses that character's voice), an earlier book's mapping, or an older author voice. Such a voice resolves to itself and takes its own accent; later books inherit the choice, and a nearer book's mapping of that voice (casting `d`) ties it again. A file without own voices is written as version 1. The global configuration contains no alias mappings. Voice aliases select shared reference audio without changing character identities in the analysis.

`files.scripts` follows book order. Each file contains a contiguous span belonging to one native source chapter. A native chapter is an EPUB resource; when it contains multiple numbered story headings, it can produce multiple script entries with the same `chapter_id`. The manifest's `chapters` records and each row's `chapter_id` remain the original source values. Display the script entry's `title`; `heading_block_id` identifies the canonical block used for that title, or is null for a source-title fallback or detected contents list.

New exports preserve a meaningful source chapter title on its first script partition, including a title read from EPUB navigation; later partitions use their own numbered headings. Empty, `Unknown`, and `Untitled` source titles retain the heading fallback, and detected contents lists remain `Contents`. Readers also accept the former first-partition heading title when it matches the canonical heading exactly, so older valid bundles remain readable. Arbitrary titles or heading references that match neither rule are rejected.

Additional boundaries require a whole-block English `Chapter` label (Arabic digits, Roman numerals, or supported English number words), an HTML heading or `heading` segment classification, and intervening non-heading prose. Dense or consecutive chapter-label lists remain one `Contents` section. Other resources retain their existing boundaries, including empty resources; named chapters, labels in other languages, arbitrary scene headings, and uncertain chapter formats are not automatically split. This conservative partition is reviewable metadata, not a guarantee that every EPUB's intended chapter structure has been recovered.

`sequence_start` is inclusive and `sequence_end` exclusive; their difference equals `segment_count`. The first entry starts at zero, and each following entry starts at the preceding entry's end. An empty source chapter has an empty file, `segment_count: 0`, and equal sequence bounds at the current global cursor. Filenames use the one-based output position, padded to at least four digits; titles and IDs never become path components.

The manifest's `sha256` object maps every relative data filename to its SHA-256, including every chapter script and empty file. Concatenate parsed rows in `files.scripts` order to reconstruct the full script. There is no root `script.jsonl` in version 2. Older version-1 bundles use `files.script: "script.jsonl"` and one complete script; readers must explicitly support their version instead of assuming one layout. Re-exporting an analysis changes the bundle layout without changing that analysis or its annotations.

Optional book-local `chapter-ignores.json` is outside canonical bundle checksums. It has exactly `format: "epub-audiobook-chapter-ignores"`, `version: 1`, `book_id`, and `ignored`, a list of `{chapter_id, block_ids}` entries. Each entry must resolve to exactly one script partition by its source chapter ID and complete ordered block-ID list; titles and ordinal numbers are not locators. An empty block list can identify an empty source chapter. Foreign-book, malformed, missing-partition and ambiguous entries are rejected. Choices never inherit to another book. Title-only repairs preserve them; source updates revalidate their partition membership before publication.

Optional book-local `line-ignores.json` is outside canonical bundle checksums too. It has exactly `format: "epub-audiobook-line-ignores"`, `version: 1`, `book_id`, and `ignored`, a list of `{segment_id, block_id, text_sha256}` entries in reading order (`text_sha256`: SHA-256 of the segment's exact UTF-8 source `text`). An entry resolves to its segment when that segment's block and text hash match, else to the one segment of the same block whose text hashes the same (a re-split paragraph); otherwise it is stale and the renderer refuses to plan until a person drops it. Foreign-book, malformed and duplicate entries are rejected. Ignored segments make no render chunks; a script partition all of whose segments are ignored is planned like an ignored chapter. Choices never inherit to another book and never change the analysis, scripts or manifest.

Ignoring preserves the source chapter, script file and ordinal. Its render-plan entry has `ignored: true` and no chunks; it contributes no speech, readiness demands or M4B chapter marker, but remains a skipped record in the audio manifest. Explicit `--chapters` selection alone determines whether output is partial. Render and assembly freeze the choices per invocation and preserve the chapter's earlier checkpoint for restoration.

Each chapter script line is a Segment plus:

- `sequence`: zero-based position in the complete book script, continuing across chapter files.
- `chapter_id`: its source chapter.
- `break_after`: `paragraph` at the end of a source block, otherwise `none`.
- Optional `break_before`: `blank_paragraph` when the source has an empty paragraph before this block. It is a literal spacing cue, not a claim that a new scene begins.

`paragraph` means an end-of-block pause hint, including headings; the renderer should use `kind` and script-file boundaries to choose actual pauses. Native chapter IDs follow selected spine resources, while script entries may divide a resource into multiple logical chapters. Validate final chaptering against the book before creating `.m4b` chapter markers.

The audio generator owns `voice_id → engine/model/voice/settings` mapping, audio chunking, pronunciation adjustments, timing, pauses, mixing, and container assembly. Multiple roles with one voice ID must retain one vocal identity. Distinct voice profiles should remain distinguishable unless the production explicitly overrides the casting.

Require the manifest, supported version, valid file checksums, valid source coverage and cast references, and assigned voices for every selected spoken passage before generation. Advisory notes and historical `ready: false` flags do not require an override. Current readiness means structurally valid and fully assigned; it does not certify perfect literary interpretation or that voices have already been auditioned.

## Text and audio synchronization

The renderer's exhausted speech-recovery path may accept a retained full-span take under `text_confirmation_method: "llm_exhaustion_selection"`. Its report has `passed: true` under the explicitly recorded `acceptance_policy`, not necessarily under ordinary lexical verification. `ordinary_verification_passed` and `original_failed_report` retain that distinction, while generation metadata binds the original request, selected attempt/audio hashes, and chooser audit. Consumers must not label these records as verbatim-transcript matches. Source text, assignments, and synchronization ranges remain unchanged; the actual selected recording supplies the frame timeline.

The pair `source_fingerprint` and segment `id`, together with `block_id`, `start`, and `end`, identifies an exact range in the canonical extracted source. Chapter-file partitioning preserves all those values. This supports attaching audio timing to the same segments later without guessing which text was synthesized.

The audio renderer must add actual clip and assembled-audiobook start/end times. Word timing requires timestamps from the TTS engine or a subsequent alignment pass. It must map any `spoken_text` bracket omissions and later pronunciation transformations back to the source range, and account for inserted pauses, trimming, and mixing when placing timestamps on the final audio timeline. This analyzer does not yet emit audio times or a synchronization sidecar.

The included renderer writes `sync.json` with source ranges and sample-frame boundaries at chapter and book level. A whole-book render also opens with a spoken opening chapter (`id` `spoken-opening`, number two past the last source chapter although it is the first chapter, `script_path` null) and ends with a spoken ending chapter (`id` `spoken-ending`, number one past the last source chapter, `script_path` null); each has a single entry whose `segment_id` and `block_id` are its chapter `id` and whose `source_ranges` lie within its own `source_text`, not the canonical source; consumers mapping entries to source blocks skip them. Chapter order is the manifest's, never the numbers'. For simultaneous speech, it synthesizes and verifies each performer independently before mixing; it does not use recognition of the mixed recording as proof that every voice spoke correctly. Lanes are mixed by a closed, versioned lane recipe (`renderer/lane_mix.py`; `tight` for `simultaneous_speakers`): each lane's first speech is aligned, a deterministic recipe offset places it (`start_frame`), its original duration is retained (never time-stretched), and the mixed chunk lasts until the last lane ends. Each lane has a fixed recipe gain, and the sum is scaled so the passage is as loud as its lanes are alone (gated RMS median), under a fixed peak ceiling, rather than averaged at `1 / speaker_count`. The `mix` record (`version: 2`, `method: "lane_recipe"`) keeps the recipe, its version, the gains/filters plan and the scale, so censorship rebuilds the same arithmetic over masked lanes. Earlier `version: 1` mixes (`aligned_fixed_average`, every lane at frame zero, `1 / speaker_count` weight) stay readable; a render re-mixes them from the same verified takes without new synthesis. Chapter loudness normalization follows composition and preserves the frame timeline.

Each simultaneous synchronization entry retains its source text once and adds `simultaneous_speakers`, `speaker_lanes`, and `mix`. Each lane includes `role_id`, `voice_id`, accepted-audio hash, request hash, validation key, relative `start_frame`/`end_frame` (the lane's placement in the mix; `end_frame - start_frame` is its own length), and chapter/book start/end frames. The enclosing entry ends where the last lane ends. `verification.json` carries each lane's full successful verification report; the combined entry records `method: "independently_verified_simultaneous_lanes"`. Mixture and chapter caches bind all performer assets, request identities, verification policy, audio hashes, and frame counts. Saved reference selection, including per-book voice aliases and recursive ancestor lookup, works the same way as for solo speech.

Canonical block coordinates are normalized Unicode code-point offsets, not offsets into the original EPUB DOM. `source.href` and optional `element_id` provide resource and coarse element references; the current output does not contain DOM ranges, EPUB CFIs, or SMIL media overlays. Reliable synchronization to the original ebook therefore requires a verified mapping back to the exact EPUB identified by `book.id`. In particular, EPUB CFI character offsets count UTF-16 code units, which differ from these code-point offsets for supplementary characters. See the [W3C EPUB CFI character-offset definition](https://w3c.github.io/epub-specs/epub33/epubcfi/#character-offset).

## Optional audio censorship audit

Censorship is an output transformation, separate from analysis, synthesis, and speech acceptance. The source script and approved spoken text retain the complete words. A configured whole-word match in original source text is projected through the existing source-to-spoken mapping; it is never selected by a fuzzy match against the ASR transcript. Masking keeps the original PCM frame count and applies independently to simultaneous speaker lanes before mixing. Chapter edge trimming is determined from the original audio before masking, so newly silenced edges do not shorten the timeline.

When enabled, each spoken synchronization entry has `censorship` with `version: 1`, a canonical `policy`, and `lanes`. Each lane contains `voice_id`, its complete `audit`, and `chapter_masks`. The audit binds `text_sha256` (exact UTF-8 approved spoken clip text), `audio_sha256` (original accepted audio), `sample_rate`, `frames`, and `policy`; its `status` must be `complete`. It includes an explicit `targets` list, including when empty. Each target has exact `text`, Unicode code-point `start`/`end` in the approved spoken clip, and `normalized` identifying the configured original-source term. Approved respellings can make `text` differ from that original term. The enclosing chunk's existing source mapping retains canonical EPUB source coordinates.

Audit `masks` correspond one-to-one with the targets. Each mask records `source_start`, `source_end`, `target`, `normalized`, `method`, `word_start_frame`, `word_end_frame`, `preserved_frames`, `mute_start_frame`, `silence_start_frame`, `silence_end_frame`, `mute_end_frame`, `fade_out_frames`, and `fade_in_frames`. Despite their names, mask `source_start`/`source_end` are the target's approved spoken-clip offsets; they are not canonical source-block offsets. All audit frame positions refer to the original, untrimmed accepted clip and use exclusive ends. Full silence covers `silence_start_frame` through `silence_end_frame`; the fades occupy the surrounding mute interval. Nonempty masks are bound by `masks_sha256`.

Methods distinguish `asr_word_timestamps` from `mlx_whisper_attention_dtw`, followed by `:exact_transcript` or `:unique_context` to identify the text-to-timing mapping. These records describe estimated word alignment, not certified phoneme boundaries. Target durations below 20 milliseconds are unusable. Ambiguous or unusable timings require separate alignment or block composition; they do not invalidate or regenerate accepted speech. Forced alignment additionally requires independent ASR evidence of complete known-text lexical coverage, allowing case, punctuation, and word-spacing differences. Missing or different words after the saved audio-only recognition check block alignment rather than imposing nonexistent words on neighboring audio. An empty target list requires no new alignment.

Each `chapter_masks` item carries the target's `source_start`/`source_end` and `chapter_start_frame`/`chapter_end_frame` after original edge trimming. Book publication adds `book_start_frame`/`book_end_frame`. These frame intervals cover the fade/silence envelope, while the audit retains its precise subintervals. Ordinary chapter/paragraph synchronization precision is unchanged. Original verification continues to describe the uncensored recording; no new claim of ordinary speech acceptance is made for the censored derivative. Censorship policy participates in chapter composition and publication identity only, leaving accepted speech and reference-voice identities reusable.

## Optional expressive performance sidecar

`performance-plan.json` is separate from the canonical analysis bundle. Its format is `epub-tts-performance-plan`, version `1`, with `book_id`, `source_fingerprint`, selected one-based `chapters`, `status` (`pending` or `complete`), `segments` keyed by canonical segment ID, and `provenance`. Provenance binds selected script rows and the cast by SHA256, plus planner, provider, and prompt versions. A pending or mismatched plan cannot render. Each selected row must have a record, including an explicit empty control list when no change is justified.

Each segment record has `version: 1`, `text_sha256` (SHA256 of its exact UTF-8 approved spoken text), and `controls`. Coordinates count Unicode code points in `build_spoken(row)`, after approved spelling replacements and bracket omissions. They are not canonical-source offsets. Render chunks project these controls while retaining their existing source mapping.

| Control | Fields and meaning |
| --- | --- |
| `delivery` | `start`, `end`, exact `text`, `tag`, `direction`. Tags: `style`, `whisper`, `emphasis`, `soft`, `fast`, `slow`, `stress`, `forceful`. `style` requires a plain direction; named tags specify the execution. |
| `pronunciation` | `start`, `end`, exact `text`, and either `alphabet: "cmu_arpabet"` with validated `phonemes`, or `alphabet: "respelling"` with a plain single-word `replacement` (hyphens allowed). Syntax validation does not establish pronunciation correctness. |
| `pause` | `offset`, `duration_ms` from 100 through 5000. Drama 3 interprets this as an approximate duration hint. |
| `vocalization` | `offset`, `sound`: `sigh`, `laugh`, `chuckle`, `breath`, `gasp`, `sob`, `cough`, `throat_clear`, `groan`, `pant`, or `yawn`. Inline only; no standalone event clips. Drama 3 receives them as its documented third-person point tags (`[sighs]`, `[laughs]`, `[clears throat]`, ...). |

Optional `evidence` contains exact `{block_id, quote}` source citations; optional `reason` explains the decision. Automatic planning validates those quotations and performs an independent remove-only review. Its current proposals cover delivery and explicitly evidenced internal pauses. It does not guess phonemes or invent vocalizations. Style ranges cannot overlap each other, and paired-tag ranges (whisper, emphasis, soft, fast, slow, stress, forceful) cannot overlap each other; a paired tag may be wholly inside a style range, so an emphasized word can sit inside a mid-line delivery change. Pronunciation ranges cannot overlap each other or cross a delivery boundary. A pronunciation may be wholly inside a delivery span. Event offsets cannot be inside a pronunciation replacement.

The renderer keeps model markup out of source and `spoken_text`. Its adapter compiles validated controls to engine input; expected lexical speech remains the approved spoken text. Full controls and compiler audits remain in request and take provenance. Accepted-audio identity uses the resulting model input, voice conditioning, sampling and seed, so an unchanged effective input remains reusable even when new planning metadata is present. Evidence-only changes do not invalidate speech. Source synchronization uses actual assembled frames, and paragraph precision is reported honestly when finer timing is unavailable.

Engine support is explicit. Current Drama 3 adapters support the controls above; freeform style reset and pause duration remain approximate. Standalone events, language switching, and native continuation/infilling are unsupported. See [chapter comparison](RENDERER.md#compare-legacy-and-expressive-chapter-generation) for the opt-in evaluation workflow and recovery limits.

## Book pronunciation registry

`pronunciations.json` is a mutable per-book sidecar, outside canonical bundle checksums. Its object has `format: "epub-tts-pronunciations"`, `version: 1`, `book_id`, `source_fingerprint`, and `entries`. An optional `discovery` marker binds the completed discovery version, source fingerprint, and cast fingerprint; an interrupted scan does not mark itself complete. Candidate requests use the ordinary validated request cache.

Each entry contains `id` (`pron_` plus SHA256 of the exact UTF-8 word), `word`, `status` (`pending`, `confirmed`, or `ignored`), `kind` (`name`, `place`, `invented`, `foreign`, `ambiguous`, or `other`), a brief `reason`, and `evidence` with exact `{block_id, quote}` citations into its owning book. Only confirmed entries contain `pronunciation`, shaped as `{"alphabet":"respelling","value":"Quarm"}` or `{"alphabet":"cmu_arpabet","value":"K W AO1 R M"}`. Legacy pending entries may contain a CMU `proposal`; it never affects synthesis and is not acoustic verification. Analysis no longer discovers candidates or generates proposals. Explicit confirmation saves the chosen pronunciation; an ignored entry selects normal engine pronunciation and shadows an inherited correction.

An optional `review_requested: true` entry extension records explicit manual intent, preserving a pending word through dictionary filtering and rediscovery. If present it must be exactly `true`; absence retains automatic-candidate semantics. Legacy manual-selection reasons are recognized on read. The field propagates through effective capitalization families and local proposal checkpoints without rewriting ancestor files. Updated readers accept registries with or without it; older releases whose v1 validators reject unknown fields need updating before reading newly edited registries.

Legacy discovery policy version 3, CMU proposal version 2, and display-only estimate sidecars may remain stored. Estimate `proposal_policy` contains the proposal version and dictionary hash; it never changes drafts, proposals, or confirmed choices. These fields do not trigger discovery, suggestions, or estimate generation during analysis or manual editing.

Effective lookup rereads the validated continuation chain and groups ordinary capitalization variants. The closest confirmed or ignored choice wins for the family; pending entries are considered only when no explicit decision exists. A local pending family without a proposal can reuse the nearest ancestor's pending proposal. Inherited entries and proposals are not copied into descendant files during lookup. Thus later parent decisions remain visible without reanalysis, while a descendant override never changes the parent. Exact case variants retain distinct v1 IDs and evidence on disk; no migration is required. The effective view adds `variants` containing actual current-source spellings, plus `origin_word` when the displayed spelling differs from its owning record. Runtime provenance also includes the owning directory, whether a decision was inherited, and `proposal_origin_directory` when a proposal exists; these lookup fields are not stored in the registry. Exact legacy lookup remains available internally with `group_cases=False`.

Grouping uses lowercase equality, never fuzzy or phonetic similarity; distinct typography and possessives remain separate. Conservative guards preserve known pronunciation-changing capitonyms and short uppercase initialisms. Conflicting explicit choices at the nearest explicit level remain separate with restricted `variants` and `case_conflict: true`; unclaimed forms remain pending instead of inheriting an arbitrary choice. Pending proposal differences alone do not split a family. A deliberate set/ignore/reset resolves the whole family atomically in the current book with valid local evidence, preserving ancestor files.

The renderer projects each applicable confirmed source word to the approved spoken span and merges it with any explicit performance record. Identical pronunciation controls deduplicate; conflicts or ambiguous source mappings fail. CMU values compile to native phoneme tokens, and readable respellings replace only the synthesis input span. Both retain canonical expected text and source coordinates. Only affected synthesis inputs acquire different audio identities; voice references stay unchanged.

## Compact name annotations and scoped choices

These are legacy persisted formats. Analysis and the pronunciation UI do not generate annotations. Existing scoped rules retain their validation and never widen into spelling-based rules when annotations are missing. The future per-word name/JEV workflow is not implemented.

`name-script.json` is an explicit, mutable derived sidecar outside manifest checksums.
It has `format: "epub-tts-name-script"`, `version: 1`, `binding`, `ids`, `names`,
`windows`, and `status: "pending" | "ready"`. Binding hashes canonical source and
the published character identity/aliases/description/evidence table, not voice
profiles. `ids` is an append-only list of character IDs; index zero maps to N1.
Removed identities remain reserved. Active `names` map numeric labels to those
character records. Numeric labels are book-local presentation, never series identity.

Each window contains exact `block_id`, source `start`/`end`, annotated `text`, and
`unresolved` candidate indexes. Candidates are re-derived in source order from
whole lexical alias words, without deciding their meaning by capitalization.
`(N17:Ally)` wraps one complete alias word. Literal parentheses and backslashes
are escaped with backslash; unknown escapes, malformed/nested markers, unknown
IDs, non-alias words, partial words, altered unwrapped text and incomplete ready
coverage are rejected. Unmarked candidates are explicitly classified ordinary
uses; unresolved indexes cannot also be marked. Persisted windows use compact
text, not a redundant span object per mention. Validated runtime parsing derives
original Unicode-code-point offsets for the frozen render snapshot.

`scoped-pronunciations.json` has `format: "epub-tts-scoped-pronunciations"`,
`version: 1`, owning `book_id`, `source_fingerprint`, `entries`, and `migrated`.
Each entry retains the legacy word/status/kind/reason/evidence and optional
proposal/pronunciation/manual-review fields, with an additional `scope`:
`{"class":"special"}` or
`{"class":"name","character_id":"...","namespace":["series","..."]}`
(namespace is `["book", book_id]` without series identity).
Entry `id` is the JSON fingerprint of `[scope, exact_word]`. Capitalization
grouping happens within one scope; contextual name groups can share variants
because their referent is already identified. Different entities never merge.

Every owner file is validated against its own source during inheritance. Scoped
name rules inherit only for the actual stable series character identity, never
by numeric label, spelling or voice. Mentions never inherit. Pending descendants
do not shadow explicit ancestor choices. Marked names select their name rule or
engine default; ordinary occurrences select a Special rule or default. Existing
legacy controls remain compatible outside explicit migration/activation.

Migration records contain `word` and a `family` array matching the legacy
`case_key` (for example `["ally"]`, `["polish","capital"]`, or
`["us","initialism","US"]`). The closest migration suppresses global choices
from its own book or older ancestors only. Records persist after scoped reset
so a retired global override cannot reappear. Legacy registry IDs/files remain
unchanged. Preview receipts and draft/queue state are namespaced by scope hash.

The renderer compiles resolved source mentions through existing normalization
mapping into pronunciation controls. Wrappers never modify canonical script
text, spoken-text expectations, chunk IDs, or source ranges; remote workers
receive the existing validated performance controls, not marker-bearing text.
Only changed effective synthesis inputs invalidate speech caches. Missing,
stale or unresolved annotation evidence blocks dependent overrides, never
authorizes global substitution or an annotation-model call during synthesis.
