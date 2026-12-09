# Drama 3 sampling: what we know

Findings on temperature, top-p and top-k for Drama 3, gathered from four investigations (2026-11-05 to 2026-11-26) and the commits that came out of them. Read this before you describe, change or test sampling. Add new measurements here.

## The short version

- **0.7 / 0.7 / 30 is not "Fish's default" without qualification.** It is the setting from Fish's evaluation and the default in its code and inference docs. Fish's own production benchmark, its training rollouts, its newer serving guidance and every maintained port use hotter settings, with no top-k cap on the main token.
- Our measurements agree with the hotter direction where we have them:
  - **Silence stalls:** 0.7 / 0.7 / 30 stalled far more often than the model card's settings or the open main-token rule.
  - **Verification:** dialogue at 0.95 / 0.8 cost nothing in first-attempt acceptance.
- **Temperature is not a fix for history echo.** At 1.0, takes echoed as often as at 0.7.
- **For accents, a direction mattered far more than sampling.** That test used lines with no delivery direction. How sampling interacts with an accent tag followed by delivery tags is untested.
- **Sampling is part of a take's identity.** Changing `[engine]` re-renders every narration line in every book. Changing `[dialogue_sampling]` re-renders every character line. The main-token rule is the exception: it is not part of identity (see below).

## Settings in this project

| Setting | Values | Applies to |
|---|---|---|
| `[engine]` temperature / top_p / top_k | 0.7 / 0.7 / 30 | Narration, headings, mixed paragraphs; and `top_k`/`max_new_tokens` for everything |
| `[dialogue_sampling]` temperature / top_p (34729d2) | 0.95 / 0.8 in the user's config; the example TOML shows 0.95 / 0.7 | Requests in which every passage is a character's speech (`dialogue`, `thought`, `letter`) |
| `[narration_sampling] open_main_token` (bab9021) | on by default | Requests not under `[dialogue_sampling]`. Main token only, drawn at T 1.0, top-p 0.95, keeping the token that crosses top-p, no top-k cap, dropping p < 0.001. Codebook values keep `[engine]` sampling |

Mechanics worth knowing:

- **Main token.** Drama 3 draws each frame's main token (the stop token, or a semantic token) and then the residual codebook values.
  - The vendored sampler (`vendor/drama3-mlx/drama3_mlx/sampling.py`, `tower.py`) drops the token whose cumulative probability crosses top-p, and caps at top-k for both the main token and the codebooks.
  - Repetition-aware resampling redraws a semantic main token that repeats one of the last 16 frames, at T 1.0, top-p 0.95, top-k 30. It never redraws the stop token.
- **Where the open rule applies.** It runs only on single-request decoders: the local MLX loop, and `serve` workers that advertise `main_token_rules`.
  - Batched decoders (`concurrency` / `batch_rows` above 1), MLX-Audio and Runpod's CUDA engine draw as the vendored runtime does.
  - On 2026-12-07, no take in `runs/7tower5` or `runs/7tower6` recorded `engine_metadata.main_token`, and both Macs are configured at concurrency 8 (batched). Either those takes predate bab9021, or batched decoding never applies the rule. In that setup, narration has probably drawn its main token at 0.7 / 0.7 / 30 throughout.
- **What is part of a take's identity.** `[dialogue_sampling]` values are part of a request's engine identity. The main-token rule is recorded on the take but is not part of its identity.
- **Remote workers.** `serve` workers must echo the exact sampling they used, or the take is refused (`fish_http`). They never use their own configuration's sampling.

## What the sources say

| Source | Temperature / top-p / top-k | Context |
|---|---|---|
| [Drama 3 technical report](https://arxiv.org/html/2610.18010v2), evaluation (§5) | 0.7 / 0.7 / 30 | Quality evaluation; takes failing signal checks (silence, runaway length) were regenerated. After RL, 1.84% of first takes still failed (Table 4) |
| Same report, RL rollouts (§3.3) | 1.0, no top-p or top-k | The distribution the policy was tuned on |
| [Drama 3 model card](https://huggingface.co/fishaudio/drama-3), production benchmark | 1.0 / 0.9 / 30 | Fish's serving benchmark |
| [Fish inference docs](https://speech.fish.audio/inference/), fish-speech `sampling.py`, vendored drama3-mlx | 0.7 / 0.7 / 30 | Code defaults (may predate Drama 3's serving setup). `repetition_penalty` is ignored by Drama 3 |
| [SGLang-Omni Drama 3 cookbook](https://sgl-project.github.io/sglang-omni/cookbook/fishaudio_drama3.html) | 1.0 / 0.9, no main-token top-k | Warns that a top-k of 30 on the main token lets a stream fall silent; codebook heads keep 30 |
| fish-speech reference sampler (PR #1368, `--reference-sampling`) | 1.0 / 1.0 / none, epsilon 1e-3 on the main token | Fish's own opt-in sampler |
| [sglang-omni #2890](https://github.com/sgl-project/sglang-omni/pull/2890), [#2823](https://github.com/sgl-project/sglang-omni/issues/2823), [#2810](https://github.com/sgl-project/sglang-omni/pull/2810) | measured | Main-token cap 30: 20/80 collapses; uncapped (codebooks still at 30): 6–7/80, speaker similarity 64.35 → 63.86. 11/40 → 0/40 by removing the cap; 0.7 / 0.7 was worse (17/40). Keeping the crossing token: 47/56 → 56/56 clean finishes |
| [drama3-mlx README](https://github.com/Sogni-AI/drama3-mlx#sampling-stalls-at-fishs-sdk-defaults) | measured | Model-card line complete 14/24 at 0.7 / 0.7 / 30 vs 20/24 at 1.0 / 0.9 |
| [fish-speech #1356](https://github.com/fishaudio/fish-speech/issues/1356), [#1357](https://github.com/fishaudio/fish-speech/issues/1357) | measured | French: 14/104 broken at 0.7 / 0.7 vs 6–9/104 at 1.0 / 0.9. A stall is decided about 8–15 frames in |
| [mlx-audio #1074](https://github.com/Blaizzy/mlx-audio/pull/1074), [ComfyUI-Drama3](https://github.com/PedroMarinhoDev/ComfyUI-Drama3) | 1.0 / 0.9 / no main-token cap | Ports moved to the newer settings; ComfyUI says these are the Drama 3 Space's defaults |

## Our measurements

| When | What | Result |
|---|---|---|
| 2026-11-06 | History-echo replay: 16 real echo cases, 3 seeds, 48 takes per prompt | Correct takes: 6/48 at 0.7 and 7/48 at 1.0. Temperature does not fix echo; the streaming layout did (47/48). See RENDERER.md "History echo" |
| 2026-11-07 | Run-on probe (`batched-drama3-status.md` in the shared notes) | In stuck silence p(eos) ≈ 0.01–0.04 at rank 2–8, always cut by top-p 0.7. Run-on rate: 1.7% with no direction, 3.8% with a direction, 11.8% with an ellipsis, 47% with `[pause for N seconds]`. Stripping directions on prone lines: 34/90 → 16/90 silent |
| 2026-11-10 (34729d2) | Belgariad 1, 48 lines (24 narrator, 24 character), two seed sets, at 0.7 / 0.7, 0.8 / 0.8 and 0.95 / 0.8 | First-attempt acceptance 45–46/48 (character) and 46–47/48 (narrator) at every setting: no measurable verification cost at 0.95 |
| 2026-11-12 | Blind accent test, 11 sets: plain vs `[accent]` direction vs looser sampling (1.0 / 0.95), same seed, three-clip references | Accent direction chosen 9/11, looser sampling 2/11, plain 0/11. Lines had **no** delivery direction. Led to the per-voice accent cue |
| 2026-11-25 | About 56,000 takes since Nov 15 | Silent stops per sentence end: narration (0.7 / 0.7) 6.0%, dialogue (0.95 / 0.8) 2.6%. Voices range 0–12%. Different voices read each kind, so voice and setting cannot be separated |
| 2026-11-26 | Stalled takes by line length, all 9 books | Under 15 words: narration 0.6%, dialogue 0.8%. 15–40 words: 4.3% vs 2.5%. Over 40 words: 11.5% vs 4.7% |
| 2026-11-26 | A/B on 40 narration passages that had gone silent (5 voices, 2 seeds, 80 takes per setting). Main token only; codebooks at 0.7 / 0.7 / 30 throughout | Stalled takes: 27/80 at 0.7 / 0.7 / 30; 5/80 at 1.0 / 0.9 / 30; **0/80** with the open rule. Transcript coverage equal. Open-rule takes were about 7% shorter. Not listened to. Led to bab9021 |
| 2026-12-07 | Accent A/B (`scripts/accent_experiment.py`): Milla, book 3, lines whose accent tag is followed by delivery tags, at the line's own 0.95 / 0.8. Listened: 3 lines (plus 3 takes of a fourth), 3 seeds, both Macs, blind marks accent/none | Accent heard: line's own sampling 9/18 (no history), `[engine]` 0.7 / 0.7 / 30 9/17, model card 1.0 / 0.9 / 30 11/18: **sampling made no difference**. Neither did history in total (10/18), the Mac (50/88 vs 47/87) or book 1's reference (6/12). The tags did more: accent tag alone, delivery tags dropped 14/18; `[speaking with a strong … accent]` last 12/18; accent tag moved last 8/18. The line mattered most (screamed 4-word line 44/60, calm 11-word line 16/53). No comparison is significant at this size |
| 2026-12-07 | Accent follow-up: same voice, 5 more lines (4 seeds, this Mac only, 20 takes per variant) | Accent heard: no history 11/20, as sent with history 7/20, accent tag alone 14/20, strong accent last 12/20, strong accent alone 10/20, **strong accent last at the model card's 1.0 / 0.9 / 30: 8/20** (4 better, 8 worse than the same tags at 0.95 / 0.8): sampling still no help. Both runs together, accent tag alone vs no history on the same seed: 12 better, 4 worse (p ≈ 0.08); the strong wording gave nothing reliable. With history a line's takes tended to agree (0/4, 0/4, 0/4, 4/4 for its four lines with history), without history they were mixed: the heard turns may decide whether the accent is kept, untested |
| 2026-12-07 | Accent follow-up, history marked: each line's heard takes (first and latest of the voice in its chapter) marked accent/none | **The latest turn decided the line.** Four lines whose latest turn lacked the accent: 0/16 takes accented with history, 10/16 without (p ≈ 0.0001), even when the first turn had it (3 of the 4). The line whose latest turn had it: 4/4 with history, 1/4 without. The book's own accepted takes of the 8 marked lines: 0/8 accented. So within a chapter an unaccented take tends to make the next one unaccented, and an accented one keeps it: runs that start and stop mid-chapter. **Caveat:** marks were then only accent/none, and the user later heard that some "accent" takes were a faint Scandinavian accent and some a British one; the page now marks clear / faint / another accent / none, and the accent counts above need re-sorting |
| 2026-12-08 | Accent follow-up, marked clear / faint / another accent (British) / none: 10 lines, 4 seeds, 40 takes per variant (marks in `render-work/accent-experiment/Milla-follow-up/marks-2026-12-08.json`) | Right accent (clear + faint): as sent with history 8/40 (6 British); no history 23/40 (14 clear; 18 better, 3 worse than as sent on the same seed, p ≈ 0.0015); accent tag alone 27/40, strong accent last 21/40, strong accent alone 22/40, strong accent last at the model card's 1.0 / 0.9 / 30 20/40: **no tag wording or sampling differs reliably from plain no history** (accent tag alone vs no history 12 better, 8 worse, p ≈ 0.5). **History: two unaccented takes as history 0/40 on all 10 lines**; two short takes marked clear (2.1 s and 3.7 s) as history 15/40 with 9 British, the most of any variant (vs no history 6 better, 14 worse, p ≈ 0.12; vs unaccented history 15 better, 0 worse). As sent, a latest turn marked none or faint gave 0 of 24 takes with the accent; one marked British gave 3 British of 4; a 16 s take marked clear gave 4/4 clear. So history reliably passes on a missing or wrong accent but short accented takes do not pass on the right one. The book's own takes of these lines: 0 clear, 1 faint, 3 British, 6 none |
| 2026-12-08 | Local accent check (`scripts/accent_check.py`) on Milla's 346 marked takes, and three more history variants on the same 10 lines and 4 seeds, scored by the check only (not yet marked) | The check compares each take with windows of the voice's own reference of the take's length: an English-variety classifier's class distribution (it puts Milla's Scandinavian reference on "england" and her unaccented takes on "canada") and Whisper's non-English probability. At overlap ≥ 0.5 it keeps 77/80 clear, 37/66 faint, 29/34 British, 27/166 none (clear over none AUC 0.92; within a line Whisper alone 0.85); it does not tell British from Scandinavian (0.54; Whisper 0.76), and the reference itself scores no more foreign than the British takes. Kept by the check, of 40: no history 28, as sent 18, only the chapter's first take as history 19, the first reference clip (13.9 s, opened by the accent tag) as the only history 17, that clip then the latest take 16, unaccented takes as history 0. So by the check a long reference clip as history does not hold the accent better than no history; marks needed before relying on it. One voice only. |
| 2026-12-09 | The three new history variants marked (line 7 left unmarked, so 9 lines × 4 seeds = 36 each; marks in `render-work/accent-experiment/Milla-follow-up/marks-2026-12-09.json`) | Right accent (clear + faint) of 36, same lines: as sent 4, only the chapter's first take as history 11, the first reference clip (13.9 s, part of the cloning reference itself) as the only history 15 (0 British), that clip then the latest take 5, no history 22, accent tag alone 25. Paired by line and seed: the clip alone beats as sent (14 better, 3 worse, p ≈ 0.013) but not no history (5 better, 12 worse, p ≈ 0.14); adding the latest take after the clip undoes it (clip alone vs clip then latest 13 better, 3 worse, p ≈ 0.02); the first take alone beats as sent (7 better, 0 worse, p ≈ 0.016) but loses to no history (3 better, 14 worse, p ≈ 0.013). **No history variant beats no history; the latest turn decides, and even the voice's own reference audio as history does not hold the accent.** The clip helped on 2 lines (3, 4) and failed on most others. The local check on these 108 newly marked takes kept 18/18 clear, 5/13 faint, 6/7 British, 15/70 none — the same pattern as before (all marks: clear over none AUC 0.91, clear over British 0.54). |

## Open questions

- **Temperature or cut-off rule?** It is untested whether the open rule's gain comes from T 1.0 or from the cut-off rule. The planned runs would show it:
  - D: the rule at narration's 0.7.
  - E: the rule at dialogue's 0.95 / 0.8, on dialogue lines that had stalled.

  Neither has run.
- **Listening.** Nobody has listened to the open rule against the old draw for voice or pace.
- **Codebook sampling.** Residual codebooks are sampled at the request's top-p and top-k, which may trim timbre detail. A separate codebook sampling in our decode copy (never in vendor) is unbuilt and untested.
- **Batched decoders and the open rule.** If batched decoding never applies it, narration rendered at concurrency above 1 does not get the stall fix.
- **Accents.** Over two runs on 2026-12-07 sampling made no measurable difference to an accent tag followed by delivery tags, and "strong" wording none either (see the table). The accent tag alone kept it best. The latest history turn's accent decides the line's (see the table); whether a chosen accented take as history (`--accented-take`) keeps it is being tested. Takes drift two ways besides losing it: a faint, barely-there accent, and a British one. Marked four ways (2026-12-08), history passes on a missing, faint or British accent almost every time, while two short clear takes as history did worse than none. A local check (`scripts/accent_check.py`, 2026-12-08) finds a lost accent against the voice's own reference (clear over none AUC 0.92 on Milla) but not a wrong one; it needs marks on several voices with different accents (native and foreign) before its cut-off means anything. Marked (2026-12-09), a reference clip as history (alone 15/36, before the latest take 5/36) and the chapter's first take alone (11/36) all did worse than no history (22/36): no history arrangement tried holds the accent better than none. Untested: telling another accent from the voice's own locally (perhaps a local audio-language model, with Drama 3 stopped).

## How to talk about it

- Name the source with the numbers:
  - "Fish's evaluation and code defaults, 0.7 / 0.7 / 30"
  - "the model card's production benchmark, 1.0 / 0.9 / 30"
  - "the open main-token rule"

  Never "Fish's defaults" alone.
- Any sampling change re-renders the takes it touches. Measure it first: stall rate, verification acceptance and a listening check, on copies, with the local node off while a test holds the model.
