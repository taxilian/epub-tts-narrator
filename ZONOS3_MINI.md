# ZONOS3-Mini for changed voices

Can ZONOS3-Mini change a character's voice (older, ill, hoarse, growling) better than cloning with direction tags does? First test: 2026-12-26, `scripts/changed_voice_experiment.py`. Add later results here.

**Status: measured, not yet listened to. Not integrated.** The measurements cannot settle the question: no local check here says whether a listener hears an illness, or whether a Yorkshire accent survived.

## What it is

| Fact | Source |
|---|---|
| Released 2026-11-09. Weights Apache 2.0, code MIT | [model card](https://huggingface.co/Zyphra/ZONOS3-Mini), [repository](https://github.com/Zyphra/ZONOS3-Mini) |
| Runs on Apple Silicon through Zyphra's own MLX server, with its controls. The `mlx-audio` port does not expose the controls, so it cannot be used for this | [MLX server](https://github.com/Zyphra/ZONOS3-Mini/blob/main/servers/mlx/README.md), [port's card](https://huggingface.co/mlx-community/ZONOS3-Mini) |
| Controls include age, pitch, intonation range, deep, husky, raspy, soft, whisper, pace, hesitation and seven English accents. Illness, drunkenness and monsters have none: they must be mixtures | [guide](https://github.com/Zyphra/ZONOS3-Mini/blob/main/docs/guide.md#steering-controls) |
| Age, pitch and texture work only from the 192-number speaker embedding of a clip, never from the clip itself, so the clip's own delivery is not copied | same guide |
| Zyphra's own likeness scores fall with the dose (its threshold is 0.8): age +1 0.82, age +2 0.69; raspy 2 0.85, raspy 4 0.64 | `assets/steering/studio_bundle_mect60k_x10.json` in the repository |

Measured on this Mac (M5 Max): 1.16 GB of files, at most 4.3 GB of model memory, 45 clips of 12 to 30 seconds in about a minute.

## The test

Five changed voices with an accepted clone: Garion (older), Simon (very old, frail), Aemond (hoarse), Wes Malcolm (growling, deep), 'Zakath (weak from poison).

1. ZONOS3-Mini spoke each clone's own script: unchanged, mild and strong, 3 seeds each.
2. Drama 3 spoke 2 book lines per character, 2 seeds, without history: from today's clone with the change tags (`today`), from the typical strong clip with the same tags (`new-tags`), and from that clip with only the accent tag (`new-alone`). Garion and Wes also from their base recording moved 2 and 4 semitones down, with the tags (`shifted`). 68 takes, none failed to generate.

Output, with the listening page: `dist-runs/changed-voice-experiment/zonos3-mini/` (not tracked).

## Measurements

Means of the Drama 3 lines, 4 takes per cell. 'Zakath's row leaves out one line and seed in every arm (3 takes), because its `today` take was broken: 31 seconds long, most of its words not recognised. Likeness is a WavLM speaker model's similarity to the base recording; roughness is harmonics-to-noise in dB (lower is rougher or breathier).

| Voice | Arm | Likeness | Pitch (Hz) | Roughness (dB) | Words per second |
|---|---|---|---|---|---|
| Garion, older | today | 0.96 | 103 | 10.7 | 4.4 |
| | new-tags | 0.91 | 83 | 8.1 | 4.6 |
| | new-alone | 0.93 | 95 | 9.6 | 4.7 |
| | shifted | 0.95 | 96 | 9.9 | 4.2 |
| Simon, frail | today | 0.93 | 120 | 14.4 | 1.5 |
| | new-tags | 0.91 | 103 | 10.8 | 1.8 |
| | new-alone | 0.89 | 107 | 12.7 | 2.1 |
| Aemond, hoarse | today | 0.93 | 101 | 11.0 | 2.4 |
| | new-tags | 0.91 | 100 | 8.8 | 3.0 |
| | new-alone | 0.92 | 108 | 9.3 | 3.8 |
| Wes, growl | today | 0.94 | 117 | 12.3 | 2.3 |
| | new-tags | 0.83 | 112 | 13.2 | 2.7 |
| | new-alone | 0.83 | 96 | 14.3 | 2.9 |
| | shifted | 0.74 | 108 | 10.1 | 2.1 |
| 'Zakath, weak | today | 0.96 | 72 | 13.7 | 1.5 |
| | new-tags | 0.95 | 81 | 15.7 | 1.6 |
| | new-alone | 0.94 | 84 | 14.3 | 2.0 |

What they suggest, at two lines and two seeds per voice (too few to call any difference reliable):

- **Some of the change reaches Drama 3.** With the new clip and the tags, Garion's lines are lower and rougher than today's, and Simon's and Aemond's rougher.
- **Wes loses the most likeness.** His new lines score 0.83, inside the range between *different* characters' base recordings (0.60 to 0.93). Moving his recording four semitones down scored lower still, 0.74. A growl should score lower, so this alone does not say he stopped being himself.
- **'Zakath gained nothing measurable.** His new lines are higher and clearer than today's, not weaker.
- **The slow pace comes mostly from the tags.** `new-alone` was the fastest arm for every voice.
- **Words are safe in both.** Apart from the broken take, the differences were names the recognizer spells its own way and "going to" heard as "gonna" in two `new-alone` takes.

## What the measurements cannot say

- **Accent.** `scripts/accent_check.py` scores Garion's Yorkshire, Simon's upper-class English, Aemond's Estuary and 'Zakath's Persian clones 0.98 to 1.00 against each other's recordings. It can show only a voice moving between American and English. On that, Wes's ZONOS3-Mini clips scored 0.83 to 0.99, against 0.99 for today's clone.
- **Whether the condition is heard**, and as the right one. That needs the page.
- **Likeness between arms** favours whatever changed least, so a lower score is not by itself worse.
- The doses are first guesses inside Zyphra's safe ranges, not tuned by ear. Only the strong clips were given to Drama 3.
- Lines were spoken without history. In a book, a voice also hears its own earlier takes.

## If listening favours it

It would be one more way to make a changed voice's reference clip, chosen in cast, never a replacement and never part of a render:

1. `workflow.derive_voice_take` keeps its verification and publication. Only the source of the take changes: a `method` beside today's clone, with the controls in its request, so they are part of the candidate's identity.
2. ZONOS3-Mini runs as a short-lived process in its own environment, since its packages must not enter `.venv-renderer`, and only while no other speech model is loaded.
3. Cast offers a few named changes with a strength, as `E` does for effects, and plays the result beside today's clone before it is accepted.
4. The change tags stay on every line (`line_cues`) unless listening shows `new-alone` is as good.

If listening does not favour it, keep today's way.
