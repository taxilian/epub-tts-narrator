# ZONOS3 for changed voices

How cast can make a character's changed voice (older, ill, hoarse, growling) with ZONOS3-Mini or ZONOS3-Small, and what is known about them. How to use it: [RENDERER.md](RENDERER.md#changing-voices-and-equipment-effects).

**Status (2026-12-26): built into cast.** ZONOS3-Mini made one voice through cast's own steps, on a copy of a book: Aemond's hoarse voice from his three clips (3 huskier, 2 raspier, 0.5 slower) in 9 seconds, all three clips passing the word check. No book lines have been rendered from it. The model also accepted every dial at both ends of its range and its tested range, every accent and every variation. The first test below ran it on five voices outside cast. Since then both models moved onto the local speech server (`renderer/local_designers.py`); neither has yet made a changed voice there. ZONOS3-Small has designed new voices on this Mac, not changed one.

## Which one

`g` on a changed voice offers Drama 3 (the clone with a direction), ZONOS3-Mini and ZONOS3-Small. Designers that only make a voice from a description (Gemini, ElevenLabs) are not offered: they cannot start from the main voice.

| | ZONOS3-Mini | ZONOS3-Small |
|---|---|---|
| How a change is asked for | 24 dials, an accent and how much tries vary | A written instruction |
| What it hears of the main voice | An embedding of every clip: who speaks, not how they spoke | One recording, the longest clip, with its delivery and its script |
| Good for | An exact, repeatable amount of age, pitch or huskiness; trying one step more | A performance or a condition no dial names |
| Weak at | Acting: moods are only pushes | Exact amounts; the same words may do more or less. Some takes hum, misread words or never end; they are refused and tried again |
| Memory | At most 4.3 GB (measured here) | About 42 GB (measured here, designing voices) |
| On a Mac | Zyphra's own MLX package | An unofficial MLX-Audio port, not in a release |

Either one hears the main voice's clips and reads the changed voice's own sample scripts (cast `s`) in that voice; only a changed voice with no script of its own reads what the main voice's recording reads. (Until 2026-12-26 both always read the main voice's scripts, which was a mistake.) Each clip's words are checked like any designed voice's. Drama 3 then clones the book's lines from those clips, still directed with the change on every line (`line_cues`).

## What ZONOS3-Mini is

| Fact | Source |
|---|---|
| Released 2026-11-09. Weights Apache 2.0, code MIT | [model card](https://huggingface.co/Zyphra/ZONOS3-Mini), [repository](https://github.com/Zyphra/ZONOS3-Mini) |
| Runs on Apple Silicon through Zyphra's own MLX package, with its controls. The `mlx-audio` port does not expose them | [MLX server](https://github.com/Zyphra/ZONOS3-Mini/blob/main/servers/mlx/README.md), [port's card](https://huggingface.co/mlx-community/ZONOS3-Mini) |
| Illness, drunkenness and monsters have no dial of their own: they must be mixtures | [guide](https://github.com/Zyphra/ZONOS3-Mini/blob/main/docs/guide.md#steering-controls) |
| Age, pitch and texture work only from the 192-number speaker embedding of a clip, never from the clip itself, so the clip's own delivery is not copied | same guide |
| Every dial stays at full strength for the whole clip. The guide describes fading mood and delivery after the first seconds (`steer_hold`), because a steady push can climb on a long line, but the released `steer.gguf` has no `steer_release` block and the engine refuses it | same guide, the file's metadata, and the first try from cast (2026-12-26) |
| Zyphra's own likeness scores fall with the dose (its threshold is 0.8): age +1 0.82, age +2 0.69; raspy 2 0.85, raspy 4 0.64 | `assets/steering/studio_bundle_mect60k_x10.json` in the repository |

The dials' ranges, tested ranges and effects (`zonos_voice.CONTROLS`) are Zyphra's, from that bundle. The hesitation dial stops at 16 of its 20, because words are dropped from there on.

Its clips can come out quieter than the main voice's (Aemond's by about 5 dB). They are kept as made, like every recording; rendering levels each line.

Measured on this Mac (M5 Max): 1.1 GB of model files, 45 clips of 12 to 30 seconds in about a minute.

## The first test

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

The measurements did not decide anything: a changed voice is judged by listening, which is why cast gives the dials to a person instead of choosing settings from scores like these.
