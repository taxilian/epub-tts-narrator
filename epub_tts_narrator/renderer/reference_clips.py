"""Several clips of one designed voice, each kept as its own file.

Drama 3 clones a voice more closely from more reference speech (its technical
report: speaker similarity 0.605 from one clip, 0.633 from three), and Fish
recommends two or three clips of 15–20 seconds. Drama 3 was trained both on
several clips joined into one reference and on separate reference blocks
(Appendix A, Figure 8). The voice store keeps every clip as its own file with
the script it read, and rendering sends each as its own reference
(``reference_parts``). Nothing is joined: a voice the cast tool says has three
clips has three files.

Casting and automatic voice creation ask the voice designer for the first clip
as before (the voice's audition script), then for up to two more clips of the
same voice speaking other book excerpts by the same character, or, when the
book has too few, scripts the text model wrote in that character's style while
the auditions were prepared (``audition_scripts``). Every clip is
verified like any reference (a clip with background noise fails, see
``reference_levels``), and each is brought to the quietest clip's speech level
(a clip that needs it is kept as its own level-matched file) and passes the
hard acoustic gates again at that level. The voice's report records
``basis: verified_clips`` and each clip's audio checksum and take request.

Every designer but Drama 3 keeps one voice across several scripts:
Gemini one hosted voice per creation request, ElevenLabs the chosen preview
saved as a temporary voice that speaks the other clips and is deleted once
they are made (``release_clip_voice``), and a local designer
(``local_designers``) carries on from the first clip's recording. Drama 3 would design a new
voice for each clip, so its voices keep one clip. A character without enough clean book
speech and no prepared invented scripts keeps fewer clips. An extra clip that fails verification is left out.
Once the hosted voice is deleted (an interrupted creation),
missing clips cannot come from the same voice, so creation starts again with a
fresh voice (``FreshVoiceRequired``).

Voices saved before clips were kept apart hold one joined recording
(``basis: joined_verified_clips``); ``clip_split`` keeps their clips as files.
"""

from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
import wave

from .audio_naming import descriptive_audio_filename
from .common import digest, read_json
from .local_designers import SPECS as LOCAL_DESIGNERS
from .workflow import ProviderAccountRefused, RenderBlocked, SpeechVerificationFailed, verified_take


PAUSE_SECONDS = 0.5  # the pause older voices' joined recordings put between clips (``clip_split``)
JOINED_BASIS = "joined_verified_clips"  # an older voice's one joined recording
CLIPS_BASIS = "verified_clips"  # a voice kept as its clips, each verified and kept as its own file


class FreshVoiceRequired(RenderBlocked):
    """The hosted voice that spoke the first clips is gone; another clip cannot match them."""


SEVERAL_CLIP_DESIGNERS = {"gemini_voice_design", "elevenlabs_voice_design",
                          *(spec.engine for spec in LOCAL_DESIGNERS.values())}


def keeps_one_voice(designer_identity):
    """Whether this designer keeps one voice across several scripts in one creation."""
    return isinstance(designer_identity, dict) and designer_identity.get("engine") in SEVERAL_CLIP_DESIGNERS


def plan_scripts(config, designer_identity, bundle, voice_id, canonical_id, first_source, chosen=()):
    """The extra clips' scripts for one creation request, as ``[{"text", "source"}]``.

    The count is the voice's own casting choice (``voice_clip_counts``), else
    ``casting.reference_clips``. Empty when that count is one clip, the designer cannot keep one voice,
    there is no book to choose from, or the character has neither more suitable
    speech nor prepared invented scripts. ``chosen``: a person's scripts for clips 2 and on (cast ``s``),
    used first.
    """
    if not keeps_one_voice(designer_identity):
        return []
    return planned_scripts(config, bundle, voice_id, canonical_id, first_source, chosen)


def planned_scripts(config, bundle, voice_id, canonical_id, first_source, chosen=()):
    """``plan_scripts`` for a designer that keeps one voice: what the next generation's extra clips read."""
    if not isinstance(bundle, dict) or not {"cast", "chapters"} <= set(bundle):
        return []
    from .voice_clip_counts import clip_choice
    wanted = clip_choice(bundle, config, voice_id, canonical_id=canonical_id)[0] - 1
    if wanted < 1:
        return []
    picked = [{"text": text, "source": {"kind": "user"}} for text in list(chosen)[:wanted]]
    if len(picked) == wanted:
        return picked
    from .samples import prepared_extra_samples, select_extra_samples
    present = next((voice["id"] for voice in bundle["cast"]["voices"]
                    if canonical_id(voice["id"]) == canonical_id(voice_id)), None)
    if present is None:
        return picked
    exclude = (first_source or {}).get("segment_ids", []) if isinstance(first_source, dict) else []
    samples = select_extra_samples(bundle, present, canonical_id=canonical_id,
                                   exclude_segments=exclude, count=wanted)
    # Book speech first; invented scripts prepared with the auditions fill the rest.
    samples += prepared_extra_samples(bundle, present, canonical_id=canonical_id, count=wanted)
    taken = {item["text"] for item in picked}
    for sample in samples:
        if len(picked) == wanted:
            break
        if sample["reference_text"] not in taken:
            taken.add(sample["reference_text"])
            picked.append({"text": sample["reference_text"], "source": deepcopy(sample["source"])})
    return picked


def _hosted_voice_removed(directory):
    return any((Path(directory) / name).exists() or (Path(directory) / name).is_symlink()
               for name in ("gemini-voice-cleanup.json", "gemini-voice-cleanup-request.json",
                            "elevenlabs-voice-cleanup.json"))


def _generator(designer, prompt, text, directory, label, first=None):
    """Speak ``text`` in the creation folder (where the hosted voice lives), then hand the take over.

    The hosted voice is keyed by the folder a take is written to, so every clip
    is first written beside the first clip's takes. A designer with
    ``speak_clip`` (ElevenLabs, the local designers) is told which first clip it continues.
    """
    from .voice_bindings import design_voice

    def generate(path, seed):
        staged = Path(directory) / descriptive_audio_filename("reference-clip-take", label, f"seed-{seed}",
                                                              suffix=".wav")
        staged.unlink(missing_ok=True)  # This creation's own leftover from an interrupted attempt.
        speak = getattr(designer, "speak_clip", None)
        if callable(speak):
            metadata = speak(prompt, text, staged, seed=seed, first=first)
        else:
            metadata = design_voice(designer, prompt, text, staged, seed=seed)
        os.replace(staged, path)
        return metadata
    return generate


def _release(release, directory, notify):
    """Delete a designer's temporary clip voice; a failure is reported, never fatal."""
    if not callable(release):
        return
    try:
        released = release(directory)
    except Exception as exc:
        notify(f"  Warning: the temporary voice used for reference clips was not deleted: {exc}")
        return
    if released:
        notify("  Deleted the temporary voice used for reference clips; the recording stays local.")


def add_clips(first_wav, first_accepted, scripts, *, designer, prompt, directory, request, verifier, config,
              label, notify=print):
    """The joined reference for this creation, or the first clip alone.

    Returns ``(wav, accepted, clips)``: the recording and acceptance record to
    publish, and the clip provenance for the voice's creation metadata (empty
    when only the first clip is used).
    """
    directory = Path(directory)
    # A clip's words are the script it was asked to read, never what the recognizer heard.
    clips = [{"index": 1, "wav": Path(first_wav), "accepted": first_accepted, "text": request["text"],
              "source": request.get("sample_source")}]
    removed = _hosted_voice_removed(directory)
    missing = [index for index in range(2, len(scripts) + 2)
               if not (directory / f"clip-{index}" / "accepted.json").is_file()]
    speaks_clips = callable(getattr(designer, "speak_clip", None))
    check = getattr(designer, "check_clip_voice", None)
    if missing and not removed and callable(check):
        try:
            check()
        except RenderBlocked:
            raise
        except Exception as exc:
            notify(f"  Only one reference clip for {request['voice_id']}: {exc}")
            scripts = []
    release = getattr(designer, "release_clip_voice", None)
    # What a designer continues the voice from: its own record of the first clip, that recording and its words.
    first = {**(first_accepted.get("engine_metadata") or {}), "audio": str(first_wav), "text": request["text"]}
    try:
        for index, script in enumerate(scripts, 2):
            clip_directory = directory / f"clip-{index}"
            if removed and not (clip_directory / "accepted.json").is_file():
                raise FreshVoiceRequired("The temporary hosted voice that spoke this voice's first reference clip "
                                         "was removed before its other clips were made")
            clip_request = dict(request, clip=index, text=script["text"], sample_source=script["source"])
            notify(f"  Reference clip {index} of {len(scripts) + 1} for {request['voice_id']}")
            try:
                wav, accepted = verified_take(
                    script["text"], _generator(designer, prompt, script["text"], directory,
                                               f"{label}-clip-{index}", first),
                    clip_directory, clip_request, verifier, config, notify=notify, purpose="reference")
            except SpeechVerificationFailed:
                notify(f"  Reference clip {index} failed verification; the voice is saved without it.")
                continue
            except RenderBlocked as exc:
                # A provider refusal (permissions, quota) would refuse every further clip
                # too; the first clip stays a complete voice.
                if isinstance(exc, FreshVoiceRequired) or not (
                        speaks_clips or isinstance(exc, ProviderAccountRefused)):
                    raise
                notify(f"  Reference clip {index} could not be made, so the voice keeps the clips "
                       f"it has: {exc}")
                break
            if accepted.get("engine_metadata", {}).get("description_applied") is not True:
                raise RenderBlocked("Saved reference clip has no evidence that the voice description was applied")
            clips.append({"index": index, "wav": Path(wav), "accepted": accepted,
                          "text": script["text"], "source": script["source"]})
    except Exception:
        _release(release, directory, notify)
        raise
    # Not on an interruption: rerunning reuses the temporary voice for the missing clips.
    _release(release, directory, notify)
    if len(clips) == 1:
        return [{"audio": Path(first_wav), "text": request["text"]}], first_accepted, []
    from .stored_audio import audio_hash
    hashes = [audio_hash(clip["wav"]) for clip in clips]
    # Each clip is a separate request (an ElevenLabs voice's first clip is quieter than its others):
    # each is brought to the quietest one's speech level, so the voice keeps one level. A clip that
    # needs a gain is kept as its own level-matched file beside its take; nothing is ever joined.
    from .reference_levels import clip_gains
    gains = clip_gains([clip["wav"] for clip in clips])
    from .quality import acoustic_check
    recording, checked = [], []
    for clip, gain, checksum in zip(clips, gains, hashes):
        path = Path(clip["wav"]) if not gain else level_matched(clip["wav"], gain, label, clip["index"])
        try:
            metrics, reasons = acoustic_check(path, config.get("quality"))
        except (OSError, EOFError, ValueError, wave.Error) as exc:
            metrics, reasons = {}, [f"invalid_audio: {exc}"]
        if reasons:
            if clip["index"] == 1:
                notify("  The first reference clip failed an audio check at the matched level ("
                       + ", ".join(reasons) + "); the voice is saved with its first clip as made.")
                return [{"audio": Path(first_wav), "text": request["text"]}], first_accepted, []
            notify(f"  Reference clip {clip['index']} failed an audio check at the matched level ("
                   + ", ".join(reasons) + "); the voice is saved without it.")
            continue
        recording.append({"audio": path, "text": clip["text"]})
        checked.append((clip, gain, checksum, metrics))
    if len(recording) == 1:
        return [{"audio": Path(first_wav), "text": request["text"]}], first_accepted, []
    provenance = [{"index": clip["index"], "reference_text": clip["text"], "audio_sha256": checksum,
                   "request_hash": clip["accepted"].get("request_hash"), "gain_db": gain,
                   **({"sample_source": deepcopy(clip["source"])} if clip["source"] is not None else {})}
                  for clip, gain, checksum, _metrics in checked]
    report = {"passed": True, "purpose": "reference", "basis": CLIPS_BASIS, "reasons": [],
              "clips": [{"index": clip["index"], "audio_sha256": checksum, "metrics": metrics,
                         "request_hash": clip["accepted"].get("request_hash"), "gain_db": gain}
                        for clip, gain, checksum, metrics in checked]}
    accepted = {"report": report, "seed": clips[0]["accepted"].get("seed"),
                "request_hash": digest({"clips": [item["request_hash"] for item in report["clips"]]}),
                "engine_metadata": {**clips[0]["accepted"].get("engine_metadata", {}),
                                    "reference_clips": len(recording)}}
    return recording, accepted, provenance


def level_matched(path, gain_db, label, index):
    """A clip brought ``gain_db`` (attenuation) toward the voice's other clips, kept beside its take as FLAC."""
    from .reference_levels import read_samples, scaled, write_wav
    from .stored_audio import audio_present, store_quietly
    samples, rate = read_samples(path)
    target = Path(path).parent / descriptive_audio_filename(
        "level-matched-reference-clip", label, f"clip-{index}", f"{gain_db:+.2f}-db".replace(".", "-"), suffix=".wav")
    if not audio_present(target):
        staged = target.with_name(f".{target.stem}-in-progress.wav")
        write_wav(staged, scaled(samples, gain_db), rate)
        os.replace(staged, target)
        store_quietly(target)  # kept as its exact FLAC, like every take
    return target


def sample_text(accepted, script):
    """The words a saved sample of one recording is sent to Drama 3 with: the script it was asked to read.

    Never what the recognizer heard: a transcript spells the book's names its
    own way ("Theodame" for Thedeim), and Drama 3 would take that spelling as
    how the voice says the name. A voice of several clips keeps each clip's
    script with that clip (``reference_parts``).
    """
    return script


def creation_metadata(clips):
    """Fields recording where a voice's clips came from in its creation metadata (empty for one clip)."""
    if not clips:
        return {}
    from .sample_scripts import VERSION
    return {"reference_clips": clips,
            "reference_clips_sha256": digest([clip["audio_sha256"] for clip in clips]),
            # Each clip's ``reference_text`` is the script it read (``sample_scripts``).
            "sample_script": {"version": VERSION}}


def recheck(path, reference_text, verification, verifier, policy):
    """A saved recording's report under the current settings.

    An older joined reference (``basis: joined_verified_clips``) passes the
    current acoustic gates and keeps its clips' verification evidence; its words
    were verified clip by clip and are not transcribed again. So does a sample a
    person accepted although it failed verification, and a person's own
    recording. Any other recording
    is verified in full.
    """
    # A person's choice of a sample that failed its word check (casting ``accept_rejected``)
    # stays their choice: like a joined reference, only the acoustic gates apply again.
    from .recorded_voices import METHOD as RECORDED
    chosen = (isinstance(verification, dict) and verification.get("ordinary_verification_passed") is False
              and verification.get("text_confirmation_method") in ("manual_casting_acceptance", RECORDED))
    if isinstance(verification, dict) and (verification.get("basis") == JOINED_BASIS or chosen):
        from .quality import acoustic_check
        metrics, reasons = acoustic_check(path, policy)
        return {**verification, "passed": not reasons, "reasons": reasons, "metrics": metrics}
    from .quality import validate_audio
    return validate_audio(path, reference_text, verifier, policy, purpose="reference")


def recheck_voice(voice, verifier, policy, *, verification=None):
    """A saved voice's report under the current settings: its one recording (``recheck``), or each of its
    clips, whose words were verified when it was made, through the current acoustic gates."""
    from .reference_parts import clips as voice_clips
    from .stored_audio import materialize
    verification = voice.get("verification") if verification is None else verification
    parts = voice_clips(voice)
    if len(parts) == 1:
        with materialize(parts[0]["reference_audio"]) as recording:
            return recheck(recording, parts[0]["reference_text"], verification, verifier, policy)
    from .quality import acoustic_check
    report = deepcopy(verification) if isinstance(verification, dict) else {}
    reasons, checked = [], []
    for number, part in enumerate(parts, 1):
        with materialize(part["reference_audio"]) as recording:
            metrics, failed = acoustic_check(recording, policy)
        checked.append({"index": number, "audio_sha256": part["reference_sha256"], "metrics": metrics,
                        "reasons": failed})
        reasons += [f"clip {number}: {reason}" for reason in failed]
    report.update(passed=not reasons, reasons=reasons, basis=CLIPS_BASIS, purpose="reference", checked_clips=checked)
    return report


def clip_count(voice):
    """How many clip files a saved voice has (1 for a voice of one recording)."""
    from .reference_parts import clip_count as files
    return files(voice or {})


def clip_summary(voice, config):
    """One line saying how many clips a new voice kept, and whether that is fewer than it could have."""
    count = clip_count(voice)
    line = f"{count} reference clip{'s' if count != 1 else ''}"
    wanted = (config.get("casting") or {}).get("reference_clips", 3)
    designer = ((voice or {}).get("creation") or {}).get("designer")
    if keeps_one_voice(designer) and count < wanted:
        line += (f" (fewer than the {wanted} requested: the character has too little speech, or a clip "
                 "failed its check; the notes above say which)")
    return line
