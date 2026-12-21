"""Several clips of one designed voice, joined into that voice's saved reference.

Drama 3 clones a voice more closely from more reference speech (its technical
report: speaker similarity 0.605 from one clip, 0.633 from three), and Fish
recommends two or three clips of 15–20 seconds. Drama 3 was trained both on
several clips joined into one reference and on separate reference blocks
(Appendix A, Figure 8). The voice store keeps the joined recording; rendering
sends its clips again as separate references, cut back out at the joining
pauses (``reference_parts``).

Casting and automatic voice creation ask the voice designer for the first clip
as before (the voice's audition script), then for up to two more clips of the
same voice speaking other book excerpts by the same character, or, when the
book has too few, scripts the text model wrote in that character's style while
the auditions were prepared (``audition_scripts``). Every clip is
verified like any reference (a clip with background noise fails, see
``reference_levels``), and the clips are joined in order with a short pause,
each brought to the quietest clip's speech level first. The joined recording passes the same hard acoustic gates as any take;
its words are the verified clips' words, so it is not transcribed again (a
long recording mostly measures the recognizer: invented closing words, other
spellings of names). Its report records ``basis: joined_verified_clips`` and
each clip's audio checksum and take request.

The Gemini and ElevenLabs designers keep one voice across several scripts:
Gemini one hosted voice per creation request, ElevenLabs the chosen preview
saved as a temporary voice that speaks the other clips and is deleted once
they are made (``release_clip_voice``). The local designer would design a new
voice for each clip, so its voices keep one clip. A character without enough clean book
speech and no prepared invented scripts keeps fewer clips. An extra clip that fails verification is left out,
and a joined recording that fails an acoustic gate leaves the first clip alone
as the reference. Once the hosted voice is deleted (an interrupted creation),
missing clips cannot come from the same voice, so creation starts again with a
fresh voice (``FreshVoiceRequired``).
"""

from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
import wave

from .audio_naming import descriptive_audio_filename
from .common import digest, read_json
from .workflow import RenderBlocked, SpeechVerificationFailed, verified_take


PAUSE_SECONDS = 0.5
JOINED_BASIS = "joined_verified_clips"


class FreshVoiceRequired(RenderBlocked):
    """The hosted voice that spoke the first clips is gone; another clip cannot match them."""


SEVERAL_CLIP_DESIGNERS = {"gemini_voice_design", "elevenlabs_voice_design"}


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
    ``speak_clip`` (ElevenLabs) is told which first clip it continues.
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


def join_wavs(paths, output, *, pause_seconds=PAUSE_SECONDS, gains_db=None):
    """Concatenate mono PCM WAVs of one format with silence between them (stdlib only).

    ``gains_db``: one gain per clip (``reference_levels.clip_gains``), applied before joining."""
    from .stored_audio import open_wave, stored_path
    params = None
    frames = []
    for path in paths:
        with open_wave(path) as source:  # a clip take may be kept as its exact FLAC
            current = source.getparams()
            if current.nchannels != 1:
                raise ValueError("Reference clips must be mono to be joined")
            if params is not None and (current.sampwidth, current.framerate) != (params.sampwidth, params.framerate):
                raise ValueError("Reference clips must share one sample format and rate to be joined")
            params = current
            data = source.readframes(source.getnframes())
            gain = (gains_db or [0.0] * len(paths))[len(frames)]
            if gain:
                if current.sampwidth != 2:
                    raise ValueError("Only 16-bit reference clips can be level-matched")
                from .reference_levels import scaled
                from array import array
                import sys
                samples = array("h")
                samples.frombytes(data)
                if sys.byteorder != "little":
                    samples.byteswap()
                samples = scaled(samples, gain)
                if sys.byteorder != "little":
                    samples.byteswap()
                data = samples.tobytes()
            frames.append(data)
    silence = b"\0" * (round(params.framerate * pause_seconds) * params.sampwidth)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    staged = output.with_name("." + output.name + ".partial")
    with wave.open(str(staged), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(params.sampwidth)
        target.setframerate(params.framerate)
        target.writeframes(silence.join(frames))
    os.replace(staged, output)
    stored_path(output).unlink(missing_ok=True)  # an older join kept as FLAC is replaced, never read instead
    return output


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
                                               f"{label}-clip-{index}", first_accepted.get("engine_metadata")),
                    clip_directory, clip_request, verifier, config, notify=notify, purpose="reference")
            except SpeechVerificationFailed:
                notify(f"  Reference clip {index} failed verification; the voice is saved without it.")
                continue
            except RenderBlocked as exc:
                # A provider refusal (permissions, quota) would refuse every further clip
                # too; the first clip stays a complete voice.
                if isinstance(exc, FreshVoiceRequired) or not speaks_clips:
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
        return first_wav, first_accepted, []
    joined_directory = directory / "joined"
    joined = joined_directory / descriptive_audio_filename(
        "joined-reference-source", label, f"{len(clips)}-clips", suffix=".wav")
    from .stored_audio import audio_hash, audio_present, store_quietly
    hashes = [audio_hash(clip["wav"]) for clip in clips]
    marker = joined.with_suffix(".json")
    from .reference_levels import VERSION as LEVELS_VERSION, clip_gains
    saved = read_json(marker) if marker.is_file() else {}
    if not (audio_present(joined) and saved.get("clips_sha256") == hashes and saved.get("levels_version") == LEVELS_VERSION):
        # Each clip is a separate request (an ElevenLabs voice's first clip is quieter than its others):
        # the clips are brought to the quietest one's speech level, so the reference keeps one level.
        gains = clip_gains([clip["wav"] for clip in clips])
        join_wavs([clip["wav"] for clip in clips], joined, gains_db=gains)
        from .common import write_json
        saved = {"clips_sha256": hashes, "pause_seconds": PAUSE_SECONDS, "levels_version": LEVELS_VERSION,
                 "gains_db": gains}
        write_json(marker, saved)
    store_quietly(joined)  # kept as its exact FLAC, like every take
    gains = saved["gains_db"]
    text = " ".join(clip["text"].strip() for clip in clips)
    # Every word was verified clip by clip, and joining only adds silence
    # between unchanged PCM; transcribing the long recording again mostly
    # measures the recognizer (invented closing words, other name spellings).
    # The joined recording still passes every hard acoustic gate.
    from .quality import acoustic_check
    try:
        metrics, reasons = acoustic_check(joined, config.get("quality"))
    except (OSError, EOFError, ValueError, wave.Error) as exc:
        metrics, reasons = {}, [f"invalid_audio: {exc}"]
    if reasons:
        notify("  The joined reference clips failed an audio check (" + ", ".join(reasons)
               + "); the voice is saved with its first clip only.")
        return first_wav, first_accepted, []
    provenance = [{"index": clip["index"], "reference_text": clip["text"], "audio_sha256": hashes[number],
                   "request_hash": clip["accepted"].get("request_hash"),
                   **({"sample_source": deepcopy(clip["source"])} if clip["source"] is not None else {})}
                  for number, clip in enumerate(clips)]
    joined_request = dict(request, text=text, joined_clips=hashes, joined_pause_seconds=PAUSE_SECONDS,
                          joined_gains_db=gains)
    joined_request.pop("sample_source", None)
    report = {"passed": True, "purpose": "reference", "basis": JOINED_BASIS,
              "expected_text": text, "reference_text": text, "reasons": [], "metrics": metrics,
              "clips": [{"index": clip["index"], "audio_sha256": clip["audio_sha256"],
                         "request_hash": clip["request_hash"]} for clip in provenance],
              "pause_seconds": PAUSE_SECONDS, "gains_db": gains}
    accepted = {"report": report, "seed": clips[0]["accepted"].get("seed"),
                "request_hash": digest(joined_request), "audio_sha256": audio_hash(joined),
                "engine_metadata": {**clips[0]["accepted"].get("engine_metadata", {}),
                                    "joined_reference_clips": len(clips)}}
    return joined, accepted, provenance


def sample_text(accepted, script):
    """The words a saved sample is sent to Drama 3 with: the script it was asked to read.

    Never what the recognizer heard: a transcript spells the book's names its
    own way ("Theodame" for Thedeim), and Drama 3 would take that spelling as
    how the voice says the name. A joined sample's text is its clips' scripts.
    """
    report = (accepted or {}).get("report") or {}
    return report["expected_text"] if report.get("basis") == JOINED_BASIS else script


def creation_metadata(clips):
    """Fields recording a joined reference's clips in a voice's creation metadata."""
    if not clips:
        return {}
    from .sample_scripts import VERSION
    return {"reference_clips": clips, "reference_clip_pause_seconds": PAUSE_SECONDS,
            "reference_clips_sha256": digest([clip["audio_sha256"] for clip in clips]),
            # Each clip's ``reference_text`` is the script it read (``sample_scripts``).
            "sample_script": {"version": VERSION}}


def recheck(path, reference_text, verification, verifier, policy):
    """A saved reference's report under the current settings.

    A joined reference (``basis: joined_verified_clips``) passes the current
    acoustic gates and keeps its clips' verification evidence; its words were
    verified clip by clip and are not transcribed again. So does a sample a
    person accepted although it failed verification. Any other reference
    is verified in full.
    """
    # A person's choice of a sample that failed its word check (casting ``accept_rejected``)
    # stays their choice: like a joined reference, only the acoustic gates apply again.
    chosen = (isinstance(verification, dict) and verification.get("ordinary_verification_passed") is False
              and verification.get("text_confirmation_method") == "manual_casting_acceptance")
    if isinstance(verification, dict) and (verification.get("basis") == JOINED_BASIS or chosen):
        from .quality import acoustic_check
        metrics, reasons = acoustic_check(path, policy)
        return {**verification, "passed": not reasons, "reasons": reasons, "metrics": metrics}
    from .quality import validate_audio
    return validate_audio(path, reference_text, verifier, policy, purpose="reference")


def clip_count(voice):
    """How many reference clips a saved voice's recording joins (1 for an ordinary recording)."""
    creation = (voice or {}).get("creation") or {}
    return len(creation.get("reference_clips") or []) or 1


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
