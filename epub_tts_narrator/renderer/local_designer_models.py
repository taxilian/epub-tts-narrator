"""How each local voice designer's model is loaded and spoken with, inside its own process.

``local_designer_worker`` imports this in the model's own Python environment;
nothing else does. A runner has ``load``, ``design`` (a new voice from a
description, speaking a script) and ``continue_voice`` (that voice speaking
another script), both returning ``(samples, rate)``. ``continue_voice`` gets the
first clip's recording and script:

* Qwen3-TTS and MOSS-VoiceGenerator carry on from it: the model is given the
  description, both scripts and the first clip's audio codes as what it has said
  so far, and says the rest. Neither has a cloning mode, and a description alone
  gives another voice every time.
* FireRedTTS3 and ZONOS3-Small have a cloning mode and use the first clip as its
  reference (ZONOS3 is given the description too).

A recording that stops because it reached the model's length limit is an error,
never a clip cut short.
"""

from __future__ import annotations

import re
import sys


class CutShort(ValueError):
    pass


def _samples(audio):
    """A model's audio as mono float samples."""
    import numpy as np
    return np.asarray(audio, dtype=np.float32).reshape(-1)


class _MLX:
    """What the MLX models share."""

    def __init__(self, settings):
        self.settings = settings
        self.model = None

    def load(self):
        from mlx_audio.tts.utils import load_model
        self.model = load_model(self.settings["checkpoint"])

    def peak_memory_gb(self):
        import mlx.core as mx
        return mx.get_peak_memory() / 1e9

    def _only(self, results):
        results = list(results)
        if len(results) != 1:
            raise ValueError("the model did not return exactly one recording")
        return results[0]


class Qwen3(_MLX):
    SAMPLING = {"top_k": 50, "top_p": 1.0, "repetition_penalty": 1.05}

    def load(self):
        super().load()
        if self.model.config.tts_model_type != "voice_design":
            raise ValueError("the checkpoint is not Qwen3-TTS VoiceDesign")

    def _generate(self, text, description, seed):
        import mlx.core as mx
        mx.random.seed(seed)
        result = self._only(self.model.generate_voice_design(
            text=text, instruct=description, language=self.settings["language"],
            temperature=self.settings["temperature"], max_tokens=self.settings["max_tokens"],
            stream=False, verbose=False, **self.SAMPLING))
        if result.token_count >= self.settings["max_tokens"]:
            raise CutShort("the recording reached the model's length limit")
        return _samples(result.audio), int(result.sample_rate)

    def design(self, description, text, seed):
        return self._generate(text, description, seed)

    def continue_voice(self, description, first_text, first_audio, text, seed):
        import mlx.core as mx
        from mlx_audio.utils import load_audio
        model, talker = self.model, self.model.talker
        audio = load_audio(first_audio, sample_rate=model.sample_rate)
        codes = model.speech_tokenizer.encode(audio.reshape(1, 1, -1))  # [1, codebooks, frames]
        said = talker.get_input_embeddings()(codes[:, 0, :])
        for index in range(model.config.talker_config.num_code_groups - 1):
            said = said + talker.code_predictor.codec_embedding[index](codes[:, index + 1, :])
        prepare = model._prepare_generation_inputs

        def prepared(*args, **kwargs):
            # The whole text is in the prompt; every frame said so far is its codes over text padding,
            # exactly what generation itself feeds back after each frame.
            embeds, trailing, padding = prepare(*args, **kwargs)
            return mx.concatenate([embeds, padding + said], axis=1), trailing, padding
        model._prepare_generation_inputs = prepared
        try:
            return self._generate(f"{first_text.strip()} {text.strip()}", description, seed)
        finally:
            del model._prepare_generation_inputs


def moss_words(text, *, description=False):
    """Text and descriptions as MOSS-VoiceGenerator's own processor writes them (``normalize_inputs``)."""
    text = re.sub(r"\{.*?\}", "", re.sub(r"\[.*?\]", "", text.replace("\n", " ")))
    for char in "【】《》（）『』「」～" + ("-_" if description else ""):
        text = text.replace(char, "，")
    if not description:
        text = re.sub('["“”]', "", text)
    return re.sub(r"([，。！？,.!?;；])+", r"\1", text).strip()


class Moss(_MLX):
    # The defaults of the model's own ``generate``; the port's are another MOSS model's.
    SAMPLING = {"text_temperature": 1.5, "text_top_p": 1.0, "text_top_k": 50, "audio_temperature": 1.5,
                "audio_top_p": 0.6, "audio_top_k": 50, "audio_repetition_penalty": 1.1}
    MAX_FRAMES = 1000  # 80 seconds at 12.5 a second, as the model's own limit

    def _generate(self, seed, **request):
        import mlx.core as mx
        mx.random.seed(seed)
        result = self._only(self.model.generate(
            max_tokens=self.MAX_FRAMES, audio_tokenizer_source=self.settings["audio_tokenizer"],
            **self.SAMPLING, **request))
        # 16 delayed codebooks end a recording over as many further steps.
        if len(_samples(result.audio)) / result.sample_rate * 12.5 >= self.MAX_FRAMES - 34:
            raise CutShort("the recording reached the model's length limit")
        return _samples(result.audio), int(result.sample_rate)

    def design(self, description, text, seed):
        return self._generate(seed, text=moss_words(text), instruction=moss_words(description, description=True))

    def continue_voice(self, description, first_text, first_audio, text, seed):
        return self._generate(seed, mode="continuation", ref_audio=first_audio, ref_text=moss_words(first_text) + " ",
                              text=moss_words(text), instruction=moss_words(description, description=True))


class Zonos3(_MLX):
    FRAMES_A_SECOND = 15

    def _generate(self, text, seed, **request):
        # The port's own allowance for a text, given here so that reaching it is seen.
        limit = int(self.FRAMES_A_SECOND * (5 + 0.3 * len(text)))
        result = self._only(self.model.generate(
            text, max_tokens=limit, seed=seed, temperature=self.settings["temperature"], **request))
        audio = _samples(result.audio)
        if len(audio) / result.sample_rate * self.FRAMES_A_SECOND >= limit - 1:
            raise CutShort("the recording reached the model's length limit")
        return audio, int(result.sample_rate)

    def design(self, description, text, seed):
        return self._generate(text, seed, instruct=description)

    def continue_voice(self, description, first_text, first_audio, text, seed):
        return self._generate(text, seed, instruct=description, ref_audio=first_audio, ref_text=first_text)


class FireRedTTS3:
    """FireRedTTS3-Instruct from its own source, written for NVIDIA cards, on Apple's GPU.

    Its files are not changed. What only an NVIDIA card has is replaced as it is
    loaded: its attention code (PyTorch's own instead) and its device. The audio
    codec runs on the processor, which has every operation it uses.
    """

    MAX_SECONDS = 64  # 400 steps of 0.16 seconds, its built-in limit

    def __init__(self, settings):
        self.settings = settings
        self.model = None

    def load(self):
        import torch
        sys.path.insert(0, self.settings["source"])
        from fireredtts3.llm import fireredtts3_base, fireredtts3_instruct
        from fireredtts3.redae import redae
        from fireredtts3.utils.text_tokenizer import load_text_tokenizer
        fireredtts3_base.Qwen3_1_7B_ConfigDict["attn_implementation"] = "sdpa"
        configure = redae.Qwen3Config
        redae.Qwen3Config = lambda **settings: configure(**{**settings, "attn_implementation": "sdpa"})
        checkpoint = self.settings["checkpoint"]
        model = fireredtts3_instruct.FireRedTTS3Instruct.__new__(fireredtts3_instruct.FireRedTTS3Instruct)
        model.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        model.redae = redae.RedAE.from_pretrained(f"{checkpoint}/redae").eval()
        model.tts_core = fireredtts3_instruct.FireRedTTS3InstructCore.from_pretrained(
            f"{checkpoint}/fireredtts3_instruct").to(model.device).eval()
        model.text_tokenizer = load_text_tokenizer(f"{checkpoint}/text_tokenizer")
        encode, decode = model.redae.encode, model.redae.decode
        model.redae.encode = lambda audio, rate: encode(audio.cpu(), rate).to(model.device)
        model.redae.decode = lambda latents: decode(latents.float().cpu())
        self.model = model

    def peak_memory_gb(self):
        import torch
        return torch.mps.driver_allocated_memory() / 1e9 if torch.backends.mps.is_available() else 0

    def _checked(self, audio, rate):
        audio = _samples(audio.detach().cpu())
        if len(audio) / rate >= self.MAX_SECONDS - 0.2:
            raise CutShort("the recording reached the model's length limit")
        return audio, int(rate)

    def design(self, description, text, seed):
        audio, rate, _plan = self.model.generate_voice_design(instruction=description, text=text, seed=seed)
        return self._checked(audio, rate)

    def continue_voice(self, description, first_text, first_audio, text, seed):
        import soundfile as sf
        import torch
        samples, rate = sf.read(first_audio, dtype="float32", always_2d=True)
        audio, rate = self.model.generate_tts(
            prompt_text=first_text.strip() + " ", prompt_audio=torch.from_numpy(samples.T.copy()),
            prompt_audio_sr=rate, text=text, seed=seed)
        return self._checked(audio, rate)
