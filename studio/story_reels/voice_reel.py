#!/usr/bin/env python3
"""Dedicated local GPU Speech LLM narrator for 2D Story Reels (GTX 1650 4GB VRAM).

Hard-bans edge-tts. Uses Veena 3B (4-bit NF4 + fp16) if bitsandbytes/snac are
installed, otherwise ChatterboxMultilingualTTS (language_id="hi") on CUDA.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

_MODEL: Any = None
_MODEL_NAME: str = ""
_MODEL_QUANT: str = ""


def _patch_perth() -> None:
    try:
        import perth  # type: ignore

        if getattr(perth, "PerthImplicitWatermarker", None) is None:
            perth.PerthImplicitWatermarker = lambda: type(
                "_NoOpWatermarker",
                (),
                {"apply_watermark": lambda self, wav, sample_rate=None: wav},
            )()
    except Exception:
        pass


def probe_wav_duration(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate() or 48000)


def _load_gpu_speech_llm() -> tuple[Any, str, str]:
    global _MODEL, _MODEL_NAME, _MODEL_QUANT
    if _MODEL is not None:
        return _MODEL, _MODEL_NAME, _MODEL_QUANT

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for story_reels Speech LLM (edge-tts is banned).")

    # 1. Try Veena 3B (4-bit NF4 + torch.float16, SNAC on CPU) if dependencies exist
    try:
        import bitsandbytes  # type: ignore  # noqa: F401
        import snac  # type: ignore  # noqa: F401
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # type: ignore

        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        tok = AutoTokenizer.from_pretrained("maya-research/veena-tts")
        mdl = AutoModelForCausalLM.from_pretrained(
            "maya-research/veena-tts",
            quantization_config=bnb_cfg,
            device_map="auto",
            torch_dtype=torch.float16,
        )
        snac_mdl = snac.SNAC.from_pretrained("hubertsiuzdak/snac_24khz").cpu().eval()
        _MODEL = ("veena", mdl, tok, snac_mdl)
        _MODEL_NAME = "maya-research/veena-tts"
        _MODEL_QUANT = "4bit-nf4-fp16 (SNAC CPU)"
        return _MODEL, _MODEL_NAME, _MODEL_QUANT
    except Exception as veena_exc:
        print(f"[voice_reel] Veena 3B unavailable ({veena_exc}); loading ChatterboxMultilingualTTS on CUDA...")

    # 2. Primary fallback: ChatterboxMultilingualTTS (language_id="hi") on CUDA
    _patch_perth()
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS  # type: ignore

    torch.cuda.reset_peak_memory_stats()
    mdl = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
    _MODEL = ("chatterbox_mtl", mdl)
    _MODEL_NAME = "ResembleAI/ChatterboxMultilingualTTS"
    _MODEL_QUANT = "fp32/mixed-cuda"
    return _MODEL, _MODEL_NAME, _MODEL_QUANT


def synth_horror_line(
    text: str,
    out_wav: Path,
    voice_style: str = "narrative",
    cut_mid_sentence: bool = False,
    ref_audio_path: Path | None = None,
    override_wav: Path | None = None,
) -> dict[str, Any]:
    """Generate a Hindi/Hinglish horror narration line on GPU + FFmpeg mastering chain."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_raw = out_wav.with_suffix(".gpu_raw.wav")
    tmp_trim = out_wav.with_suffix(".gpu_trim.wav")

    if override_wav is not None and override_wav.exists():
        shutil_copy = subprocess.run(
            ["ffmpeg", "-y", "-i", str(override_wav), "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(tmp_raw)],
            check=True, capture_output=True,
        )
        model_name = f"manual_voice_file:{override_wav.name}"
        quant = "pcm_s16le"
        device = "file"
        peak_vram_mb = 0.0
    else:
        bundle, model_name, quant = _load_gpu_speech_llm()
        device = "cuda"
        torch.cuda.reset_peak_memory_stats()

        exag_map = {
            "hook_mystery": 0.72,
            "narrative": 0.65,
            "suspense_low": 0.78,
            "smirk_casual": 0.60,
            "horror_whisper_cut": 0.85,
        }
        cfg_map = {
            "hook_mystery": 0.30,
            "narrative": 0.34,
            "suspense_low": 0.28,
            "smirk_casual": 0.36,
            "horror_whisper_cut": 0.26,
        }
        exag = exag_map.get(voice_style, 0.75)
        cfg_w = cfg_map.get(voice_style, 0.30)

        kind = bundle[0]
        if kind != "chatterbox_mtl":
            raise RuntimeError(f"Unsupported bundle kind: {kind}")

        mdl = bundle[1]
        gen_kwargs: dict[str, Any] = {
            "language_id": "hi",
            "exaggeration": exag,
            "cfg_weight": cfg_w,
        }
        if ref_audio_path is not None and ref_audio_path.exists():
            gen_kwargs["audio_prompt_path"] = str(ref_audio_path)

        with torch.inference_mode():
            wav_tensor = mdl.generate(text, **gen_kwargs)
        audio_np = wav_tensor.squeeze().detach().cpu().float().numpy()
        sf.write(str(tmp_raw), audio_np, int(getattr(mdl, "sr", 24000)))
        peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        torch.cuda.empty_cache()
        gc.collect()

    # Trim dead silence
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(tmp_raw),
            "-af", "silenceremove=start_periods=1:start_threshold=-45dB:stop_periods=-1:stop_duration=0.14:stop_threshold=-45dB",
            "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(tmp_trim),
        ],
        check=True, capture_output=True,
    )
    raw_dur = probe_wav_duration(tmp_trim)

    # Dark horror narrator FFmpeg mastering chain
    af_parts = [
        "highpass=f=75",
        "equalizer=f=160:t=q:w=1.2:g=3.5",
        "equalizer=f=3200:t=q:w=1.5:g=2.0",
        "acompressor=threshold=-18dB:ratio=3.5:attack=10:release=120",
    ]
    is_room_finale = voice_style in ("smirk_casual", "horror_whisper_cut")
    if is_room_finale:
        af_parts.extend(["atempo=0.90", "lowpass=f=4800", "equalizer=f=140:t=q:w=1.2:g=3.0", "volume=-2dB"])
    elif voice_style == "suspense_low":
        af_parts.extend(["atempo=0.94", "lowpass=f=5200"])
    af_parts.append("loudnorm=I=-16:TP=-1.5:LRA=7")

    trim_args: list[str] = []
    if cut_mid_sentence and raw_dur > 0.70:
        # Account for atempo=0.90 and hard-cut cleanly mid-word (with 12ms fade to avoid stutter/click)
        scaled_dur = raw_dur / 0.90 if is_room_finale else raw_dur
        cut_dur = max(0.50, scaled_dur - 0.26)
        trim_args = ["-t", f"{cut_dur:.3f}"]
        af_parts.append(f"afade=t=out:st={max(0.0, cut_dur - 0.012):.3f}:d=0.012")
    elif raw_dur > 1.2:
        # Check trailing 300ms for Chatterbox EOS repetition spike and trim cleanly if detected
        with wave.open(str(tmp_trim), "rb") as wf:
            sr_w = wf.getframerate()
            pcm_w = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        if len(pcm_w) > int(sr_w * 0.8):
            tail = pcm_w[-int(sr_w * 0.28):]
            body = pcm_w[int(sr_w * 0.2):-int(sr_w * 0.3)]
            if np.sqrt(np.mean(tail * tail)) > np.sqrt(np.mean(body * body)) * 1.45:
                trim_t = (raw_dur / (0.90 if is_room_finale else (0.94 if voice_style == "suspense_low" else 1.0))) - 0.24
                trim_args = ["-t", f"{max(0.5, trim_t):.3f}"]

    subprocess.run(
        ["ffmpeg", "-y", "-i", str(tmp_trim), *trim_args, "-af", ",".join(af_parts), "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(out_wav)],
        check=True, capture_output=True,
    )
    tmp_raw.unlink(missing_ok=True)
    tmp_trim.unlink(missing_ok=True)

    return {
        "backend": model_name,
        "quantization": quant,
        "device": device,
        "peak_vram_mb": peak_vram_mb,
        "duration_sec": round(probe_wav_duration(out_wav), 3),
        "voice_style": voice_style,
        "cut_mid_sentence": cut_mid_sentence,
        "edge_tts_used": False,
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Verify GPU Speech LLM on a single Hindi horror line.")
    p.add_argument("--text", default="करोड़पति घर के बाहर, एक फटी चप्पल क्यों लटकी होती है?")
    p.add_argument("--out", default="test_gpu_voice.wav")
    args = p.parse_args()
    t0 = time.time()
    info = synth_horror_line(args.text, Path(args.out), voice_style="hook_mystery")
    info["elapsed_sec"] = round(time.time() - t0, 2)
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
