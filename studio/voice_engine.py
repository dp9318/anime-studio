#!/usr/bin/env python3
"""Local emotional voice-acting engine for 1990s Anime Studio (GTX 1650 4GB VRAM).

Features:
- Stage-Direction Interceptor: *heavy exhale*, [gasp], *sigh* never go to TTS;
  routed to assets/sfx/vocals/<name>.wav (synthesized if missing) with subtitle_hide=True.
- Backends: ChatterboxTTS (CUDA/CPU), Kokoro-82M (CPU fallback), edge-tts (HI/fallback).
- Explicit backend & device logging to voice_manifest.json with loud fallback warnings.
- Emotion-specific ref audio (studio/voices/<char>_<emotion>.wav -> <char>.wav),
  high-intensity RMS energy gate (+4 dB over calm baseline), and upgraded DSP presets:
  helmet_radio_filter, helmet_radio_glitch, outdoor_shout_reverb, close_intimate_warm.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from scipy.signal import butter, lfilter


SAMPLE_RATE = 48000
VOCALS_SFX_DIR = Path("d:/proj/Video Gen/Animation Studio/assets/sfx/vocals")

EMOTION_PRESETS: dict[str, dict[str, float]] = {
    "weary": {"exaggeration": 0.28, "cfg_weight": 0.30},
    "hollow": {"exaggeration": 0.25, "cfg_weight": 0.28},
    "calm": {"exaggeration": 0.30, "cfg_weight": 0.32},
    "gravelly_calm": {"exaggeration": 0.32, "cfg_weight": 0.30},
    "quiet_defiant_whisper": {"exaggeration": 0.35, "cfg_weight": 0.28},
    "gentle": {"exaggeration": 0.40, "cfg_weight": 0.35},
    "fragile": {"exaggeration": 0.40, "cfg_weight": 0.35},
    "natural": {"exaggeration": 0.50, "cfg_weight": 0.50},
    "cold_mocking": {"exaggeration": 0.48, "cfg_weight": 0.35},
    "desperate": {"exaggeration": 0.88, "cfg_weight": 0.30},
    "urgent": {"exaggeration": 0.90, "cfg_weight": 0.28},
    "urgent_shout": {"exaggeration": 0.95, "cfg_weight": 0.28},
    "battle_cry": {"exaggeration": 1.00, "cfg_weight": 0.25},
    "pained_strained": {"exaggeration": 0.90, "cfg_weight": 0.30},
}

HIGH_INTENSITY_EMOTIONS = {"urgent_shout", "battle_cry", "pained_strained", "desperate"}
BASELINE_CALM_RMS_DB = -24.0

_CHATTERBOX_MODEL: Any = None
_CHATTERBOX_DEVICE: str = "cpu"
_KOKORO_PIPELINE: Any = None


def _get_free_vram_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    free_bytes, _ = torch.cuda.mem_get_info()
    return free_bytes / (1024 ** 3)


def unload_tts_models() -> None:
    """Release TTS models from VRAM so ComfyUI can run safely afterward."""
    global _CHATTERBOX_MODEL, _KOKORO_PIPELINE
    _CHATTERBOX_MODEL = None
    _KOKORO_PIPELINE = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def is_stage_direction(text: str) -> str | None:
    """Return normalized stage direction name if text is wrapped in *...* or [...], else None."""
    s = text.strip()
    m = re.fullmatch(r"(?:\*([^*]+)\*|\[([^\]]+)\])", s)
    if not m:
        return None
    inner = (m.group(1) or m.group(2) or "").strip().lower()
    norm = re.sub(r"[^a-z0-9]+", "_", inner).strip("_")
    return norm or "breath"


def _synthesize_vocal_sfx(name: str, out_wav: Path) -> Path:
    """Synthesize a realistic breath/vocal-formant clip for stage directions."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(abs(hash(name)) % (2 ** 31))
    dur = 0.85 if "exhale" in name or "sigh" in name else 0.48
    n = int(SAMPLE_RATE * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)

    noise = rng.normal(0.0, 1.0, n)
    # Vocal tract formant bandpass (450-1600 Hz) + chest resonance (140 Hz)
    b1, a1 = butter(2, [420 / (0.5 * SAMPLE_RATE), 1650 / (0.5 * SAMPLE_RATE)], btype="band")
    breath = lfilter(b1, a1, noise)
    chest = np.sin(2 * np.pi * (145 - 25 * t / dur) * t) * 0.06
    env = np.minimum(1.0, t / 0.09) * np.exp(-t * (2.6 if dur > 0.6 else 4.8))
    sig = np.clip((breath * 0.35 + chest) * env, -0.9, 0.9)
    stereo = np.stack([sig, sig], axis=1)
    pcm16 = (stereo * 32767.0).astype(np.int16)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm16.tobytes())
    return out_wav


def _measure_rms_db(wav_path: Path) -> float:
    data, _ = sf.read(str(wav_path), dtype="float32")
    if data.size == 0:
        return -60.0
    rms = float(np.sqrt(np.mean(np.square(data))))
    return 20.0 * float(np.log10(max(1e-6, rms)))


def _resolve_ref_audio(char_cfg: dict[str, Any], emotion: str) -> Path | None:
    """Look up studio/voices/<char>_<emotion>.wav, falling back to studio/voices/<char>.wav."""
    base_ref = char_cfg.get("ref_audio")
    if not base_ref:
        return None
    p = Path(base_ref)
    emo_norm = re.sub(r"[^a-z0-9]+", "_", emotion.lower()).strip("_")
    emo_cand = p.with_name(f"{p.stem}_{emo_norm}{p.suffix}")
    if emo_cand.exists():
        return emo_cand
    return p if p.exists() else None


def _synth_chatterbox(
    text: str,
    out_wav: Path,
    exaggeration: float = 0.50,
    cfg_weight: float = 0.50,
    ref_audio: Path | None = None,
    seed: int = 1996,
) -> tuple[Path, str]:
    global _CHATTERBOX_MODEL, _CHATTERBOX_DEVICE
    import perth
    if getattr(perth, "PerthImplicitWatermarker", None) is None:
        class _NoOpWatermarker:
            def apply_watermark(self, wav, sample_rate=None, **kwargs):
                return wav
        perth.PerthImplicitWatermarker = _NoOpWatermarker

    from chatterbox.tts import ChatterboxTTS

    device = "cuda" if (torch.cuda.is_available() and _get_free_vram_gb() >= 2.6) else "cpu"
    if _CHATTERBOX_MODEL is None:
        _CHATTERBOX_DEVICE = device
        print(f"[tts:chatterbox] Loading ChatterboxTTS on {device} (free VRAM: {_get_free_vram_gb():.2f} GB)...")
        try:
            _CHATTERBOX_MODEL = ChatterboxTTS.from_pretrained(device=device)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            _CHATTERBOX_DEVICE = "cpu"
            print("[tts:chatterbox] CUDA OOM, falling back to CPU...")
            _CHATTERBOX_MODEL = ChatterboxTTS.from_pretrained(device="cpu")

    torch.manual_seed(seed)
    kwargs: dict[str, Any] = {
        "exaggeration": float(exaggeration),
        "cfg_weight": float(cfg_weight),
    }
    if ref_audio and ref_audio.exists():
        kwargs["audio_prompt_path"] = str(ref_audio)

    try:
        wav_tensor = _CHATTERBOX_MODEL.generate(text, **kwargs)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        _CHATTERBOX_DEVICE = "cpu"
        _CHATTERBOX_MODEL = ChatterboxTTS.from_pretrained(device="cpu")
        wav_tensor = _CHATTERBOX_MODEL.generate(text, **kwargs)

    audio_np = wav_tensor.squeeze().detach().cpu().numpy()
    sf.write(str(out_wav), audio_np, int(_CHATTERBOX_MODEL.sr))
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_wav, _CHATTERBOX_DEVICE


def _synth_kokoro(text: str, out_wav: Path, voice: str = "am_michael", speed: float = 0.95) -> tuple[Path, str]:
    global _KOKORO_PIPELINE
    from kokoro import KPipeline

    if _KOKORO_PIPELINE is None:
        print("[tts:kokoro] Initializing Kokoro-82M pipeline (CPU)...")
        _KOKORO_PIPELINE = KPipeline(lang_code="a", device="cpu")

    chunks: list[np.ndarray] = []
    for _, _, audio in _KOKORO_PIPELINE(text, voice=voice, speed=speed):
        if audio is not None:
            chunks.append(np.asarray(audio, dtype=np.float32))
    if not chunks:
        raise RuntimeError(f"Kokoro produced no audio for: {text!r}")
    sf.write(str(out_wav), np.concatenate(chunks), 24000)
    return out_wav, "cpu"


def _synth_edge_tts(
    text: str,
    out_path: Path,
    voice: str = "hi-IN-MadhurNeural",
    rate: str | None = None,
    pitch: str | None = None,
) -> tuple[Path, str]:
    cmd = ["edge-tts", "--voice", voice, "--text", text, "--write-media", str(out_path)]
    if rate:
        cmd.append(f"--rate={rate}")
    if pitch:
        cmd.append(f"--pitch={pitch}")
    print(f"[tts:edge-tts] Synthesizing ({voice})...")
    import time as _time
    for attempt in range(3):
        try:
            subprocess.run(cmd, check=True)
            return out_path, "cpu"
        except subprocess.CalledProcessError:
            if attempt == 2:
                raise
            _time.sleep(1.5)
    return out_path, "cpu"


def _generate_squelch_click(out_wav: Path, duration_ms: int = 50) -> Path:
    n = int(SAMPLE_RATE * duration_ms / 1000)
    t = np.linspace(0.0, duration_ms / 1000.0, n, endpoint=False)
    rng = np.random.default_rng(1996)
    burst = rng.normal(0.0, 1.0, n) * np.exp(-t * 58.0)
    tone = 0.4 * np.sin(2 * np.pi * 2050.0 * t) * np.exp(-t * 85.0)
    sig = np.clip((burst * 0.28 + tone * 0.22), -0.9, 0.9)
    stereo = np.stack([sig, sig], axis=1)
    pcm16 = (stereo * 32767.0).astype(np.int16)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm16.tobytes())
    return out_wav


def _probe_duration(path: Path) -> float:
    res = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(res.stdout.strip())


def apply_dsp_and_normalize(
    raw_audio: Path,
    final_audio: Path,
    dsp_profile: str = "close_intimate_warm",
    emotion: str = "natural",
    fallback_mode: bool = False,
    target_lufs: float = -18.0,
) -> Path:
    """Trim dead padding, apply character DSP chain, 15ms fades, and -18 LUFS normalization."""
    final_audio.parent.mkdir(parents=True, exist_ok=True)
    tmp_dsp = final_audio.with_suffix(".dsp.wav")

    base_clean = (
        "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
        "silenceremove=start_periods=1:start_threshold=-45dB:"
        "stop_periods=-1:stop_duration=0.18:stop_threshold=-45dB"
    )

    is_shout = emotion.lower() in HIGH_INTENSITY_EMOTIONS
    fallback_sat = ",acompressor=threshold=-14dB:ratio=4,volume=1.35" if (fallback_mode and is_shout) else ""

    if dsp_profile in ("helmet_radio_filter", "future_ren"):
        dsp_chain = (
            "asetrate=48000*0.92,aresample=48000,atempo=1.087,"
            "highpass=f=400,lowpass=f=2400,"
            "acrusher=level_in=1:level_out=1:bits=10:mode=log:aa=1,"
            "aecho=0.8:0.7:12|24:0.25|0.15,"
            "acompressor=threshold=-16dB:ratio=5:attack=10:release=120"
        )
    elif dsp_profile == "helmet_radio_glitch":
        dsp_chain = (
            "asetrate=48000*0.92,aresample=48000,atempo=1.087,"
            "highpass=f=400,lowpass=f=2400,"
            "acrusher=level_in=1:level_out=1:bits=9:mode=log:aa=1,"
            "aecho=0.8:0.7:12|24:0.25|0.15,"
            "volume='if(lt(mod(t,0.75),0.045),0.12,1.0)':eval=frame,"
            "acompressor=threshold=-16dB:ratio=5:attack=10:release=120"
        )
    elif dsp_profile == "outdoor_shout_reverb":
        dsp_chain = (
            "highpass=f=100,equalizer=f=2400:width_type=o:width=1.4:g=2.5,"
            "aecho=0.8:0.75:45|90:0.22|0.12,"
            f"acompressor=threshold=-16dB:ratio=3.5:attack=8:release=140{fallback_sat}"
        )
    elif dsp_profile == "sora_child":
        dsp_chain = (
            "asetrate=48000*1.1225,aresample=48000,atempo=0.8909,"
            "highpass=f=240,lowpass=f=4500,"
            "aecho=0.8:0.75:35|60:0.22|0.14,volume=0.88"
        )
    else:  # close_intimate_warm / ren_narrator
        dsp_chain = (
            "equalizer=f=180:width_type=o:width=1.2:g=2.5,"
            f"acompressor=threshold=-20dB:ratio=2.5:attack=15:release=180{fallback_sat}"
        )

    subprocess.run(
        ["ffmpeg", "-y", "-i", str(raw_audio), "-af", f"{base_clean},{dsp_chain}", "-ar", "48000", "-ac", "2", str(tmp_dsp)],
        check=True, capture_output=True, text=True,
    )

    if dsp_profile in ("helmet_radio_filter", "helmet_radio_glitch", "future_ren"):
        squelch = final_audio.with_suffix(".squelch.wav")
        _generate_squelch_click(squelch)
        tmp_sq = final_audio.with_suffix(".sq.wav")
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", str(squelch), "-i", str(tmp_dsp), "-i", str(squelch),
                "-filter_complex", "[0:a][1:a][2:a]concat=n=3:v=0:a=1[out]",
                "-map", "[out]", "-ar", "48000", "-ac", "2", str(tmp_sq),
            ],
            check=True, capture_output=True, text=True,
        )
        squelch.unlink(missing_ok=True)
        tmp_dsp.unlink(missing_ok=True)
        tmp_dsp = tmp_sq

    dur = max(0.1, _probe_duration(tmp_dsp))
    fade_out_st = max(0.0, dur - 0.015)
    norm_filter = (
        f"afade=t=in:st=0:d=0.015,afade=t=out:st={fade_out_st:.4f}:d=0.015,"
        f"loudnorm=I={target_lufs}:TP=-1.5:LRA=7"
    )
    res = subprocess.run(
        ["ffmpeg", "-y", "-i", str(tmp_dsp), "-af", norm_filter, "-ar", "48000", "-ac", "2", str(final_audio)],
        capture_output=True, text=True,
    )
    if res.returncode != 0:
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(tmp_dsp),
                "-af", f"afade=t=in:st=0:d=0.015,afade=t=out:st={fade_out_st:.4f}:d=0.015,dynaudnorm",
                "-ar", "48000", "-ac", "2", str(final_audio),
            ],
            check=True, capture_output=True, text=True,
        )
    tmp_dsp.unlink(missing_ok=True)
    return final_audio


def _record_manifest(manifest_path: Path, entry: dict[str, Any]) -> None:
    records: list[dict[str, Any]] = []
    if manifest_path.exists():
        try:
            records = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            records = []
    records.append(entry)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


def synthesize_line(
    text: str,
    output_path: Path,
    backend: str = "chatterbox",
    character_cfg: dict[str, Any] | None = None,
    emotion: str = "natural",
    exaggeration: float | None = None,
    cfg_weight: float | None = None,
    lang: str = "en",
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Synthesize dialogue or intercept stage direction, returning metadata."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    m_path = manifest_path or (output_path.parent / "voice_manifest.json")

    stage_name = is_stage_direction(text)
    if stage_name:
        sfx_wav = VOCALS_SFX_DIR / f"{stage_name}.wav"
        if not sfx_wav.exists():
            _synthesize_vocal_sfx(stage_name, sfx_wav)
        shutil.copy2(sfx_wav, output_path)
        entry = {
            "file": output_path.name,
            "text": text,
            "backend": "stage_direction_sfx",
            "device": "cpu",
            "subtitle_hide": True,
            "sfx_source": str(sfx_wav),
        }
        _record_manifest(m_path, entry)
        print(f"[voice:stage_direction] Intercepted {text!r} -> {sfx_wav.name} (subtitle_hide=True)")
        return entry

    cfg = character_cfg or {}
    emo = EMOTION_PRESETS.get(emotion.lower(), EMOTION_PRESETS["natural"])
    exag = exaggeration if exaggeration is not None else float(cfg.get("exaggeration", emo["exaggeration"]))
    cfg_w = cfg_weight if cfg_weight is not None else float(cfg.get("cfg_weight", emo["cfg_weight"]))
    dsp_profile = cfg.get("dsp_profile", "close_intimate_warm")
    ref_audio = _resolve_ref_audio(cfg, emotion)

    raw_tmp = output_path.with_suffix(".raw_tts.wav")
    chosen = backend.lower()
    if lang.lower() != "en" and chosen in ("chatterbox", "kokoro"):
        chosen = "edge-tts"

    used_backend = chosen
    used_device = "cpu"
    fallback_mode = False
    attempts = 1
    raw_rms_db = -60.0

    if chosen == "chatterbox":
        try:
            max_tries = 3 if emotion.lower() in HIGH_INTENSITY_EMOTIONS else 1
            for attempt in range(max_tries):
                attempts = attempt + 1
                _, used_device = _synth_chatterbox(
                    text, raw_tmp, exaggeration=exag, cfg_weight=cfg_w,
                    ref_audio=ref_audio, seed=1996 + attempt,
                )
                raw_rms_db = _measure_rms_db(raw_tmp)
                if emotion.lower() not in HIGH_INTENSITY_EMOTIONS or raw_rms_db >= (BASELINE_CALM_RMS_DB + 4.0):
                    break
                print(f"[voice:rms-retry] High-intensity RMS {raw_rms_db:.1f} dB < -20.0 dB, retrying seed...")
        except Exception as exc:
            print(f"[WARNING] ChatterboxTTS failed ({exc}); falling back to Kokoro-82M!")
            fallback_mode = True
            try:
                used_backend = "kokoro"
                _, used_device = _synth_kokoro(
                    text, raw_tmp, voice=cfg.get("kokoro_voice", "am_michael"),
                    speed=1.08 if emotion.lower() in HIGH_INTENSITY_EMOTIONS else 0.94,
                )
            except Exception:
                used_backend = "edge-tts"
                raw_mp3 = output_path.with_suffix(".raw_tts.mp3")
                _, used_device = _synth_edge_tts(text, raw_mp3, voice=cfg.get("voice", "en-US-AndrewNeural"))
                raw_tmp = raw_mp3
    elif chosen == "kokoro":
        fallback_mode = True
        _, used_device = _synth_kokoro(
            text, raw_tmp, voice=cfg.get("kokoro_voice", "am_michael"),
            speed=1.08 if emotion.lower() in HIGH_INTENSITY_EMOTIONS else 0.94,
        )
    else:
        fallback_mode = True
        raw_mp3 = output_path.with_suffix(".raw_tts.mp3")
        rate = cfg.get("rate") or ("-10%" if "calm" in emotion.lower() or "weary" in emotion.lower() else None)
        pitch = cfg.get("pitch") or ("+6Hz" if "child" in dsp_profile else None)
        _, used_device = _synth_edge_tts(
            text, raw_mp3,
            voice=cfg.get("voice", "hi-IN-MadhurNeural" if lang == "hi" else "en-US-AndrewNeural"),
            rate=rate, pitch=pitch,
        )
        raw_tmp = raw_mp3

    apply_dsp_and_normalize(raw_tmp, output_path, dsp_profile=dsp_profile, emotion=emotion, fallback_mode=fallback_mode)
    raw_tmp.unlink(missing_ok=True)

    entry = {
        "file": output_path.name,
        "text": text,
        "emotion": emotion,
        "dsp_profile": dsp_profile,
        "backend": used_backend,
        "device": used_device,
        "attempts": attempts,
        "raw_rms_db": round(raw_rms_db, 2),
        "subtitle_hide": False,
    }
    _record_manifest(m_path, entry)
    return entry


def main() -> int:
    p = argparse.ArgumentParser(description="Local emotional TTS + character DSP voice engine.")
    p.add_argument("--text", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--backend", default="chatterbox", choices=["chatterbox", "kokoro", "edge-tts"])
    p.add_argument("--dsp-profile", default="close_intimate_warm")
    p.add_argument("--emotion", default="natural")
    p.add_argument("--exaggeration", type=float)
    p.add_argument("--cfg-weight", type=float)
    p.add_argument("--ref-audio", type=Path)
    p.add_argument("--lang", default="en")
    args = p.parse_args()

    cfg = {"dsp_profile": args.dsp_profile, "ref_audio": str(args.ref_audio) if args.ref_audio else None}
    meta = synthesize_line(
        text=args.text, output_path=args.out, backend=args.backend,
        character_cfg=cfg, emotion=args.emotion,
        exaggeration=args.exaggeration, cfg_weight=args.cfg_weight, lang=args.lang,
    )
    print(f"[voice] {meta['backend']} ({meta['device']}) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
