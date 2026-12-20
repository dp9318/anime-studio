#!/usr/bin/env python3
"""Scene-synced Foley & Ambience SFX Engine (48 kHz stereo).

Generates and manages a reusable local CC0/original SFX bank at assets/sfx/:
- ambience/: heavy_rain_window, distant_city_wind, dark_room_tone_60hz
- radio/: analog_dial_tune_sweep, static_burst_short, squelch_click_in, squelch_click_out, signal_lock_tone
- foley/: photograph_paper_rustle, footsteps_hollow, power_flicker_buzz, electrical_shutoff_thud
"""

from __future__ import annotations

import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import butter, lfilter


SAMPLE_RATE = 48000
DEFAULT_SFX_ROOT = Path("d:/proj/Video Gen/Animation Studio/assets/sfx")


def _lp(sig: np.ndarray, fc: float) -> np.ndarray:
    b, a = butter(2, min(0.95, fc / (0.5 * SAMPLE_RATE)), btype="low")
    return lfilter(b, a, sig)


def _bp(sig: np.ndarray, f1: float, f2: float) -> np.ndarray:
    b, a = butter(2, [f1 / (0.5 * SAMPLE_RATE), min(0.95, f2 / (0.5 * SAMPLE_RATE))], btype="band")
    return lfilter(b, a, sig)


def _save_stereo_wav(path: Path, stereo: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = (np.clip(stereo, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm16.tobytes())
    return path


def ensure_sfx_bank(sfx_root: Path = DEFAULT_SFX_ROOT) -> Path:
    """Create all 12 categorized 48kHz stereo SFX assets if missing."""
    rng = np.random.default_rng(2096)

    def _mk(rel: str, dur: float, fn) -> None:
        p = sfx_root / rel
        if p.exists():
            return
        n = int(dur * SAMPLE_RATE)
        t = np.linspace(0.0, dur, n, endpoint=False)
        _save_stereo_wav(p, fn(t, n))

    # --- ambience/ ---
    _mk("ambience/heavy_rain_window.wav", 8.0, lambda t, n: np.stack([
        _bp(rng.normal(0, 1, n), 450, 3800) * 0.16 + _lp(rng.normal(0, 1, n), 350) * 0.10,
        _bp(rng.normal(0, 1, n), 450, 3800) * 0.16 + _lp(rng.normal(0, 1, n), 350) * 0.10,
    ], axis=1))

    _mk("ambience/distant_city_wind.wav", 8.0, lambda t, n: np.stack([
        _bp(rng.normal(0, 1, n), 140, 650) * (0.14 + 0.08 * np.sin(2 * np.pi * 0.18 * t)),
        _bp(rng.normal(0, 1, n), 140, 650) * (0.14 + 0.08 * np.cos(2 * np.pi * 0.18 * t)),
    ], axis=1))

    _mk("ambience/dark_room_tone_60hz.wav", 6.0, lambda t, n: np.stack([
        np.sin(2 * np.pi * 60 * t) * 0.05 + np.sin(2 * np.pi * 120 * t) * 0.025 + _lp(rng.normal(0, 1, n), 220) * 0.03,
        np.sin(2 * np.pi * 60 * t) * 0.05 + np.sin(2 * np.pi * 120 * t) * 0.025 + _lp(rng.normal(0, 1, n), 220) * 0.03,
    ], axis=1))

    # --- radio/ ---
    def _tune_sweep(t, n):
        freq = 320.0 + 1800.0 * (0.5 + 0.5 * np.sin(2 * np.pi * 1.4 * t))
        carrier = np.sin(2 * np.pi * np.cumsum(freq) / SAMPLE_RATE) * 0.14
        crackle = _bp(rng.normal(0, 1, n), 900, 4600) * 0.35
        env = np.minimum(1.0, t / 0.08) * np.minimum(1.0, (t[-1] - t) / 0.12)
        s = (carrier + crackle) * env
        return np.stack([s, s * 0.92], axis=1)

    _mk("radio/analog_dial_tune_sweep.wav", 1.8, _tune_sweep)

    _mk("radio/static_burst_short.wav", 0.75, lambda t, n: np.stack([
        _bp(rng.normal(0, 1, n), 800, 5200) * 0.55 * np.minimum(1.0, t / 0.02) * np.exp(-t * 2.2),
        _bp(rng.normal(0, 1, n), 800, 5200) * 0.55 * np.minimum(1.0, t / 0.02) * np.exp(-t * 2.2),
    ], axis=1))

    _mk("radio/squelch_click_in.wav", 0.08, lambda t, n: np.stack([
        (rng.normal(0, 1, n) * 0.35 + 0.3 * np.sin(2 * np.pi * 2100 * t)) * np.exp(-t * 45),
        (rng.normal(0, 1, n) * 0.35 + 0.3 * np.sin(2 * np.pi * 2100 * t)) * np.exp(-t * 45),
    ], axis=1))

    _mk("radio/squelch_click_out.wav", 0.09, lambda t, n: np.stack([
        (rng.normal(0, 1, n) * 0.30 + 0.25 * np.sin(2 * np.pi * 1450 * t)) * np.exp(-t * 38),
        (rng.normal(0, 1, n) * 0.30 + 0.25 * np.sin(2 * np.pi * 1450 * t)) * np.exp(-t * 38),
    ], axis=1))

    _mk("radio/signal_lock_tone.wav", 1.1, lambda t, n: np.stack([
        np.sin(2 * np.pi * 980 * t) * 0.22 * np.minimum(1.0, t / 0.03) * np.exp(-t * 2.5),
        np.sin(2 * np.pi * 980 * t) * 0.22 * np.minimum(1.0, t / 0.03) * np.exp(-t * 2.5),
    ], axis=1))

    # --- foley/ ---
    _mk("foley/photograph_paper_rustle.wav", 0.65, lambda t, n: np.stack([
        _bp(rng.normal(0, 1, n), 1800, 7500) * 0.35 * np.sin(np.pi * t / t[-1]) ** 1.5,
        _bp(rng.normal(0, 1, n), 1800, 7500) * 0.32 * np.sin(np.pi * t / t[-1]) ** 1.5,
    ], axis=1))

    def _footsteps(t, n):
        s = np.zeros(n)
        for st in (0.1, 0.65, 1.2):
            mask = (t >= st) & (t < st + 0.18)
            dt = t[mask] - st
            s[mask] = _lp(rng.normal(0, 1, len(dt)), 380) * 0.6 * np.exp(-dt * 24)
        return np.stack([s, s], axis=1)

    _mk("foley/footsteps_hollow.wav", 1.6, _footsteps)

    _mk("foley/power_flicker_buzz.wav", 0.9, lambda t, n: np.stack([
        (np.sin(2 * np.pi * 120 * t) * 0.25 + _bp(rng.normal(0, 1, n), 1200, 4800) * 0.2) * (rng.random(n) > 0.25),
        (np.sin(2 * np.pi * 120 * t) * 0.25 + _bp(rng.normal(0, 1, n), 1200, 4800) * 0.2) * (rng.random(n) > 0.25),
    ], axis=1))

    _mk("foley/electrical_shutoff_thud.wav", 0.8, lambda t, n: np.stack([
        np.sin(2 * np.pi * (95 * np.exp(-t * 6)) * t) * 0.65 * np.exp(-t * 5.5),
        np.sin(2 * np.pi * (95 * np.exp(-t * 6)) * t) * 0.65 * np.exp(-t * 5.5),
    ], axis=1))

    # --- Rain & Steel action / ambience SFX ---
    _mk("ambience/heavy_rain_concrete.wav", 8.0, lambda t, n: np.stack([
        _bp(rng.normal(0, 1, n), 500, 4200) * 0.18 + _lp(rng.normal(0, 1, n), 320) * 0.12,
        _bp(rng.normal(0, 1, n), 500, 4200) * 0.18 + _lp(rng.normal(0, 1, n), 320) * 0.12,
    ], axis=1))

    _mk("ambience/thunder_crack_deep.wav", 2.6, lambda t, n: np.stack([
        _lp(rng.normal(0, 1, n), 180) * 0.75 * np.exp(-t * 1.4) + _bp(rng.normal(0, 1, n), 400, 1800) * 0.30 * np.exp(-t * 6.0),
        _lp(rng.normal(0, 1, n), 180) * 0.75 * np.exp(-t * 1.4) + _bp(rng.normal(0, 1, n), 400, 1800) * 0.30 * np.exp(-t * 6.0),
    ], axis=1))

    _mk("ambience/distant_city_siren.wav", 2.8, lambda t, n: np.stack([
        np.sin(2 * np.pi * (520 + 180 * np.sin(2 * np.pi * 0.55 * t)) * t) * 0.12 * np.sin(np.pi * t / t[-1]),
        np.sin(2 * np.pi * (520 + 180 * np.sin(2 * np.pi * 0.55 * t)) * t) * 0.12 * np.sin(np.pi * t / t[-1]),
    ], axis=1))

    _mk("foley/heavy_boot_splash.wav", 0.55, lambda t, n: np.stack([
        (_lp(rng.normal(0, 1, n), 420) * 0.5 + _bp(rng.normal(0, 1, n), 1200, 4800) * 0.45) * np.exp(-t * 8.0),
        (_lp(rng.normal(0, 1, n), 420) * 0.5 + _bp(rng.normal(0, 1, n), 1200, 4800) * 0.45) * np.exp(-t * 8.0),
    ], axis=1))

    _mk("foley/wet_gravel_skid.wav", 1.5, lambda t, n: np.stack([
        _bp(rng.normal(0, 1, n), 600, 3600) * 0.48 * np.minimum(1.0, t / 0.08) * np.exp(-t * 1.6),
        _bp(rng.normal(0, 1, n), 600, 3600) * 0.48 * np.minimum(1.0, t / 0.08) * np.exp(-t * 1.6),
    ], axis=1))

    _mk("action/plasma_blade_ignite.wav", 1.1, lambda t, n: np.stack([
        (np.sin(2 * np.pi * (120 + 480 * np.exp(-t * 5)) * t) * 0.4 + _bp(rng.normal(0, 1, n), 900, 5000) * 0.45) * np.exp(-t * 2.5),
        (np.sin(2 * np.pi * (120 + 480 * np.exp(-t * 5)) * t) * 0.4 + _bp(rng.normal(0, 1, n), 900, 5000) * 0.45) * np.exp(-t * 2.5),
    ], axis=1))

    _mk("action/rain_sizzle_metal.wav", 1.4, lambda t, n: np.stack([
        _bp(rng.normal(0, 1, n), 2400, 7500) * 0.25 * np.sin(np.pi * t / t[-1]),
        _bp(rng.normal(0, 1, n), 2400, 7500) * 0.25 * np.sin(np.pi * t / t[-1]),
    ], axis=1))

    _mk("action/katana_tsuba_click.wav", 0.25, lambda t, n: np.stack([
        (np.sin(2 * np.pi * 3200 * t) * 0.55 + np.sin(2 * np.pi * 5100 * t) * 0.35) * np.exp(-t * 32),
        (np.sin(2 * np.pi * 3200 * t) * 0.55 + np.sin(2 * np.pi * 5100 * t) * 0.35) * np.exp(-t * 32),
    ], axis=1))

    _mk("action/puddle_explosion_sprint.wav", 1.1, lambda t, n: np.stack([
        (_lp(rng.normal(0, 1, n), 500) * 0.55 + _bp(rng.normal(0, 1, n), 1100, 5200) * 0.45) * np.exp(-t * 3.5),
        (_lp(rng.normal(0, 1, n), 500) * 0.55 + _bp(rng.normal(0, 1, n), 1100, 5200) * 0.45) * np.exp(-t * 3.5),
    ], axis=1))

    _mk("action/katana_unsheathe_whoosh.wav", 0.65, lambda t, n: (
        lambda env: np.stack([
            sum(
                _bp(rng.normal(0, 1, n), f0, min(7800, f0 + 450)) * ((t >= i * 0.14) & (t < (i + 1.5) * 0.14))
                for i, f0 in enumerate([1500, 2400, 3600, 5100])
            ) * 0.42 * env + _bp(rng.normal(0, 1, n), 350, 1400) * 0.25 * env,
            sum(
                _bp(rng.normal(0, 1, n), f0, min(7800, f0 + 450)) * ((t >= i * 0.14) & (t < (i + 1.5) * 0.14))
                for i, f0 in enumerate([1500, 2400, 3600, 5100])
            ) * 0.42 * env + _bp(rng.normal(0, 1, n), 350, 1400) * 0.25 * env,
        ], axis=1)
    )(np.sin(np.pi * t / t[-1])))

    def _steel_clang(t, n):
        # 25ms sharp noise transient + 14 inharmonic high partials (1.8k-7.5kHz) + midrange crunch + sub thump
        transient = _bp(rng.normal(0, 1, n), 1200, 7800) * 0.65 * (t < 0.025)
        inharm_freqs = [1847, 2113, 2477, 2861, 3191, 3673, 4129, 4591, 5023, 5581, 6133, 6689, 7109, 7487]
        partials = sum(
            np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi)) * (0.11 / (1 + 0.15 * i)) * np.exp(-t * (8.5 + i * 0.9))
            for i, f in enumerate(inharm_freqs)
        )
        crunch = _bp(rng.normal(0, 1, n), 600, 1400) * 0.48 * np.exp(-t * 9.0)
        sub = np.sin(2 * np.pi * (80 * np.exp(-t * 4.0) + 35) * t) * 0.55 * np.exp(-t * 6.5)
        s = np.clip(transient + partials + crunch + sub, -0.95, 0.95)
        return np.stack([s, s * 0.96], axis=1)

    _mk("action/steel_clang_massive.wav", 0.75, _steel_clang)

    _mk("action/sub_bass_shockwave.wav", 1.4, lambda t, n: np.stack([
        np.sin(2 * np.pi * (110 * np.exp(-t * 4.5) + 32) * t) * 0.85 * np.exp(-t * 2.8),
        np.sin(2 * np.pi * (110 * np.exp(-t * 4.5) + 32) * t) * 0.85 * np.exp(-t * 2.8),
    ], axis=1))

    _mk("action/sparks_crackle_burst.wav", 1.2, lambda t, n: np.stack([
        _bp(rng.normal(0, 1, n), 2200, 7800) * 0.50 * (rng.random(n) > 0.55) * np.exp(-t * 2.2),
        _bp(rng.normal(0, 1, n), 2200, 7800) * 0.50 * (rng.random(n) > 0.55) * np.exp(-t * 2.2),
    ], axis=1))

    _mk("action/visor_glass_shatter.wav", 0.9, lambda t, n: np.stack([
        _bp(rng.normal(0, 1, n), 2800, 8000) * 0.65 * (rng.random(n) > 0.35) * np.exp(-t * 4.0),
        _bp(rng.normal(0, 1, n), 2800, 8000) * 0.65 * (rng.random(n) > 0.35) * np.exp(-t * 4.0),
    ], axis=1))

    _mk("action/electric_short_sputter.wav", 0.85, lambda t, n: np.stack([
        (np.sin(2 * np.pi * 120 * t) * 0.3 + _bp(rng.normal(0, 1, n), 1500, 5800) * 0.45) * (rng.random(n) > 0.3) * np.exp(-t * 3.0),
        (np.sin(2 * np.pi * 120 * t) * 0.3 + _bp(rng.normal(0, 1, n), 1500, 5800) * 0.45) * (rng.random(n) > 0.3) * np.exp(-t * 3.0),
    ], axis=1))

    def _blade_settle(t, n):
        scrape = _bp(rng.normal(0, 1, n), 1900, 5600) * 0.45 * np.exp(-t * 22.0)
        inharm = sum(np.sin(2 * np.pi * f * t) * 0.08 * np.exp(-t * 38.0) for f in (2137, 3491, 4729, 6113))
        s = np.clip(scrape + inharm, -0.9, 0.9)
        return np.stack([s, s], axis=1)

    _mk("action/blade_guard_settle.wav", 0.18, _blade_settle)

    # --- Horror Story Reels SFX ---
    def _floorboard_steps(t, n):
        out = np.zeros(n, dtype=np.float64)
        for st_t in (0.05, 0.65, 1.25):
            idx = int(st_t * SAMPLE_RATE)
            if idx < n:
                seg_n = min(n - idx, int(0.32 * SAMPLE_RATE))
                tt = np.arange(seg_n) / SAMPLE_RATE
                thud = np.sin(2 * np.pi * (95 * np.exp(-tt * 9.0) + 42) * tt) * 0.55 * np.exp(-tt * 14.0)
                creak = np.sin(2 * np.pi * (240 + 65 * np.sin(2 * np.pi * 14 * tt)) * tt) * 0.25 * np.exp(-tt * 8.0)
                out[idx : idx + seg_n] += thud + creak
        s = np.clip(out, -0.92, 0.92)
        return np.stack([s, s * 0.95], axis=1)

    _mk("horror/heavy_floorboard_footsteps.wav", 1.8, _floorboard_steps)

    _mk("horror/wooden_door_creak.wav", 1.6, lambda t, n: np.stack([
        (np.sin(2 * np.pi * (185 + 90 * np.sin(2 * np.pi * 3.2 * t)) * t) * 0.35 + _bp(rng.normal(0, 1, n), 380, 1400) * 0.18) * np.sin(np.pi * t / t[-1]),
        (np.sin(2 * np.pi * (188 + 90 * np.sin(2 * np.pi * 3.2 * t)) * t) * 0.35 + _bp(rng.normal(0, 1, n), 380, 1400) * 0.18) * np.sin(np.pi * t / t[-1]),
    ], axis=1))

    _mk("horror/lightbulb_buzz_flicker.wav", 1.0, lambda t, n: np.stack([
        (np.sin(2 * np.pi * 120 * t) * 0.32 + _bp(rng.normal(0, 1, n), 1400, 5600) * 0.28) * (((t > 0.08) & (t < 0.20)) | ((t > 0.32) & (t < 0.45)) | (t > 0.58)),
        (np.sin(2 * np.pi * 120 * t) * 0.32 + _bp(rng.normal(0, 1, n), 1400, 5600) * 0.28) * (((t > 0.08) & (t < 0.20)) | ((t > 0.32) & (t < 0.45)) | (t > 0.58)),
    ], axis=1))

    _mk("horror/deep_sub_hook_boom.wav", 1.6, lambda t, n: np.stack([
        np.sin(2 * np.pi * (88 * np.exp(-t * 3.5) + 30) * t) * 0.85 * np.exp(-t * 2.2),
        np.sin(2 * np.pi * (88 * np.exp(-t * 3.5) + 30) * t) * 0.85 * np.exp(-t * 2.2),
    ], axis=1))

    def _jumpscare_scream_slam(t, n):
        # Layered horror scream formant + dissonant violin screech + sub-bass slam (-1 dB peak)
        sub_slam = np.sin(2 * np.pi * (135 * np.exp(-t * 6.5) + 34) * t) * 0.90 * np.exp(-t * 2.5)
        vib = 18 * np.sin(2 * np.pi * 24 * t)
        screech = (
            np.sin(2 * np.pi * (1240 + vib) * t) * 0.35
            + np.sin(2 * np.pi * (1315 + vib * 1.1) * t) * 0.35
            + np.sin(2 * np.pi * (2480 - vib) * t) * 0.22
        ) * np.exp(-t * 2.0)
        scream_noise = _bp(rng.normal(0, 1, n), 750, 3400) * 0.55 * np.exp(-t * 2.1)
        raw = np.tanh((sub_slam + screech + scream_noise) * 1.6)
        peak = np.max(np.abs(raw)) or 1.0
        target = 10 ** (-1.0 / 20.0)  # -1 dB peak
        s = raw * (target / peak)
        return np.stack([s, s], axis=1)

    _mk("horror/jumpscare_scream_slam.wav", 1.35, _jumpscare_scream_slam)

    return sfx_root


def resolve_sfx_path(sfx_name: str, sfx_root: Path = DEFAULT_SFX_ROOT) -> Path | None:
    """Real-WAV-first loader: prefers custom/real WAVs in assets/sfx/ before procedural assets."""
    rel = sfx_name if sfx_name.endswith(".wav") else f"{sfx_name}.wav"
    for cand in (sfx_root / "custom" / rel, sfx_root / rel):
        if cand.exists() and cand.is_file():
            return cand
    return None


def build_sfx_bus(
    timeline: list[dict[str, Any]],
    total_duration: float,
    output_wav: Path,
    sfx_root: Path = DEFAULT_SFX_ROOT,
    ambience_rel: str = "ambience/heavy_rain_window.wav",
    ambience_gain_db: float = -28.0,
    silence_windows: list[tuple[float, float]] | None = None,
) -> Path:
    """Build Bus 2 (Timed SFX cues + -6dB attenuated Ambience bed with silence_drop automation)."""
    ensure_sfx_bank(sfx_root)
    output_wav.parent.mkdir(parents=True, exist_ok=True)

    cmd = ["ffmpeg", "-y", "-f", "lavfi", "-t", f"{total_duration:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
    filter_parts: list[str] = []
    mix_labels: list[str] = ["[0:a]"]
    idx = 1

    amb_path = resolve_sfx_path(ambience_rel, sfx_root)
    if amb_path:
        cmd.extend(["-stream_loop", "-1", "-i", str(amb_path)])
        fade_out_st = max(0.0, total_duration - 2.0)
        amb_filters = [
            f"[{idx}:a]atrim=0:{total_duration:.3f},asetpts=PTS-STARTPTS",
            "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo",
            f"volume={ambience_gain_db}dB",
        ]
        # Multi-bus silence drop: dip ambience by -16 dB (0.158) during silence_drop windows
        for ds, de in (silence_windows or []):
            amb_filters.append(f"volume=enable='between(t,{ds:.3f},{de:.3f})':volume=0.158")
        amb_filters.extend([f"afade=t=in:st=0:d=1.0,afade=t=out:st={fade_out_st:.2f}:d=2.0[amb]"])
        filter_parts.append(",".join(amb_filters))
        mix_labels.append("[amb]")
        idx += 1

    for item in timeline:
        for cue in item.get("sfx_cues", []):
            sfx_path = resolve_sfx_path(cue["sfx"], sfx_root)
            if not sfx_path:
                continue
            delay_ms = max(0, int(round((item["start"] * 1000.0) + float(cue.get("offset_ms", 0)))))
            gain_db = float(cue.get("gain_db", -8.0))
            cmd.extend(["-i", str(sfx_path)])
            lbl = f"[s{idx}]"
            filter_parts.append(
                f"[{idx}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"volume={gain_db}dB,adelay={delay_ms}|{delay_ms}{lbl}"
            )
            mix_labels.append(lbl)
            idx += 1

    filter_parts.append(f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:normalize=0,alimiter=limit=0.95[out]")
    cmd.extend(["-filter_complex", ";".join(filter_parts), "-map", "[out]", "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(output_wav)])
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return output_wav
