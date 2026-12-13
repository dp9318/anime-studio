#!/usr/bin/env python3
"""Original 3-act 1990s sci-fi noir OVA instrumental score synthesizer.

Generates a 100% original, royalty-free 48 kHz stereo WAV track using NumPy & SciPy:
- Act I  (0% - 33%): Lonely atmospheric synth pad, distant rain ambience, sparse melancholic piano.
- Act II (33% - 68%): Subtle tension, pulsing low-frequency sub-bass, radio static texture, rising strings.
- Act III(68% - 100%): Emotional piano melody, warm sustained strings, restrained climax, gradual fade.
"""

from __future__ import annotations

import argparse
import wave
from pathlib import Path

import numpy as np
from scipy.signal import butter, lfilter


SAMPLE_RATE = 48000


def midi_to_hz(midi: int) -> float:
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


def lowpass(sig: np.ndarray, cutoff_hz: float, sr: int = SAMPLE_RATE, order: int = 2) -> np.ndarray:
    b, a = butter(order, min(0.95, cutoff_hz / (0.5 * sr)), btype="low")
    return lfilter(b, a, sig)


def bandpass(sig: np.ndarray, low_hz: float, high_hz: float, sr: int = SAMPLE_RATE, order: int = 2) -> np.ndarray:
    b, a = butter(order, [low_hz / (0.5 * sr), min(0.95, high_hz / (0.5 * sr))], btype="band")
    return lfilter(b, a, sig)


def synth_piano_note(freq: float, dur: float, sr: int = SAMPLE_RATE, velocity: float = 0.7) -> np.ndarray:
    """Warm electric/acoustic hybrid 1990s anime piano tone."""
    n = int(dur * sr)
    t = np.linspace(0.0, dur, n, endpoint=False)
    env = np.minimum(1.0, t / 0.012) * np.exp(-t * 2.1)
    # Fundamental + soft 2nd/3rd harmonics with slight FM warmth
    mod = 0.35 * np.exp(-t * 6.0) * np.sin(2 * np.pi * freq * 2.0 * t)
    tone = (
        0.65 * np.sin(2 * np.pi * freq * t + mod)
        + 0.25 * np.sin(2 * np.pi * freq * 2.0 * t) * np.exp(-t * 3.0)
        + 0.10 * np.sin(2 * np.pi * freq * 3.0 * t) * np.exp(-t * 5.0)
    )
    return velocity * env * tone


def synth_pad_chord(freqs: list[float], dur: float, sr: int = SAMPLE_RATE, brightness: float = 900.0) -> np.ndarray:
    """Stereo detuned analog synth pad / string ensemble."""
    n = int(dur * sr)
    t = np.linspace(0.0, dur, n, endpoint=False)
    attack = min(1.2, dur * 0.28)
    release = min(1.4, dur * 0.30)
    env = np.minimum(1.0, t / max(0.05, attack)) * np.minimum(1.0, (dur - t) / max(0.05, release))
    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)
    for idx, f in enumerate(freqs):
        detune = 0.0035 * (1 if idx % 2 == 0 else -1)
        s1 = np.sin(2 * np.pi * f * (1.0 - detune) * t) + 0.35 * np.sin(2 * np.pi * 2 * f * (1.0 - detune) * t)
        s2 = np.sin(2 * np.pi * f * (1.0 + detune) * t) + 0.35 * np.sin(2 * np.pi * 2 * f * (1.0 + detune) * t)
        left += 0.6 * s1 + 0.4 * s2
        right += 0.4 * s1 + 0.6 * s2
    left = lowpass(left / max(1, len(freqs)), brightness, sr) * env
    right = lowpass(right / max(1, len(freqs)), brightness, sr) * env
    return np.stack([left, right], axis=1)


def apply_stereo_reverb(stereo: np.ndarray, sr: int = SAMPLE_RATE, wet: float = 0.28) -> np.ndarray:
    """Lightweight multi-tap Schroeder-style stereo delay/reverb."""
    out = stereo.copy()
    taps_ms = [(37, 0.35), (59, 0.28), (89, 0.22), (131, 0.16)]
    for ms, gain in taps_ms:
        d = int(ms * sr / 1000)
        if d < len(stereo):
            delayed = np.zeros_like(stereo)
            delayed[d:, 0] = stereo[:-d, 1] * gain
            delayed[d:, 1] = stereo[:-d, 0] * gain
            out += wet * delayed
    return out


def generate_score(
    duration_sec: float,
    output_wav: Path,
    act1_gain: float = 0.85,
    act2_gain: float = 0.95,
    act3_gain: float = 1.00,
    seed: int = 1996,
) -> Path:
    """Synthesize a continuous 3-act 1990s sci-fi noir OVA score at 48 kHz stereo."""
    rng = np.random.default_rng(seed)
    n_samples = int(max(3.0, duration_sec) * SAMPLE_RATE)
    t_all = np.linspace(0.0, duration_sec, n_samples, endpoint=False)
    mix = np.zeros((n_samples, 2), dtype=np.float64)

    t_act1_end = duration_sec * 0.33
    t_act2_end = duration_sec * 0.68

    # 1. Lonely rain / analog room air bed across full film
    noise_l = lowpass(rng.normal(0.0, 1.0, n_samples), 1400.0)
    noise_r = lowpass(rng.normal(0.0, 1.0, n_samples), 1400.0)
    mix[:, 0] += 0.028 * noise_l
    mix[:, 1] += 0.028 * noise_r

    # 2. Pad / String progression across the 3 acts (D minor -> Bbmaj7 -> Gm7 -> A7sus4 -> Dm9)
    chords = [
        (0.0, t_act1_end, [50, 57, 62, 65], 650.0, act1_gain * 0.30),
        (t_act1_end * 0.9, t_act2_end, [46, 53, 58, 62], 1050.0, act2_gain * 0.34),
        (t_act2_end * 0.92, duration_sec, [50, 57, 60, 64, 65], 1450.0, act3_gain * 0.38),
    ]
    for start_s, end_s, midi_notes, bright, gain in chords:
        i0 = max(0, int(start_s * SAMPLE_RATE))
        i1 = min(n_samples, int(end_s * SAMPLE_RATE))
        if i1 - i0 > SAMPLE_RATE // 2:
            pad = synth_pad_chord([midi_to_hz(m) for m in midi_notes], (i1 - i0) / SAMPLE_RATE, brightness=bright)
            mix[i0:i1] += gain * pad[: i1 - i0]

    # 3. Act II pulsing sub-bass & radio static texture
    act2_mask = np.clip((t_all - t_act1_end) / 0.8, 0.0, 1.0) * np.clip((t_act2_end + 1.0 - t_all) / 1.0, 0.0, 1.0)
    pulse = 0.5 + 0.5 * np.sin(2 * np.pi * 1.25 * t_all)
    sub_bass = np.sin(2 * np.pi * midi_to_hz(38) * t_all) * pulse * act2_mask * act2_gain * 0.16
    radio_tex = bandpass(rng.normal(0.0, 1.0, n_samples), 1800.0, 4200.0) * (0.3 + 0.7 * pulse) * act2_mask * 0.022
    mix[:, 0] += sub_bass + radio_tex
    mix[:, 1] += sub_bass - radio_tex * 0.6

    # 4. Sparse melancholic piano (Act I) -> emotional melody (Act III)
    # D minor motif: D5, A4, F5, E5, C5, D5
    motif = [74, 69, 77, 76, 72, 74, 69, 65]
    note_times = np.linspace(0.4, max(1.0, duration_sec - 1.8), max(4, int(duration_sec / 1.35)))
    for idx, nt in enumerate(note_times):
        note_midi = motif[idx % len(motif)]
        in_act3 = nt >= t_act2_end * 0.92
        vel = (0.34 * act3_gain) if in_act3 else (0.24 * act1_gain)
        note_dur = 2.4 if in_act3 else 1.8
        tone = synth_piano_note(midi_to_hz(note_midi), note_dur, velocity=vel)
        i0 = int(nt * SAMPLE_RATE)
        i1 = min(n_samples, i0 + len(tone))
        if i1 > i0:
            pan = 0.45 if idx % 2 == 0 else 0.55
            mix[i0:i1, 0] += tone[: i1 - i0] * (1.0 - pan * 0.3)
            mix[i0:i1, 1] += tone[: i1 - i0] * (0.7 + pan * 0.3)

    # 5. Stereo reverb + smooth fade-in / fade-out + soft limiting
    mix = apply_stereo_reverb(mix, wet=0.30)
    fade_in = np.minimum(1.0, t_all / min(1.5, duration_sec * 0.15))
    fade_out = np.minimum(1.0, (duration_sec - t_all) / min(2.2, duration_sec * 0.22))
    mix *= (fade_in * fade_out)[:, None]

    peak = float(np.max(np.abs(mix)))
    if peak > 0.0:
        mix = np.tanh(mix / max(1.0, peak * 1.05)) * 0.85

    pcm16 = (np.clip(mix, -1.0, 1.0) * 32767.0).astype(np.int16)
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm16.tobytes())
    return output_wav


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a 3-act 1990s sci-fi noir OVA instrumental score (48kHz stereo WAV).")
    parser.add_argument("--duration", type=float, default=15.0, help="Target score duration in seconds")
    parser.add_argument("--out", type=Path, default=Path("studio/audio/score_noir.wav"), help="Output WAV path")
    parser.add_argument("--act1-gain", type=float, default=0.85)
    parser.add_argument("--act2-gain", type=float, default=0.95)
    parser.add_argument("--act3-gain", type=float, default=1.00)
    args = parser.parse_args()
    out = generate_score(args.duration, args.out, args.act1_gain, args.act2_gain, args.act3_gain)
    print(f"[bgm] Generated 48kHz stereo score at {out} ({args.duration:.2f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
