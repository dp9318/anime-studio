#!/usr/bin/env python3
"""Multi-track MIDI + FluidSynth + FFmpeg tape-warmth orchestral score engine.

Composes dynamic emotional cues (no repetitive loops) driven by storyboard timestamps:
- melancholy_sparse: Deep cello drone + sparse slow minor piano phrases (2-4s space).
- silence_drop: Rapid -24 dB dip into near-silence before a twist/reveal.
- dread_tension: Low sub-bass pulse + dissonant sustained strings + muted metallic hits.
- tender_farewell: High-register solo piano + warm soft string swell -> natural silence.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path
from typing import Any

from midiutil import MIDIFile


DEFAULT_FLUIDSYNTH_BIN = r"d:\proj\Video Gen\tools\fluidsynth\fluidsynth-v2.6.4-win10-x64-cpp11\bin\fluidsynth.exe"
DEFAULT_SOUNDFONT = r"d:\proj\Video Gen\tools\soundfonts\GeneralUser_GS.sf2"
SAMPLE_RATE = 48000
TEMPO_BPM = 60  # 1 beat == 1.0 second for exact timestamp alignment


def _add_melancholy_sparse(midi: MIDIFile, t0: float, t1: float) -> None:
    """Deep cello drone + sparse slow D-minor piano chords with 2-4s breathing space."""
    dur = t1 - t0
    if dur <= 0.5:
        return
    # Track 1: Deep Cello drone (D2 / A2)
    midi.addNote(1, 1, 38, t0, max(1.0, dur - 0.3), 56)
    if dur > 4.0:
        midi.addNote(1, 1, 45, t0 + dur * 0.45, max(1.0, dur * 0.50), 48)

    # Track 0: Sparse felt piano phrases separated by 2.8-3.5s
    phrases = [
        (0.4, [62, 69, 74], 54, 2.4),     # Dm
        (3.6, [65, 69, 72], 48, 2.2),     # Fmaj
        (7.0, [58, 65, 74], 50, 2.6),     # Bbmaj7
        (10.6, [57, 64, 72], 46, 2.8),    # Am
    ]
    for offset, notes, vel, ndur in phrases:
        nt = t0 + offset
        if nt + 0.5 < t1:
            for i, p in enumerate(notes):
                midi.addNote(0, 0, p, nt + i * 0.14, min(ndur, t1 - nt), vel - i * 4)


def _add_dread_tension(midi: MIDIFile, t0: float, t1: float, action_punch: bool = False) -> None:
    """Low sub-bass pulse + dissonant strings + Taiko drums (GM 116) & brass accents on action cues."""
    dur = t1 - t0
    if dur <= 0.5:
        return
    # Track 2: Dissonant sustained/staccato strings (D4 + Eb4 + A4)
    for p in (62, 63, 69):
        midi.addNote(2, 2, p, t0 + 0.05, max(0.8, dur - 0.25), 96 if action_punch else 68)

    # Track 1: Low cello/contrabass staccato pulses
    step = 0.50 if action_punch else 1.40
    cur = t0 + 0.1
    while cur + 0.35 < t1:
        midi.addNote(1, 1, 38, cur, 0.35 if action_punch else 1.0, 112 if action_punch else 78)
        cur += step

    # Track 3: Taiko drums (GM 116) + Brass accents (GM 61)
    if action_punch:
        cur = t0
        while cur + 0.4 < t1:
            midi.addNote(3, 3, 43, cur, 0.45, 118)
            if cur + 0.75 < t1:
                midi.addNote(3, 3, 43, cur + 0.75, 0.35, 108)
            midi.addNote(4, 4, 50, cur, 0.9, 110)
            cur += 1.5
    else:
        cur = t0 + 0.8
        while cur + 0.5 < t1:
            midi.addNote(3, 3, 43, cur, 0.8, 86)
            cur += 2.4


def _add_tender_farewell(midi: MIDIFile, t0: float, t1: float) -> None:
    """Strip low-end tension; delicate high-register solo piano + warm string swell."""
    dur = t1 - t0
    if dur <= 0.5:
        return
    # Track 2: Warm high string swell (F4, A4, C5, E5)
    for p in (65, 69, 72, 76):
        midi.addNote(2, 2, p, t0 + 0.3, max(1.0, dur - 0.8), 46)

    # Track 0: Delicate high-register solo piano melody decaying cleanly
    melody = [
        (0.2, 81, 56, 1.8),   # A5
        (1.4, 79, 50, 1.6),   # G5
        (2.5, 77, 54, 2.0),   # F5
        (3.9, 76, 46, 2.2),   # E5
        (5.4, 74, 48, 2.8),   # D5
    ]
    for offset, pitch, vel, ndur in melody:
        nt = t0 + offset
        if nt + 0.4 < t1:
            midi.addNote(0, 0, pitch, nt, min(ndur, t1 - nt), vel)


def extract_silence_windows(cues: list[dict[str, Any]], duration_sec: float) -> list[tuple[float, float]]:
    """Compute (start, end) silence_drop windows from storyboard mood cues."""
    import re
    windows: list[tuple[float, float]] = []
    for cue in cues:
        s = float(cue["start"])
        e = min(duration_sec, float(cue["end"]))
        mood = str(cue.get("mood", "")).lower()
        if "silence_drop" in mood:
            m = re.search(r"(\d+)ms", mood)
            drop_at = s + (int(m.group(1)) / 1000.0 if m else 0.0)
            if drop_at < e:
                windows.append((drop_at, e))
    return windows


def generate_score(
    duration_sec: float,
    output_wav: Path,
    cues: list[dict[str, Any]] | None = None,
    fluidsynth_bin: str = DEFAULT_FLUIDSYNTH_BIN,
    soundfont: str = DEFAULT_SOUNDFONT,
    act1_gain: float = 0.85,
    act2_gain: float = 0.95,
    act3_gain: float = 1.00,
) -> Path:
    """Compose timestamped MIDI cues, render via FluidSynth, and apply 1990s OVA tape warmth."""
    if not shutil.which(fluidsynth_bin) and not Path(fluidsynth_bin).exists():
        raise FileNotFoundError(f"FluidSynth not found at {fluidsynth_bin}")
    if not Path(soundfont).exists():
        raise FileNotFoundError(f"SoundFont not found at {soundfont}")

    if not cues:
        t1 = duration_sec * 0.34
        t2 = duration_sec * 0.68
        cues = [
            {"start": 0.0, "end": t1, "mood": "melancholy_sparse"},
            {"start": t1, "end": t2, "mood": "dread_tension"},
            {"start": t2, "end": duration_sec, "mood": "tender_farewell"},
        ]

    midi = MIDIFile(5)
    for trk, name, prog in [
        (0, "FeltPiano", 0),       # Acoustic Grand Piano
        (1, "CelloDrone", 42),     # Cello
        (2, "WarmStrings", 49),    # String Ensemble 2 (Slow)
        (3, "TaikoDrums", 116),    # Taiko Drum
        (4, "BrassSection", 61),   # Brass Section
    ]:
        midi.addTrackName(trk, 0, name)
        midi.addTempo(trk, 0, TEMPO_BPM)
        midi.addProgramChange(trk, trk, 0, prog)

    silence_drops = extract_silence_windows(cues, duration_sec)
    for cue in cues:
        s = float(cue["start"])
        e = min(duration_sec, float(cue["end"]))
        mood = str(cue.get("mood", "melancholy_sparse")).lower()
        if "silence_drop" in mood:
            drop_at = s + 2.3 if "2300ms" in mood else s
            if drop_at > s:
                _add_melancholy_sparse(midi, s, min(e, drop_at))
        elif any(k in mood for k in ("taiko", "combat", "dissonant")):
            _add_dread_tension(midi, s, e, action_punch=True)
        elif "dread" in mood:
            _add_dread_tension(midi, s, e, action_punch=False)
        elif any(k in mood for k in ("tender", "piano_decay", "high_harmonic")):
            _add_tender_farewell(midi, s, e)
        else:
            _add_melancholy_sparse(midi, s, e)

    output_wav.parent.mkdir(parents=True, exist_ok=True)
    mid_path = output_wav.with_suffix(".mid")
    raw_fs_wav = output_wav.with_suffix(".fs_raw.wav")
    with open(mid_path, "wb") as mf:
        midi.writeFile(mf)

    subprocess.run(
        [fluidsynth_bin, "-ni", "-F", str(raw_fs_wav), "-r", str(SAMPLE_RATE), str(soundfont), str(mid_path)],
        check=True, capture_output=True, text=True,
    )

    # FFmpeg 1990s OVA tape-warmth + reverb + silence_drop -24dB dips + fade-in/out
    fade_out_dur = min(2.5, duration_sec * 0.20)
    fade_out_st = max(0.0, duration_sec - fade_out_dur)
    vf_parts = [
        f"atrim=0:{duration_sec:.3f},asetpts=PTS-STARTPTS",
        "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo",
        "lowpass=f=9000",
        "equalizer=f=160:width_type=o:width=1.2:g=1.5",
        "acompressor=threshold=-16dB:ratio=3:attack=15:release=180",
        "aecho=0.8:0.88:45|75|120:0.28|0.20|0.12",
    ]
    for ds, de in silence_drops:
        # -16 dB = 0.158 linear gain during silence_drop window
        vf_parts.append(f"volume=enable='between(t,{ds:.3f},{de:.3f})':volume=0.158")

    vf_parts.append("afade=t=in:st=0:d=1.0")
    vf_parts.append(f"afade=t=out:st={fade_out_st:.3f}:d={fade_out_dur:.3f}")
    vf_parts.append("alimiter=limit=0.95")

    subprocess.run(
        ["ffmpeg", "-y", "-i", str(raw_fs_wav), "-af", ",".join(vf_parts), "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(output_wav)],
        check=True, capture_output=True, text=True,
    )
    mid_path.unlink(missing_ok=True)
    raw_fs_wav.unlink(missing_ok=True)
    return output_wav


def main() -> int:
    p = argparse.ArgumentParser(description="Render 1990s OVA orchestral score via MIDI + FluidSynth.")
    p.add_argument("--duration", type=float, default=20.0)
    p.add_argument("--out", type=Path, default=Path("studio/audio/score_orchestral.wav"))
    args = p.parse_args()
    out = generate_score(args.duration, args.out)
    print(f"[bgm] Rendered FluidSynth orchestral score at {out} ({args.duration:.2f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
