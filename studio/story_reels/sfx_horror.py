#!/usr/bin/env python3
"""FluidSynth + shaped-Foley horror SFX bank for 2D Story Reels (zero 8-bit sine sirens)."""

from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
from midiutil import MIDIFile
from scipy.signal import butter, lfilter

SAMPLE_RATE = 48000
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
HORROR_SFX_DIR = ROOT_DIR / "assets" / "sfx" / "horror"
CUSTOM_HORROR_SFX_DIR = ROOT_DIR / "assets" / "sfx" / "custom" / "horror"
DEFAULT_FLUIDSYNTH = r"d:\proj\Video Gen\tools\fluidsynth\fluidsynth-v2.6.4-win10-x64-cpp11\bin\fluidsynth.exe"
DEFAULT_SOUNDFONT = r"d:\proj\Video Gen\tools\soundfonts\GeneralUser_GS.sf2"


def _save_stereo_wav(path: Path, data: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(data, -0.98, 0.98)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())


def _bp(noise: np.ndarray, lo: float, hi: float) -> np.ndarray:
    b, a = butter(3, [lo / (SAMPLE_RATE / 2), min(0.95, hi / (SAMPLE_RATE / 2))], btype="band")
    return lfilter(b, a, noise)


def _lp(noise: np.ndarray, hi: float) -> np.ndarray:
    b, a = butter(3, min(0.95, hi / (SAMPLE_RATE / 2)), btype="low")
    return lfilter(b, a, noise)


def _fluidsynth_render(midi: MIDIFile, out_wav: Path, af: str = "") -> None:
    tmp_mid = out_wav.with_suffix(".tmp.mid")
    tmp_wav = out_wav.with_suffix(".tmp.wav")
    with open(tmp_mid, "wb") as f:
        midi.writeFile(f)
    subprocess.run(
        [DEFAULT_FLUIDSYNTH, "-ni", "-F", str(tmp_wav), "-r", str(SAMPLE_RATE), DEFAULT_SOUNDFONT, str(tmp_mid)],
        check=True, capture_output=True,
    )
    cmd = ["ffmpeg", "-y", "-i", str(tmp_wav)]
    if af:
        cmd.extend(["-af", af])
    cmd.extend(["-ar", str(SAMPLE_RATE), "-ac", "2", "-c:a", "pcm_s16le", str(out_wav)])
    subprocess.run(cmd, check=True, capture_output=True)
    tmp_mid.unlink(missing_ok=True)
    tmp_wav.unlink(missing_ok=True)


def ensure_horror_sfx_bank() -> Path:
    """Build cinematic FluidSynth + shaped-Foley horror SFX (replacing raw sine sirens)."""
    HORROR_SFX_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1999)

    # 1. horror_drone.wav: FluidSynth contrabass (GM 43) + tremolo strings (GM 44) dissonant m2 bed
    midi_drone = MIDIFile(2)
    midi_drone.addTempo(0, 0, 60)
    midi_drone.addProgramChange(0, 0, 0, 43)  # Contrabass
    midi_drone.addProgramChange(1, 1, 0, 44)  # Tremolo Strings
    midi_drone.addNote(0, 0, 36, 0.0, 6.0, 95)   # C2
    midi_drone.addNote(0, 0, 37, 0.2, 5.8, 82)   # C#2 dissonant minor-2nd
    midi_drone.addNote(1, 1, 48, 0.0, 6.0, 78)   # C3 tremolo
    midi_drone.addNote(1, 1, 49, 0.5, 5.5, 72)   # C#3 tremolo
    _fluidsynth_render(
        midi_drone,
        HORROR_SFX_DIR / "horror_drone.wav",
        af="lowpass=f=2400,aecho=0.8:0.85:60|110:0.4|0.25,afade=t=in:st=0:d=0.6,afade=t=out:st=5.0:d=1.0",
    )

    # 2. bulb_flicker.wav: Realistic 60Hz electrical arc crackle + tungsten switch click
    n = int(1.0 * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE
    hum60 = (np.sin(2 * np.pi * 60 * t) * 0.14 + np.sin(2 * np.pi * 120 * t) * 0.08)
    arc = _bp(rng.normal(0, 1, n), 1800, 6800) * 0.45 * (((t > 0.06) & (t < 0.14)) | ((t > 0.28) & (t < 0.36)) | ((t > 0.52) & (t < 0.68)))
    click = _bp(rng.normal(0, 1, n), 2400, 7200) * 0.65 * (np.exp(-np.maximum(0, t - 0.06) * 90) * (t >= 0.06) + np.exp(-np.maximum(0, t - 0.28) * 90) * (t >= 0.28))
    sig = np.clip(hum60 + arc + click, -0.95, 0.95)
    _save_stereo_wav(HORROR_SFX_DIR / "bulb_flicker.wav", np.stack([sig, sig * 0.96], axis=1))

    # 3. door_creak.wav & footsteps.wav: Damped wooden thuds + filtered friction scrape
    n_dc = int(1.4 * SAMPLE_RATE)
    t_dc = np.arange(n_dc) / SAMPLE_RATE
    scrape = _bp(rng.normal(0, 1, n_dc), 240, 880) * 0.42 * (0.5 + 0.5 * np.sin(2 * np.pi * 7.5 * t_dc)) * np.sin(np.pi * t_dc / t_dc[-1])
    wood_res = _bp(rng.normal(0, 1, n_dc), 110, 260) * 0.35 * np.sin(np.pi * t_dc / t_dc[-1])
    s_dc = np.clip(scrape + wood_res, -0.92, 0.92)
    _save_stereo_wav(HORROR_SFX_DIR / "door_creak.wav", np.stack([s_dc, s_dc * 0.94], axis=1))

    n_fs = int(1.8 * SAMPLE_RATE)
    out_fs = np.zeros(n_fs, dtype=np.float64)
    for st_t in (0.06, 0.64, 1.24):
        idx = int(st_t * SAMPLE_RATE)
        seg_n = min(n_fs - idx, int(0.26 * SAMPLE_RATE))
        tt = np.arange(seg_n) / SAMPLE_RATE
        thud = _lp(rng.normal(0, 1, seg_n), 190) * 0.85 * np.exp(-tt * 15.0)
        heel = _bp(rng.normal(0, 1, seg_n), 320, 950) * 0.35 * np.exp(-tt * 22.0)
        out_fs[idx : idx + seg_n] += thud + heel
    out_fs = np.clip(out_fs, -0.95, 0.95)
    _save_stereo_wav(HORROR_SFX_DIR / "footsteps.wav", np.stack([out_fs, out_fs * 0.95], axis=1))

    # 4. deep_sub_hook_boom.wav: FluidSynth Taiko + Timpani + low sub drop
    midi_boom = MIDIFile(2)
    midi_boom.addTempo(0, 0, 120)
    midi_boom.addProgramChange(0, 0, 0, 116)  # Taiko Drum
    midi_boom.addProgramChange(1, 1, 0, 47)   # Timpani
    midi_boom.addNote(0, 0, 36, 0.0, 1.5, 127)
    midi_boom.addNote(1, 1, 36, 0.0, 1.5, 120)
    _fluidsynth_render(
        midi_boom,
        HORROR_SFX_DIR / "deep_sub_hook_boom.wav",
        af="lowpass=f=320,aecho=0.8:0.7:45|90:0.35|0.2,loudnorm=I=-12:TP=-1.5",
    )

    # 5. jumpscare_scream_slam.wav: -0.5 dB low-end cinema boom (60->25Hz + hard transient) + dissonant bowed-string screech + sharp metallic scrape (0ms hard attack, NO steam hiss)
    midi_js = MIDIFile(4)
    midi_js.addTempo(0, 0, 120)
    midi_js.addProgramChange(0, 0, 0, 40)   # Violin (bowed screech)
    midi_js.addProgramChange(1, 1, 0, 44)   # Tremolo Strings
    midi_js.addProgramChange(2, 2, 0, 116)  # Taiko Drum
    midi_js.addProgramChange(3, 3, 0, 47)   # Timpani
    for note in (84, 85, 90, 91, 96):       # Dissonant bowed-string screech cluster (m2 + tritone)
        midi_js.addNote(0, 0, note, 0.0, 1.2, 127)
    for note in (60, 61, 66, 72):           # Dissonant low-mid strings
        midi_js.addNote(1, 1, note, 0.0, 1.1, 127)
    midi_js.addNote(2, 2, 36, 0.0, 1.2, 127)
    midi_js.addNote(3, 3, 36, 0.0, 1.2, 127)

    fs_js_wav = HORROR_SFX_DIR / "_tmp_fs_js.wav"
    _fluidsynth_render(midi_js, fs_js_wav, af="aecho=0.8:0.8:18|42:0.4|0.2")
    with wave.open(str(fs_js_wav), "rb") as wf:
        raw_fs = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float64) / 32768.0
    fs_arr = raw_fs.reshape(-1, 2)[: int(1.35 * SAMPLE_RATE)]
    fs_js_wav.unlink(missing_ok=True)

    n_js = len(fs_arr)
    t_js = np.arange(n_js) / SAMPLE_RATE
    # Punchy 60Hz->25Hz cinema boom + hard-clipped 12ms transient
    sub_boom = np.sin(2 * np.pi * (60 * np.exp(-t_js * 6.0) + 25) * t_js) * 1.15 * np.exp(-t_js * 2.3)
    hard_transient = np.tanh(np.sin(2 * np.pi * 140 * t_js) * 4.0) * 0.85 * np.exp(-t_js * 45.0)
    # Sharp distorted metallic scrape (inharmonic partials, NO white-noise steam hiss)
    inharm = sum(
        np.sin(2 * np.pi * f * t_js + rng.uniform(0, 2 * np.pi)) * (0.14 / (1 + 0.12 * i)) * np.exp(-t_js * (9.5 + i * 0.8))
        for i, f in enumerate((2137, 2689, 3191, 3847, 4421, 5113, 5741))
    )
    metal_scrape = np.tanh(inharm * 2.2) * 0.65
    mono_hit = sub_boom + hard_transient + metal_scrape
    combined = np.tanh((fs_arr * 1.25 + np.stack([mono_hit, mono_hit], axis=1)) * 1.55)
    peak = np.max(np.abs(combined)) or 1.0
    target = 10 ** (-0.5 / 20.0)  # -0.5 dB peak, 0ms instant attack
    _save_stereo_wav(HORROR_SFX_DIR / "jumpscare_scream_slam.wav", combined * (target / peak))

    # 6. clock_tick.wav (soft analog clock tick-tock)
    n_ct = int(2.0 * SAMPLE_RATE)
    out_ct = np.zeros(n_ct, dtype=np.float64)
    for k, st_t in enumerate((0.05, 1.05)):
        idx = int(st_t * SAMPLE_RATE)
        seg_n = min(n_ct - idx, int(0.06 * SAMPLE_RATE))
        tt = np.arange(seg_n) / SAMPLE_RATE
        f0 = 1850 if k == 0 else 1550
        out_ct[idx : idx + seg_n] = (_bp(rng.normal(0, 1, seg_n), f0 - 350, f0 + 450) * 0.6 + np.sin(2 * np.pi * f0 * tt) * 0.25) * np.exp(-tt * 75.0)
    _save_stereo_wav(HORROR_SFX_DIR / "clock_tick.wav", np.stack([out_ct, out_ct * 0.95], axis=1))

    # 7. distant_dog_bark.wav (eerie muffled distant bark)
    n_db = int(1.4 * SAMPLE_RATE)
    out_db = np.zeros(n_db, dtype=np.float64)
    for st_t in (0.08, 0.52):
        idx = int(st_t * SAMPLE_RATE)
        seg_n = min(n_db - idx, int(0.22 * SAMPLE_RATE))
        tt = np.arange(seg_n) / SAMPLE_RATE
        f = 340 * np.exp(-tt * 3.0) + 160
        out_db[idx : idx + seg_n] = _bp(np.sin(2 * np.pi * f * tt) * 0.6 + rng.normal(0, 0.25, seg_n), 180, 900) * np.sin(np.pi * tt / tt[-1])
    _save_stereo_wav(HORROR_SFX_DIR / "distant_dog_bark.wav", np.stack([out_db, out_db * 0.9], axis=1))

    # 8. paper_flick.wav (scrapbook card flick)
    n_pf = int(0.35 * SAMPLE_RATE)
    t_pf = np.arange(n_pf) / SAMPLE_RATE
    s_pf = _bp(rng.normal(0, 1, n_pf), 900, 4200) * 0.45 * np.exp(-t_pf * 18.0)
    _save_stereo_wav(HORROR_SFX_DIR / "paper_flick.wav", np.stack([s_pf, s_pf], axis=1))

    return HORROR_SFX_DIR


def resolve_horror_sfx(name: str) -> Path | None:
    rel = name if name.endswith(".wav") else f"{name}.wav"
    for cand in (CUSTOM_HORROR_SFX_DIR / rel, HORROR_SFX_DIR / rel, ROOT_DIR / "assets" / "sfx" / rel):
        if cand.exists() and cand.is_file():
            return cand
    return None


if __name__ == "__main__":
    ensure_horror_sfx_bank()
    print("[sfx_horror] Generated FluidSynth + Foley horror SFX in", HORROR_SFX_DIR)
