#!/usr/bin/env python3
"""Full dual-language production orchestrator for THE LAST TRANSMISSION."""

from __future__ import annotations

import argparse
import html
import json
import math
import shutil
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import butter, lfilter

STUDIO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(STUDIO_DIR))
import compose_bgm  # noqa: E402
import make_movie as mm  # noqa: E402
import render_shot as rs  # noqa: E402


def format_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hrs = ms_total // 3_600_000
    mins = (ms_total % 3_600_000) // 60_000
    secs = (ms_total % 60_000) // 1000
    ms = ms_total % 1000
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def write_srt(timeline: list[dict[str, Any]], srt_path: Path) -> None:
    lines: list[str] = []
    idx = 1
    for item in timeline:
        dlg = (item.get("dialogue") or "").strip()
        if not dlg:
            continue
        speaker_id = item.get("speaker_id") or ""
        speaker_name = item.get("speaker_name") or ""
        text = dlg if (speaker_id == "narrator" or not speaker_name) else f"{speaker_name}: {dlg}"
        t0 = format_srt_time(item["start"])
        t1 = format_srt_time(item["start"] + item["duration"])
        lines.extend([str(idx), f"{t0} --> {t1}", text, ""])
        idx += 1
    srt_path.parent.mkdir(parents=True, exist_ok=True)
    srt_path.write_text("\n".join(lines), encoding="utf-8")


def synth_tts(
    text: str,
    voice: str,
    output_mp3: Path,
    rate: str | None = None,
    pitch: str | None = None,
    radio_filter: bool = False,
) -> Path:
    output_mp3.parent.mkdir(parents=True, exist_ok=True)
    raw_mp3 = output_mp3.with_suffix(".raw.mp3") if radio_filter else output_mp3
    cmd = ["edge-tts", "--voice", voice, "--text", text, "--write-media", str(raw_mp3)]
    if rate:
        cmd.extend([f"--rate={rate}"])
    if pitch:
        cmd.extend([f"--pitch={pitch}"])
    subprocess.run(cmd, check=True)

    if radio_filter:
        ff_cmd = [
            "ffmpeg", "-y", "-i", str(raw_mp3),
            "-af", "highpass=f=320,lowpass=f=2800,acompressor=threshold=-18dB:ratio=4,volume=1.15",
            "-ar", "48000", "-ac", "2", str(output_mp3),
        ]
        subprocess.run(ff_cmd, check=True, capture_output=True, text=True)
        raw_mp3.unlink(missing_ok=True)
    return output_mp3


def generate_sfx_bed(duration_sec: float, act2_start: float, act3_start: float, output_wav: Path) -> Path:
    """Synthesize subtle rain/wind, 60Hz electrical hum, and Act II radio static."""
    sr = 48000
    rng = np.random.default_rng(2096)
    n = int(max(3.0, duration_sec) * sr)
    t = np.linspace(0.0, duration_sec, n, endpoint=False)

    def lp(sig: np.ndarray, fc: float) -> np.ndarray:
        b, a = butter(2, min(0.95, fc / (0.5 * sr)), btype="low")
        return lfilter(b, a, sig)

    def bp(sig: np.ndarray, f1: float, f2: float) -> np.ndarray:
        b, a = butter(2, [f1 / (0.5 * sr), min(0.95, f2 / (0.5 * sr))], btype="band")
        return lfilter(b, a, sig)

    # Rain & wind ambience
    rain_l = lp(rng.normal(0.0, 1.0, n), 1800.0) * 0.022
    rain_r = lp(rng.normal(0.0, 1.0, n), 1800.0) * 0.022
    # Subtle 60Hz control-room electrical hum
    hum = (np.sin(2 * np.pi * 60.0 * t) * 0.008 + np.sin(2 * np.pi * 120.0 * t) * 0.004)
    # Act II radio tuning static
    act2_mask = np.clip((t - act2_start) / 0.5, 0.0, 1.0) * np.clip((act3_start - t) / 0.5, 0.0, 1.0)
    static = bp(rng.normal(0.0, 1.0, n), 1500.0, 4500.0) * 0.018 * act2_mask

    sfx = np.stack([rain_l + hum + static, rain_r + hum - static * 0.7], axis=1)
    fade_in = np.minimum(1.0, t / 1.0)
    fade_out = np.minimum(1.0, (duration_sec - t) / 2.0)
    sfx *= (fade_in * fade_out)[:, None]

    pcm16 = (np.clip(sfx, -1.0, 1.0) * 32767.0).astype(np.int16)
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return output_wav


def mix_film_audio(
    timeline: list[dict[str, Any]],
    total_duration: float,
    bgm_wav: Path,
    sfx_wav: Path,
    output_wav: Path,
    recede_at: float,
) -> Path:
    """Mix dialogue + SFX + continuous 3-act BGM with sidechain ducking and final fade-to-silence."""
    dialogue_items = [item for item in timeline if item.get("audio_abs")]
    cmd = ["ffmpeg", "-y", "-f", "lavfi", "-t", f"{total_duration:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
    filter_parts: list[str] = []
    dlg_labels = ["[0:a]"]

    idx = 1
    for item in dialogue_items:
        cmd.extend(["-i", str(item["audio_abs"])])
        delay_ms = int(round(item["start"] * 1000))
        lbl = f"[d{idx}]"
        filter_parts.append(
            f"[{idx}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,adelay={delay_ms}|{delay_ms}{lbl}"
        )
        dlg_labels.append(lbl)
        idx += 1

    filter_parts.append(f"{''.join(dlg_labels)}amix=inputs={len(dlg_labels)}:duration=first:normalize=0[dlg]")

    bgm_idx = idx
    sfx_idx = idx + 1
    cmd.extend(["-stream_loop", "-1", "-i", str(bgm_wav)])
    cmd.extend(["-stream_loop", "-1", "-i", str(sfx_wav)])

    fade_out_dur = max(2.5, total_duration - recede_at)
    fade_out_start = max(0.0, total_duration - fade_out_dur)

    filter_parts.append(
        f"[{bgm_idx}:a]atrim=0:{total_duration:.3f},asetpts=PTS-STARTPTS,"
        f"aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
        f"volume=0.38,afade=t=in:st=0:d=1.2,"
        f"afade=t=out:st={fade_out_start:.2f}:d={fade_out_dur:.2f}[bgm_pre]"
    )
    filter_parts.append(
        f"[{sfx_idx}:a]atrim=0:{total_duration:.3f},asetpts=PTS-STARTPTS,"
        f"aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
        f"volume=0.55,afade=t=out:st={fade_out_start:.2f}:d={fade_out_dur:.2f}[sfx_pre]"
    )
    filter_parts.append("[bgm_pre][sfx_pre]amix=inputs=2:duration=first:normalize=0[bed]")
    filter_parts.append("[dlg]asplit=2[dlg_sc][dlg_mix]")
    filter_parts.append("[bed][dlg_sc]sidechaincompress=threshold=0.015:ratio=4.5:attack=80:release=450[bed_ducked]")
    filter_parts.append("[dlg_mix][bed_ducked]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95[out]")

    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd.extend(["-filter_complex", ";".join(filter_parts), "-map", "[out]", "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(output_wav)])
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return output_wav


def write_film_hyperframes(
    project_dir: Path,
    title: str,
    timeline: list[dict[str, Any]],
    total_duration: float,
    master_audio_rel: str,
    width: int = 1536,
    height: int = 864,
    output_fps: int = 24,
) -> None:
    project_dir.mkdir(parents=True, exist_ok=True)
    (project_dir / "package.json").write_text(
        json.dumps(
            {
                "name": mm.slugify(title),
                "private": True,
                "type": "module",
                "scripts": {
                    "dev": "npx --yes hyperframes@0.10.29 preview",
                    "check": "npx --yes hyperframes@0.10.29 check",
                    "render": f"npx --yes hyperframes@0.10.29 render --fps {output_fps} --gpu --browser-gpu --quality delivery",
                },
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    (project_dir / "hyperframes.json").write_text(
        json.dumps(
            {
                "$schema": "https://hyperframes.heygen.com/schema/hyperframes.json",
                "fps": output_fps,
                "width": width,
                "height": height,
                "media": {"autoProxy": True},
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    video_tags: list[str] = []
    caption_tags: list[str] = []
    for item in timeline:
        start = f"{item['start']:.2f}"
        dur = f"{item['duration']:.2f}"
        sid = html.escape(item["id"])
        if item.get("video_rel"):
            video_tags.append(
                f'      <video id="vid-{sid}" src="{html.escape(item["video_rel"])}" '
                f'data-start="{start}" data-duration="{dur}" data-track-index="0" loop muted playsinline '
                f'style="position:absolute;inset:0;width:100%;height:100%;object-fit:cover;"></video>'
            )
        if item.get("dialogue"):
            speaker_id = item.get("speaker_id") or ""
            speaker_name = html.escape(item.get("speaker_name") or "")
            line = html.escape(item["dialogue"])
            prefix = "" if (speaker_id == "narrator" or not speaker_name) else f"{speaker_name}: "
            caption_tags.append(
                f'      <div id="cap-{sid}" class="anime-subtitle" '
                f'data-start="{start}" data-duration="{dur}" data-track-index="2">{prefix}{line}</div>'
            )

    fade_start = max(0.0, total_duration - 1.5)
    html_doc = f"""<!doctype html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width={width}, height={height}" />
    <title>{html.escape(title)}</title>
    <style>
      * {{ margin: 0; padding: 0; box-sizing: border-box; }}
      html, body {{ width: {width}px; height: {height}px; overflow: hidden; background: #000; }}
      #root {{ position: relative; width: {width}px; height: {height}px; overflow: hidden; font-family: "Trebuchet MS", "Noto Sans Devanagari", "Segoe UI", sans-serif; }}
      .anime-subtitle {{
        position: absolute; left: 8%; right: 8%; bottom: 54px; text-align: center;
        font-size: 34px; font-weight: 700; line-height: 1.35; color: #ffe866;
        text-shadow: -2px -2px 0 #000, 2px -2px 0 #000, -2px 2px 0 #000, 2px 2px 0 #000, 0px 4px 8px rgba(0,0,0,0.85);
        z-index: 10; pointer-events: none;
      }}
      #fade-black {{
        position: absolute; inset: 0; background: #000; opacity: 0; z-index: 20; pointer-events: none;
        animation: fadeToBlack 1.5s ease-in forwards;
        animation-delay: {fade_start:.2f}s;
      }}
      @keyframes fadeToBlack {{ from {{ opacity: 0; }} to {{ opacity: 1; }} }}
    </style>
  </head>
  <body>
    <div id="root" data-composition-id="main" data-start="0" data-duration="{total_duration:.2f}" data-width="{width}" data-height="{height}" data-fps="{output_fps}">
{chr(10).join(video_tags)}
      <audio id="master-audio" src="{html.escape(master_audio_rel)}" data-start="0" data-duration="{total_duration:.2f}" data-track-index="1"></audio>
{chr(10).join(caption_tags)}
      <div id="fade-black" data-start="{fade_start:.2f}" data-duration="1.50" data-track-index="3"></div>
    </div>
  </body>
</html>
"""
    (project_dir / "index.html").write_text(html_doc, encoding="utf-8")


def build_language_version(
    lang: str,
    storyboard_path: Path,
    renders_root: Path,
    project_dir: Path,
    export_mp4: Path,
    srt_path: Path,
    render_visuals: bool = False,
) -> dict[str, Any]:
    sb = json.loads(storyboard_path.read_text(encoding="utf-8"))
    characters = sb.get("characters", {})
    cadence_fps = int(sb.get("cadence_fps", 8))
    output_fps = int(sb.get("output_fps", 24))
    min_dur = float(sb.get("min_shot_duration", 2.0))
    pad = float(sb.get("dialogue_padding", 0.6))
    style_prefix = sb.get("style_prefix", "")
    neg = sb.get("negative_prompt", rs.DEFAULT_NEGATIVE_PROMPT)

    assets_dir = project_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    timeline: list[dict[str, Any]] = []
    cursor = 0.0
    act2_start = 0.0
    act3_start = 0.0
    recede_at = 0.0

    for idx, shot in enumerate(sb["shots"], start=1):
        sid = shot["id"]
        dlg = (shot.get("dialogue") or "").strip()
        sp_id = shot.get("speaker") or ""
        sp_char = characters.get(sp_id, {})

        audio_abs: Path | None = None
        audio_dur = 0.0
        if dlg:
            audio_abs = assets_dir / f"{sid}.mp3"
            synth_tts(
                text=dlg,
                voice=sp_char.get("voice", "en-US-AndrewNeural"),
                output_mp3=audio_abs,
                rate=sp_char.get("rate"),
                pitch=sp_char.get("pitch"),
                radio_filter=bool(sp_char.get("radio_filter", False)),
            )
            audio_dur = mm.probe_duration(audio_abs)

        shot_dur = max(min_dur, audio_dur + pad if dlg else min_dur)
        shot_mp4 = renders_root / sid / f"{sid}.mp4"

        if render_visuals and not shot_mp4.exists():
            full_prompt = mm.build_shot_prompt(style_prefix, shot, characters)
            rs.render_shot(
                prompt=full_prompt,
                negative_prompt=neg,
                shot_name=sid,
                out_root=renders_root,
                seed=int(shot.get("seed", 199500 + idx)),
                steps=14,
                cfg=6.5,
                frames=16,
                scale=2,
                cadence_fps=cadence_fps,
                output_fps=output_fps,
            )

        if not shot_mp4.exists():
            raise FileNotFoundError(f"Missing rendered MP4 for {sid}: {shot_mp4}")

        shutil.copy2(shot_mp4, assets_dir / f"{sid}.mp4")

        if sid == "shot_05_static":
            act2_start = cursor
        elif sid == "shot_10_the_photograph":
            act3_start = cursor
        elif sid == "shot_14_goodnight":
            recede_at = cursor

        timeline.append(
            {
                "id": sid,
                "start": cursor,
                "duration": shot_dur,
                "video_rel": f"assets/{sid}.mp4",
                "audio_abs": audio_abs,
                "audio_duration": audio_dur,
                "dialogue": dlg,
                "speaker_id": sp_id,
                "speaker_name": sp_char.get("name", sp_id),
            }
        )
        cursor += shot_dur

    # Add 1.5s tail on last shot for clean fade-to-black
    timeline[-1]["duration"] += 1.0
    cursor += 1.0

    bgm_wav = assets_dir / "bgm_score.wav"
    sfx_wav = assets_dir / "sfx_bed.wav"
    master_wav = assets_dir / "master_audio.wav"
    compose_bgm.generate_score(duration_sec=cursor, output_wav=bgm_wav, act1_gain=0.85, act2_gain=0.95, act3_gain=1.00)
    generate_sfx_bed(duration_sec=cursor, act2_start=act2_start, act3_start=act3_start, output_wav=sfx_wav)
    mix_film_audio(timeline, cursor, bgm_wav, sfx_wav, master_wav, recede_at=recede_at)

    write_srt(timeline, srt_path)
    write_film_hyperframes(project_dir, sb["title"], timeline, cursor, "assets/master_audio.wav", 1536, 864, output_fps)

    export_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "npx", "--yes", "hyperframes@0.10.29", "render",
        "--fps", str(output_fps),
        "--gpu", "--browser-gpu", "--quality", "delivery",
        "--output", str(export_mp4.resolve()),
    ]
    print(f"[{lang}] Exporting {export_mp4} ({cursor:.2f}s)...")
    subprocess.run(cmd, cwd=str(project_dir), shell=True, check=True)
    return {"lang": lang, "duration": cursor, "export_mp4": str(export_mp4), "srt": str(srt_path)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Produce English and Hindi exports of THE LAST TRANSMISSION.")
    parser.add_argument("--skip-visuals", action="store_true", help="Assume all 15 shot MP4s are already rendered")
    args = parser.parse_args()

    base = Path("d:/proj/Video Gen/Animation Studio/studio/last_transmission")
    renders_root = Path("d:/proj/Video Gen/Animation Studio/studio/renders_last_transmission")
    exports = base / "exports"

    en_res = build_language_version(
        lang="EN",
        storyboard_path=base / "storyboard_en.json",
        renders_root=renders_root,
        project_dir=base / "en",
        export_mp4=exports / "THE_LAST_TRANSMISSION_EN.mp4",
        srt_path=exports / "THE_LAST_TRANSMISSION_EN.srt",
        render_visuals=not args.skip_visuals,
    )
    hi_res = build_language_version(
        lang="HI",
        storyboard_path=base / "storyboard_hi.json",
        renders_root=renders_root,
        project_dir=base / "hi",
        export_mp4=exports / "THE_LAST_TRANSMISSION_HI.mp4",
        srt_path=exports / "THE_LAST_TRANSMISSION_HI.srt",
        render_visuals=False,  # Visuals already rendered during EN pass
    )
    print(json.dumps({"en": en_res, "hi": hi_res}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
