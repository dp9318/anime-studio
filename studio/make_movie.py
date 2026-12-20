#!/usr/bin/env python3
"""Multi-shot 1990s Anime Movie builder.

Reads a JSON storyboard, generates free edge-tts voiceovers, synthesizes or loads
a continuous 48 kHz stereo BGM score with automatic dialogue ducking, renders
1990s anime clips via render_shot.py, and assembles a 24 fps HyperFrames movie
project with synced audio, clean subtitles, and h264_nvenc export.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

# Allow importing sibling studio modules when executed from repo root or studio/
sys.path.insert(0, str(Path(__file__).resolve().parent))
import compose_bgm  # noqa: E402
import post_process as pp  # noqa: E402
import prompt_compiler as pc  # noqa: E402
import qc_preview  # noqa: E402
import render_shot as rs  # noqa: E402
import voice_engine as ve  # noqa: E402


DEFAULT_CHARACTERS_DB = Path("studio/characters.json")
CONCISE_STYLE_SUFFIX = "1990s anime OVA, 2D cel animation, dark ink outlines, muted palette, subtle film grain"


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "anime-movie"


def load_character_registry(db_path: Path) -> dict[str, dict[str, str]]:
    if db_path.exists():
        return json.loads(db_path.read_text(encoding="utf-8"))
    return {}


def save_character_registry(db_path: Path, registry: dict[str, dict[str, str]]) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")


def synthesize_dialogue(text: str, voice: str, output_mp3: Path, edge_tts_bin: str = "edge-tts") -> Path:
    """Generate free voiceover audio using edge-tts CLI."""
    if not shutil.which(edge_tts_bin) and not Path(edge_tts_bin).exists():
        raise FileNotFoundError(f"'{edge_tts_bin}' not found in PATH.")
    output_mp3.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        edge_tts_bin,
        "--voice",
        voice,
        "--text",
        text,
        "--write-media",
        str(output_mp3),
    ]
    print(f"[tts] Generating {output_mp3.name} ({voice})...")
    subprocess.run(cmd, check=True)
    return output_mp3


def probe_duration(media_path: Path, ffprobe_bin: str = "ffprobe") -> float:
    """Return media duration in seconds using ffprobe."""
    if not shutil.which(ffprobe_bin) and not Path(ffprobe_bin).exists():
        raise FileNotFoundError(f"'{ffprobe_bin}' not found in PATH.")
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(media_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(res.stdout.strip())


def build_shot_prompt(
    style_prefix: str,
    shot: dict[str, Any],
    characters: dict[str, dict[str, str]],
) -> tuple[str, str]:
    """Compile Danbooru-tag positive & negative prompts via schema-driven prompt_compiler."""
    return pc.compile_shot_prompts(shot, characters)


def mix_master_audio(
    timeline: list[dict[str, Any]],
    total_duration: float,
    output_wav: Path,
    bgm_cfg: dict[str, Any],
    disable_bgm: bool = False,
    ffmpeg_bin: str = "ffmpeg",
) -> Path | None:
    """Mix dialogue tracks + continuous 48kHz stereo BGM with sidechain ducking and fades."""
    dialogue_items = [item for item in timeline if item.get("audio_abs")]
    bgm_enabled = (not disable_bgm) and bool(bgm_cfg.get("enabled", False))
    bgm_path = Path(bgm_cfg["path"]) if bgm_enabled and bgm_cfg.get("path") else None

    if bgm_enabled and bgm_path and not bgm_path.exists() and bgm_cfg.get("auto_generate", True):
        compose_bgm.generate_score(
            duration_sec=total_duration,
            output_wav=bgm_path,
            act1_gain=float(bgm_cfg.get("act1_gain", 0.85)),
            act2_gain=float(bgm_cfg.get("act2_gain", 0.95)),
            act3_gain=float(bgm_cfg.get("act3_gain", 1.00)),
        )

    if not dialogue_items and not (bgm_enabled and bgm_path and bgm_path.exists()):
        return None

    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg_bin, "-y"]
    filter_parts: list[str] = []

    # Input 0: silent 48kHz stereo bed for exact total_duration
    cmd.extend(["-f", "lavfi", "-t", f"{total_duration:.3f}", "-i", "anullsrc=r=48000:cl=stereo"])
    dlg_labels: list[str] = ["[0:a]"]

    idx = 1
    for item in dialogue_items:
        cmd.extend(["-i", str(item["audio_abs"])])
        delay_ms = int(round(item.get("audio_start", item["start"]) * 1000))
        lbl = f"[d{idx}]"
        filter_parts.append(
            f"[{idx}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"adelay={delay_ms}|{delay_ms}{lbl}"
        )
        dlg_labels.append(lbl)
        idx += 1

    filter_parts.append(
        f"{''.join(dlg_labels)}amix=inputs={len(dlg_labels)}:duration=first:normalize=0[dlg]"
    )

    if bgm_enabled and bgm_path and bgm_path.exists():
        bgm_idx = idx
        cmd.extend(["-stream_loop", "-1", "-i", str(bgm_path)])
        vol = float(bgm_cfg.get("volume", 0.38))
        fade_in = float(bgm_cfg.get("fade_in", 1.2))
        fade_out = float(bgm_cfg.get("fade_out", 2.0))
        fade_out_start = max(0.0, total_duration - fade_out)
        ratio = float(bgm_cfg.get("duck_ratio", 4.5))
        filter_parts.append(
            f"[{bgm_idx}:a]atrim=0:{total_duration:.3f},asetpts=PTS-STARTPTS,"
            f"aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"volume={vol:.3f},"
            f"afade=t=in:st=0:d={fade_in:.2f},"
            f"afade=t=out:st={fade_out_start:.2f}:d={fade_out:.2f}[bgm_pre]"
        )
        if dialogue_items:
            filter_parts.append("[dlg]asplit=2[dlg_sc][dlg_mix]")
            filter_parts.append(
                f"[bgm_pre][dlg_sc]sidechaincompress=threshold=0.015:ratio={ratio:.1f}:attack=80:release=450[bgm_ducked]"
            )
            filter_parts.append(
                "[dlg_mix][bgm_ducked]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95[out]"
            )
        else:
            filter_parts.append("[bgm_pre]alimiter=limit=0.95[out]")
    else:
        filter_parts.append("[dlg]alimiter=limit=0.95[out]")

    cmd.extend([
        "-filter_complex",
        ";".join(filter_parts),
        "-map",
        "[out]",
        "-ar",
        "48000",
        "-ac",
        "2",
        "-c:a",
        "pcm_s16le",
        str(output_wav),
    ])
    print(f"[audio] Mixing master 48kHz stereo track ({len(dialogue_items)} dialogue(s), bgm={'on' if bgm_enabled else 'off'})...")
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return output_wav


def write_hyperframes_project(
    project_dir: Path,
    title: str,
    timeline: list[dict[str, Any]],
    total_duration: float,
    master_audio_rel: str | None,
    width: int = 1536,
    height: int = 864,
    output_fps: int = 24,
) -> None:
    """Generate package.json, hyperframes.json, and index.html for HyperFrames."""
    project_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = project_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    pkg = {
        "name": slugify(title),
        "private": True,
        "type": "module",
        "scripts": {
            "dev": "npx --yes hyperframes@0.10.29 preview",
            "check": "npx --yes hyperframes@0.10.29 check",
            "render": f"npx --yes hyperframes@0.10.29 render --fps {output_fps} --gpu --browser-gpu --quality delivery",
        },
    }
    (project_dir / "package.json").write_text(json.dumps(pkg, indent=2) + "\n", encoding="utf-8")

    hf_cfg = {
        "$schema": "https://hyperframes.heygen.com/schema/hyperframes.json",
        "fps": output_fps,
        "width": width,
        "height": height,
        "media": {"autoProxy": True},
    }
    (project_dir / "hyperframes.json").write_text(json.dumps(hf_cfg, indent=2) + "\n", encoding="utf-8")

    video_tags: list[str] = []
    audio_tags: list[str] = []
    caption_tags: list[str] = []

    for item in timeline:
        start = f"{item['start']:.2f}"
        dur = f"{item['duration']:.2f}"
        shot_id = html.escape(item["id"])

        if item.get("video_rel"):
            v_src = html.escape(item["video_rel"])
            video_tags.append(
                f'      <video id="vid-{shot_id}" src="{v_src}" '
                f'data-start="{start}" data-duration="{dur}" '
                f'data-track-index="0" loop muted playsinline '
                f'style="position:absolute;inset:0;width:100%;height:100%;object-fit:cover;"></video>'
            )

        if item.get("dialogue"):
            line = html.escape(item["dialogue"])
            sub_start = float(item.get("audio_start", item["start"]))
            sub_dur = float(item.get("audio_duration") or item["duration"])
            sp_id = item.get("speaker_id") or ""
            is_italic = sp_id in ("narrator", "future_ren") or bool(item.get("is_offscreen"))
            cls = "anime-subtitle is-italic" if is_italic else "anime-subtitle"
            caption_tags.append(
                f'      <div id="cap-{shot_id}" class="{cls}" '
                f'data-start="{sub_start:.2f}" data-duration="{sub_dur:.2f}" data-track-index="2">'
                f'{line}</div>'
            )

    if master_audio_rel:
        audio_tags.append(
            f'      <audio id="master-audio" src="{html.escape(master_audio_rel)}" '
            f'data-start="0" data-duration="{total_duration:.2f}" data-track-index="1"></audio>'
        )

    html_doc = f"""<!doctype html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width={width}, height={height}" />
    <title>{html.escape(title)}</title>
    <style>
      * {{ margin: 0; padding: 0; box-sizing: border-box; }}
      html, body {{
        width: {width}px;
        height: {height}px;
        overflow: hidden;
        background: #08090d;
      }}
      #root {{
        position: relative;
        width: {width}px;
        height: {height}px;
        overflow: hidden;
        font-family: "Trebuchet MS", "Segoe UI", sans-serif;
      }}
      .anime-subtitle {{
        position: absolute;
        left: 8%;
        right: 8%;
        bottom: 6%;
        text-align: center;
        font-size: 32px;
        font-weight: 600;
        line-height: 1.32;
        color: #F4F4F0;
        -webkit-text-stroke: 2px #0b0d12;
        paint-order: stroke fill;
        text-shadow: 0 3px 10px rgba(0, 0, 0, 0.88);
        z-index: 10;
        pointer-events: none;
      }}
      .anime-subtitle.is-italic {{
        font-style: italic;
      }}
    </style>
  </head>
  <body>
    <div
      id="root"
      data-composition-id="main"
      data-start="0"
      data-duration="{total_duration:.2f}"
      data-width="{width}"
      data-height="{height}"
      data-fps="{output_fps}"
    >
{chr(10).join(video_tags)}
{chr(10).join(audio_tags)}
{chr(10).join(caption_tags)}
    </div>
  </body>
</html>
"""
    (project_dir / "index.html").write_text(html_doc, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a 1990s Anime Movie project from a JSON storyboard."
    )
    parser.add_argument("--storyboard", type=Path, default=Path("studio/storyboard.json"), help="Path to storyboard JSON")
    parser.add_argument("--characters-db", type=Path, default=DEFAULT_CHARACTERS_DB, help="Local character consistency DB")
    parser.add_argument("--out-dir", type=Path, help="Output HyperFrames movie directory (default: studio/movies/<slug>)")
    parser.add_argument("--renders-root", type=Path, default=Path("studio/renders"), help="Shot renders cache directory")
    parser.add_argument("--comfyui-url", default=rs.DEFAULT_COMFYUI_URL, help="ComfyUI server URL")
    parser.add_argument("--scale", type=int, default=2, choices=[2, 3, 4], help="Real-ESRGAN scale (2 -> 1536x864)")
    parser.add_argument("--steps", type=int, default=14, help="KSampler steps (default: 14)")
    parser.add_argument("--cfg", type=float, default=6.5, help="CFG scale (default: 6.5)")
    parser.add_argument("--tts-backend", default="chatterbox", choices=["chatterbox", "kokoro", "edge-tts"], help="Primary TTS backend")
    parser.add_argument("--no-bgm", action="store_true", help="Disable background music track")
    parser.add_argument("--only-shots", help="Comma-separated shot IDs to selectively render/re-roll")
    parser.add_argument("--qc-only", action="store_true", help="Render 1-frame QC previews + qc_grid.png and stop")
    parser.add_argument("--force-render", action="store_true", help="Re-render shots even if MP4 already exists")
    parser.add_argument("--skip-render", action="store_true", help="Skip ComfyUI/Real-ESRGAN shot rendering")
    parser.add_argument("--render-hyperframes", action="store_true", help="Run HyperFrames GPU render at the end")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    storyboard = json.loads(args.storyboard.read_text(encoding="utf-8"))
    title = storyboard.get("title", "1990s Anime Movie")
    movie_dir = args.out_dir or Path("studio/movies") / slugify(title)
    assets_dir = movie_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    characters = load_character_registry(args.characters_db)
    characters.update(storyboard.get("characters", {}))
    save_character_registry(args.characters_db, characters)

    cadence_fps = int(storyboard.get("cadence_fps", 8))
    output_fps = int(storyboard.get("output_fps", 24))
    min_shot_dur = float(storyboard.get("min_shot_duration", 1.5))
    dialogue_pad = float(storyboard.get("dialogue_padding", 0.4))
    style_prefix = storyboard.get("style_prefix", "")
    negative_prompt = storyboard.get("negative_prompt", rs.DEFAULT_NEGATIVE_PROMPT)
    bgm_cfg = storyboard.get("bgm", {})

    timeline: list[dict[str, Any]] = []
    cursor = 0.0

    lang = storyboard.get("lang", "en")
    only_shots = {s.strip() for s in args.only_shots.split(",") if s.strip()} if args.only_shots else None

    if args.qc_only:
        qc_root = args.renders_root / "qc_frames"
        for idx, shot in enumerate(storyboard.get("shots", []), start=1):
            shot_id = shot.get("id") or f"shot_{idx:03d}"
            if only_shots and shot_id not in only_shots:
                continue
            pos_prompt, neg_prompt = build_shot_prompt(style_prefix, shot, characters)
            rs.render_shot(
                prompt=pos_prompt,
                negative_prompt=neg_prompt,
                shot_name=shot_id,
                out_root=qc_root,
                comfyui_url=args.comfyui_url,
                motion_mode="cinematic_still",
                seed=int(shot.get("seed", 199500 + idx)),
                scale=2,
                blocking_preset=shot.get("blocking_preset"),
                control_strength=float(shot.get("control_strength", 0.60)),
                control_end=float(shot.get("control_end", 0.65)),
                skip_mp4=True,
            )
        qc_preview.build_qc_grid(qc_root, args.renders_root / "qc_grid.png")
        return 0

    # Pass 1: Synthesize all dialogue stems sequentially first so TTS never collides with ComfyUI VRAM
    shot_audio_meta: list[dict[str, Any]] = []
    for idx, shot in enumerate(storyboard.get("shots", []), start=1):
        shot_id = shot.get("id") or f"shot_{idx:03d}"
        dialogue = (shot.get("dialogue") or "").strip()
        speaker_id = shot.get("speaker")
        speaker_char = characters.get(speaker_id, {}) if speaker_id else {}

        audio_abs: Path | None = None
        audio_dur = 0.0
        pre_pause_s = float(shot.get("pre_pause_ms", 150)) / 1000.0 if dialogue else 0.0
        post_pause_s = float(shot.get("post_pause_ms", int(dialogue_pad * 1000))) / 1000.0 if dialogue else 0.0
        sub_hide = bool(shot.get("subtitle_hide", False))
        if dialogue:
            audio_dest = assets_dir / f"{shot_id}.wav"
            v_meta = ve.synthesize_line(
                text=dialogue,
                output_path=audio_dest,
                backend=args.tts_backend,
                character_cfg=speaker_char,
                emotion=shot.get("emotion", "natural"),
                exaggeration=shot.get("exaggeration"),
                cfg_weight=shot.get("cfg_weight"),
                lang=lang,
            )
            if v_meta.get("subtitle_hide"):
                sub_hide = True
            audio_dur = probe_duration(audio_dest)
            audio_abs = audio_dest
        shot_audio_meta.append({
            "shot": shot,
            "shot_id": shot_id,
            "dialogue": "" if sub_hide else dialogue,
            "speaker_id": speaker_id,
            "speaker_char": speaker_char,
            "audio_abs": audio_abs,
            "audio_dur": audio_dur,
            "pre_pause_s": pre_pause_s,
            "post_pause_s": post_pause_s,
        })

    ve.unload_tts_models()

    for idx, meta in enumerate(shot_audio_meta, start=1):
        shot = meta["shot"]
        shot_id = meta["shot_id"]
        dialogue = meta["dialogue"]
        speaker_id = meta["speaker_id"]
        speaker_char = meta["speaker_char"]
        audio_abs = meta["audio_abs"]
        audio_dur = meta["audio_dur"]
        pre_pause_s = meta["pre_pause_s"]
        post_pause_s = meta["post_pause_s"]

        shot_duration = max(min_shot_dur, pre_pause_s + audio_dur + post_pause_s if dialogue else min_shot_dur)
        req_frames = max(12, min(16, int(math.ceil(shot_duration * cadence_fps))))

        shot_mp4 = args.renders_root / shot_id / f"{shot_id}.mp4"
        should_render = (not args.skip_render) and (not only_shots or shot_id in only_shots) and (args.force_render or not shot_mp4.exists())
        if should_render:
            pos_prompt, neg_prompt = build_shot_prompt(style_prefix, shot, characters)
            motion_mode = shot.get("motion_mode", "animated_hero")
            ref_img = shot.get("ref_image")
            if not ref_img and shot.get("characters"):
                first_char = characters.get(shot["characters"][0], {})
                cand_ref = first_char.get("ref_image")
                if cand_ref and Path(cand_ref).exists():
                    ref_img = cand_ref
            rs.render_shot(
                prompt=pos_prompt,
                negative_prompt=neg_prompt,
                shot_name=shot_id,
                out_root=args.renders_root,
                comfyui_url=args.comfyui_url,
                motion_mode=motion_mode,
                seed=int(shot.get("seed", 199500 + idx)),
                steps=args.steps if args.steps != 14 else None,
                cfg=args.cfg,
                frames=req_frames,
                scale=args.scale,
                cadence_fps=cadence_fps,
                output_fps=output_fps,
                duration=shot_duration,
                camera_move=shot.get("camera_move", "push_in"),
                atmosphere=shot.get("atmosphere", "rain"),
                ref_image=ref_img,
                denoise=float(shot.get("denoise", 0.66)),
                blocking_preset=shot.get("blocking_preset"),
                control_strength=float(shot.get("control_strength", 0.60)),
                control_end=float(shot.get("control_end", 0.65)),
            )

        video_rel: str | None = None
        if shot_mp4.exists():
            video_dest = assets_dir / f"{shot_id}.mp4"
            shutil.copy2(shot_mp4, video_dest)
            video_rel = f"assets/{shot_id}.mp4"

        timeline.append(
            {
                "id": shot_id,
                "start": cursor,
                "audio_start": cursor + pre_pause_s,
                "duration": shot_duration,
                "video_rel": video_rel,
                "audio_abs": audio_abs,
                "audio_duration": audio_dur,
                "dialogue": dialogue,
                "speaker_id": speaker_id or "",
                "speaker_name": speaker_char.get("name", speaker_id or ""),
            }
        )
        cursor += shot_duration

    master_wav = mix_master_audio(
        timeline=timeline,
        total_duration=cursor,
        output_wav=assets_dir / "master_audio.wav",
        bgm_cfg=bgm_cfg,
        disable_bgm=args.no_bgm,
    )
    master_audio_rel = "assets/master_audio.wav" if master_wav and master_wav.exists() else None

    width = 768 * args.scale
    height = 432 * args.scale
    write_hyperframes_project(
        project_dir=movie_dir,
        title=title,
        timeline=timeline,
        total_duration=cursor,
        master_audio_rel=master_audio_rel,
        width=width,
        height=height,
        output_fps=output_fps,
    )
    print(f"[movie] HyperFrames project generated at {movie_dir} ({len(timeline)} shots, {cursor:.2f}s, {output_fps}fps)")

    if args.render_hyperframes:
        raw_export = movie_dir / "renders" / f"{slugify(title)}_raw.mp4"
        final_export = movie_dir / "renders" / f"{slugify(title)}_final.mp4"
        cmd = [
            "npx",
            "--yes",
            "hyperframes@0.10.29",
            "render",
            "--fps",
            str(output_fps),
            "--gpu",
            "--browser-gpu",
            "--quality",
            "delivery",
            "--output",
            str(raw_export.resolve()),
        ]
        print(f"[hyperframes] Running: {' '.join(cmd)}")
        subprocess.run(cmd, cwd=str(movie_dir), shell=True, check=True)
        pp.finish_video(raw_export, final_export, fade_in=1.0, fade_out=1.5)
        print(f"[movie] Final finished export: {final_export}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
