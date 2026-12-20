#!/usr/bin/env python3
"""Unified 1990s OVA film finishing pass (FFmpeg).

Applies a cohesive 1990s cel-anime grade (cool slate shadows, warm muted
highlights, subtle halation/bloom, 35mm organic grain, vignette), deterministic
act-boundary crossfades, and hard-coded fade-in / fade-to-black + audio afade.
"""

from __future__ import annotations

import argparse
import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def probe_duration(media_path: Path) -> float:
    res = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(media_path)],
        capture_output=True, text=True, check=True,
    )
    return float(res.stdout.strip())


def build_ova_grade_filter(
    total_duration: float,
    fade_in: float = 1.0,
    fade_out: float = 1.5,
) -> str:
    """Return an FFmpeg filtergraph for 1990s OVA film grade + halation + grain + vignette + fades."""
    fade_out_st = max(0.0, total_duration - fade_out)
    # 1) Subtle halation/bloom on bright highlights (>205 luma)
    # 2) Cool slate shadows + warm muted highlights + slight desaturation
    # 3) 35mm organic film grain + gentle vignette + deterministic fade-in/out
    return (
        "[0:v]format=yuv420p,split[base][hi];"
        "[hi]lutyuv=y='if(gt(val,205),val,0)',gblur=sigma=8[bloom];"
        "[base][bloom]blend=all_mode=screen:all_opacity=0.16,"
        "colorbalance=rs=-0.03:gs=0.0:bs=0.04:rm=0.02:gm=0.0:bm=-0.02:rh=0.04:gh=0.02:bh=-0.03,"
        "eq=saturation=0.92:contrast=1.03,"
        "noise=alls=5:allf=t+u,"
        "vignette=PI/5,"
        f"fade=t=in:st=0:d={fade_in:.2f},"
        f"fade=t=out:st={fade_out_st:.2f}:d={fade_out:.2f}[vout]"
    )


def finish_video(
    input_mp4: Path,
    output_mp4: Path,
    fade_in: float = 1.0,
    fade_out: float = 1.5,
    codec: str = "h264_nvenc",
) -> Path:
    """Apply unified 1990s OVA finishing grade and deterministic video/audio fades."""
    total_duration = probe_duration(input_mp4)
    fade_out_st = max(0.0, total_duration - fade_out)
    vf = build_ova_grade_filter(total_duration, fade_in=fade_in, fade_out=fade_out)
    af = f"[0:a]afade=t=in:st=0:d=0.60,afade=t=out:st={fade_out_st:.2f}:d={fade_out:.2f}[aout]"
    fc = f"{vf};{af}"

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-i", str(input_mp4),
        "-filter_complex", fc,
        "-map", "[vout]", "-map", "[aout]",
        "-c:v", codec, "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        "-movflags", "+faststart",
        str(output_mp4),
    ]
    print(f"[post] Applying 1990s OVA grade + fade-to-black ({total_duration:.2f}s, {codec})...")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 and codec == "h264_nvenc":
        print("[post] h264_nvenc unavailable, falling back to libx264...")
        cmd[cmd.index("h264_nvenc")] = "libx264"
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    elif res.returncode != 0:
        raise RuntimeError(f"FFmpeg finishing failed:\n{res.stderr}")
    return output_mp4


def xfade_act_transitions(
    clip_paths: list[Path],
    act_shift_indices: set[int],
    output_mp4: Path,
    xfade_dur: float = 0.35,
    codec: str = "h264_nvenc",
) -> Path:
    """Concatenate shot clips with deterministic 0.35s xfade at act boundaries."""
    if len(clip_paths) == 1:
        output_mp4.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-y", "-i", str(clip_paths[0]), "-c", "copy", str(output_mp4)], check=True, capture_output=True)
        return output_mp4

    cmd = ["ffmpeg", "-y"]
    for p in clip_paths:
        cmd.extend(["-i", str(p)])

    durations = [probe_duration(p) for p in clip_paths]
    filter_parts: list[str] = []
    cur_label = "[0:v]"
    cur_dur = durations[0]

    for i in range(1, len(clip_paths)):
        out_lbl = f"[vx{i}]"
        if i in act_shift_indices:
            offset = max(0.0, cur_dur - xfade_dur)
            filter_parts.append(
                f"{cur_label}[{i}:v]xfade=transition=fade:duration={xfade_dur:.2f}:offset={offset:.3f}{out_lbl}"
            )
            cur_dur = offset + durations[i]
        else:
            filter_parts.append(f"{cur_label}[{i}:v]concat=n=2:v=1:a=0{out_lbl}")
            cur_dur += durations[i]
        cur_label = out_lbl

    cmd.extend([
        "-filter_complex", ";".join(filter_parts),
        "-map", cur_label,
        "-c:v", codec, "-pix_fmt", "yuv420p",
        str(output_mp4),
    ])
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 and codec == "h264_nvenc":
        cmd[cmd.index("h264_nvenc")] = "libx264"
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    elif res.returncode != 0:
        raise RuntimeError(f"FFmpeg xfade failed:\n{res.stderr}")
    return output_mp4


def bw_impact_flash_2f(
    input_mp4: Path,
    output_mp4: Path,
    flash_sec: float = 0.70,
    shake_frames: int = 8,
    fps: int = 24,
    codec: str = "h264_nvenc",
) -> Path:
    """Insert 2 stark monochrome inverted impact frames at flash_sec + 8-frame exponential-decay camera shake."""
    t_end_flash = flash_sec + (2.0 / max(1, fps))
    t_end_shake = flash_sec + (shake_frames / max(1, fps))
    dt = f"(t-{flash_sec:.3f})"
    decay = f"exp(-{dt}*10.0)*between(t,{flash_sec:.3f},{t_end_shake:.3f})"
    vf = (
        f"scale=1568:882:flags=lanczos,"
        f"crop=1536:864:x='16+14*sin(t*95)*{decay}':y='9+8*cos(t*115)*{decay}',"
        f"hue=s=0:enable='between(t,{flash_sec:.3f},{t_end_flash:.3f})',"
        f"negate=enable='between(t,{flash_sec:.3f},{t_end_flash:.3f})',"
        f"eq=contrast=1.8:enable='between(t,{flash_sec:.3f},{t_end_flash:.3f})'"
    )
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-i", str(input_mp4),
        "-vf", vf,
        "-c:v", codec, "-pix_fmt", "yuv420p",
        "-c:a", "copy",
        str(output_mp4),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 and codec == "h264_nvenc":
        cmd[cmd.index("h264_nvenc")] = "libx264"
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    elif res.returncode != 0:
        raise RuntimeError(f"bw_impact_flash_2f failed:\n{res.stderr}")
    return output_mp4


def _generate_overlay_frames(overlay_dir: Path, kinds: list[str], width: int = 1536, height: int = 864, n_frames: int = 16) -> Path:
    """Render a 16-frame looping transparent RGBA overlay sequence for rain, sparks, and blade steam."""
    overlay_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1996)

    # Pre-seed particles
    rain_pts = [(rng.integers(0, width), rng.integers(0, height), rng.integers(32, 65)) for _ in range(160)]
    spark_pts = [(width // 2 + rng.integers(-180, 180), height // 2 + rng.integers(-120, 120), rng.uniform(0, 2 * math.pi), rng.uniform(25, 90)) for _ in range(70)]
    steam_pts = [(width // 2 + rng.integers(-220, 220), height * 0.65 + rng.integers(-60, 80), rng.integers(35, 95)) for _ in range(28)]

    for f_idx in range(n_frames):
        img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)

        if any("rain" in k for k in kinds):
            for rx, ry, rlen in rain_pts:
                px = (rx - f_idx * 18) % width
                py = (ry + f_idx * 72) % height
                draw.line([(px, py), (px - 8, py + rlen)], fill=(205, 225, 245, 78), width=2)

        if any("spark" in k or "glass" in k or "ember" in k for k in kinds):
            t_norm = f_idx / max(1, n_frames - 1)
            for sx, sy, ang, spd in spark_pts:
                px = int(sx + math.cos(ang) * spd * t_norm * 3.2)
                py = int(sy + math.sin(ang) * spd * t_norm * 3.2 + 40 * (t_norm ** 2))
                alpha = int(230 * (1.0 - t_norm * 0.6))
                draw.line([(px, py), (px - int(math.cos(ang) * 14), py - int(math.sin(ang) * 14))], fill=(255, 175, 65, alpha), width=3)

        if any("steam" in k or "mist" in k for k in kinds):
            for tx, ty, rad in steam_pts:
                py = int((ty - f_idx * 14) % height)
                px = int(tx + math.sin(f_idx * 0.4 + tx * 0.01) * 18)
                draw.ellipse([px - rad, py - rad // 2, px + rad, py + rad // 2], fill=(225, 232, 240, 28))

        img.save(overlay_dir / f"ov_{f_idx:03d}.png")
    return overlay_dir


def apply_procedural_overlays(
    input_mp4: Path,
    output_mp4: Path,
    overlays: list[str],
    work_dir: Path,
    codec: str = "h264_nvenc",
) -> Path:
    """Composite procedural Pillow/FFmpeg particle overlays onto a rendered shot MP4."""
    active = [o for o in overlays if any(k in o for k in ("rain", "spark", "steam", "mist", "glass", "ember"))]
    if not active:
        return input_mp4

    ov_dir = _generate_overlay_frames(work_dir / "_overlays", active)
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-i", str(input_mp4),
        "-stream_loop", "-1", "-framerate", "16", "-i", str(ov_dir / "ov_%03d.png"),
        "-filter_complex", "[0:v][1:v]overlay=0:0:shortest=1:format=auto[vout]",
        "-map", "[vout]", "-map", "0:a?",
        "-c:v", codec, "-pix_fmt", "yuv420p",
        "-c:a", "copy",
        str(output_mp4),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 and codec == "h264_nvenc":
        cmd[cmd.index("h264_nvenc")] = "libx264"
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    elif res.returncode != 0:
        raise RuntimeError(f"apply_procedural_overlays failed:\n{res.stderr}")
    return output_mp4


def main() -> int:
    p = argparse.ArgumentParser(description="Apply unified 1990s OVA finishing grade and fades.")
    p.add_argument("--in", dest="inp", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fade-in", type=float, default=1.0)
    p.add_argument("--fade-out", type=float, default=1.5)
    args = p.parse_args()
    finish_video(args.inp, args.out, fade_in=args.fade_in, fade_out=args.fade_out)
    print(f"[post] Finished video written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
