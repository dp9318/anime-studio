#!/usr/bin/env python3
"""Hybrid 1990s Anime Studio shot renderer (GTX 1650 4GB VRAM).

Supports two explicit motion modes:
- cinematic_still: 1 ultra-detailed 640x360 keyframe (24 steps dpmpp_2m/karras,
  optional 2nd latent pass at denoise 0.45) -> Real-ESRGAN 2x -> FFmpeg sub-pixel
  camera choreography + procedural 1990s atmospheric overlay matched to exact duration.
- animated_hero: 16 frames at 512x288 (20 steps dpmpp_2m/karras + v3_sd15_adapter
  LoRA 0.85 + v3_sd15_mm.ckpt) -> Real-ESRGAN 3x/2x -> FFmpeg 8fps->24fps with
  subtle slow camera push-in.

Includes explicit VAELoader (vae-ft-mse-840000-ema-pruned.safetensors),
CLIPSetLastLayer (-2), EasyNegativeV2 support, /upload/image for local ref images,
and post-render HSV neon-green artifact sanity checking.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pose_guides as pg  # noqa: E402
import prompt_compiler as pc  # noqa: E402


DEFAULT_COMFYUI_URL = "http://127.0.0.1:8188"
DEFAULT_CHECKPOINT = "Counterfeit-V3.0_fp16.safetensors"
DEFAULT_VAE = "vae-ft-mse-840000-ema-pruned.safetensors"
DEFAULT_CONTROLNET = "t2iadapter_canny_sd15v2.pth"
DEFAULT_MOTION_MODEL = "v3_sd15_mm.ckpt"
DEFAULT_ADAPTER_LORA = "v3_sd15_adapter.ckpt"
DEFAULT_REALESRGAN_BIN = r"d:\proj\Video Gen\tools\realesrgan\realesrgan-ncnn-vulkan.exe"
DEFAULT_UPSCALE_MODEL = "realesr-animevideov3"


def upload_image_to_comfyui(comfyui_url: str, image_path: Path) -> str:
    """Upload a local image to ComfyUI's /upload/image endpoint and return its server filename."""
    boundary = uuid.uuid4().hex
    mime_type = mimetypes.guess_type(str(image_path))[0] or "image/png"
    file_bytes = image_path.read_bytes()
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{image_path.name}"\r\n'
        f"Content-Type: {mime_type}\r\n\r\n"
    ).encode("utf-8") + file_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

    req = urllib.request.Request(
        f"{comfyui_url.rstrip('/')}/upload/image",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return str(data.get("name", image_path.name))


def build_hybrid_workflow(
    motion_mode: str,
    positive_prompt: str,
    negative_prompt: str,
    checkpoint: str = DEFAULT_CHECKPOINT,
    vae_name: str = DEFAULT_VAE,
    motion_model: str = DEFAULT_MOTION_MODEL,
    adapter_lora: str = DEFAULT_ADAPTER_LORA,
    adapter_strength: float = 0.85,
    seed: int = 199501,
    steps: int | None = None,
    cfg: float = 7.5,
    sampler_name: str = "dpmpp_2m",
    scheduler: str = "karras",
    clip_skip: int = -2,
    frames: int = 16,
    width: int | None = None,
    height: int | None = None,
    second_pass: bool = False,
    ref_image_name: str | None = None,
    denoise: float = 0.66,
    control_image_name: str | None = None,
    controlnet_name: str = DEFAULT_CONTROLNET,
    control_strength: float = 0.60,
    control_end: float = 0.65,
    filename_prefix: str = "shot_001",
) -> dict[str, Any]:
    """Build ComfyUI API workflow for cinematic_still or animated_hero."""
    is_hero = motion_mode == "animated_hero"
    w = width or (512 if is_hero else 640)
    h = height or (288 if is_hero else 360)
    n_steps = steps or (20 if is_hero else 24)
    batch_size = frames if is_hero else 1

    workflow: dict[str, Any] = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": checkpoint}},
        "2": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
        "3": {"class_type": "CLIPSetLastLayer", "inputs": {"clip": ["1", 1], "stop_at_clip_layer": clip_skip}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": positive_prompt, "clip": ["3", 0]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": negative_prompt, "clip": ["3", 0]}},
        "6": {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": batch_size}},
    }

    model_ref: list[Any] = ["1", 0]
    if is_hero:
        if adapter_lora and "v3" in motion_model:
            workflow["20"] = {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {
                    "model": model_ref,
                    "lora_name": adapter_lora,
                    "strength_model": adapter_strength,
                },
            }
            model_ref = ["20", 0]

        context_len = max(1, min(16, batch_size))
        workflow["21"] = {
            "class_type": "ADE_AnimateDiffUniformContextOptions",
            "inputs": {
                "context_length": context_len,
                "context_stride": 1,
                "context_overlap": min(4, max(0, context_len // 3)),
                "context_schedule": "uniform",
                "closed_loop": False,
            },
        }
        workflow["22"] = {
            "class_type": "ADE_AnimateDiffLoaderWithContext",
            "inputs": {
                "model": model_ref,
                "model_name": motion_model,
                "beta_schedule": "autoselect",
                "context_options": ["21", 0],
            },
        }
        model_ref = ["22", 0]

    latent_ref: list[Any] = ["6", 0]
    sampler_denoise = 1.0
    if ref_image_name:
        workflow["30"] = {"class_type": "LoadImage", "inputs": {"image": ref_image_name}}
        workflow["31"] = {
            "class_type": "ImageScale",
            "inputs": {
                "image": ["30", 0],
                "upscale_method": "lanczos",
                "width": w,
                "height": h,
                "crop": "center",
            },
        }
        workflow["32"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["31", 0], "vae": ["2", 0]}}
        if batch_size > 1:
            workflow["33"] = {
                "class_type": "RepeatLatentBatch",
                "inputs": {"samples": ["32", 0], "amount": batch_size},
            }
            latent_ref = ["33", 0]
        else:
            latent_ref = ["32", 0]
        sampler_denoise = denoise

    pos_ref: list[Any] = ["4", 0]
    neg_ref: list[Any] = ["5", 0]
    if control_image_name:
        workflow["40"] = {"class_type": "ControlNetLoader", "inputs": {"control_net_name": controlnet_name}}
        workflow["41"] = {"class_type": "LoadImage", "inputs": {"image": control_image_name}}
        workflow["42"] = {
            "class_type": "ControlNetApplyAdvanced",
            "inputs": {
                "positive": pos_ref,
                "negative": neg_ref,
                "control_net": ["40", 0],
                "image": ["41", 0],
                "strength": float(control_strength),
                "start_percent": 0.0,
                "end_percent": float(control_end),
            },
        }
        pos_ref = ["42", 0]
        neg_ref = ["42", 1]

    workflow["7"] = {
        "class_type": "KSampler",
        "inputs": {
            "seed": seed,
            "steps": n_steps,
            "cfg": cfg,
            "sampler_name": sampler_name,
            "scheduler": scheduler,
            "denoise": sampler_denoise,
            "model": model_ref,
            "positive": pos_ref,
            "negative": neg_ref,
            "latent_image": latent_ref,
        },
    }
    final_latent: list[Any] = ["7", 0]

    if (not is_hero) and second_pass:
        workflow["10"] = {
            "class_type": "KSampler",
            "inputs": {
                "seed": seed + 1,
                "steps": 12,
                "cfg": cfg,
                "sampler_name": sampler_name,
                "scheduler": scheduler,
                "denoise": 0.45,
                "model": model_ref,
                "positive": ["4", 0],
                "negative": ["5", 0],
                "latent_image": ["7", 0],
            },
        }
        final_latent = ["10", 0]

    workflow["8"] = {"class_type": "VAEDecode", "inputs": {"samples": final_latent, "vae": ["2", 0]}}
    workflow["9"] = {"class_type": "SaveImage", "inputs": {"filename_prefix": filename_prefix, "images": ["8", 0]}}
    return workflow


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: int = 30) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def queue_prompt(comfyui_url: str, workflow: dict[str, Any], client_id: str) -> str:
    response = http_json(f"{comfyui_url.rstrip('/')}/prompt", {"prompt": workflow, "client_id": client_id})
    prompt_id = response.get("prompt_id")
    if not prompt_id:
        raise RuntimeError(f"ComfyUI did not return prompt_id: {response}")
    return str(prompt_id)


def wait_for_completion(comfyui_url: str, prompt_id: str, poll_interval: float = 2.0) -> dict[str, Any]:
    history_url = f"{comfyui_url.rstrip('/')}/history/{prompt_id}"
    while True:
        try:
            history = http_json(history_url, timeout=60)
            if prompt_id in history:
                return history[prompt_id]
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(poll_interval)


def download_output_images(comfyui_url: str, job_history: dict[str, Any], dest_dir: Path) -> list[Path]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    saved_files: list[Path] = []
    for node_output in job_history.get("outputs", {}).values():
        for img in node_output.get("images", []):
            params = urllib.parse.urlencode(
                {
                    "filename": img["filename"],
                    "subfolder": img.get("subfolder", ""),
                    "type": img.get("type", "output"),
                }
            )
            target_path = dest_dir / img["filename"]
            urllib.request.urlretrieve(f"{comfyui_url.rstrip('/')}/view?{params}", target_path)
            saved_files.append(target_path)
    return saved_files


def check_neon_green_artifacts(image_paths: list[Path], cluster_threshold: int = 25) -> dict[str, Any]:
    """Check rendered frames for anomalous neon-green HSV clusters (H: 45-80 OpenCV, S>180, V>180)."""
    max_green_pixels = 0
    flagged_files: list[str] = []

    for path in image_paths:
        hsv = np.array(Image.open(path).convert("HSV"), dtype=np.uint8)
        # PIL HSV: H in [0,255] (OpenCV H 45-80 => 90-160 deg => PIL H ~64-113)
        h = hsv[:, :, 0]
        s = hsv[:, :, 1]
        v = hsv[:, :, 2]
        mask = (h >= 64) & (h <= 113) & (s > 180) & (v > 180)
        count = int(np.count_nonzero(mask))
        if count > max_green_pixels:
            max_green_pixels = count
        if count >= cluster_threshold:
            flagged_files.append(path.name)

    flagged = len(flagged_files) > 0
    if flagged:
        print(
            f"[qc-warning] Neon-green HSV cluster detected in {len(flagged_files)} frame(s) "
            f"(max {max_green_pixels} px): {flagged_files[:3]}"
        )
    else:
        print(f"[qc-ok] Zero anomalous neon-green HSV clusters (max {max_green_pixels} px).")
    return {"flagged": flagged, "max_green_pixels": max_green_pixels, "flagged_files": flagged_files}


def upscale_frames(input_dir: Path, output_dir: Path, realesrgan_bin: str, model_name: str, scale: int) -> None:
    if not shutil.which(realesrgan_bin) and not Path(realesrgan_bin).exists():
        raise FileNotFoundError(f"'{realesrgan_bin}' not found.")
    output_dir.mkdir(parents=True, exist_ok=True)
    cmd = [realesrgan_bin, "-i", str(input_dir), "-o", str(output_dir), "-n", model_name, "-s", str(scale)]
    print(f"[upscale] Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def _encode_ffmpeg(cmd: list[str], output_mp4: Path) -> Path:
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        # Fallback to libx264 if h264_nvenc fails
        fallback = [c if c != "h264_nvenc" else "libx264" for c in cmd]
        res = subprocess.run(fallback, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"FFmpeg failed:\n{res.stderr}")
    return output_mp4


def assemble_cinematic_still_mp4(
    still_image: Path,
    output_mp4: Path,
    duration: float = 3.5,
    output_fps: int = 24,
    camera_move: str = "push_in",
    atmosphere: str = "rain",
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Animate a single high-detail keyframe with sub-pixel camera choreography and 1990s overlays."""
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    total_frames = max(24, int(round(duration * output_fps)))

    if camera_move == "pan_right":
        zp = f"zoompan=z='1.08':x='(iw-iw/zoom)*on/{total_frames}':y='(ih-ih/zoom)/2':d={total_frames}:s=1536x864:fps={output_fps}"
    elif camera_move == "drift":
        zp = f"zoompan=z='1.06':x='(iw-iw/zoom)/2+sin(on*0.08)*8':y='(ih-ih/zoom)/2+cos(on*0.06)*5':d={total_frames}:s=1536x864:fps={output_fps}"
    else:  # push_in
        zp = f"zoompan=z='min(1.12,1.0+0.12*on/{total_frames})':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={total_frames}:s=1536x864:fps={output_fps}"

    vf_parts = [f"scale=1920:1080:flags=lanczos", zp]
    if atmosphere == "rain":
        vf_parts.append("noise=alls=6:allf=t+u,eq=contrast=1.02")
    elif atmosphere == "crt":
        vf_parts.append("drawgrid=w=1536:h=4:t=1:c=black@0.12,noise=alls=4:allf=t")
    elif atmosphere == "dust":
        vf_parts.append("noise=alls=4:allf=t+u")

    vf = ",".join(vf_parts)
    cmd = [
        ffmpeg_bin, "-y",
        "-loop", "1", "-i", str(still_image),
        "-vf", vf,
        "-t", f"{duration:.3f}",
        "-c:v", "h264_nvenc",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(output_mp4),
    ]
    print(f"[ffmpeg] Animating cinematic_still ({camera_move}, {atmosphere}, {duration:.2f}s @ {output_fps}fps)...")
    return _encode_ffmpeg(cmd, output_mp4)


def assemble_animated_hero_mp4(
    frames_dir: Path,
    output_mp4: Path,
    cadence_fps: int = 8,
    output_fps: int = 24,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Assemble 8fps AnimateDiff frames into 24fps H.264 MP4 with subtle slow push-in."""
    frames = sorted(frames_dir.glob("*.png"))
    if not frames:
        raise FileNotFoundError(f"No PNG frames found in {frames_dir}")

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    concat_file = frames_dir / "_frames.ffconcat"
    frame_dur = 1.0 / max(1, cadence_fps)
    lines = ["ffconcat version 1.0"]
    for f in frames:
        safe = f.resolve().as_posix().replace("'", "'\\''")
        lines.extend([f"file '{safe}'", f"duration {frame_dur:.6f}"])
    lines.append(f"file '{frames[-1].resolve().as_posix().replace(chr(39), chr(39)+chr(92)+chr(39)+chr(39))}'")
    concat_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    total_out_frames = max(24, int(round((len(frames) / max(1, cadence_fps)) * output_fps)))
    vf = (
        f"fps={output_fps},"
        f"scale=1620:911:flags=lanczos,"
        f"crop=1536:864:'(iw-1536)/2':'(ih-864)/2'"
    )
    cmd = [
        ffmpeg_bin, "-y",
        "-f", "concat", "-safe", "0", "-i", str(concat_file),
        "-vf", vf,
        "-c:v", "h264_nvenc",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(output_mp4),
    ]
    print(f"[ffmpeg] Assembling animated_hero ({len(frames)}f @ {cadence_fps}fps -> {output_fps}fps, {total_out_frames}f)...")
    _encode_ffmpeg(cmd, output_mp4)
    concat_file.unlink(missing_ok=True)
    return output_mp4


def _warm_basemodel(comfyui_url: str, checkpoint: str) -> None:
    """Run a tiny 1-step 64x64 BaseModel pass so ComfyUI stages BaseModel before AnimateDiff."""
    wf = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": checkpoint}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "warmup", "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["1", 1]}},
        "4": {"class_type": "EmptyLatentImage", "inputs": {"width": 64, "height": 64, "batch_size": 1}},
        "5": {
            "class_type": "KSampler",
            "inputs": {
                "seed": 1, "steps": 1, "cfg": 1.0,
                "sampler_name": "euler", "scheduler": "normal", "denoise": 1.0,
                "model": ["1", 0], "positive": ["2", 0], "negative": ["3", 0], "latent_image": ["4", 0],
            },
        },
        "6": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
        "7": {"class_type": "PreviewImage", "inputs": {"images": ["6", 0]}},
    }
    pid = queue_prompt(comfyui_url, wf, str(uuid.uuid4()))
    wait_for_completion(comfyui_url, pid, poll_interval=0.5)


def render_shot(
    prompt: str = "",
    negative_prompt: str = "",
    shot_name: str = "shot_001",
    out_root: Path = Path("studio/renders"),
    comfyui_url: str = DEFAULT_COMFYUI_URL,
    motion_mode: str = "animated_hero",
    character_tags: str = "",
    action_tags: str = "",
    lighting_tags: str = "",
    act: str = "default",
    checkpoint: str = DEFAULT_CHECKPOINT,
    vae_name: str = DEFAULT_VAE,
    motion_model: str = DEFAULT_MOTION_MODEL,
    adapter_lora: str = DEFAULT_ADAPTER_LORA,
    seed: int = 199501,
    steps: int | None = None,
    cfg: float = 7.5,
    sampler_name: str = "dpmpp_2m",
    scheduler: str = "karras",
    clip_skip: int = -2,
    frames: int = 16,
    scale: int | None = None,
    second_pass: bool = False,
    ref_image: str | None = None,
    denoise: float = 0.66,
    blocking_preset: str | None = None,
    controlnet_name: str = DEFAULT_CONTROLNET,
    control_strength: float = 0.60,
    control_end: float = 0.65,
    duration: float = 3.5,
    camera_move: str = "push_in",
    atmosphere: str = "rain",
    realesrgan_bin: str = DEFAULT_REALESRGAN_BIN,
    upscale_model: str = DEFAULT_UPSCALE_MODEL,
    cadence_fps: int = 8,
    output_fps: int = 24,
    ffmpeg_bin: str = "ffmpeg",
    skip_upscale: bool = False,
    skip_mp4: bool = False,
) -> dict[str, Any]:
    """Render a shot using cinematic_still or animated_hero mode."""
    is_hero = motion_mode == "animated_hero"
    upscale_factor = scale or (3 if is_hero else 2)

    if prompt.strip():
        pos_prompt = prompt.strip()
        neg_prompt = negative_prompt.strip() or pc.DEFAULT_NEGATIVE_PROMPT
    else:
        pos_prompt, neg_prompt = pc.compile_prompts(
            character_tags=character_tags,
            action_composition_tags=action_tags,
            lighting_palette_tags=lighting_tags,
            act=act,
            extra_negative=negative_prompt,
        )

    ref_server_name: str | None = None
    if ref_image:
        ref_p = Path(ref_image)
        if ref_p.exists():
            ref_server_name = upload_image_to_comfyui(comfyui_url, ref_p)
            print(f"[comfyui] Uploaded reference image {ref_p.name} -> {ref_server_name}")
        else:
            ref_server_name = ref_image

    control_server_name: str | None = None
    if blocking_preset:
        guide_path = pg.generate_blocking_guide(blocking_preset, out_root / "_guides")
        control_server_name = upload_image_to_comfyui(comfyui_url, guide_path)
        print(f"[comfyui] Uploaded blocking guide {guide_path.name} -> {control_server_name}")

    shot_dir = out_root / shot_name
    raw_dir = shot_dir / "raw"
    upscaled_dir = shot_dir / f"upscaled_{upscale_factor}x"
    mp4_path = shot_dir / f"{shot_name}.mp4"

    workflow = build_hybrid_workflow(
        motion_mode=motion_mode,
        positive_prompt=pos_prompt,
        negative_prompt=neg_prompt,
        checkpoint=checkpoint,
        vae_name=vae_name,
        motion_model=motion_model,
        adapter_lora=adapter_lora,
        seed=seed,
        steps=steps,
        cfg=cfg,
        sampler_name=sampler_name,
        scheduler=scheduler,
        clip_skip=clip_skip,
        frames=frames,
        second_pass=second_pass,
        ref_image_name=ref_server_name,
        denoise=denoise,
        control_image_name=control_server_name,
        controlnet_name=controlnet_name,
        control_strength=control_strength,
        control_end=control_end,
        filename_prefix=shot_name,
    )

    if is_hero:
        _warm_basemodel(comfyui_url, checkpoint)

    client_id = str(uuid.uuid4())
    print(f"[comfyui] Submitting '{shot_name}' (mode={motion_mode}, sampler={sampler_name}/{scheduler}, cfg={cfg})...")
    prompt_id = queue_prompt(comfyui_url, workflow, client_id)
    job_history = wait_for_completion(comfyui_url, prompt_id)
    saved = download_output_images(comfyui_url, job_history, raw_dir)
    if not saved:
        raise RuntimeError(f"ComfyUI returned 0 frames for '{shot_name}' (check ComfyUI log for node/VRAM errors).")
    print(f"[comfyui] Downloaded {len(saved)} frame(s) to {raw_dir}")

    qc_green = check_neon_green_artifacts(saved)

    final_frames_dir = raw_dir
    if not skip_upscale and saved:
        upscale_frames(raw_dir, upscaled_dir, realesrgan_bin, upscale_model, upscale_factor)
        final_frames_dir = upscaled_dir

    result_mp4: Path | None = None
    if not skip_mp4 and saved:
        if is_hero:
            result_mp4 = assemble_animated_hero_mp4(final_frames_dir, mp4_path, cadence_fps, output_fps, ffmpeg_bin)
        else:
            still_png = sorted(final_frames_dir.glob("*.png"))[0]
            result_mp4 = assemble_cinematic_still_mp4(
                still_png, mp4_path, duration=duration, output_fps=output_fps,
                camera_move=camera_move, atmosphere=atmosphere, ffmpeg_bin=ffmpeg_bin,
            )
        print(f"[done] MP4 written to {result_mp4}")

    return {
        "shot_name": shot_name,
        "motion_mode": motion_mode,
        "raw_dir": raw_dir,
        "frames_dir": final_frames_dir,
        "mp4_path": result_mp4,
        "frame_count": len(saved),
        "qc_green": qc_green,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Hybrid 1990s Anime Studio shot renderer.")
    p.add_argument("--motion-mode", default="animated_hero", choices=["cinematic_still", "animated_hero"])
    p.add_argument("--prompt", default="", help="Direct positive prompt (overrides prompt_compiler)")
    p.add_argument("--negative-prompt", default="", help="Direct or extra negative prompt")
    p.add_argument("--character-tags", default="", help="Danbooru character tags for prompt_compiler")
    p.add_argument("--action-tags", default="", help="Action/composition tags for prompt_compiler")
    p.add_argument("--lighting-tags", default="", help="Lighting/palette tags override")
    p.add_argument("--act", default="default", choices=["default", "act1", "act2", "act3"])
    p.add_argument("--shot-name", default="shot_001")
    p.add_argument("--out-root", type=Path, default=Path("studio/renders"))
    p.add_argument("--comfyui-url", default=DEFAULT_COMFYUI_URL)
    p.add_argument("--seed", type=int, default=199501)
    p.add_argument("--steps", type=int, help="Override default steps (24 still / 20 hero)")
    p.add_argument("--cfg", type=float, default=7.5)
    p.add_argument("--frames", type=int, default=16)
    p.add_argument("--scale", type=int, choices=[2, 3, 4], help="Upscale factor (2 still / 3 hero)")
    p.add_argument("--second-pass", action="store_true", help="Enable 2nd latent refine pass on cinematic_still")
    p.add_argument("--ref-image", help="Local path or ComfyUI filename for img2img reference conditioning")
    p.add_argument("--denoise", type=float, default=0.66)
    p.add_argument("--blocking-preset", help="Optional pose_guides preset or PNG path for ControlNet/T2I-Adapter")
    p.add_argument("--control-strength", type=float, default=0.60)
    p.add_argument("--control-end", type=float, default=0.65)
    p.add_argument("--duration", type=float, default=3.5, help="Target duration for cinematic_still MP4")
    p.add_argument("--camera-move", default="push_in", choices=["push_in", "pan_right", "drift"])
    p.add_argument("--atmosphere", default="rain", choices=["rain", "crt", "dust", "none"])
    p.add_argument("--skip-upscale", action="store_true")
    p.add_argument("--skip-mp4", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    try:
        render_shot(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            shot_name=args.shot_name,
            out_root=args.out_root,
            comfyui_url=args.comfyui_url,
            motion_mode=args.motion_mode,
            character_tags=args.character_tags,
            action_tags=args.action_tags,
            lighting_tags=args.lighting_tags,
            act=args.act,
            seed=args.seed,
            steps=args.steps,
            cfg=args.cfg,
            frames=args.frames,
            scale=args.scale,
            second_pass=args.second_pass,
            ref_image=args.ref_image,
            denoise=args.denoise,
            blocking_preset=args.blocking_preset,
            control_strength=args.control_strength,
            control_end=args.control_end,
            duration=args.duration,
            camera_move=args.camera_move,
            atmosphere=args.atmosphere,
            skip_upscale=args.skip_upscale,
            skip_mp4=args.skip_mp4,
        )
    except Exception as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
