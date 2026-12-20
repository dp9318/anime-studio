#!/usr/bin/env python3
"""Fast CPU-only verification suite for 1990s Anime Studio upgrades (<15s)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from PIL import Image

STUDIO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(STUDIO_DIR))

import compose_bgm  # noqa: E402
import pose_guides as pg  # noqa: E402
import prompt_compiler as pc  # noqa: E402
import sound_design as sd  # noqa: E402
import voice_engine as ve  # noqa: E402


def test_prompt_compiler() -> None:
    chars = json.loads((STUDIO_DIR / "characters.json").read_text(encoding="utf-8"))
    shot = {
        "characters_in_shot": ["kairo", "vex"],
        "scene_tone": "combat",
        "prompt_tags": "rooftop duel in pouring rain",
    }
    pos, neg = pc.compile_shot_prompts(shot, chars)
    assert "(masculine face:1.25)" in pos, "Missing male counter-bias positive"
    assert "1girl" in neg and "school uniform" in neg, "Missing male counter-bias negative"
    assert "(masked faceless helmet, opaque visor:1.35)" in pos, "Missing masked counter-bias positive"
    assert "exposed face" in neg, "Missing masked counter-bias negative"
    assert "wide gap between them" in pos and "romantic" in neg, "Missing combat separation"
    assert "(crimson red scarf:1.3)" in pos and "blue scarf" in neg, "Missing signature/forbidden colors"
    print("[PASS] prompt_compiler anti-drift & color locks")


def test_pose_guides_and_model() -> None:
    model_path = Path(r"d:\proj\Video Gen\tools\ComfyUI\models\controlnet\t2iadapter_canny_sd15v2.pth")
    assert model_path.exists() and model_path.stat().st_size > 100_000_000, f"Missing {model_path}"
    out_dir = STUDIO_DIR / "tests" / "_tmp_guides"
    for preset in pg.PRESETS:
        p = pg.generate_blocking_guide(preset, out_dir)
        assert p.exists(), f"Guide missing: {p}"
        assert Image.open(p).size == (640, 360), f"Wrong guide size for {preset}"
    print(f"[PASS] pose_guides ({len(pg.PRESETS)} presets @ 640x360) + t2iadapter_canny_sd15v2.pth")


def test_voice_interceptor() -> None:
    out_dir = STUDIO_DIR / "tests" / "_tmp_voice"
    out_wav = out_dir / "exhale.wav"
    manifest = out_dir / "voice_manifest.json"
    manifest.unlink(missing_ok=True)
    meta = ve.synthesize_line("*heavy exhale*", out_wav, backend="chatterbox", manifest_path=manifest)
    assert meta["backend"] == "stage_direction_sfx", f"Unexpected backend: {meta}"
    assert meta["subtitle_hide"] is True, "subtitle_hide not forced True"
    assert out_wav.exists() and out_wav.stat().st_size > 1000, "Stage direction WAV missing"
    assert manifest.exists() and "stage_direction_sfx" in manifest.read_text(encoding="utf-8")
    print("[PASS] voice_engine stage-direction interceptor + voice_manifest.json")


def test_audio_and_silence_drop() -> None:
    # Rebuild metallic Foley with inharmonic synthesis
    for rel in ("action/steel_clang_massive.wav", "action/katana_unsheathe_whoosh.wav", "action/blade_guard_settle.wav"):
        (sd.DEFAULT_SFX_ROOT / rel).unlink(missing_ok=True)
    sd.ensure_sfx_bank()
    for rel in ("action/steel_clang_massive.wav", "action/katana_unsheathe_whoosh.wav", "action/blade_guard_settle.wav"):
        p = sd.resolve_sfx_path(rel)
        assert p is not None and p.exists(), f"Missing rebuilt metallic WAV: {rel}"

    out_dir = STUDIO_DIR / "tests" / "_tmp_audio"
    out_dir.mkdir(parents=True, exist_ok=True)
    cues = [
        {"start": 0.0, "end": 4.0, "mood": "melancholy_sparse"},
        {"start": 4.0, "end": 6.0, "mood": "silence_drop_at_500ms"},
        {"start": 6.0, "end": 10.0, "mood": "taiko_action_drop"},
    ]
    bgm_wav = out_dir / "bgm.wav"
    sfx_wav = out_dir / "sfx.wav"
    compose_bgm.generate_score(10.0, bgm_wav, cues=cues)
    sw = compose_bgm.extract_silence_windows(cues, 10.0)
    assert len(sw) == 1 and abs(sw[0][0] - 4.5) < 0.01, f"Unexpected silence windows: {sw}"
    timeline = [{"id": "s1", "start": 0.0, "sfx_cues": [{"sfx": "action/steel_clang_massive", "offset_ms": 6200, "gain_db": -6}]}]
    sd.build_sfx_bus(timeline, 10.0, sfx_wav, silence_windows=sw)
    assert bgm_wav.exists() and sfx_wav.exists()
    print("[PASS] sound_design inharmonic metallic Foley + compose_bgm Taiko/multi-bus silence_drop")


def main() -> int:
    t0 = time.time()
    test_prompt_compiler()
    test_pose_guides_and_model()
    test_voice_interceptor()
    test_audio_and_silence_drop()
    print(f"[ALL PASS] Verified all 4 upgrade suites in {time.time() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
