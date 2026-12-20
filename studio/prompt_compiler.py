#!/usr/bin/env python3
"""Schema-driven anti-drift Danbooru prompt compiler for Counterfeit-V3.0."""

from __future__ import annotations

from typing import Any, Iterable


POSITIVE_STYLE_HEADER = (
    "masterpiece, best quality, 1990s anime ova, cel shading, "
    "retro anime aesthetic, film grain"
)

DEFAULT_NEGATIVE_PROMPT = (
    "embedding:EasyNegativeV2, worst quality, low quality, abstract, blurry, "
    "watermark, text, neon green artifact, bad anatomy, extra limbs, "
    "3d, cgi, photorealistic, modern glossy anime, extra fingers"
)

MALE_COUNTER_POSITIVE = "(masculine face:1.25), (sharp jawline:1.2), (narrow serious eyes:1.2)"
MALE_COUNTER_NEGATIVE = (
    "1girl, girl, female, woman, feminine, bishoujo, cute, blush, "
    "large sparkly eyes, tears, school uniform, skirt"
)

MASKED_COUNTER_POSITIVE = "(masked faceless helmet, opaque visor:1.35)"
MASKED_COUNTER_NEGATIVE = "exposed face, anime girl face, cute face, bare face, uncovered face"

COMBAT_SEPARATION_POSITIVE = (
    "rival fighters standing apart on opposite sides of frame, "
    "wide gap between them, combat stance, no physical contact"
)
COMBAT_SEPARATION_NEGATIVE = "romantic, couple, holding hands, hugging"

ACT_PALETTES: dict[str, str] = {
    "act1": "muted cyan shadows, warm amber tungsten highlights, dark moody night, deep navy",
    "act2": "cold blue key light, deep navy shadows, subtle red warning glow, dark moody night",
    "act3": "warm amber practical light, soft sepia nostalgia, deep navy shadows, melancholic night",
    "default": "muted cyan shadows, warm amber tungsten highlights, dark moody night",
}


def _dedupe_tags(chunks: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for chunk in chunks:
        if not chunk:
            continue
        for raw in chunk.split(","):
            tag = " ".join(raw.strip().split())
            if not tag:
                continue
            key = tag.lower()
            if key not in seen:
                seen.add(key)
                out.append(tag)
    return out


def compile_prompts(
    character_tags: str | list[str] = "",
    action_composition_tags: str = "",
    lighting_palette_tags: str = "",
    act: str = "default",
    extra_positive: str = "",
    extra_negative: str = "",
) -> tuple[str, str]:
    """Compile Danbooru-style positive and negative prompts for Counterfeit-V3.0."""
    char_str = ", ".join(character_tags) if isinstance(character_tags, list) else character_tags
    act_palette = ACT_PALETTES.get(act.lower(), ACT_PALETTES["default"])
    palette_str = lighting_palette_tags.strip() or act_palette

    pos_tags = _dedupe_tags([
        POSITIVE_STYLE_HEADER,
        char_str,
        action_composition_tags,
        extra_positive,
        palette_str,
    ])
    neg_tags = _dedupe_tags([
        DEFAULT_NEGATIVE_PROMPT,
        extra_negative,
    ])
    return ", ".join(pos_tags), ", ".join(neg_tags)


def compile_shot_prompts(
    shot: dict[str, Any],
    characters: dict[str, dict[str, Any]],
    act: str = "default",
) -> tuple[str, str]:
    """Apply character gender, face_visibility, signature/forbidden colors, and scene_tone counter-bias."""
    char_ids: list[str] = list(shot.get("characters_in_shot") or shot.get("characters") or [])
    char_objs = [characters[cid] for cid in char_ids if cid in characters]

    char_tag_chunks: list[str] = []
    extra_pos: list[str] = []
    extra_neg: list[str] = []

    for c in char_objs:
        tags = (c.get("danbooru_tags") or c.get("visual_tags") or c.get("visual_prompt") or "").strip()
        if tags:
            char_tag_chunks.append(tags)
        for sig in c.get("signature_colors", []):
            sig_clean = sig.strip()
            if sig_clean:
                extra_pos.append(f"({sig_clean}:1.3)")
        for forb in c.get("forbidden_colors", []):
            forb_clean = forb.strip()
            if forb_clean:
                extra_neg.append(forb_clean)

    # Male counter-bias when all characters in shot are male
    if char_objs and all(c.get("gender") == "male" for c in char_objs):
        extra_pos.append(MALE_COUNTER_POSITIVE)
        extra_neg.append(MALE_COUNTER_NEGATIVE)

    # Masked / helmeted counter-bias
    if any(c.get("face_visibility") in ("masked", "helmeted") for c in char_objs):
        extra_pos.append(MASKED_COUNTER_POSITIVE)
        extra_neg.append(MASKED_COUNTER_NEGATIVE)

    # Combat / standoff 2+ character separation
    scene_tone = str(shot.get("scene_tone", "")).lower()
    if scene_tone in ("combat", "standoff") and len(char_ids) >= 2:
        extra_pos.append(COMBAT_SEPARATION_POSITIVE)
        extra_neg.append(COMBAT_SEPARATION_NEGATIVE)

    action_tags = (shot.get("action_tags") or shot.get("prompt_tags") or shot.get("prompt") or "").strip()
    lighting_tags = (shot.get("lighting_tags") or "").strip()

    return compile_prompts(
        character_tags=char_tag_chunks,
        action_composition_tags=action_tags,
        lighting_palette_tags=lighting_tags,
        act=shot.get("act", act),
        extra_positive=", ".join(extra_pos),
        extra_negative=", ".join(extra_neg),
    )
