#!/usr/bin/env python3
"""Danbooru-tag prompt compiler for Counterfeit-V3.0 (1990s Anime Studio).

Compiles structured character tags, action/composition tags, and locked per-act
lighting/palette tokens into a clean, deduplicated prompt without CLIP truncation.
"""

from __future__ import annotations

from typing import Iterable


POSITIVE_STYLE_HEADER = (
    "masterpiece, best quality, 1990s anime ova, cel shading, "
    "retro anime aesthetic, film grain"
)

DEFAULT_NEGATIVE_PROMPT = (
    "embedding:EasyNegativeV2, worst quality, low quality, abstract, blurry, "
    "watermark, text, neon green artifact, bad anatomy, extra limbs, "
    "3d, cgi, photorealistic, modern glossy anime, extra fingers"
)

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
        palette_str,
    ])
    neg_tags = _dedupe_tags([
        DEFAULT_NEGATIVE_PROMPT,
        extra_negative,
    ])
    return ", ".join(pos_tags), ", ".join(neg_tags)
