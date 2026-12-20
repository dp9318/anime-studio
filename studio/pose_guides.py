#!/usr/bin/env python3
"""Procedural minimalist 640x360 composition/silhouette edge guides for T2I-Adapter / ControlNet."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw


GUIDE_WIDTH = 640
GUIDE_HEIGHT = 360

PRESETS = (
    "duel_clash_center",
    "standoff_opposite_thirds",
    "low_angle_sprint",
    "over_shoulder_confrontation",
)


def generate_blocking_guide(preset_or_path: str, output_dir: Path = Path("studio/guides")) -> Path:
    """Return path to a 640x360 white-on-black edge guide PNG for the given preset or custom file."""
    cand = Path(preset_or_path)
    if cand.exists() and cand.is_file():
        return cand

    preset = preset_or_path.strip().lower()
    if preset not in PRESETS:
        raise ValueError(f"Unknown blocking_preset {preset_or_path!r}. Expected one of {PRESETS} or a PNG path.")

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{preset}.png"

    img = Image.new("RGB", (GUIDE_WIDTH, GUIDE_HEIGHT), (0, 0, 0))
    draw = ImageDraw.Draw(img)
    white = (255, 255, 255)

    if preset == "duel_clash_center":
        # Horizon line + left/right fighters lunging toward central blade clash X
        draw.line([(0, 290), (640, 290)], fill=white, width=3)
        # Left fighter silhouette
        draw.ellipse([160, 120, 205, 165], outline=white, width=3)
        draw.polygon([(170, 165), (210, 165), (235, 290), (145, 290)], outline=white, width=3)
        # Right fighter silhouette
        draw.ellipse([435, 115, 480, 160], outline=white, width=3)
        draw.polygon([(430, 160), (475, 160), (495, 290), (405, 290)], outline=white, width=3)
        # Crossed blades + radial clash burst at center (320, 150)
        draw.line([(215, 185), (380, 105)], fill=white, width=4)
        draw.line([(425, 185), (260, 105)], fill=white, width=4)
        draw.ellipse([295, 125, 345, 175], outline=white, width=2)

    elif preset == "standoff_opposite_thirds":
        # Rooftop horizon + wide gap between fighters at x=160 and x=480
        draw.line([(0, 275), (640, 275)], fill=white, width=3)
        # Left figure (1/3)
        draw.ellipse([142, 130, 178, 166], outline=white, width=3)
        draw.rectangle([138, 166, 182, 275], outline=white, width=3)
        draw.line([(178, 200), (225, 245)], fill=white, width=3)
        # Right figure (2/3)
        draw.ellipse([462, 125, 498, 161], outline=white, width=3)
        draw.rectangle([456, 161, 504, 275], outline=white, width=3)
        draw.line([(460, 195), (415, 240)], fill=white, width=3)

    elif preset == "low_angle_sprint":
        # Perspective rooftop leading lines converging toward (420, 140) + sprinting figure
        draw.line([(0, 340), (420, 140)], fill=white, width=2)
        draw.line([(640, 340), (420, 140)], fill=white, width=2)
        draw.ellipse([285, 115, 330, 160], outline=white, width=3)
        draw.polygon([(280, 160), (345, 160), (370, 260), (240, 250)], outline=white, width=3)
        # Billowing scarf/coat lines
        draw.line([(285, 165), (150, 145)], fill=white, width=3)
        draw.line([(280, 175), (165, 170)], fill=white, width=2)

    elif preset == "over_shoulder_confrontation":
        # Foreground over-shoulder silhouette on left + distant opponent on right
        draw.ellipse([70, 95, 155, 180], outline=white, width=3)
        draw.polygon([(20, 360), (40, 180), (195, 210), (220, 360)], outline=white, width=3)
        draw.line([(0, 260), (640, 260)], fill=white, width=2)
        # Facing opponent
        draw.ellipse([445, 125, 485, 165], outline=white, width=3)
        draw.rectangle([440, 165, 490, 260], outline=white, width=3)

    img.save(out_path)
    return out_path


def main() -> int:
    p = argparse.ArgumentParser(description="Generate 640x360 structural blocking edge guides.")
    p.add_argument("--preset", default="all", help="Preset name or 'all'")
    p.add_argument("--out-dir", type=Path, default=Path("studio/guides"))
    args = p.parse_args()

    targets = PRESETS if args.preset == "all" else (args.preset,)
    for t in targets:
        path = generate_blocking_guide(t, args.out_dir)
        print(f"[guide] Generated {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
