#!/usr/bin/env python3
"""Visual QC Gate: builds a 1-frame contact sheet (qc_grid.png) of all rendered shots."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_shot as rs  # noqa: E402


def build_qc_grid(
    renders_root: Path,
    output_grid: Path,
    cols: int = 3,
    tile_w: int = 512,
    tile_h: int = 288,
) -> Path:
    shot_dirs = sorted(d for d in renders_root.iterdir() if d.is_dir())
    tiles: list[tuple[str, Path, bool]] = []

    for sdir in shot_dirs:
        candidates = sorted((sdir / "upscaled_2x").glob("*.png")) or sorted((sdir / "upscaled_3x").glob("*.png")) or sorted((sdir / "raw").glob("*.png"))
        if not candidates:
            continue
        frame = candidates[0]
        qc = rs.check_neon_green_artifacts([frame])
        tiles.append((sdir.name, frame, qc["flagged"]))

    if not tiles:
        raise FileNotFoundError(f"No rendered PNG frames found under {renders_root}")

    rows = math.ceil(len(tiles) / cols)
    grid = Image.new("RGB", (cols * tile_w, rows * tile_h), (12, 14, 18))
    draw = ImageDraw.Draw(grid)

    for idx, (name, frame_path, flagged) in enumerate(tiles):
        r, c = divmod(idx, cols)
        x0, y0 = c * tile_w, r * tile_h
        img = Image.open(frame_path).convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        grid.paste(img, (x0, y0))
        badge_color = (220, 50, 50) if flagged else (30, 170, 90)
        label = f"{name} [{'GREEN-WARN' if flagged else 'OK'}]"
        draw.rectangle([x0 + 6, y0 + 6, x0 + 8 + len(label) * 7, y0 + 26], fill=badge_color)
        draw.text((x0 + 10, y0 + 10), label, fill=(255, 255, 255))

    output_grid.parent.mkdir(parents=True, exist_ok=True)
    grid.save(output_grid)
    print(f"[qc] Saved {len(tiles)}-shot contact sheet to {output_grid}")
    return output_grid


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a visual QC contact sheet from rendered shots.")
    parser.add_argument("--renders-root", type=Path, default=Path("studio/renders"))
    parser.add_argument("--out", type=Path, default=Path("studio/qc_grid.png"))
    parser.add_argument("--cols", type=int, default=3)
    args = parser.parse_args()
    build_qc_grid(args.renders_root, args.out, cols=args.cols)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
