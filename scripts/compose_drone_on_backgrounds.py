#!/usr/bin/env python3
"""Compose drone references onto clean backgrounds for a small training-data smoke test."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass(frozen=True)
class Foreground:
    source: str
    source_kind: str
    original_size: tuple[int, int]
    transparent_fraction: float
    selected_fraction: float


@dataclass(frozen=True)
class Background:
    source: str
    dataset: str
    relative_path: str
    size: tuple[int, int]


@dataclass(frozen=True)
class Placement:
    output: str
    label: str
    foreground: str
    background: str
    bbox_xyxy: tuple[int, int, int, int]
    rotation_degrees: float
    drone_width_fraction: float
    foreground_kind: str
    refinement_status: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compose a smoke-test batch of drone images on clean backgrounds."
    )
    parser.add_argument(
        "--drone-root",
        type=Path,
        default=Path("data/vlm_filtered/accepted"),
        help="Root containing accepted drone references.",
    )
    parser.add_argument(
        "--background-root",
        type=Path,
        nargs="+",
        default=[
            Path("/data/BaseDatasetBuilder/VisioDECT/backgrounds/generated"),
            Path("/data/BaseDatasetBuilder/Drone_VS_Bird/backgrounds/generated"),
        ],
        help="One or more clean background roots.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/drone_background_smoke_10"),
    )
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument(
        "--min-transparent-fraction",
        type=float,
        default=0.03,
        help="Skip references with too little transparent area for a clean cutout.",
    )
    parser.add_argument(
        "--max-transparent-fraction",
        type=float,
        default=0.90,
        help="Skip references whose alpha mask covers almost the entire input.",
    )
    return parser.parse_args()


def connected_components(mask: np.ndarray) -> list[tuple[int, tuple[int, int, int, int]]]:
    """Return eight-connected component areas and boxes for a downscaled alpha mask."""
    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    components: list[tuple[int, tuple[int, int, int, int]]] = []

    for seed_y, seed_x in zip(*np.nonzero(mask)):
        if visited[seed_y, seed_x]:
            continue

        queue = deque([(int(seed_y), int(seed_x))])
        visited[seed_y, seed_x] = True
        area = 0
        min_x = max_x = int(seed_x)
        min_y = max_y = int(seed_y)

        while queue:
            y, x = queue.popleft()
            area += 1
            min_x = min(min_x, x)
            max_x = max(max_x, x)
            min_y = min(min_y, y)
            max_y = max(max_y, y)

            for next_y in range(max(0, y - 1), min(height, y + 2)):
                for next_x in range(max(0, x - 1), min(width, x + 2)):
                    if mask[next_y, next_x] and not visited[next_y, next_x]:
                        visited[next_y, next_x] = True
                        queue.append((next_y, next_x))

        if area >= max(8, int(mask.size * 0.0002)):
            components.append((area, (min_x, min_y, max_x + 1, max_y + 1)))

    return components


def select_upper_components(
    mask: np.ndarray,
) -> tuple[np.ndarray, list[tuple[int, tuple[int, int, int, int]]]]:
    """Keep drone-like components in the upper portion and exclude product accessories below."""
    height, width = mask.shape
    scale = min(1.0, 480.0 / max(height, width))
    reduced_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    reduced = np.asarray(
        Image.fromarray(mask.astype(np.uint8) * 255).resize(reduced_size, Image.Resampling.NEAREST)
    ) > 0

    components = connected_components(reduced)
    if not components:
        raise ValueError("alpha mask has no connected foreground region")

    largest_area = max(area for area, _ in components)
    selected: list[tuple[int, tuple[int, int, int, int]]] = []
    for area, box in components:
        _, y1, _, y2 = box
        center_y = (y1 + y2) / (2 * reduced_size[1])
        if area >= largest_area * 0.10 and center_y < 0.72:
            selected.append((area, box))

    if not selected:
        selected = [max(components, key=lambda item: item[0])]

    reduced_selected = np.zeros_like(reduced, dtype=np.uint8)
    for _, (x1, y1, x2, y2) in selected:
        component_region = reduced[y1:y2, x1:x2]
        # Re-run the connection inside this box to retain exact component pixels.
        component_mask = np.zeros_like(component_region, dtype=bool)
        seeds = np.argwhere(component_region)
        if not len(seeds):
            continue
        queue = deque([tuple(map(int, seeds[0]))])
        seen = {tuple(map(int, seeds[0]))}
        while queue:
            y, x = queue.popleft()
            component_mask[y, x] = True
            for next_y in range(max(0, y - 1), min(component_region.shape[0], y + 2)):
                for next_x in range(max(0, x - 1), min(component_region.shape[1], x + 2)):
                    point = (next_y, next_x)
                    if component_region[next_y, next_x] and point not in seen:
                        seen.add(point)
                        queue.append(point)
        reduced_selected[y1:y2, x1:x2] = np.maximum(
            reduced_selected[y1:y2, x1:x2], component_mask.astype(np.uint8) * 255
        )

    restored = Image.fromarray(reduced_selected).resize((width, height), Image.Resampling.NEAREST)
    selected_mask = (mask & (np.asarray(restored) > 0)).astype(bool)
    return selected_mask, selected


def extract_alpha_foreground(
    path: Path, min_transparent_fraction: float, max_transparent_fraction: float
) -> tuple[Image.Image, Foreground] | None:
    try:
        with Image.open(path) as source:
            image = source.convert("RGBA")
    except Exception:
        return None

    alpha = np.asarray(image.getchannel("A"))
    transparent_fraction = float((alpha > 16).mean())
    if not (min_transparent_fraction <= transparent_fraction <= max_transparent_fraction):
        return None

    try:
        selected_mask, _ = select_upper_components(alpha > 16)
    except ValueError:
        return None

    selected_fraction = float(selected_mask.mean())
    if selected_fraction < min_transparent_fraction:
        return None

    ys, xs = np.nonzero(selected_mask)
    if not len(xs):
        return None
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)

    pixels = np.asarray(image).copy()
    pixels[:, :, 3] = np.where(selected_mask, pixels[:, :, 3], 0).astype(np.uint8)
    cropped = Image.fromarray(pixels, mode="RGBA").crop((x1, y1, x2, y2))

    foreground = Foreground(
        source=str(path),
        source_kind="transparent_reference",
        original_size=image.size,
        transparent_fraction=round(transparent_fraction, 6),
        selected_fraction=round(selected_fraction, 6),
    )
    return cropped, foreground


def discover_foregrounds(
    root: Path, min_transparent_fraction: float, max_transparent_fraction: float
) -> list[tuple[Image.Image, Foreground]]:
    candidates: list[tuple[Image.Image, Foreground]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        extracted = extract_alpha_foreground(path, min_transparent_fraction, max_transparent_fraction)
        if extracted:
            candidates.append(extracted)

    # Prefer isolated references, then keep source diversity before repeating any asset.
    candidates.sort(
        key=lambda item: (
            abs(item[1].selected_fraction - 0.30),
            item[1].source,
        )
    )
    return candidates


def discover_backgrounds(roots: list[Path]) -> list[Background]:
    backgrounds: list[Background] = []
    for root in roots:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            if "review" in path.parts:
                continue
            try:
                with Image.open(path) as image:
                    size = image.size
            except Exception:
                continue
            relative = path.relative_to(root)
            dataset = root.parents[1].name if len(root.parents) > 1 else root.name
            backgrounds.append(
                Background(
                    source=str(path),
                    dataset=dataset,
                    relative_path=str(relative),
                    size=size,
                )
            )
    return backgrounds


def balanced_background_sample(
    backgrounds: list[Background], count: int, rng: random.Random
) -> list[Background]:
    by_dataset: dict[str, list[Background]] = {}
    for background in backgrounds:
        by_dataset.setdefault(background.dataset, []).append(background)

    for values in by_dataset.values():
        rng.shuffle(values)

    dataset_names = sorted(by_dataset)
    selected: list[Background] = []
    index = 0
    while len(selected) < count and dataset_names:
        added = False
        for name in dataset_names:
            values = by_dataset[name]
            if index < len(values):
                selected.append(values[index])
                added = True
                if len(selected) == count:
                    break
        if not added:
            break
        index += 1
    return selected


def choose_foregrounds(
    candidates: list[tuple[Image.Image, Foreground]], count: int
) -> list[tuple[Image.Image, Foreground]]:
    if not candidates:
        return []
    selected: list[tuple[Image.Image, Foreground]] = []
    while len(selected) < count:
        selected.extend(candidates)
    return selected[:count]


def compose_one(
    background: Background,
    foreground_image: Image.Image,
    foreground: Foreground,
    index: int,
    rng: random.Random,
    output_dir: Path,
) -> Placement:
    with Image.open(background.source) as source:
        canvas = source.convert("RGB")

    width, height = canvas.size
    target_width = max(42, round(width * rng.uniform(0.045, 0.105)))
    scale = target_width / foreground_image.width
    target_height = max(1, round(foreground_image.height * scale))
    drone = foreground_image.resize((target_width, target_height), Image.Resampling.LANCZOS)

    angle = rng.uniform(-7.0, 7.0)
    rotated = drone.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)

    # Keep the object inside the upper half where the clean open-sky regions occur.
    x2 = width - 8
    y1 = max(8, round(height * 0.06))
    y2 = min(height - 8, round(height * 0.52))
    max_x1 = max(8, x2 - rotated.width)
    max_y1 = max(y1, y2 - rotated.height)
    x1 = rng.randint(8, max_x1) if max_x1 > 8 else 8
    top = rng.randint(y1, max_y1) if max_y1 > y1 else y1

    alpha = rotated.getchannel("A").filter(ImageFilter.GaussianBlur(0.45))
    rotated.putalpha(alpha)

    brightness = rng.uniform(0.96, 1.04)
    rgb = rotated.convert("RGB")
    rgb = ImageEnhance.Brightness(rgb).enhance(brightness)
    rgb = ImageEnhance.Contrast(rgb).enhance(rng.uniform(0.97, 1.05))
    rotated = Image.merge("RGBA", (*rgb.split(), rotated.getchannel("A")))

    canvas.paste(rotated, (x1, top), rotated)

    # A low-amplitude sensor-noise pass reduces the studio-cutout appearance.
    array = np.asarray(canvas).astype(np.int16)
    noise = np.random.default_rng(rng.randrange(2**32)).normal(0, 1.2, array.shape).astype(np.int16)
    canvas = Image.fromarray(np.clip(array + noise, 0, 255).astype(np.uint8), mode="RGB")

    bbox = (x1, top, min(width, x1 + rotated.width), min(height, top + rotated.height))
    output_path = output_dir / "images" / f"{index:04d}_drone.jpg"
    label_path = output_dir / "labels" / f"{index:04d}_drone.txt"
    canvas.save(output_path, quality=95, subsampling=0)

    center_x = (bbox[0] + bbox[2]) / 2 / width
    center_y = (bbox[1] + bbox[3]) / 2 / height
    bbox_width = (bbox[2] - bbox[0]) / width
    bbox_height = (bbox[3] - bbox[1]) / height
    label_path.write_text(
        f"0 {center_x:.8f} {center_y:.8f} {bbox_width:.8f} {bbox_height:.8f}\n",
        encoding="utf-8",
    )

    return Placement(
        output=str(output_path),
        label=str(label_path),
        foreground=foreground.source,
        background=background.source,
        bbox_xyxy=bbox,
        rotation_degrees=round(angle, 3),
        drone_width_fraction=round(target_width / width, 6),
        foreground_kind=foreground.source_kind,
        refinement_status="geometric smoke test; ComfyUI refinement pending",
    )


def write_contact_sheet(output_dir: Path, placements: list[Placement]) -> None:
    thumb_width, thumb_height = 480, 270
    columns = 2
    rows = math.ceil(len(placements) / columns)
    sheet = Image.new("RGB", (thumb_width * columns, thumb_height * rows), "white")

    for index, placement in enumerate(placements):
        with Image.open(placement.output) as image:
            thumb = image.convert("RGB")
            thumb.thumbnail((thumb_width, thumb_height - 24))
        cell = Image.new("RGB", (thumb_width, thumb_height), "white")
        cell.paste(thumb, ((thumb_width - thumb.width) // 2, 0))
        ImageDraw.Draw(cell).text(
            (8, thumb_height - 19),
            Path(placement.output).name,
            fill="black",
        )
        sheet.paste(cell, ((index % columns) * thumb_width, (index // columns) * thumb_height))

    sheet.save(output_dir / "contact_sheet.jpg", quality=92)


def main() -> None:
    args = parse_args()
    if args.count < 1:
        raise SystemExit("--count must be positive")

    output_dir = args.output.resolve()
    image_dir = output_dir / "images"
    label_dir = output_dir / "labels"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    candidates = discover_foregrounds(
        args.drone_root.resolve(),
        args.min_transparent_fraction,
        args.max_transparent_fraction,
    )
    selected_foregrounds = choose_foregrounds(candidates, args.count)
    backgrounds = discover_backgrounds([path.resolve() for path in args.background_root])

    if len(selected_foregrounds) < args.count:
        raise SystemExit(
            f"Only {len(selected_foregrounds)} usable transparent drone references were found, "
            f"need {args.count}."
        )
    if len(backgrounds) < args.count:
        raise SystemExit(f"Only {len(backgrounds)} clean backgrounds were found, need {args.count}.")

    rng = random.Random(args.seed)
    selected_backgrounds = balanced_background_sample(backgrounds, args.count, rng)
    placements = [
        compose_one(background, foreground_image, foreground, index, rng, output_dir)
        for index, (background, (foreground_image, foreground)) in enumerate(
            zip(selected_backgrounds, selected_foregrounds)
        )
    ]

    manifest = {
        "count": len(placements),
        "seed": args.seed,
        "drone_root": str(args.drone_root.resolve()),
        "background_roots": [str(path.resolve()) for path in args.background_root],
        "output": str(output_dir),
        "refinement_status": "geometric smoke test; ComfyUI refinement pending",
        "placements": [asdict(item) for item in placements],
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    with (output_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        fieldnames = list(asdict(placements[0]).keys())
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(asdict(item) for item in placements)

    write_contact_sheet(output_dir, placements)
    print(f"generated={len(placements)}")
    print(f"output={output_dir}")
    print(f"contact_sheet={output_dir / 'contact_sheet.jpg'}")


if __name__ == "__main__":
    main()
