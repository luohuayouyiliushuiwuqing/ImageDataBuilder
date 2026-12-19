#!/usr/bin/env python3
"""Export accepted ComfyUI composites as a self-contained YOLO detection subset."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

from PIL import Image, ImageDraw


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("outputs/drone_background_comfy_smoke_10"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/drone_detection_comfy_smoke_10"),
    )
    return parser.parse_args()


def write_preview(records: list[dict[str, object]], output_dir: Path) -> None:
    width, height = 480, 285
    columns = 2
    rows = (len(records) + columns - 1) // columns
    sheet = Image.new("RGB", (width * columns, height * rows), "white")
    for index, record in enumerate(records):
        image_path = Path(str(record["image"]))
        label_path = Path(str(record["label"]))
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        _, x, y, bbox_width, bbox_height = map(
            float, label_path.read_text(encoding="utf-8").split()
        )
        image_width, image_height = image.size
        box = (
            (x - bbox_width / 2) * image_width,
            (y - bbox_height / 2) * image_height,
            (x + bbox_width / 2) * image_width,
            (y + bbox_height / 2) * image_height,
        )
        ImageDraw.Draw(image).rectangle(
            box, outline=(255, 40, 40), width=max(2, image_width // 600)
        )
        image.thumbnail((width, height - 24))
        cell = Image.new("RGB", (width, height), "white")
        cell.paste(image, ((width - image.width) // 2, 0))
        ImageDraw.Draw(cell).text((8, height - 18), image_path.name, fill="black")
        sheet.paste(cell, ((index % columns) * width, (index // columns) * height))
    sheet.save(output_dir / "preview.jpg", quality=94)


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    image_dir = output_dir / "images"
    label_dir = output_dir / "labels"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    scene_fit = json.loads((input_dir / "scene_fit.json").read_text(encoding="utf-8"))
    validation = json.loads((input_dir / "validation.json").read_text(encoding="utf-8"))
    validations = {str(Path(item["path"]).resolve()): item for item in validation["records"]}

    accepted: list[dict[str, object]] = []
    excluded: list[dict[str, object]] = []
    for item in scene_fit["records"]:
        image_path = Path(str(item["image"])).resolve()
        check = item["check"]
        if check.get("recommendation") != "accept":
            excluded.append(
                {
                    "image": str(image_path),
                    "recommendation": check.get("recommendation"),
                    "issues": check.get("issues", []),
                    "reason": check.get("reason", ""),
                }
            )
            continue

        source_label = input_dir / "labels" / f"{image_path.stem}.txt"
        if not source_label.is_file():
            raise SystemExit(f"Missing label: {source_label}")
        label_parts = source_label.read_text(encoding="utf-8").split()
        if len(label_parts) != 5 or int(label_parts[0]) != 0:
            raise SystemExit(f"Invalid YOLO label: {source_label}")
        x, y, width, height = map(float, label_parts[1:])
        if not all(0.0 <= value <= 1.0 for value in (x, y, width, height)):
            raise SystemExit(f"Out-of-range YOLO label: {source_label}")
        if not (0 <= x - width / 2 < x + width / 2 <= 1):
            raise SystemExit(f"Invalid horizontal box in {source_label}")
        if not (0 <= y - height / 2 < y + height / 2 <= 1):
            raise SystemExit(f"Invalid vertical box in {source_label}")

        target_image = image_dir / image_path.name
        target_label = label_dir / source_label.name
        shutil.copy2(image_path, target_image)
        shutil.copy2(source_label, target_label)
        accepted.append(
            {
                "image": str(target_image),
                "label": str(target_label),
                "source_image": str(image_path),
                "source_label": str(source_label),
                "background": item["background"],
                "foreground": item["foreground"],
                "scene_context": item["context"],
                "yolo_bbox": {
                    "x_center": x,
                    "y_center": y,
                    "width": width,
                    "height": height,
                },
                "target_area_ratio": width * height,
                "detector": validations[str(image_path)]["det_confidence"],
                "scene_fit": check,
                "validation": validations[str(image_path)]["vlm"],
            }
        )

    if not accepted:
        raise SystemExit("No accepted images were available to export")

    (output_dir / "images.txt").write_text(
        "\n".join(str(Path(item["image"])) for item in accepted) + "\n",
        encoding="utf-8",
    )
    target_areas = sorted(float(item["target_area_ratio"]) for item in accepted)
    (output_dir / "dataset.json").write_text(
        json.dumps(
            {
                "name": "drone_detection_comfy_smoke_10",
                "class_names": {0: "drone"},
                "image_count": len(accepted),
                "excluded_count": len(excluded),
                "source_dir": str(input_dir),
                "target_area_ratio": {
                    "min": target_areas[0],
                    "median": target_areas[len(target_areas) // 2],
                    "max": target_areas[-1],
                },
                "records": accepted,
                "excluded": excluded,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    with (output_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "image",
            "label",
            "background",
            "foreground",
            "scene_context",
            "detector_confidence",
            "scene_fit_confidence",
            "validation_confidence",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for item in accepted:
            writer.writerow(
                {
                    "image": item["image"],
                    "label": item["label"],
                    "background": item["background"],
                    "foreground": item["foreground"],
                    "scene_context": item["scene_context"],
                    "detector_confidence": item["detector"],
                    "scene_fit_confidence": item["scene_fit"].get("confidence"),
                    "validation_confidence": item["validation"].get("confidence"),
                }
            )

    write_preview(accepted, output_dir)
    print(f"accepted={len(accepted)} excluded={len(excluded)} output={output_dir}")


if __name__ == "__main__":
    main()
