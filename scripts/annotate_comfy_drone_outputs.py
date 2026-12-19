#!/usr/bin/env python3
"""Detect refined drones, write YOLO labels, and validate outputs with Qwen3-VL."""

from __future__ import annotations

import argparse
import base64
import csv
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from PIL import Image, ImageDraw
from ultralytics import YOLO


VLM_PROMPT = """Inspect this synthetic outdoor image for use as a drone detection training sample.
Return one JSON object with exactly these keys:
drone_count: integer number of clearly visible physical drones or UAVs;
other_flying_objects: array containing any visible bird, airplane, helicopter, kite,
balloon, paraglider, or other flying object, using [] when none are present;
scene_preserved: boolean, true when the outdoor background looks natural and coherent;
usable: boolean, true when there is exactly one clear drone with a visually plausible
photo integration and no other flying object or obvious malformed artifact;
confidence: number from 0 to 1; reason: short English text.
Ignore street lights, lamp heads, signs, logos, tiny image specks and cloud texture."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("outputs/drone_background_comfy_smoke_10"),
    )
    parser.add_argument(
        "--source-manifest",
        type=Path,
        default=Path("outputs/drone_background_smoke_10/manifest.json"),
    )
    parser.add_argument(
        "--detector",
        default="/data/runs/Aviation-UAV-Drone_qc_split/yolo26x_relu_640/weights/best.pt",
    )
    parser.add_argument("--det-conf", type=float, default=0.20)
    parser.add_argument("--imgsz", type=int, default=1600)
    parser.add_argument("--vlm-url", default="http://127.0.0.1:8082/v1/chat/completions")
    parser.add_argument("--vlm-workers", type=int, default=2)
    return parser.parse_args()


def image_data_url(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return "data:image/png;base64," + encoded


def validate_with_vlm(path: Path, url: str) -> dict[str, object]:
    payload = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": VLM_PROMPT},
                    {"type": "image_url", "image_url": {"url": image_data_url(path)}},
                ],
            }
        ],
        "temperature": 0,
        "max_tokens": 220,
        "stream": False,
        "response_format": {"type": "json_object"},
    }
    response = requests.post(url, json=payload, timeout=300)
    response.raise_for_status()
    content = response.json()["choices"][0]["message"]["content"]
    start = content.find("{")
    end = content.rfind("}")
    if start < 0 or end < start:
        raise ValueError("VLM response did not contain JSON")
    return json.loads(content[start : end + 1])


def write_contact_sheet(
    path: Path, outputs: list[dict[str, object]], image_dir: Path, label_dir: Path
) -> None:
    width, height = 480, 290
    sheet = Image.new("RGB", (width * 2, height * 5), "white")
    for index, item in enumerate(outputs):
        image_path = Path(str(item["path"]))
        label_path = label_dir / f"{image_path.stem}.txt"
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        bbox_w, bbox_h = image.size
        _, x, y, bw, bh = label_path.read_text().split()
        x, y, bw, bh = map(float, (x, y, bw, bh))
        x1, y1 = (x - bw / 2) * bbox_w, (y - bh / 2) * bbox_h
        x2, y2 = (x + bw / 2) * bbox_w, (y + bh / 2) * bbox_h
        draw = ImageDraw.Draw(image)
        draw.rectangle((x1, y1, x2, y2), outline=(255, 40, 40), width=max(3, bbox_w // 500))
        draw.text((x1, max(2, y1 - 18)), f"drone {float(item['det_confidence']):.2f}", fill=(255, 255, 0))
        image.thumbnail((width, height - 26))
        cell = Image.new("RGB", (width, height), "white")
        cell.paste(image, ((width - image.width) // 2, 0))
        validation = item["vlm"]
        status = "PASS" if validation.get("usable") is True else "REVIEW"
        ImageDraw.Draw(cell).text((8, height - 20), f"{image_path.name}  {status}", fill="black")
        sheet.paste(cell, ((index % 2) * width, (index // 2) * height))
    sheet.save(path, quality=94)


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    image_dir = input_dir / "images"
    label_dir = input_dir / "labels"
    label_dir.mkdir(parents=True, exist_ok=True)

    comfy_manifest = json.loads((input_dir / "manifest.json").read_text(encoding="utf-8"))
    source_manifest = json.loads(args.source_manifest.read_text(encoding="utf-8"))
    source_by_name = {
        Path(str(item["output"])).stem: item for item in source_manifest["placements"]
    }

    model = YOLO(args.detector)
    outputs: list[dict[str, object]] = []
    for record in comfy_manifest["records"]:
        if record.get("status") != "ok":
            continue
        path = Path(str(record["output"]))
        source_stem = path.stem.removesuffix("_comfy")
        source = source_by_name[source_stem]
        expected_box = list(source["bbox_xyxy"])
        expected_x = (expected_box[0] + expected_box[2]) / 2
        expected_y = (expected_box[1] + expected_box[3]) / 2

        prediction = model.predict(
            source=str(path),
            imgsz=args.imgsz,
            conf=args.det_conf,
            iou=0.5,
            device=0,
            verbose=False,
            max_det=50,
        )[0]
        if not len(prediction.boxes):
            raise RuntimeError(f"Detector found no drone in {path.name}")

        candidates = []
        for box in prediction.boxes:
            xyxy = [float(value) for value in box.xyxy[0]]
            confidence = float(box.conf[0])
            center_x = (xyxy[0] + xyxy[2]) / 2
            center_y = (xyxy[1] + xyxy[3]) / 2
            distance = ((center_x - expected_x) ** 2 + (center_y - expected_y) ** 2) ** 0.5
            candidates.append((confidence, -distance, xyxy))
        confidence, _, xyxy = max(candidates)

        with Image.open(path) as image:
            width, height = image.size
        margin = max(2, round(max(xyxy[2] - xyxy[0], xyxy[3] - xyxy[1]) * 0.02))
        x1 = max(0, int(xyxy[0] - margin))
        y1 = max(0, int(xyxy[1] - margin))
        x2 = min(width, int(round(xyxy[2] + margin)))
        y2 = min(height, int(round(xyxy[3] + margin)))
        center_x = ((x1 + x2) / 2) / width
        center_y = ((y1 + y2) / 2) / height
        bbox_width = (x2 - x1) / width
        bbox_height = (y2 - y1) / height
        label_path = label_dir / f"{path.stem}.txt"
        label_path.write_text(
            f"0 {center_x:.8f} {center_y:.8f} {bbox_width:.8f} {bbox_height:.8f}\n",
            encoding="utf-8",
        )
        outputs.append(
            {
                "path": str(path),
                "label": str(label_path),
                "source_stem": source_stem,
                "background": source["background"],
                "foreground": source["foreground"],
                "bbox_xyxy": [x1, y1, x2, y2],
                "det_confidence": round(confidence, 6),
                "vlm": {},
            }
        )

    with ThreadPoolExecutor(max_workers=args.vlm_workers) as executor:
        futures = {
            executor.submit(validate_with_vlm, Path(str(item["path"])), args.vlm_url): item
            for item in outputs
        }
        for future in as_completed(futures):
            item = futures[future]
            try:
                item["vlm"] = future.result()
            except Exception as exc:
                item["vlm"] = {
                    "usable": False,
                    "confidence": 0.0,
                    "reason": f"validation error: {exc}",
                }
            print(f"validated {Path(str(item['path'])).name}: {item['vlm'].get('usable')}")

    passed = [item for item in outputs if item["vlm"].get("usable") is True]
    review = [item for item in outputs if item["vlm"].get("usable") is not True]
    summary = {
        "detector": args.detector,
        "images": len(outputs),
        "passed": len(passed),
        "review": len(review),
        "records": outputs,
    }
    (input_dir / "validation.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (input_dir / "validation.csv").open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "path",
            "det_confidence",
            "drone_count",
            "other_flying_objects",
            "scene_preserved",
            "usable",
            "confidence",
            "reason",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for item in outputs:
            validation = item["vlm"]
            writer.writerow(
                {
                    "path": item["path"],
                    "det_confidence": item["det_confidence"],
                    "drone_count": validation.get("drone_count"),
                    "other_flying_objects": ";".join(
                        map(str, validation.get("other_flying_objects", []))
                    ),
                    "scene_preserved": validation.get("scene_preserved"),
                    "usable": validation.get("usable"),
                    "confidence": validation.get("confidence"),
                    "reason": validation.get("reason"),
                }
            )

    write_contact_sheet(input_dir / "contact_sheet_boxes.jpg", outputs, image_dir, label_dir)
    print(f"images={len(outputs)} passed={len(passed)} review={len(review)}")


if __name__ == "__main__":
    main()
