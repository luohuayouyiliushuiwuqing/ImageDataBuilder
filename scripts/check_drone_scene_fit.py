#!/usr/bin/env python3
"""Check whether refined drones plausibly fit their scene and camera field of view."""

from __future__ import annotations

import argparse
import base64
import csv
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from PIL import Image, ImageDraw


PROMPT = """Evaluate this image for drone-detection training. Focus on whether the one intended
drone is physically and visually credible in the current scene and within the camera's current
field of view. Do not merely check that a drone exists.

Check all of the following:
1. environment fit: sky, clouds, coast, fields, forest, buildings and weather must make the
   drone's altitude and flight state plausible;
2. field-of-view fit: apparent size, perspective, lens character, horizon, camera pitch and
   distance must make the drone plausible in this frame;
3. pose and state: orientation, propeller state, motion blur and apparent direction of flight
   must look coherent rather than like a static product cutout;
4. lighting and atmosphere: color temperature, contrast, haze, sharpness and shadows must fit
   the scene;
5. cleanliness: exactly one intended flying drone, no bird, airplane, second drone, duplicate,
   clipped target, conspicuous cutout edge, malformed propeller or physically impossible shape.

Ignore streetlights, lamp heads, signs and logos unless they are genuinely indistinguishable from
another flying drone. Return one JSON object with exactly these keys:
environment_fit: boolean;
field_of_view_fit: boolean;
scale_perspective_fit: boolean;
pose_flight_state_fit: boolean;
lighting_atmosphere_fit: boolean;
cleanliness: boolean;
target_count: integer;
recommendation: one of [accept, review, reject];
confidence: number from 0 to 1;
issues: array of short English issue strings, using [] when there are no substantial issues;
reason: one or two concise English sentences.
Set recommendation=accept only if every boolean is true and the result is credible as a real
drone photo. Use review for visible ambiguity or a weak but potentially usable result. Use reject
for duplicated or missing targets, physically impossible placement, severe malformation, or
obviously incoherent scene integration."""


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
    parser.add_argument("--url", default="http://127.0.0.1:8082/v1/chat/completions")
    parser.add_argument("--workers", type=int, default=2)
    return parser.parse_args()


def scene_context(background: str) -> str:
    path = Path(background)
    parts = path.parts
    if "VisioDECT" in parts:
        index = parts.index("generated")
        weather = parts[index + 1] if index + 1 < len(parts) else "unknown"
        model = parts[index + 2] if index + 2 < len(parts) else "unknown"
        return f"outdoor drone aerial-view background, weather={weather}, capture model={model}"
    if "Drone_VS_Bird" in parts:
        index = parts.index("generated")
        values = parts[index + 1 : index + 4]
        return "outdoor background, scene/weather/brightness=" + "/".join(values)
    return "outdoor scene"


def image_data_url(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return "data:image/png;base64," + encoded


def validate(image_path: Path, context: str, url: str) -> dict[str, object]:
    prompt = PROMPT + f"\nKnown scene context: {context}."
    payload = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_data_url(image_path)}},
                ],
            }
        ],
        "temperature": 0,
        "max_tokens": 320,
        "stream": False,
        "response_format": {"type": "json_object"},
    }
    response = requests.post(url, json=payload, timeout=300)
    response.raise_for_status()
    content = response.json()["choices"][0]["message"]["content"]
    start, end = content.find("{"), content.rfind("}")
    if start < 0 or end < start:
        raise ValueError("VLM response did not contain JSON")
    return json.loads(content[start : end + 1])


def draw_contact_sheet(path: Path, records: list[dict[str, object]]) -> None:
    width, height = 480, 310
    sheet = Image.new("RGB", (width * 2, height * 5), "white")
    colors = {"accept": (20, 150, 60), "review": (220, 150, 20), "reject": (210, 35, 35)}
    for index, record in enumerate(records):
        with Image.open(str(record["image"])) as source:
            image = source.convert("RGB")
        image.thumbnail((width, height - 58))
        cell = Image.new("RGB", (width, height), "white")
        cell.paste(image, ((width - image.width) // 2, 0))
        result = record["check"]
        recommendation = str(result.get("recommendation", "review"))
        draw = ImageDraw.Draw(cell)
        draw.text(
            (8, height - 50),
            Path(str(record["image"])).name,
            fill="black",
        )
        draw.text(
            (8, height - 32),
            f"{recommendation.upper()}  {float(result.get('confidence', 0)):.2f}",
            fill=colors.get(recommendation, (0, 0, 0)),
        )
        issues = result.get("issues", [])
        if isinstance(issues, list) and issues:
            draw.text((8, height - 16), str(issues[0])[:75], fill="black")
        sheet.paste(cell, ((index % 2) * width, (index // 2) * height))
    sheet.save(path, quality=94)


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    output_manifest = json.loads((input_dir / "manifest.json").read_text(encoding="utf-8"))
    source_manifest = json.loads(args.source_manifest.read_text(encoding="utf-8"))
    sources = {Path(str(item["output"])).stem: item for item in source_manifest["placements"]}

    records: list[dict[str, object]] = []
    for generated in output_manifest["records"]:
        if generated.get("status") != "ok":
            continue
        image_path = Path(str(generated["output"]))
        source_stem = image_path.stem.removesuffix("_comfy")
        source = sources[source_stem]
        records.append(
            {
                "image": str(image_path),
                "source_stem": source_stem,
                "background": source["background"],
                "foreground": source["foreground"],
                "context": scene_context(str(source["background"])),
                "check": {},
            }
        )

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(validate, Path(str(item["image"])), str(item["context"]), args.url): item
            for item in records
        }
        for future in as_completed(futures):
            item = futures[future]
            try:
                item["check"] = future.result()
            except Exception as exc:
                item["check"] = {
                    "recommendation": "review",
                    "confidence": 0.0,
                    "issues": [f"validation error: {exc}"],
                    "reason": "Could not complete scene-fit validation.",
                }
            print(
                f"checked {Path(str(item['image'])).name}: "
                f"{item['check'].get('recommendation')}"
            )

    records.sort(key=lambda item: Path(str(item["image"])).name)
    counts = {name: 0 for name in ("accept", "review", "reject")}
    for item in records:
        recommendation = str(item["check"].get("recommendation", "review"))
        counts[recommendation] = counts.get(recommendation, 0) + 1

    report = {"counts": counts, "records": records}
    (input_dir / "scene_fit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    fieldnames = [
        "image",
        "context",
        "environment_fit",
        "field_of_view_fit",
        "scale_perspective_fit",
        "pose_flight_state_fit",
        "lighting_atmosphere_fit",
        "cleanliness",
        "target_count",
        "recommendation",
        "confidence",
        "issues",
        "reason",
    ]
    with (input_dir / "scene_fit.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for item in records:
            check = item["check"]
            writer.writerow(
                {
                    "image": item["image"],
                    "context": item["context"],
                    **{name: check.get(name) for name in fieldnames[2:10]},
                    "issues": "; ".join(map(str, check.get("issues", []))),
                    "reason": check.get("reason"),
                }
            )

    draw_contact_sheet(input_dir / "scene_fit_contact.jpg", records)
    print(json.dumps(counts, ensure_ascii=False))


if __name__ == "__main__":
    main()
