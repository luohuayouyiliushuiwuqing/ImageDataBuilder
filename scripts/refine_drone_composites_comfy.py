#!/usr/bin/env python3
"""Refine geometric drone composites with Qwen Image Edit in ComfyUI."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import time
from pathlib import Path

from PIL import Image

from build_drone_bird_backgrounds import ComfyClient, _comfy_workflow, _model_canvas


COMFY_ROOT = Path("/code/ComfyUI")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("outputs/drone_background_smoke_10"),
        help="Composite batch containing images/ and manifest.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/drone_background_comfy_smoke_10"),
    )
    parser.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=1800.0)
    return parser.parse_args()


def edit_prompt(placement: dict[str, object]) -> str:
    return (
        "Edit this outdoor photograph to integrate the existing flying drone naturally "
        "into the scene. Keep exactly one drone at its current location, scale, orientation "
        "and silhouette. Preserve the complete background, camera angle, horizon, framing, "
        "clouds, terrain, buildings and vegetation without changing their geometry. Make the "
        "drone look like a real aerial photograph captured in this scene: match the local sky "
        "lighting, color temperature, haze and sharpness, give the propellers a natural motion "
        "blur, and remove cutout edges or studio-product appearance. Use the existing drone "
        "shape as the visual reference and keep its body markings recognizable. Do not move, "
        "duplicate or remove the drone. Do not add birds, aircraft, people, text, logos, borders "
        "or watermarks. Do not create a collage, illustration or CGI-looking object. "
        f"The drone occupies pixel bounding box {placement['bbox_xyxy']} in the source."
    )


def load_manifest(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest(input_dir / "manifest.json")
    placements = manifest.get("placements", [])
    if not isinstance(placements, list) or not placements:
        raise SystemExit(f"No placements found in {input_dir / 'manifest.json'}")

    client = ComfyClient(args.comfy_url, timeout=args.timeout)
    client._json("/system_stats")
    input_root = COMFY_ROOT / "input" / "drone_composites"
    input_root.mkdir(parents=True, exist_ok=True)

    logs: list[dict[str, object]] = []
    for index, placement in enumerate(placements[: args.limit]):
        source_path = Path(str(placement["output"]))
        stem = source_path.stem
        if not source_path.is_file():
            raise SystemExit(f"Missing composite image: {source_path}")

        with Image.open(source_path) as source_image:
            source_size = source_image.size
        canvas_size = _model_canvas(*source_size)
        input_name = f"drone_composites/{stem}.jpg"
        shutil.copy2(source_path, input_root / f"{stem}.jpg")

        seed = int(hashlib.sha256(stem.encode()).hexdigest()[:12], 16)
        workflow = _comfy_workflow(
            input_name=input_name,
            prompt=edit_prompt(placement),
            negative=(
                "second drone, duplicate drone, moved drone, bird, airplane, person, "
                "text, logo, watermark, border, collage, illustration, CGI, cutout halo, "
                "changed horizon, changed background, distorted propellers"
            ),
            source_size=source_size,
            canvas_size=canvas_size,
            seed=seed,
            steps=args.steps,
            prefix=f"drone_composites/{stem}",
        )

        started = time.monotonic()
        try:
            files = client.generate(workflow)
            if not files:
                raise RuntimeError("ComfyUI returned no images")
            result = files[0]
            generated_path = (
                COMFY_ROOT / "output" / result.get("subfolder", "") / result["filename"]
            )
            destination = image_dir / f"{stem}_comfy.png"
            temporary = destination.with_suffix(".png.part")
            shutil.copy2(generated_path, temporary)
            temporary.replace(destination)
            seconds = time.monotonic() - started
            logs.append(
                {
                    "source": str(source_path),
                    "output": str(destination),
                    "comfy_output": str(generated_path),
                    "seconds": round(seconds, 3),
                    "status": "ok",
                    "model": "qwen-image-edit-2511-Q8_0.gguf",
                    "steps": args.steps,
                    "seed": seed,
                    "source_size": list(source_size),
                    "canvas_size": list(canvas_size),
                    "prompt": edit_prompt(placement),
                }
            )
            print(f"[{index + 1}/{min(args.limit, len(placements))}] {destination} ({seconds:.1f}s)")
        except Exception as exc:
            seconds = time.monotonic() - started
            logs.append(
                {
                    "source": str(source_path),
                    "output": "",
                    "comfy_output": "",
                    "seconds": round(seconds, 3),
                    "status": f"fail: {exc}",
                    "model": "qwen-image-edit-2511-Q8_0.gguf",
                    "steps": args.steps,
                    "seed": seed,
                    "source_size": list(source_size),
                    "canvas_size": list(canvas_size),
                }
            )
            print(f"[{index + 1}/{min(args.limit, len(placements))}] failed: {exc}")

    (output_dir / "manifest.json").write_text(
        json.dumps(
            {
                "source_batch": str(input_dir),
                "requested_count": args.limit,
                "successful_count": sum(item["status"] == "ok" for item in logs),
                "model": "qwen-image-edit-2511-Q8_0.gguf",
                "comfy_url": args.comfy_url,
                "records": logs,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    with (output_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(logs[0]))
        writer.writeheader()
        writer.writerows(logs)


if __name__ == "__main__":
    main()
