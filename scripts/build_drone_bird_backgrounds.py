#!/usr/bin/env python3
"""Build scene-grouped, target-free backgrounds from the Drone_VS_Bird VOC set."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import math
import re
import shutil
import statistics
import subprocess
import time
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps
import requests


SOURCE_DEFAULT = Path("/data/BaseDataset/Drone_VS_Bird/VOC2007")
OUTPUT_DEFAULT = Path("/data/BaseDatasetBuilder/Drone_VS_Bird/backgrounds")
REPORT_DEFAULT = Path("/data/dataset/VOC_vlm_prompts_full_v5/report.csv")
COMFY_DEFAULT = "http://127.0.0.1:8188"
VLM_DEFAULT = "http://127.0.0.1:8082"
COMFY_ROOT = Path("/code/ComfyUI")


@dataclass(frozen=True)
class Box:
    xmin: float
    ymin: float
    xmax: float
    ymax: float

    @property
    def area(self) -> float:
        return max(0.0, self.xmax - self.xmin) * max(0.0, self.ymax - self.ymin)


@dataclass
class SourceImage:
    stem: str
    path: Path
    width: int
    height: int
    boxes: list[Box]
    category: str = "outdoor_other"
    weather: str = "mixed"
    brightness: str = "medium"
    scene_ref: str = ""
    existing_birds: int = 0
    sky_top_pct: int = 0
    sky_bottom_pct: int = 0
    sky_ratio: int = 0
    splits: list[str] = field(default_factory=list)
    scene_number: int = 0
    scene_key: str = ""
    target_area_ratio: float = 0.0


@dataclass
class SceneGroup:
    number: int
    key: str
    start_stem: str
    end_stem: str
    category: str
    weather: str
    brightness: str
    images: list[SourceImage]


def _category(scene_ref: str) -> str:
    rules = (
        ("snow", r"雪"),
        ("coast_sea", r"海|海岸|海岸线|海天|海湾|沙滩"),
        ("urban", r"城市|建筑|屋顶|楼群|楼房|街道|广场|城镇"),
        ("desert", r"沙漠|荒漠|戈壁|沙地"),
        ("field", r"田野|农田|草地|草原|耕地|平原|稻田|麦田"),
        ("forest", r"森林|树林|树冠|植被|林线|林木|树梢"),
        ("mountain", r"山|山地|山体|山峦|山谷|山脊"),
        ("ground", r"无天空|地面|道路|路面"),
        ("sky", r"天空|云层|云朵|蓝天|暮色|黄昏|日落"),
    )
    for category, pattern in rules:
        if re.search(pattern, scene_ref):
            return category
    return "outdoor_other"


def _weather(scene_ref: str) -> str:
    if re.search(r"暮|黄昏|日落|日出|紫粉|橙色", scene_ref):
        return "twilight"
    if re.search(r"阴|灰暗|灰蒙|云层密|云层厚|云层厚重|厚云|多云", scene_ref):
        return "overcast"
    if re.search(r"晴|蓝|无云|薄云|白云|云层稀薄|云层较少", scene_ref):
        return "clear"
    return "mixed"


def _brightness(gray_mean: float) -> str:
    if gray_mean < 70:
        return "dark"
    if gray_mean > 170:
        return "bright"
    return "medium"


def _read_report(path: Path) -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    if not path.is_file():
        return rows
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            rows[Path(str(row.get("input", ""))).stem] = row
    return rows


def _read_splits(image_sets: Path) -> dict[str, list[str]]:
    result: dict[str, set[str]] = defaultdict(set)
    for split in ("train", "val", "test"):
        path = image_sets / f"{split}.txt"
        if path.is_file():
            for stem in path.read_text(encoding="utf-8").splitlines():
                if stem.strip():
                    result[stem.strip()].add(split)
    return {stem: sorted(splits) for stem, splits in result.items()}


def _scene_reference(stem: str, report: dict[str, dict[str, str]]) -> str:
    row = report.get(stem, {})
    return str(row.get("scene_ref", "")).strip()


def _load_sources(source_root: Path, report_path: Path) -> list[SourceImage]:
    annotations = source_root / "Annotations"
    image_dir = source_root / "JPEGImages"
    report = _read_report(report_path)
    splits = _read_splits(source_root / "ImageSets" / "Main")
    records: list[SourceImage] = []
    for xml_path in sorted(annotations.glob("*.xml")):
        root = ET.parse(xml_path).getroot()
        size = root.find("size")
        if size is None:
            continue
        width = int(size.findtext("width", "0"))
        height = int(size.findtext("height", "0"))
        image_path = next(
            (image_dir / f"{xml_path.stem}{suffix}" for suffix in (".jpg", ".jpeg", ".png") if (image_dir / f"{xml_path.stem}{suffix}").is_file()),
            None,
        )
        if image_path is None or not width or not height:
            continue
        boxes = []
        for obj in root.findall("object"):
            bbox = obj.find("bndbox")
            if bbox is None:
                continue
            try:
                boxes.append(
                    Box(
                        float(bbox.findtext("xmin", "0")),
                        float(bbox.findtext("ymin", "0")),
                        float(bbox.findtext("xmax", "0")),
                        float(bbox.findtext("ymax", "0")),
                    )
                )
            except ValueError:
                continue
        scene_ref = _scene_reference(xml_path.stem, report)
        report_row = report.get(xml_path.stem, {})
        brightness = str(report_row.get("brightness", "")).strip().lower()
        if brightness not in {"dark", "medium", "bright"}:
            with Image.open(image_path) as image:
                gray = ImageOps.grayscale(image.resize((64, 64)))
                brightness = _brightness(statistics.mean(gray.tobytes()))
        try:
            sky_top = int(float(report_row.get("sky_top_pct") or 0))
            sky_bottom = int(float(report_row.get("sky_bottom_pct") or 0))
        except ValueError:
            sky_top = sky_bottom = 0
        records.append(
            SourceImage(
                stem=xml_path.stem,
                path=image_path,
                width=width,
                height=height,
                boxes=boxes,
                category=_category(scene_ref),
                weather=_weather(scene_ref),
                brightness=brightness,
                scene_ref=scene_ref,
                existing_birds=int(float(report_row.get("existing_birds") or 0)),
                sky_top_pct=sky_top,
                sky_bottom_pct=sky_bottom,
                sky_ratio=max(0, sky_bottom - sky_top),
                splits=splits.get(xml_path.stem, []),
                target_area_ratio=sum(box.area for box in boxes) / float(width * height),
            )
        )
    return sorted(records, key=lambda item: item.stem)


def _dhash(image: Image.Image) -> int:
    gray = image.convert("L").resize((17, 16), Image.Resampling.LANCZOS)
    pixels = list(gray.tobytes())
    value = 0
    for y in range(16):
        for x in range(16):
            value = (value << 1) | int(pixels[y * 17 + x] > pixels[y * 17 + x + 1])
    return value


def _visual_features(records: list[SourceImage]) -> list[tuple[int, float]]:
    result = []
    for index, record in enumerate(records, 1):
        with Image.open(record.path) as image:
            thumbnail = ImageOps.grayscale(image.resize((64, 64)))
            result.append((_dhash(image), statistics.mean(thumbnail.tobytes())))
        if index % 500 == 0:
            print(f"场景特征进度: {index}/{len(records)}", flush=True)
    return result


def _assign_scenes(
    records: list[SourceImage],
    features: list[tuple[int, float]],
    min_scene_frames: int = 8,
) -> list[SceneGroup]:
    boundaries = []
    for index, (left, right) in enumerate(zip(records, records[1:])):
        dh = (features[index][0] ^ features[index + 1][0]).bit_count()
        mean_delta = abs(features[index][1] - features[index + 1][1])
        if (
            left.category != right.category
            or mean_delta >= 12.0
            or (mean_delta >= 6.0 and dh >= 80)
        ):
            boundaries.append(index + 1)

    ranges = []
    start = 0
    for end in boundaries + [len(records)]:
        ranges.append((start, end))
        start = end

    merged: list[tuple[int, int]] = []
    for start, end in ranges:
        if end - start < min_scene_frames and merged:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    if len(merged) > 1 and merged[0][1] - merged[0][0] < min_scene_frames:
        merged[1] = (merged[0][0], merged[1][1])
        merged.pop(0)

    groups = []
    for number, (start, end) in enumerate(merged, 1):
        images = records[start:end]
        category = Counter(item.category for item in images).most_common(1)[0][0]
        weather = Counter(item.weather for item in images).most_common(1)[0][0]
        brightness = Counter(item.brightness for item in images).most_common(1)[0][0]
        key = f"scene_{number:03d}_{images[0].stem}-{images[-1].stem}"
        for item in images:
            item.scene_number = number
            item.scene_key = key
        groups.append(
            SceneGroup(
                number=number,
                key=key,
                start_stem=images[0].stem,
                end_stem=images[-1].stem,
                category=category,
                weather=weather,
                brightness=brightness,
                images=images,
            )
        )
    return groups


def _select_representatives(
    groups: list[SceneGroup],
    per_scene: int,
    min_sky_percent: float,
) -> list[SourceImage]:
    if per_scene <= 0:
        return [item for group in groups for item in group.images if item.sky_ratio >= min_sky_percent]
    selected = []
    for group in groups:
        candidates = sorted(
            (item for item in group.images if item.sky_ratio >= min_sky_percent),
            key=lambda item: (item.existing_birds > 0, item.target_area_ratio, item.stem),
        )
        if not candidates:
            continue
        if per_scene >= len(candidates):
            selected.extend(candidates)
            continue
        chosen = set()
        for index in range(per_scene):
            window_start = round(index * len(candidates) / per_scene)
            window_end = round((index + 1) * len(candidates) / per_scene)
            window = candidates[window_start:window_end]
            best = min(window, key=lambda item: (item.existing_birds > 0, item.target_area_ratio, item.stem))
            if best.stem in chosen and len(candidates) > per_scene:
                best = min((item for item in candidates if item.stem not in chosen), key=lambda item: item.target_area_ratio)
            chosen.add(best.stem)
        selected.extend(sorted((item for item in candidates if item.stem in chosen), key=lambda item: item.stem))
    covered_categories = {item.category for item in selected}
    all_categories = {
        item.category
        for group in groups
        for item in group.images
        if item.sky_ratio >= min_sky_percent
    }
    for category in sorted(all_categories - covered_categories):
        candidate = min(
            (
                item
                for group in groups
                for item in group.images
                if item.category == category and item.sky_ratio >= min_sky_percent
            ),
            key=lambda item: (item.existing_birds > 0, item.target_area_ratio, item.stem),
        )
        selected.append(candidate)
    return selected


def _group_dir(root: Path, record: SourceImage) -> Path:
    return (
        root
        / record.category
        / f"{record.weather}_{record.brightness}"
        / record.scene_key
    )


def _write_manifests(
    output_dir: Path,
    records: list[SourceImage],
    groups: list[SceneGroup],
    selected: list[SourceImage],
) -> None:
    manifest_dir = output_dir / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    selected_set = {item.stem for item in selected}
    columns = (
        "stem",
        "source_path",
        "width",
        "height",
        "objects",
        "target_area_ratio",
        "scene_number",
        "scene_key",
        "scene_category",
        "weather",
        "brightness",
        "scene_ref",
        "existing_birds",
        "sky_top_pct",
        "sky_bottom_pct",
        "sky_ratio",
        "splits",
        "selected",
    )
    with (manifest_dir / "source_inventory.csv").open("w", encoding="utf-8-sig", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=columns)
        writer.writeheader()
        for item in records:
            writer.writerow(
                {
                    "stem": item.stem,
                    "source_path": item.path,
                    "width": item.width,
                    "height": item.height,
                    "objects": len(item.boxes),
                    "target_area_ratio": f"{item.target_area_ratio:.8f}",
                    "scene_number": item.scene_number,
                    "scene_key": item.scene_key,
                    "scene_category": item.category,
                    "weather": item.weather,
                    "brightness": item.brightness,
                    "scene_ref": item.scene_ref,
                    "existing_birds": item.existing_birds,
                    "sky_top_pct": item.sky_top_pct,
                    "sky_bottom_pct": item.sky_bottom_pct,
                    "sky_ratio": item.sky_ratio,
                    "splits": ";".join(item.splits),
                    "selected": item.stem in selected_set,
                }
            )
    with (manifest_dir / "scenes.csv").open("w", encoding="utf-8-sig", newline="") as destination:
        writer = csv.writer(destination)
        writer.writerow(("scene_number", "scene_key", "start", "end", "images", "category", "weather", "brightness", "selected"))
        selected_counts = Counter(item.scene_number for item in selected)
        for group in groups:
            writer.writerow(
                (
                    group.number,
                    group.key,
                    group.start_stem,
                    group.end_stem,
                    len(group.images),
                    group.category,
                    group.weather,
                    group.brightness,
                    selected_counts[group.number],
                )
            )


def _extract_original_backgrounds(output_dir: Path, records: list[SourceImage]) -> int:
    count = 0
    for record in records:
        if record.boxes:
            continue
        destination_dir = _group_dir(output_dir / "original", record)
        destination_dir.mkdir(parents=True, exist_ok=True)
        destination = destination_dir / f"{record.stem}.png"
        if not destination.exists():
            with Image.open(record.path) as image:
                ImageOps.exif_transpose(image).convert("RGB").save(destination)
        count += 1
    return count


def _model_canvas(width: int, height: int) -> tuple[int, int]:
    aspect = width / float(height)
    if aspect >= 1.45:
        return 1376, 768
    return 1120, 928


def _comfy_workflow(
    input_name: str,
    prompt: str,
    negative: str,
    source_size: tuple[int, int],
    canvas_size: tuple[int, int],
    seed: int,
    steps: int,
    prefix: str,
) -> dict[str, Any]:
    width, height = source_size
    canvas_width, canvas_height = canvas_size
    return {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "qwen-image-edit-2511-Q8_0.gguf"}},
        "2": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 3.1}},
        "3": {"class_type": "CFGNorm", "inputs": {"model": ["2", 0], "strength": 1.0}},
        "4": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_2.5_vl_7b_fp8_scaled.safetensors", "type": "qwen_image", "device": "default"}},
        "5": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
        "6": {"class_type": "LoadImage", "inputs": {"image": input_name}},
        "7": {"class_type": "GetImageSize", "inputs": {"image": ["6", 0]}},
        "8": {"class_type": "ImageScale", "inputs": {"image": ["6", 0], "upscale_method": "lanczos", "width": canvas_width, "height": canvas_height, "crop": "disabled"}},
        "9": {"class_type": "TextEncodeQwenImageEditPlus", "inputs": {"clip": ["4", 0], "prompt": negative, "vae": ["5", 0], "image1": ["8", 0]}},
        "10": {"class_type": "FluxKontextMultiReferenceLatentMethod", "inputs": {"conditioning": ["9", 0], "reference_latents_method": "index_timestep_zero"}},
        "11": {"class_type": "TextEncodeQwenImageEditPlus", "inputs": {"clip": ["4", 0], "prompt": prompt, "vae": ["5", 0], "image1": ["8", 0]}},
        "12": {"class_type": "FluxKontextMultiReferenceLatentMethod", "inputs": {"conditioning": ["11", 0], "reference_latents_method": "index_timestep_zero"}},
        "13": {"class_type": "VAEEncode", "inputs": {"pixels": ["8", 0], "vae": ["5", 0]}},
        "14": {"class_type": "KSampler", "inputs": {"model": ["3", 0], "seed": seed, "steps": steps, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "positive": ["12", 0], "negative": ["10", 0], "latent_image": ["13", 0], "denoise": 1.0}},
        "15": {"class_type": "VAEDecode", "inputs": {"samples": ["14", 0], "vae": ["5", 0]}},
        "16": {"class_type": "ImageScale", "inputs": {"image": ["15", 0], "upscale_method": "lanczos", "width": ["7", 0], "height": ["7", 1], "crop": "disabled"}},
        "17": {"class_type": "SaveImage", "inputs": {"images": ["16", 0], "filename_prefix": prefix}},
    }


class ComfyClient:
    def __init__(self, base_url: str, timeout: float = 900.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()

    def _json(self, path: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
        response = self.session.post(
            self.base_url + path,
            json=data,
            timeout=60,
        ) if data is not None else self.session.get(self.base_url + path, timeout=60)
        response.raise_for_status()
        return response.json()

    def generate(self, workflow: dict[str, Any]) -> list[dict[str, str]]:
        response = self._json("/prompt", {"prompt": workflow})
        if response.get("node_errors"):
            raise RuntimeError(json.dumps(response["node_errors"], ensure_ascii=False)[:1000])
        prompt_id = response["prompt_id"]
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            history = self._json(f"/history/{prompt_id}")
            item = history.get(prompt_id)
            if item:
                status = item.get("status", {})
                if status.get("status_str") == "error":
                    raise RuntimeError(json.dumps(status, ensure_ascii=False)[:2000])
                if status.get("completed"):
                    files = []
                    for output in item.get("outputs", {}).values():
                        files.extend(output.get("images", []))
                    if not files:
                        raise RuntimeError("ComfyUI completed without an image output")
                    return files
            time.sleep(1)
        raise TimeoutError(f"ComfyUI prompt {prompt_id} exceeded {self.timeout:g}s")


def _generation_prompt(record: SourceImage) -> str:
    return (
        "Edit this outdoor photo into a clean background image. Remove every drone, UAV, "
        "bird, aircraft, helicopter, kite, balloon, paraglider, and any other small flying "
        "object. Reconstruct the sky and cloud texture naturally in the removed areas. "
        "Preserve the exact camera angle, horizon, landscape, buildings, trees, water, "
        "vegetation, framing, colors and lighting. Do not move or redraw non-flying scenery. "
        "Do not add any new object, target-like speck, text, logo, border or watermark. "
        f"Scene context: {record.scene_ref or record.category}, {record.weather}, {record.brightness}. "
        f"The source contains {len(record.boxes)} annotated drone target(s)."
    )


def _delogo_filter(record: SourceImage) -> str:
    filters = []
    for box in record.boxes:
        target_width = max(1.0, box.xmax - box.xmin)
        target_height = max(1.0, box.ymax - box.ymin)
        margin = max(4, round(max(target_width, target_height) * 0.18))
        xmin = max(1, math.floor(box.xmin - margin))
        ymin = max(1, math.floor(box.ymin - margin))
        xmax = min(record.width - 2, math.ceil(box.xmax + margin))
        ymax = min(record.height - 2, math.ceil(box.ymax + margin))
        width = max(2, xmax - xmin)
        height = max(2, ymax - ymin)
        filters.append(f"delogo=x={xmin}:y={ymin}:w={width}:h={height}:show=0")
    return ",".join(filters)


def _generate_fast_backgrounds(output_dir: Path, tasks: list[SourceImage]) -> int:
    log_path = output_dir / "manifests" / "fast_generation_log.csv"
    new_log = not log_path.exists() or log_path.stat().st_size == 0
    success = skipped = failed = 0
    with log_path.open("a", encoding="utf-8-sig", newline="") as log_file:
        writer = csv.writer(log_file)
        if new_log:
            writer.writerow(("stem", "scene", "seconds", "status", "output"))
        for index, record in enumerate(tasks, 1):
            destination = _group_dir(output_dir / "generated", record) / f"{record.stem}.png"
            if destination.is_file() and destination.stat().st_size > 0:
                skipped += 1
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(destination.name + ".tmp.png")
            started = time.monotonic()
            command = [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(record.path),
                "-vf",
                _delogo_filter(record),
                "-frames:v",
                "1",
                str(temporary),
            ]
            try:
                subprocess.run(command, check=True, capture_output=True)
                temporary.replace(destination)
                seconds = time.monotonic() - started
                writer.writerow((record.stem, record.scene_key, f"{seconds:.1f}", "ok", destination))
                success += 1
                if index % 50 == 0 or index == len(tasks):
                    print(f"快速背景生成: {index}/{len(tasks)}", flush=True)
            except subprocess.CalledProcessError as exc:
                seconds = time.monotonic() - started
                temporary.unlink(missing_ok=True)
                detail = exc.stderr.decode("utf-8", errors="replace")[-300:]
                writer.writerow((record.stem, record.scene_key, f"{seconds:.1f}", f"fail: {detail}", ""))
                failed += 1
            log_file.flush()
    print(f"快速背景汇总: 成功 {success}，已有 {skipped}，失败 {failed}")
    return success + skipped


def _generate_backgrounds(
    output_dir: Path,
    selected: list[SourceImage],
    comfy_url: str,
    steps: int,
    limit: int | None,
) -> int:
    client = ComfyClient(comfy_url)
    client._json("/system_stats")
    tasks = selected[:limit] if limit is not None else selected
    input_root = COMFY_ROOT / "input" / "background_builder"
    input_root.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "manifests" / "generation_log.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    new_log = not log_path.exists() or log_path.stat().st_size == 0
    success = skipped = failed = 0
    with log_path.open("a", encoding="utf-8-sig", newline="") as log_file:
        writer = csv.writer(log_file)
        if new_log:
            writer.writerow(("stem", "scene", "category", "weather", "brightness", "seconds", "status", "output"))
        for index, record in enumerate(tasks, 1):
            destination = _group_dir(output_dir / "generated", record) / f"{record.stem}.png"
            if destination.is_file() and destination.stat().st_size > 0:
                skipped += 1
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            input_name = f"background_builder/{record.stem}.jpg"
            shutil.copy2(record.path, input_root / f"{record.stem}.jpg")
            seed = int(hashlib.sha256(record.stem.encode()).hexdigest()[:12], 16)
            canvas = _model_canvas(record.width, record.height)
            workflow = _comfy_workflow(
                input_name=input_name,
                prompt=_generation_prompt(record),
                negative="drone, UAV, quadcopter, bird, aircraft, helicopter, kite, balloon, person, text, logo, watermark",
                source_size=(record.width, record.height),
                canvas_size=canvas,
                seed=seed,
                steps=steps,
                prefix=f"background_builder/{record.stem}",
            )
            started = time.monotonic()
            try:
                files = client.generate(workflow)
                source_file = COMFY_ROOT / "output" / files[0].get("subfolder", "") / files[0]["filename"]
                temporary = destination.with_suffix(".png.part")
                shutil.copy2(source_file, temporary)
                temporary.replace(destination)
                seconds = time.monotonic() - started
                writer.writerow((record.stem, record.scene_key, record.category, record.weather, record.brightness, f"{seconds:.1f}", "ok", destination))
                success += 1
                print(f"[{index}/{len(tasks)}] 生成 {record.stem} -> {destination} ({seconds:.1f}s)", flush=True)
            except Exception as exc:
                seconds = time.monotonic() - started
                writer.writerow((record.stem, record.scene_key, record.category, record.weather, record.brightness, f"{seconds:.1f}", f"fail: {exc}", ""))
                failed += 1
                print(f"[{index}/{len(tasks)}] 失败 {record.stem}: {exc}", flush=True)
            log_file.flush()
    return success + skipped if failed == 0 else success


def _image_data_url(path: Path) -> str:
    # Generated files are PNG, so validation can use the stored pixels without recompression.
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return "data:image/png;base64," + encoded


class BackgroundValidators:
    PROMPT = """Inspect this image as a clean background for a drone-vs-bird detector.
Return one JSON object with exactly these keys:
background_clean: boolean; detected_objects: array containing only values from
[drone, bird, aircraft, helicopter, kite, balloon, paraglider, other_flying, none];
scene_type: one of [coast_sea, urban, forest, mountain, field, desert, snow, ground,
sky, outdoor_other]; weather: one of [clear, overcast, twilight, mixed];
outdoor: boolean; confidence: number from 0 to 1; reason: short English text.
Set background_clean=true only when no identifiable UAV, bird, aircraft, kite, balloon,
paraglider or other plausible detector target is visible. Tiny compression specks and cloud
texture should not be labeled as objects. Set outdoor=false for indoor scenes."""

    def __init__(self, base_url: str, timeout: float = 180.0, workers: int = 4) -> None:
        self.url = base_url.rstrip("/") + "/v1/chat/completions"
        self.timeout = timeout
        self.workers = workers

    def _validate(self, path: Path) -> dict[str, Any]:
        payload = {
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": self.PROMPT},
                {"type": "image_url", "image_url": {"url": _image_data_url(path)}},
            ]}],
            "temperature": 0,
            "max_tokens": 180,
            "stream": False,
            "response_format": {"type": "json_object"},
        }
        response = requests.post(self.url, json=payload, timeout=self.timeout)
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        start = content.find("{")
        end = content.rfind("}")
        if start < 0 or end < start:
            raise ValueError("VLM response did not contain JSON")
        return json.loads(content[start : end + 1])

    def validate(self, output_dir: Path) -> None:
        generated = sorted((output_dir / "generated").rglob("*.png"))
        review_root = output_dir / "review"
        log_path = output_dir / "manifests" / "validation_log.csv"
        rows: dict[Path, dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=self.workers) as executor:
            futures = {executor.submit(self._validate, path): path for path in generated}
            for index, future in enumerate(as_completed(futures), 1):
                path = futures[future]
                try:
                    result = future.result()
                except Exception as exc:
                    result = {
                        "background_clean": False,
                        "detected_objects": ["unknown"],
                        "outdoor": True,
                        "confidence": 0.0,
                        "reason": f"validation error: {exc}",
                    }
                rows[path] = result
                if index % 20 == 0 or index == len(generated):
                    print(f"VLM 背景校验: {index}/{len(generated)}", flush=True)
        scene_types: dict[str, Counter[str]] = defaultdict(Counter)
        scene_weather: dict[str, Counter[str]] = defaultdict(Counter)
        for path, result in rows.items():
            scene_key = path.relative_to(output_dir / "generated").parent.name
            scene_types[scene_key][str(result.get("scene_type", "outdoor_other"))] += 1
            scene_weather[scene_key][str(result.get("weather", "mixed"))] += 1
        for original, result in sorted(rows.items()):
            source_dir = original.relative_to(output_dir / "generated")
            scene_key = source_dir.parent.name
            scene_type = scene_types[scene_key].most_common(1)[0][0]
            if scene_type not in {"coast_sea", "urban", "forest", "mountain", "field", "desert", "snow", "ground", "sky", "outdoor_other"}:
                scene_type = "outdoor_other"
            weather = scene_weather[scene_key].most_common(1)[0][0]
            if weather not in {"clear", "overcast", "twilight", "mixed"}:
                weather = "mixed"
            if result.get("background_clean") is True and result.get("outdoor") is True:
                weather_brightness = source_dir.parent.parent.name
                brightness = weather_brightness.rsplit("_", 1)[-1]
                target = output_dir / "generated" / scene_type / f"{weather}_{brightness}" / scene_key / original.name
            else:
                relative = original.relative_to(output_dir / "generated")
                target = review_root / relative
            if original == target:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                target.unlink()
            shutil.move(str(original), target)
        with log_path.open("w", encoding="utf-8-sig", newline="") as destination:
            writer = csv.writer(destination)
            writer.writerow(("path", "background_clean", "detected_objects", "scene_type", "weather", "outdoor", "confidence", "reason"))
            for original, result in sorted(rows.items()):
                writer.writerow((original, result.get("background_clean"), ";".join(map(str, result.get("detected_objects", []))), result.get("scene_type"), result.get("weather"), result.get("outdoor"), result.get("confidence"), result.get("reason")))

        for directory in sorted((output_dir / "generated").rglob("*"), reverse=True):
            if directory.is_dir() and not any(directory.iterdir()):
                directory.rmdir()


def _summary(output_dir: Path, records: list[SourceImage], groups: list[SceneGroup], selected: list[SourceImage], originals: int) -> None:
    clean = sum(1 for _ in (output_dir / "generated").rglob("*.png")) if (output_dir / "generated").exists() else 0
    review = sum(1 for _ in (output_dir / "review").rglob("*.png")) if (output_dir / "review").exists() else 0
    summary = {
        "source_images": len(records),
        "source_annotated_images": sum(bool(item.boxes) for item in records),
        "source_unannotated_backgrounds": originals,
        "annotated_objects": sum(len(item.boxes) for item in records),
        "scene_groups": len(groups),
        "selected_generation_tasks": len(selected),
        "generated_clean": clean,
        "generated_review": review,
        "scene_categories": dict(Counter(item.category for item in records)),
        "weather": dict(Counter(item.weather for item in records)),
        "brightness": dict(Counter(item.brightness for item in records)),
        "output": str(output_dir),
    }
    path = output_dir / "summary.json"
    temporary = path.with_suffix(".json.part")
    temporary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE_DEFAULT)
    parser.add_argument("--output", type=Path, default=OUTPUT_DEFAULT)
    parser.add_argument("--report", type=Path, default=REPORT_DEFAULT)
    parser.add_argument("--comfy-url", default=COMFY_DEFAULT)
    parser.add_argument("--vlm-url", default=VLM_DEFAULT)
    parser.add_argument("--per-scene", type=int, default=0, help="每场景数量；0 表示处理所有满足天空比例的帧")
    parser.add_argument("--min-sky-percent", type=float, default=20.0)
    parser.add_argument("--generation-mode", choices=("fast", "hybrid", "comfy"), default="hybrid")
    parser.add_argument("--comfy-target-area", type=float, default=0.01)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--min-scene-frames", type=int, default=8)
    parser.add_argument("--generate-limit", type=int)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--no-validate", action="store_true")
    args = parser.parse_args()

    output_dir = args.output.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.validate_only:
        BackgroundValidators(args.vlm_url).validate(output_dir)
        groups = []
        records = _load_sources(args.source, args.report)
        scenes = _assign_scenes(records, _visual_features(records), args.min_scene_frames)
        selected = _select_representatives(scenes, args.per_scene, args.min_sky_percent)
        _summary(output_dir, records, scenes, selected, 0)
        return 0

    records = _load_sources(args.source, args.report)
    features = _visual_features(records)
    groups = _assign_scenes(records, features, args.min_scene_frames)
    selected = _select_representatives(groups, args.per_scene, args.min_sky_percent)
    originals = _extract_original_backgrounds(output_dir, records)
    _write_manifests(output_dir, records, groups, selected)
    print(f"源图 {len(records)}，对象 {sum(len(item.boxes) for item in records)}，场景 {len(groups)}，天空比例>={args.min_sky_percent:g}% 的生成任务 {len(selected)}，原始空背景 {originals}")
    if not args.plan_only and args.per_scene > 0:
        tasks = selected[:args.generate_limit] if args.generate_limit is not None else selected
        _generate_backgrounds(output_dir, tasks, args.comfy_url, args.steps, None)
    elif not args.plan_only and args.per_scene == 0:
        tasks = selected[:args.generate_limit] if args.generate_limit is not None else selected
        if args.generation_mode == "comfy":
            _generate_backgrounds(output_dir, tasks, args.comfy_url, args.steps, None)
        elif args.generation_mode == "fast":
            _generate_fast_backgrounds(output_dir, tasks)
        else:
            complex_tasks = [
                item
                for item in tasks
                if item.existing_birds > 0 or item.target_area_ratio > args.comfy_target_area
            ]
            fast_tasks = [item for item in tasks if item not in complex_tasks]
            _generate_fast_backgrounds(output_dir, fast_tasks)
            _generate_backgrounds(output_dir, complex_tasks, args.comfy_url, args.steps, None)
    if not args.no_validate and not args.plan_only:
        BackgroundValidators(args.vlm_url).validate(output_dir)
    _summary(output_dir, records, groups, selected, originals)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
