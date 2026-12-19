"""Vision-language filtering for collected candidate images."""

from __future__ import annotations

import base64
import csv
import json
import re
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests


_SYSTEM_PROMPT = """You inspect candidate images for a UAV object-detection dataset.
Return only one JSON object with the requested keys. Base the answer on visible image content.
"""

_USER_PROMPT = """Decide whether this image contains at least one visually identifiable UAV or drone.

Count quadcopters, fixed-wing UAVs, VTOL aircraft, FPV drones, military drones, and clearly
identifiable consumer/product drones as drones. Do not count ordinary airplanes, helicopters,
kites, birds, balloons, eVTOL air taxis, or generic flying vehicles as drones. A rendered or
model drone can count when the drone itself is clearly visible. Do not infer a drone from the
filename or metadata alone.

"VTOL aircraft" here means an uncrewed VTOL drone. Passenger-carrying or cargo-carrying eVTOL
air-taxi concepts are not drones for this dataset. Classify them as aircraft or other and mark
them as hard negatives. Remote-controlled airplanes are also not drones.

Return exactly these keys:
{
  "drone_present": "yes" | "no" | "uncertain",
  "primary_object": "drone" | "aircraft" | "helicopter" | "bird" | "kite" | "balloon" | "other" | "none",
  "object_count": "0" | "1" | "2-5" | "many",
  "image_type": "photo" | "product_photo" | "render" | "illustration" | "diagram" | "logo" | "other",
  "visibility": "clear" | "partial" | "tiny" | "occluded" | "unclear",
  "usable_positive": true | false,
  "hard_negative": true | false,
  "confidence": 0.0 to 1.0,
  "reason": "short English reason"
}

Set usable_positive=true only when a drone's shape is visible well enough to annotate with a
box. Set hard_negative=true for a clearly visible bird, aircraft, helicopter, kite, balloon, or
other aerial object that is useful to distinguish from UAVs. The source metadata is below, but
ignore it when it conflicts with the image.
group=__GROUP__
query=__QUERY__
title=__TITLE__
"""


@dataclass
class ImageRecord:
    """One unique image and all manifests that reference it."""

    sha256: str
    path: Path
    dataset: str
    relative_path: str
    group: str = ""
    query: str = ""
    provider: str = ""
    title: str = ""
    sources: list[dict[str, str]] = field(default_factory=list)


def _resolve_manifest_path(dataset_dir: Path, row: dict[str, Any]) -> Path | None:
    relative = row.get("relative_path")
    if isinstance(relative, str) and relative:
        candidate = dataset_dir / relative
        if candidate.is_file():
            return candidate

    package_path = row.get("package_path")
    if not isinstance(package_path, str) or not package_path:
        return None
    direct = Path(package_path)
    if direct.is_file():
        return direct
    marker = "/images/"
    if marker in package_path:
        candidate = dataset_dir / "images" / package_path.split(marker, 1)[1]
        if candidate.is_file():
            return candidate
    return None


def discover_images(data_dir: Path) -> tuple[list[ImageRecord], int]:
    """Collect unique manifest-backed images from all dataset directories."""
    records: dict[str, ImageRecord] = {}
    missing = 0
    for manifest_path in sorted(data_dir.glob("*/manifest.jsonl")):
        dataset_dir = manifest_path.parent
        with manifest_path.open(encoding="utf-8") as source:
            for line in source:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                image_path = _resolve_manifest_path(dataset_dir, row)
                if image_path is None:
                    missing += 1
                    continue
                sha256 = str(row.get("sha256", "")).strip().lower()
                if not sha256:
                    sha256 = image_path.name.split(".", 1)[0].lower()
                try:
                    relative = str(image_path.relative_to(dataset_dir))
                except ValueError:
                    relative = str(Path("external") / f"{sha256}{image_path.suffix.lower()}")
                source = {
                    "dataset": dataset_dir.name,
                    "relative_path": relative,
                    "group": str(row.get("group", "")),
                    "query": str(row.get("query", "")),
                    "provider": str(row.get("provider", "")),
                    "title": str(row.get("title", "")),
                }
                existing = records.get(sha256)
                if existing is not None:
                    existing.sources.append(source)
                    continue
                records[sha256] = ImageRecord(
                    sha256=sha256,
                    path=image_path,
                    dataset=dataset_dir.name,
                    relative_path=relative,
                    group=source["group"],
                    query=source["query"],
                    provider=source["provider"],
                    title=source["title"],
                    sources=[source],
                )
    return list(records.values()), missing


def _image_data_url(path: Path) -> str:
    """Return a server-compatible data URL, converting uncommon formats through ffmpeg."""
    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        mime = "image/jpeg"
        data = path.read_bytes()
    elif suffix == ".png":
        mime = "image/png"
        data = path.read_bytes()
    else:
        try:
            result = subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    str(path),
                    "-frames:v",
                    "1",
                    "-f",
                    "image2pipe",
                    "-vcodec",
                    "png",
                    "pipe:1",
                ],
                check=True,
                capture_output=True,
            )
            data = result.stdout
        except subprocess.CalledProcessError:
            if suffix != ".webp":
                raise
            with tempfile.TemporaryDirectory(prefix="image-builder-webp-") as temp_dir:
                frame_path = Path(temp_dir) / "frame.webp"
                png_path = Path(temp_dir) / "frame.png"
                subprocess.run(
                    ["webpmux", "-get", "frame", "1", str(path), "-o", str(frame_path)],
                    check=True,
                    capture_output=True,
                )
                subprocess.run(
                    ["dwebp", str(frame_path), "-o", str(png_path)],
                    check=True,
                    capture_output=True,
                )
                data = png_path.read_bytes()
        mime = "image/png"
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def _parse_model_json(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text, flags=re.IGNORECASE)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("model response did not contain a JSON object")
    parsed = json.loads(cleaned[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("model response JSON was not an object")
    return parsed


def _classify(model_result: dict[str, Any], acceptance_confidence: float) -> tuple[str, bool]:
    present = str(model_result.get("drone_present", "uncertain")).strip().lower()
    if present not in {"yes", "no", "uncertain"}:
        present = "uncertain"
    usable = model_result.get("usable_positive") is True
    hard_negative = model_result.get("hard_negative") is True
    primary = str(model_result.get("primary_object", "")).strip().lower()
    image_type = str(model_result.get("image_type", "")).strip().lower()
    try:
        confidence = float(model_result.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    if (
        present == "yes"
        and primary in {"drone", "aircraft"}
        and image_type in {"photo", "product_photo", "render"}
        and usable
        and not hard_negative
        and confidence >= acceptance_confidence
    ):
        return "accepted", True
    if hard_negative and primary in {
        "aircraft",
        "helicopter",
        "bird",
        "kite",
        "balloon",
    }:
        return "hard_negative", False
    if present == "uncertain" or present == "yes":
        return "review", False
    return "rejected", False


class _Client:
    def __init__(self, base_url: str, timeout: float, retries: int) -> None:
        self.url = base_url.rstrip("/") + "/v1/chat/completions"
        self.timeout = timeout
        self.retries = retries
        self._local = threading.local()

    def _session(self) -> requests.Session:
        session = getattr(self._local, "session", None)
        if session is None:
            session = requests.Session()
            self._local.session = session
        return session

    def classify(self, record: ImageRecord) -> dict[str, Any]:
        prompt = (
            _USER_PROMPT.replace("__GROUP__", record.group)
            .replace("__QUERY__", record.query)
            .replace("__TITLE__", record.title[:500])
        )
        payload = {
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": _image_data_url(record.path)},
                        },
                    ],
                },
            ],
            "temperature": 0,
            "max_tokens": 220,
            "stream": False,
            "response_format": {"type": "json_object"},
        }
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                response = self._session().post(self.url, json=payload, timeout=self.timeout)
                response.raise_for_status()
                body = response.json()
                content = body["choices"][0]["message"]["content"]
                return _parse_model_json(content)
            except (KeyError, IndexError, ValueError, requests.RequestException) as exc:
                last_error = exc
                if attempt < self.retries:
                    time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"VLM request failed for {record.path}: {last_error}")


def _load_previous(results_path: Path) -> dict[str, dict[str, Any]]:
    previous: dict[str, dict[str, Any]] = {}
    if not results_path.exists():
        return previous
    with results_path.open(encoding="utf-8") as source:
        for line in source:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            sha256 = str(row.get("sha256", ""))
            if sha256:
                previous[sha256] = row
    return previous


def _destination(output_dir: Path, decision: str, record: ImageRecord) -> Path:
    return output_dir / decision / record.dataset / record.relative_path


def _copy_image(output_dir: Path, decision: str, record: ImageRecord) -> str:
    destination = _destination(output_dir, decision, record)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        temporary = destination.with_name(destination.name + ".part")
        shutil.copy2(record.path, temporary)
        temporary.replace(destination)
    return str(destination.relative_to(output_dir))


def _write_outputs(
    output_dir: Path,
    records: list[ImageRecord],
    results: dict[str, dict[str, Any]],
    copy_images: bool,
) -> None:
    by_sha = {record.sha256: record for record in records}
    ordered = [results[sha] for sha in sorted(results) if sha in by_sha]
    if copy_images:
        for decision in ("accepted", "hard_negative", "rejected", "review"):
            decision_dir = output_dir / decision
            if decision_dir.exists():
                shutil.rmtree(decision_dir)
        for row in ordered:
            record = by_sha[row["sha256"]]
            row["output_path"] = _copy_image(output_dir, row["decision"], record)

    jsonl_path = output_dir / "results.jsonl"
    temporary = jsonl_path.with_suffix(".jsonl.part")
    with temporary.open("w", encoding="utf-8") as destination:
        for row in ordered:
            destination.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(jsonl_path)

    columns = [
        "sha256",
        "decision",
        "accepted_positive",
        "dataset",
        "relative_path",
        "output_path",
        "source_groups",
        "queries",
        "providers",
        "drone_present",
        "primary_object",
        "object_count",
        "image_type",
        "visibility",
        "usable_positive",
        "hard_negative",
        "confidence",
        "reason",
    ]
    csv_path = output_dir / "results.csv"
    temporary = csv_path.with_suffix(".csv.part")
    with temporary.open("w", encoding="utf-8-sig", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(ordered)
    temporary.replace(csv_path)

    counts: dict[str, int] = {}
    group_counts: dict[str, dict[str, int]] = {}
    dataset_counts: dict[str, dict[str, int]] = {}
    for row in ordered:
        decision = row["decision"]
        counts[decision] = counts.get(decision, 0) + 1
        group_bucket = group_counts.setdefault(row.get("source_groups", [""])[0], {})
        group_bucket[decision] = group_bucket.get(decision, 0) + 1
        dataset_bucket = dataset_counts.setdefault(row["dataset"], {})
        dataset_bucket[decision] = dataset_bucket.get(decision, 0) + 1
    summary = {
        "total_unique_images": len(records),
        "classified_images": len(ordered),
        "pending_images": max(0, len(records) - len(ordered)),
        "decisions": counts,
        "by_source_group": group_counts,
        "by_dataset": dataset_counts,
        "results_jsonl": str(jsonl_path),
        "results_csv": str(csv_path),
    }
    summary_path = output_dir / "summary.json"
    temporary = summary_path.with_suffix(".json.part")
    temporary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(summary_path)


def filter_images(
    data_dir: Path,
    output_dir: Path,
    server_url: str,
    workers: int = 4,
    timeout: float = 240.0,
    retries: int = 2,
    acceptance_confidence: float = 0.65,
    copy_images: bool = True,
    limit: int | None = None,
) -> int:
    """Run VLM classification over manifest-backed images and write filtered outputs."""
    if workers < 1:
        raise ValueError("workers must be at least 1")
    if not 0 <= acceptance_confidence <= 1:
        raise ValueError("acceptance_confidence must be between 0 and 1")
    records, missing = discover_images(data_dir)
    if not records:
        print(f"没有在 {data_dir} 下找到可过滤的清单图片。")
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "results.jsonl"
    results = _load_previous(results_path)
    pending = [
        record
        for record in records
        if record.sha256 not in results
        or str(results[record.sha256].get("reason", "")).startswith("inference error:")
    ]
    already_classified = len(records) - len(pending)
    if limit is not None:
        pending = pending[:limit]
    print(
        f"发现 {len(records)} 张唯一清单图片，已完成 {already_classified} 张，"
        f"本次待处理 {len(pending)} 张。"
    )
    if missing:
        print(f"跳过 {missing} 条找不到本地文件的清单记录。")

    client = _Client(server_url, timeout=timeout, retries=retries)
    completed = 0
    with results_path.open("a", encoding="utf-8") as destination:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(client.classify, record): record for record in pending}
            for future in as_completed(futures):
                record = futures[future]
                try:
                    model_result = future.result()
                except Exception as exc:
                    model_result = {
                        "drone_present": "uncertain",
                        "primary_object": "other",
                        "object_count": "0",
                        "image_type": "other",
                        "visibility": "unclear",
                        "usable_positive": False,
                        "hard_negative": False,
                        "confidence": 0.0,
                        "reason": f"inference error: {exc}",
                    }
                decision, accepted = _classify(model_result, acceptance_confidence)
                row: dict[str, Any] = {
                    "sha256": record.sha256,
                    "decision": decision,
                    "accepted_positive": accepted,
                    "dataset": record.dataset,
                    "relative_path": record.relative_path,
                    "source_groups": sorted({source["group"] for source in record.sources}),
                    "queries": sorted({source["query"] for source in record.sources}),
                    "providers": sorted({source["provider"] for source in record.sources}),
                    "sources": record.sources,
                    **model_result,
                }
                results[record.sha256] = row
                destination.write(json.dumps(row, ensure_ascii=False) + "\n")
                destination.flush()
                completed += 1
                if completed % 20 == 0 or completed == len(pending):
                    print(f"VLM 过滤进度: {completed}/{len(pending)}")

    _write_outputs(output_dir, records, results, copy_images)
    counts: dict[str, int] = {}
    for record in records:
        row = results.get(record.sha256)
        if row:
            counts[row["decision"]] = counts.get(row["decision"], 0) + 1
    formatted = ", ".join(f"{key}={value}" for key, value in sorted(counts.items()))
    print(f"VLM 过滤完成: {formatted}")
    print(f"结果目录: {output_dir}")
    return 0
