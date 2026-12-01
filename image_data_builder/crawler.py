"""Resumable image crawling, validation, deduplication, and manifests."""

from __future__ import annotations

import hashlib
import json
import os
import random
import threading
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

import requests

from image_data_builder.queries import QuerySpec
from image_data_builder.search import ImageCandidate, USER_AGENT, search


_WIKIMEDIA_RATE_LOCK = threading.Lock()
_WIKIMEDIA_NEXT_REQUEST = 0.0
_WIKIMEDIA_MIN_INTERVAL = 0.4


@dataclass(slots=True)
class DownloadResult:
    status: str
    candidate: ImageCandidate
    local_path: str = ""
    sha256: str = ""
    extension: str = ""
    content_type: str = ""
    bytes: int = 0
    error: str = ""


class Manifest:
    """Thread-safe append-only JSONL manifest."""

    def __init__(self, manifest_path: Path, failure_path: Path) -> None:
        self.manifest_path = manifest_path
        self.failure_path = failure_path
        self.lock = threading.Lock()

    def known_candidates(self) -> set[tuple[str, str]]:
        known: set[tuple[str, str]] = set()
        if not self.manifest_path.exists():
            return known
        with self.manifest_path.open("r", encoding="utf-8") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                provider = row.get("provider")
                image_url = row.get("image_url")
                if isinstance(provider, str) and isinstance(image_url, str):
                    known.add((provider, image_url))
        return known

    def append(self, row: dict[str, object]) -> None:
        encoded = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
        with self.lock:
            self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
            with self.manifest_path.open("a", encoding="utf-8") as stream:
                stream.write(encoded + "\n")

    def append_failure(self, row: dict[str, object]) -> None:
        encoded = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
        with self.lock:
            self.failure_path.parent.mkdir(parents=True, exist_ok=True)
            with self.failure_path.open("a", encoding="utf-8") as stream:
                stream.write(encoded + "\n")


def _detect_image_type(content_type: str, data: bytes) -> tuple[str, str]:
    """Return (mime type, extension) after checking file signatures."""
    normalized_type = content_type.split(";", 1)[0].strip().lower()
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg", ".jpg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png", ".png"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif", ".gif"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp", ".webp"
    if data.startswith(b"BM"):
        return "image/bmp", ".bmp"
    if normalized_type in {
        "image/jpeg",
        "image/png",
        "image/gif",
        "image/webp",
        "image/bmp",
    }:
        extensions = {
            "image/jpeg": ".jpg",
            "image/png": ".png",
            "image/gif": ".gif",
            "image/webp": ".webp",
            "image/bmp": ".bmp",
        }
        return normalized_type, extensions[normalized_type]
    return "", ""


def _rate_limit_wikimedia() -> None:
    """Keep Wikimedia CDN traffic below the public thumbnail service limit."""
    global _WIKIMEDIA_NEXT_REQUEST
    with _WIKIMEDIA_RATE_LOCK:
        now = time.monotonic()
        wait_seconds = max(0.0, _WIKIMEDIA_NEXT_REQUEST - now)
        if wait_seconds:
            time.sleep(wait_seconds)
        _WIKIMEDIA_NEXT_REQUEST = time.monotonic() + _WIKIMEDIA_MIN_INTERVAL


def _download_candidate(
    candidate: ImageCandidate,
    images_dir: Path,
    query_slug: Callable[[str], str],
    timeout: float,
    retries: int,
    max_bytes: int,
) -> DownloadResult:
    last_error = ""
    for attempt in range(1, retries + 1):
        temporary_path: Path | None = None
        attempt_deadline = time.monotonic() + max(30.0, timeout * 2)
        try:
            if candidate.provider == "wikimedia":
                _rate_limit_wikimedia()
            headers = {
                "User-Agent": USER_AGENT,
                "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.8",
            }
            if candidate.page_url:
                headers["Referer"] = candidate.page_url
            with requests.get(
                candidate.image_url,
                headers=headers,
                timeout=timeout,
                stream=True,
                allow_redirects=True,
            ) as response:
                response.raise_for_status()
                content_length = int(response.headers.get("Content-Length", "0") or 0)
                if content_length > max_bytes:
                    return DownloadResult(
                        "skip",
                        candidate,
                        error=f"文件过大: {content_length} bytes",
                    )

                chunks: list[bytes] = []
                total = 0
                for chunk in response.iter_content(chunk_size=128 * 1024):
                    if not chunk:
                        continue
                    if time.monotonic() > attempt_deadline:
                        raise ValueError("单张图片下载超时")
                    total += len(chunk)
                    if total > max_bytes:
                        return DownloadResult(
                            "skip",
                            candidate,
                            error=f"下载超过上限: {max_bytes} bytes",
                        )
                    chunks.append(chunk)
                data = b"".join(chunks)
                if len(data) < 2048:
                    raise ValueError(f"文件过小，可能不是有效图片: {len(data)} bytes")

                mime_type, extension = _detect_image_type(
                    response.headers.get("Content-Type", ""),
                    data,
                )
                if not extension:
                    raise ValueError(
                        f"响应不是支持的图片: {response.headers.get('Content-Type', '')}"
                    )

            digest = hashlib.sha256(data).hexdigest()
            query_dir = images_dir / candidate.group / query_slug(candidate.query)
            query_dir.mkdir(parents=True, exist_ok=True)
            final_path = query_dir / f"{digest}{extension}"
            if final_path.exists():
                return DownloadResult(
                    "duplicate_file",
                    candidate,
                    local_path=str(final_path),
                    sha256=digest,
                    extension=extension,
                    content_type=mime_type,
                    bytes=len(data),
                )

            temporary_path = final_path.with_suffix(
                final_path.suffix + f".{uuid.uuid4().hex}.part"
            )
            with temporary_path.open("wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            temporary_path.replace(final_path)
            return DownloadResult(
                "saved",
                candidate,
                local_path=str(final_path),
                sha256=digest,
                extension=extension,
                content_type=mime_type,
                bytes=len(data),
            )
        except requests.HTTPError as exc:
            last_error = str(exc)
            retry_after = 0.0
            if exc.response is not None:
                try:
                    retry_after = float(exc.response.headers.get("Retry-After", "0"))
                except ValueError:
                    retry_after = 0.0
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            if attempt < retries:
                delay = retry_after or ((1.2 * attempt) + random.uniform(0.0, 0.5))
                time.sleep(min(delay, 20.0))
        except (requests.RequestException, ValueError, OSError) as exc:
            last_error = str(exc)
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep((1.2 * attempt) + random.uniform(0.0, 0.5))
    return DownloadResult("failed", candidate, error=last_error)


def _manifest_row(result: DownloadResult, output_dir: Path) -> dict[str, object]:
    candidate = result.candidate
    row = asdict(candidate)
    local_path = Path(result.local_path)
    try:
        relative_path = str(local_path.relative_to(output_dir))
    except ValueError:
        relative_path = str(local_path)
    row.update(
        {
            "image_url": candidate.image_url,
            "package_path": result.local_path,
            "relative_path": relative_path,
            "sha256": result.sha256,
            "extension": result.extension,
            "content_type": result.content_type,
            "bytes": result.bytes,
            "captured_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    return row


def _write_summary(
    output_dir: Path,
    manifest: Manifest,
    selected_queries: int,
    discovered: int,
    skipped_known: int,
    counts: Counter[str],
    unique_hashes: set[str],
) -> None:
    manifest_stats = _read_manifest_stats(manifest.manifest_path)
    summary = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "selected_queries": selected_queries,
        "discovered_candidates": discovered,
        "skipped_already_in_manifest": skipped_known,
        "saved_this_run": counts["saved"],
        "failed_this_run": counts["failed"],
        "skipped_this_run": counts["skip"] + counts["duplicate_file"],
        "unique_images_in_manifest": len(unique_hashes),
        "total_manifest_rows": manifest_stats["rows"],
        "images_by_group": dict(manifest_stats["groups"]),
        "images_by_provider": dict(manifest_stats["providers"]),
        "manifest": str(manifest.manifest_path),
        "images_dir": str(output_dir / "images"),
    }
    summary_path = output_dir / "summary.json"
    temporary_path = summary_path.with_suffix(".json.part")
    temporary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(summary_path)


def _read_manifest_stats(manifest_path: Path) -> dict[str, object]:
    hashes: set[str] = set()
    groups: Counter[str] = Counter()
    providers: Counter[str] = Counter()
    rows = 0
    if not manifest_path.exists():
        return {"hashes": hashes, "groups": groups, "providers": providers, "rows": rows}
    with manifest_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            rows += 1
            digest = row.get("sha256")
            if isinstance(digest, str) and digest:
                hashes.add(digest)
            group = row.get("group")
            provider = row.get("provider")
            if isinstance(group, str) and group:
                groups[group] += 1
            if isinstance(provider, str) and provider:
                providers[provider] += 1
    return {"hashes": hashes, "groups": groups, "providers": providers, "rows": rows}


def crawl(
    specs: Iterable[QuerySpec],
    output_dir: Path,
    sources: str,
    max_per_query: int,
    workers: int,
    timeout: float,
    retries: int,
    max_images: int | None,
    max_bytes: int,
    query_slug: Callable[[str], str],
) -> int:
    output_dir = output_dir.resolve()
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    manifest = Manifest(output_dir / "manifest.jsonl", output_dir / "failures.jsonl")
    known_candidates = manifest.known_candidates()
    manifest_stats = _read_manifest_stats(manifest.manifest_path)
    unique_hashes = manifest_stats["hashes"]
    assert isinstance(unique_hashes, set)

    spec_list = list(specs)
    candidates: list[ImageCandidate] = []
    seen_now: set[tuple[str, str]] = set()
    skipped_known = 0
    search_failures = 0

    print(
        f"开始搜索: {len(spec_list)} 个查询，来源={sources}，每查询上限={max_per_query}"
    )
    for index, spec in enumerate(spec_list, 1):
        try:
            results = search(
                spec.query,
                spec.group,
                sources,
                max_per_query,
                timeout,
            )
        except (requests.RequestException, RuntimeError, ValueError) as exc:
            search_failures += 1
            manifest.append_failure(
                {
                    "type": "search",
                    "query": spec.query,
                    "group": spec.group,
                    "provider": sources,
                    "error": str(exc),
                    "failed_at": datetime.now(timezone.utc).isoformat(),
                }
            )
            print(f"[{index}/{len(spec_list)}] 搜索失败 {spec.query}: {exc}")
            continue

        accepted = 0
        for candidate in results:
            if candidate.identity in known_candidates:
                skipped_known += 1
                continue
            if candidate.identity in seen_now:
                continue
            seen_now.add(candidate.identity)
            candidates.append(candidate)
            accepted += 1
        print(
            f"[{index}/{len(spec_list)}] {spec.group}: {spec.query} "
            f"-> {len(results)} 条，新增候选 {accepted}"
        )
        time.sleep(random.uniform(0.25, 0.55))

    counts: Counter[str] = Counter()
    if max_images is not None:
        candidates = candidates[:max_images]
    print(
        f"搜索完成: {len(candidates)} 个待下载候选，"
        f"跳过清单已有 {skipped_known} 个，搜索失败 {search_failures} 个查询"
    )

    if candidates:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_map = {
                executor.submit(
                    _download_candidate,
                    candidate,
                    images_dir,
                    query_slug,
                    timeout,
                    retries,
                    max_bytes,
                ): candidate
                for candidate in candidates
            }
            completed = 0
            for future in as_completed(future_map):
                completed += 1
                try:
                    result = future.result()
                except Exception as exc:
                    candidate = future_map[future]
                    result = DownloadResult("failed", candidate, error=str(exc))

                counts[result.status] += 1
                if result.status == "saved":
                    if result.sha256 not in unique_hashes:
                        unique_hashes.add(result.sha256)
                        manifest.append(_manifest_row(result, output_dir))
                        print(
                            f"[{completed}/{len(candidates)}] 保存 "
                            f"{result.local_path} ({result.bytes / 1024:.0f} KiB)"
                        )
                    else:
                        Path(result.local_path).unlink(missing_ok=True)
                        counts["saved"] -= 1
                        counts["duplicate_file"] += 1
                elif result.status == "duplicate_file":
                    print(
                        f"[{completed}/{len(candidates)}] 重复跳过 "
                        f"{result.candidate.image_url}"
                    )
                elif result.status in {"failed", "skip"}:
                    manifest.append_failure(
                        {
                            "type": "download",
                            "provider": result.candidate.provider,
                            "group": result.candidate.group,
                            "query": result.candidate.query,
                            "image_url": result.candidate.image_url,
                            "page_url": result.candidate.page_url,
                            "status": result.status,
                            "error": result.error,
                            "failed_at": datetime.now(timezone.utc).isoformat(),
                        }
                    )

    _write_summary(
        output_dir,
        manifest,
        len(spec_list),
        len(candidates),
        skipped_known,
        counts,
        unique_hashes,
    )
    print(
        "\n抓取完成"
        f"\n本次保存: {counts['saved']}"
        f"\n重复: {counts['duplicate_file']}"
        f"\n跳过: {counts['skip']}"
        f"\n失败: {counts['failed']}"
        f"\n清单图片总数: {len(unique_hashes)}"
        f"\n输出目录: {output_dir}"
    )
    return 0 if counts["failed"] == 0 else 1

