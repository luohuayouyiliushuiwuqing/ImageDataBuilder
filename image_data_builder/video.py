"""Search video pools and extract reviewable image frames."""

from __future__ import annotations

import hashlib
import html
import json
import random
import re
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import requests

from image_data_builder.search import USER_AGENT


def collect_video_urls(
    queries: Iterable[str],
    max_videos: int,
    timeout: float,
) -> list[str]:
    """Find unique Bilibili videos from public search pages."""
    urls: list[str] = []
    seen: set[str] = set()
    query_list = list(queries)
    if not query_list:
        return urls
    base_quota, remainder = divmod(max_videos, len(query_list))
    for query_index, query in enumerate(query_list):
        quota = base_quota + (1 if query_index < remainder else 0)
        if quota <= 0:
            continue
        before_query = len(urls)
        response = requests.get(
            "https://search.bilibili.com/all",
            params={"keyword": query},
            headers={
                "User-Agent": USER_AGENT,
                "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.6",
            },
            timeout=timeout,
        )
        response.raise_for_status()
        anchors = re.findall(
            r'<a[^>]+href="([^"]*BV[0-9A-Za-z]{10}[^"]*)"[^>]*>(.*?)</a>',
            response.text,
            flags=re.DOTALL,
        )
        titles_by_id: dict[str, list[str]] = {}
        order: list[str] = []
        for href, body in anchors:
            video_match = re.search(r"BV[0-9A-Za-z]{10}", href)
            if not video_match:
                continue
            video_id = video_match.group(0)
            if video_id not in titles_by_id:
                titles_by_id[video_id] = []
                order.append(video_id)
            text = html.unescape(re.sub(r"<[^>]+>", " ", body))
            text = " ".join(text.split())
            if text and not re.fullmatch(r"[\d.:万 ]+", text):
                titles_by_id[video_id].append(text)

        query_terms = [
            term.casefold() for term in re.split(r"\s+", query) if len(term) > 1
        ]
        relevant_ids = [
            video_id
            for video_id in order
            if any(
                term in title.casefold()
                for title in titles_by_id[video_id]
                for term in query_terms
            )
        ]
        candidate_ids = relevant_ids or order
        for video_id in candidate_ids:
            if video_id in seen:
                continue
            seen.add(video_id)
            urls.append(f"https://www.bilibili.com/video/{video_id}")
            if len(urls) - before_query >= quota:
                break
            if len(urls) >= max_videos:
                return urls
        time.sleep(random.uniform(0.3, 0.6))
    return urls


def _append_jsonl(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _existing_hashes(manifest_path: Path) -> set[str]:
    hashes: set[str] = set()
    if not manifest_path.exists():
        return hashes
    with manifest_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            digest = row.get("sha256")
            if isinstance(digest, str) and digest:
                hashes.add(digest)
    return hashes


def _existing_video_urls(manifest_path: Path) -> set[str]:
    urls: set[str] = set()
    if not manifest_path.exists():
        return urls
    with manifest_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            video_url = row.get("video_url")
            if isinstance(video_url, str) and video_url:
                urls.add(video_url)
    return urls


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_slug(value: str) -> str:
    slug = "".join(char.lower() if char.isalnum() else "-" for char in value)
    slug = "-".join(part for part in slug.split("-") if part)[:32]
    suffix = hashlib.sha1(value.encode("utf-8")).hexdigest()[:8]
    return f"{slug or 'video'}-{suffix}"


def _download_clip(
    url: str,
    destination: Path,
    start_seconds: float,
    clip_seconds: float,
    max_height: int,
) -> str:
    output_template = str(destination / "source.%(ext)s")
    end_seconds = start_seconds + clip_seconds
    section = f"*{start_seconds:g}-{end_seconds:g}"
    command = [
        "yt-dlp",
        "--quiet",
        "--no-warnings",
        "--no-progress",
        "--no-playlist",
        "--print",
        "after_move:%(title)s",
        "--download-sections",
        section,
        "--force-keyframes-at-cuts",
        "-f",
        f"bv*[height<={max_height}]+ba/b[height<={max_height}]/b",
        "-o",
        output_template,
        url,
    ]
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=max(120.0, clip_seconds * 4),
        check=False,
    )
    if result.returncode != 0:
        error = (result.stderr or result.stdout).strip().splitlines()
        raise RuntimeError(error[-1] if error else f"yt-dlp 退出码 {result.returncode}")
    title = result.stdout.strip().splitlines()[-1] if result.stdout.strip() else ""
    downloaded = [
        path
        for path in destination.iterdir()
        if path.is_file() and not path.name.endswith((".part", ".ytdl"))
    ]
    if not downloaded:
        raise RuntimeError("视频下载结束但未找到媒体文件")
    return title or downloaded[0].stem


def _extract_frames(
    video_path: Path,
    frame_dir: Path,
    frame_interval: float,
) -> list[Path]:
    frame_dir.mkdir(parents=True, exist_ok=True)
    output_pattern = str(frame_dir / "%06d.jpg")
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"fps=1/{frame_interval:g},scale='min(1280,iw)':-2",
        "-q:v",
        "2",
        "-start_number",
        "0",
        output_pattern,
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "ffmpeg 抽帧失败")
    return sorted(frame_dir.glob("*.jpg"))


def extract_video_frames(
    urls: Iterable[str],
    output_dir: Path,
    group: str,
    query: str,
    start_seconds: float,
    clip_seconds: float,
    frame_interval: float,
    max_height: int,
) -> int:
    """Download short video clips and save unique extracted frames."""
    if shutil.which("yt-dlp") is None:
        raise RuntimeError("未找到 yt-dlp")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("未找到 ffmpeg")

    output_dir = output_dir.resolve()
    frames_root = output_dir / "images" / group
    manifest_path = output_dir / "manifest.jsonl"
    failure_path = output_dir / "failures.jsonl"
    known_hashes = _existing_hashes(manifest_path)
    known_videos = _existing_video_urls(manifest_path)
    saved = 0
    duplicate = 0
    failed = 0

    for video_index, url in enumerate(urls, 1):
        if url in known_videos:
            print(f"[{video_index}] 已处理，跳过视频: {url}")
            continue
        print(f"[{video_index}] 下载视频片段: {url}")
        try:
            with tempfile.TemporaryDirectory(prefix="image-data-builder-video-") as temp:
                temp_dir = Path(temp)
                title = _download_clip(
                    url,
                    temp_dir,
                    start_seconds,
                    clip_seconds,
                    max_height,
                )
                video_path = next(
                    path
                    for path in temp_dir.iterdir()
                    if path.is_file() and not path.name.endswith((".part", ".ytdl"))
                )
                frame_dir = frames_root / _safe_slug(url)
                frames = _extract_frames(video_path, frame_dir, frame_interval)

            for frame_index, frame_path in enumerate(frames):
                digest = _sha256_file(frame_path)
                if digest in known_hashes:
                    frame_path.unlink(missing_ok=True)
                    duplicate += 1
                    continue
                known_hashes.add(digest)
                relative_path = str(frame_path.relative_to(output_dir))
                saved += 1
                _append_jsonl(
                    manifest_path,
                    {
                        "sha256": digest,
                        "group": group,
                        "query": query,
                        "provider": "bilibili",
                        "relative_path": relative_path,
                        "title": title,
                        "description": "video frame",
                        "image_url": url,
                        "page_url": url,
                        "video_url": url,
                        "timestamp_seconds": round(frame_index * frame_interval, 3),
                        "bytes": frame_path.stat().st_size,
                        "captured_at": datetime.now(timezone.utc).isoformat(),
                    },
                )
            known_videos.add(url)
            print(f"  标题: {title}")
            print(f"  抽帧: {len(frames)}，累计新增: {saved}")
        except Exception as exc:
            failed += 1
            _append_jsonl(
                failure_path,
                {
                    "type": "video",
                    "group": group,
                    "query": query,
                    "video_url": url,
                    "error": str(exc),
                    "failed_at": datetime.now(timezone.utc).isoformat(),
                },
            )
            print(f"  失败: {exc}")

    summary = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "frames_saved": saved,
        "frames_duplicate": duplicate,
        "videos_failed": failed,
        "output_dir": str(output_dir),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"\n视频抽帧完成。新增 {saved} 张，重复 {duplicate} 张，失败视频 {failed} 个。"
        f"\n输出目录: {output_dir}"
    )
    return 0 if failed == 0 else 1

