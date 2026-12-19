#!/usr/bin/env python3
"""ImageDataBuilder command line entry point."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import requests

from image_data_builder.crawler import crawl
from image_data_builder.queries import group_counts, select_queries
from image_data_builder.video import collect_video_urls, extract_video_frames
from image_data_builder.vendors import VENDOR_SITES, crawl_vendors, vendor_choices
from image_data_builder.vlm_filter import filter_images


def _query_slug(query: str) -> str:
    """Return a short, filesystem-safe query key."""
    words = "".join(char.lower() if char.isalnum() else "-" for char in query)
    readable = "-".join(part for part in words.split("-") if part)[:48]
    query_hash = hashlib.sha1(query.encode("utf-8")).hexdigest()[:8]
    return f"{readable or 'query'}-{query_hash}"


def _print_queries(args: argparse.Namespace) -> int:
    specs = select_queries(
        groups=args.group,
        query_text=args.query,
        limit=args.limit_queries,
    )
    if not specs:
        print("没有匹配的查询。", file=sys.stderr)
        return 1

    for index, spec in enumerate(specs, 1):
        print(f"{index:03d}\t{spec.group}\t{spec.query}")
    print(f"\n共 {len(specs)} 个查询，按每个查询最多 {args.max_per_query} 张计算，"
          f"最多采集 {len(specs) * args.max_per_query} 张候选图片。")
    return 0


def _export_manifest(args: argparse.Namespace) -> int:
    if not args.manifest.exists():
        print(f"清单不存在: {args.manifest}", file=sys.stderr)
        return 1

    columns = [
        "sha256",
        "group",
        "query",
        "provider",
        "relative_path",
        "title",
        "description",
        "image_url",
        "page_url",
        "license",
        "creator",
        "bytes",
        "captured_at",
    ]
    rows_written = 0
    relevance_patterns = {
        "target": r"(?i)(drone|uav|quadcopter|quadrotor|fpv|unmanned|aerial vehicle|vtol|无人机|四旋翼|大疆|穿越机|固定翼)",
        "similar": r"(?i)(drone|uav|quadcopter|aircraft|airplane|helicopter|kite|vtol|evtol|ornithopter|flying vehicle|遥控飞机|飞行器|模型|无人机)",
        "distractor": r"(?i)(bird|kite|helicopter|airplane|balloon|insect|debris|cloud|street.?light|insulator|ufo|unidentified|鸟|风筝|直升机|飞机|气球|云|昆虫|飞行物)",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.manifest.open("r", encoding="utf-8") as source, args.output.open(
        "w", encoding="utf-8-sig", newline=""
    ) as destination:
        writer = csv.DictWriter(destination, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for line in source:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            package_path = row.get("package_path", "")
            relative_path = row.get("relative_path", "")
            if not relative_path and package_path:
                try:
                    relative_path = str(
                        Path(package_path).resolve().relative_to(
                            args.manifest.parent.resolve()
                        )
                    )
                except ValueError:
                    relative_path = package_path
            row["relative_path"] = relative_path
            if args.relevance_prefilter:
                pattern = relevance_patterns.get(str(row.get("group", "")))
                searchable = " ".join(
                    str(row.get(key, ""))
                    for key in ("title", "description", "page_url", "image_url")
                )
                if pattern is None or re.search(pattern, searchable) is None:
                    continue
            writer.writerow(row)
            rows_written += 1
    print(f"已导出 {rows_written} 行到 {args.output}")
    return 0


def _download_public_dataset(args: argparse.Namespace) -> int:
    try:
        import kagglehub
    except ImportError:
        print("缺少 kagglehub，请先执行 pip install -r requirements.txt。", file=sys.stderr)
        return 2
    try:
        path = kagglehub.dataset_download(
            args.dataset,
            output_dir=str(args.output),
        )
    except Exception as exc:
        print(f"公开数据集下载失败: {exc}", file=sys.stderr)
        return 1
    root = Path(path)
    normalized_yamls = 0
    for yaml_path in root.rglob("data.yaml"):
        dataset_root = yaml_path.parent.resolve()
        text = yaml_path.read_text(encoding="utf-8")
        text = re.sub(r"(?m)^path:.*$", f"path: {dataset_root.as_posix()}", text)
        text = re.sub(r"(?m)^train:.*$", "train: train/images", text)
        text = re.sub(r"(?m)^val:.*$", "val: valid/images", text)
        if "test/" in text:
            text = re.sub(r"(?m)^test:.*$", "test: test/images", text)
        yaml_path.write_text(text, encoding="utf-8")
        normalized_yamls += 1
    image_count = sum(
        1
        for candidate in root.rglob("*")
        if candidate.is_file() and candidate.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    label_count = sum(1 for candidate in root.rglob("*.txt") if candidate.is_file())
    print(f"数据集目录: {root}")
    print(f"图片: {image_count} 张")
    print(f"标签文件: {label_count} 个")
    print(f"已修正 YOLO 配置: {normalized_yamls} 个")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="image-data-builder",
        description="批量采集无人机及易混淆目标图片，供目标检测数据过滤和标注使用。",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--group",
        action="append",
        choices=sorted(group_counts()),
        help="只抓取指定目标组，可重复传入。默认抓取全部组。",
    )
    common.add_argument(
        "--query",
        help="只保留查询文本包含此字符串的查询，便于定向补量。",
    )
    common.add_argument(
        "--limit-queries",
        type=int,
        help="最多使用多少个查询。",
    )
    common.add_argument(
        "--max-per-query",
        type=int,
        default=30,
        help="每个查询最多请求多少张图片，默认 30。",
    )

    crawl_parser = subparsers.add_parser(
        "crawl",
        parents=[common],
        help="搜索并下载图片。",
    )
    crawl_parser.add_argument(
        "--output",
        type=Path,
        default=Path("data"),
        help="数据目录，默认 data/。",
    )
    crawl_parser.add_argument(
        "--source",
        choices=(
            "bing",
            "google",
            "sogou",
            "wikimedia",
            "bing,sogou",
            "bing,sogou,wikimedia",
            "all",
        ),
        default="bing,sogou",
        help="图片来源，默认 bing,sogou；all 会依次尝试全部来源。",
    )
    crawl_parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="并发下载数，默认 4。",
    )
    crawl_parser.add_argument(
        "--timeout",
        type=float,
        default=25.0,
        help="单次网络请求超时秒数，默认 25。",
    )
    crawl_parser.add_argument(
        "--retries",
        type=int,
        default=3,
        help="失败重试次数，默认 3。",
    )
    crawl_parser.add_argument(
        "--max-images",
        type=int,
        help="本次最多成功保存多少张唯一图片，达到后停止下载。",
    )
    crawl_parser.add_argument(
        "--max-bytes",
        type=int,
        default=30 * 1024 * 1024,
        help="单张图片最大字节数，默认 30 MiB。",
    )
    crawl_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只列出查询，不访问网络。",
    )

    queries_parser = subparsers.add_parser(
        "queries",
        parents=[common],
        help="查看内置查询矩阵。",
    )
    queries_parser.set_defaults(_handler=_print_queries)
    crawl_parser.set_defaults(_handler=_run_crawl)

    export_parser = subparsers.add_parser(
        "export",
        help="把 JSONL 清单导出为便于筛选的 CSV。",
    )
    export_parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/manifest.jsonl"),
        help="输入 JSONL 清单，默认 data/manifest.jsonl。",
    )
    export_parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/dataset.csv"),
        help="输出 CSV，默认 data/dataset.csv。",
    )
    export_parser.add_argument(
        "--relevance-prefilter",
        action="store_true",
        help="只导出元数据含有对应分组关键词的记录，适合先去掉明显噪声。",
    )
    export_parser.set_defaults(_handler=_export_manifest)

    public_parser = subparsers.add_parser(
        "public",
        help="下载公开的无人机目标检测数据集。",
    )
    public_parser.add_argument(
        "--dataset",
        default="muki2003/yolo-drone-detection-dataset",
        help="Kaggle 数据集标识，默认 muki2003/yolo-drone-detection-dataset。",
    )
    public_parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/public_drone_yolo"),
        help="下载目录，默认 data/public_drone_yolo。",
    )
    public_parser.set_defaults(_handler=_download_public_dataset)

    filter_parser = subparsers.add_parser(
        "filter",
        help="用本地 llama.cpp VLM 服务按图像内容过滤候选图片。",
    )
    filter_parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="包含各数据集 manifest.jsonl 的目录，默认 data/。",
    )
    filter_parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/vlm_filtered"),
        help="过滤结果目录，默认 data/vlm_filtered/。",
    )
    filter_parser.add_argument(
        "--server-url",
        default="http://127.0.0.1:8081",
        help="llama.cpp server 地址，默认 http://127.0.0.1:8081。",
    )
    filter_parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="并发推理请求数，默认 4。",
    )
    filter_parser.add_argument(
        "--timeout",
        type=float,
        default=240.0,
        help="单次推理请求超时秒数，默认 240。",
    )
    filter_parser.add_argument(
        "--retries",
        type=int,
        default=2,
        help="单图推理失败重试次数，默认 2。",
    )
    filter_parser.add_argument(
        "--confidence",
        type=float,
        default=0.65,
        help="接受为无人机正样本的最低置信度，默认 0.65。",
    )
    filter_parser.add_argument(
        "--limit",
        type=int,
        help="只处理前 N 张唯一图片，用于连通性测试。",
    )
    filter_parser.add_argument(
        "--no-copy",
        action="store_true",
        help="只生成清单，不复制分类后的图片。",
    )
    filter_parser.set_defaults(_handler=_run_filter)

    video_parser = subparsers.add_parser(
        "video",
        help="搜索 Bilibili 视频或读取视频 URL，并批量抽帧。",
    )
    video_parser.add_argument(
        "--query",
        action="append",
        help="Bilibili 搜索词，可重复传入。",
    )
    video_parser.add_argument(
        "--url",
        action="append",
        help="直接指定视频 URL，可重复传入。",
    )
    video_parser.add_argument(
        "--group",
        choices=sorted(group_counts()),
        default="target",
        help="抽帧数据的用途分组，默认 target。",
    )
    video_parser.add_argument(
        "--max-videos",
        type=int,
        default=5,
        help="本次最多处理多少个唯一视频，默认 5。",
    )
    video_parser.add_argument(
        "--start-seconds",
        type=float,
        default=0.0,
        help="从视频的哪一秒开始截取，默认 0。",
    )
    video_parser.add_argument(
        "--clip-seconds",
        type=float,
        default=30.0,
        help="每个视频截取的片段长度，默认 30 秒。",
    )
    video_parser.add_argument(
        "--frame-interval",
        type=float,
        default=2.0,
        help="抽帧间隔秒数，默认 2。",
    )
    video_parser.add_argument(
        "--height",
        type=int,
        default=720,
        help="下载视频的最大高度，默认 720。",
    )
    video_parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/video_frames"),
        help="抽帧数据目录，默认 data/video_frames。",
    )
    video_parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="搜索超时秒数，默认 60。",
    )
    video_parser.set_defaults(_handler=_run_video)

    vendor_parser = subparsers.add_parser(
        "vendor",
        help="采集无人机及航拍设备厂商官网的产品图片。",
    )
    vendor_parser.add_argument(
        "--vendor",
        action="append",
        choices=vendor_choices(),
        help="厂商名称，可重复传入；all 表示全部内置厂商。",
    )
    vendor_parser.add_argument(
        "--max-pages",
        type=int,
        default=12,
        help="每个厂商最多访问多少个页面，默认 12。",
    )
    vendor_parser.add_argument(
        "--max-per-vendor",
        type=int,
        default=180,
        help="每个厂商最多保留多少张图片候选，默认 180。",
    )
    vendor_parser.add_argument(
        "--max-images",
        type=int,
        help="本次最多成功保存多少张唯一图片。",
    )
    vendor_parser.add_argument(
        "--workers",
        type=int,
        default=6,
        help="并发下载数，默认 6。",
    )
    vendor_parser.add_argument(
        "--timeout",
        type=float,
        default=25.0,
        help="单次网络请求超时秒数，默认 25。",
    )
    vendor_parser.add_argument(
        "--retries",
        type=int,
        default=2,
        help="图片下载重试次数，默认 2。",
    )
    vendor_parser.add_argument(
        "--max-bytes",
        type=int,
        default=30 * 1024 * 1024,
        help="单张图片最大字节数，默认 30 MiB。",
    )
    vendor_parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/vendor_seed"),
        help="数据目录，默认 data/vendor_seed。",
    )
    vendor_parser.set_defaults(_handler=_run_vendor)
    return parser


def _run_crawl(args: argparse.Namespace) -> int:
    if args.max_per_query < 1:
        print("--max-per-query 必须大于 0。", file=sys.stderr)
        return 2
    if args.workers < 1:
        print("--workers 必须大于 0。", file=sys.stderr)
        return 2
    if args.max_images is not None and args.max_images < 1:
        print("--max-images 必须大于 0。", file=sys.stderr)
        return 2

    specs = select_queries(
        groups=args.group,
        query_text=args.query,
        limit=args.limit_queries,
    )
    if not specs:
        print("没有匹配的查询。", file=sys.stderr)
        return 1
    if args.dry_run:
        return _print_queries(args)

    return crawl(
        specs,
        output_dir=args.output,
        sources=args.source,
        max_per_query=args.max_per_query,
        workers=args.workers,
        timeout=args.timeout,
        retries=args.retries,
        max_images=args.max_images,
        max_bytes=args.max_bytes,
        query_slug=_query_slug,
    )


def _run_video(args: argparse.Namespace) -> int:
    if args.max_videos < 1:
        print("--max-videos 必须大于 0。", file=sys.stderr)
        return 2
    if args.frame_interval <= 0:
        print("--frame-interval 必须大于 0。", file=sys.stderr)
        return 2
    if args.clip_seconds <= 0:
        print("--clip-seconds 必须大于 0。", file=sys.stderr)
        return 2
    if args.start_seconds < 0:
        print("--start-seconds 不能小于 0。", file=sys.stderr)
        return 2

    urls = list(args.url or [])
    try:
        discovered = collect_video_urls(
            args.query or [],
            max_videos=args.max_videos,
            timeout=args.timeout,
        )
    except Exception as exc:
        print(f"视频搜索失败: {exc}", file=sys.stderr)
        discovered = []
    urls.extend(discovered)
    urls = list(dict.fromkeys(urls))[: args.max_videos]
    if not urls:
        print("没有找到视频，请用 --query 或 --url 指定来源。", file=sys.stderr)
        return 1
    return extract_video_frames(
        urls,
        output_dir=args.output,
        group=args.group,
        query=", ".join(args.query or ["manual"]),
        start_seconds=args.start_seconds,
        clip_seconds=args.clip_seconds,
        frame_interval=args.frame_interval,
        max_height=args.height,
    )


def _run_vendor(args: argparse.Namespace) -> int:
    if args.max_pages < 1 or args.max_per_vendor < 1 or args.workers < 1:
        print("页面数、每厂商图片数和并发数必须大于 0。", file=sys.stderr)
        return 2
    requested = args.vendor or ["all"]
    vendors = (
        sorted(VENDOR_SITES)
        if "all" in requested
        else list(dict.fromkeys(requested))
    )
    return crawl_vendors(
        vendors,
        output_dir=args.output,
        max_pages=args.max_pages,
        max_images_per_vendor=args.max_per_vendor,
        max_images=args.max_images,
        workers=args.workers,
        timeout=args.timeout,
        retries=args.retries,
        max_bytes=args.max_bytes,
    )


def _run_filter(args: argparse.Namespace) -> int:
    if args.limit is not None and args.limit < 1:
        print("--limit 必须大于 0。", file=sys.stderr)
        return 2
    try:
        return filter_images(
            data_dir=args.data_dir,
            output_dir=args.output,
            server_url=args.server_url,
            workers=args.workers,
            timeout=args.timeout,
            retries=args.retries,
            acceptance_confidence=args.confidence,
            copy_images=not args.no_copy,
            limit=args.limit,
        )
    except (OSError, RuntimeError, ValueError, requests.RequestException) as exc:
        print(f"VLM 过滤失败: {exc}", file=sys.stderr)
        return 1


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    return args._handler(args)


if __name__ == "__main__":
    raise SystemExit(main())

