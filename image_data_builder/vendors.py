"""Crawl product imagery from official drone and aerial-camera vendors."""

from __future__ import annotations

import html
import json
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable
from urllib.parse import urljoin, urlsplit, urlunsplit

import requests

from image_data_builder.crawler import Manifest, _download_candidate, _manifest_row, _read_manifest_stats
from image_data_builder.search import ImageCandidate, USER_AGENT


@dataclass(frozen=True, slots=True)
class VendorSite:
    key: str
    name: str
    seeds: tuple[str, ...]
    page_pattern: str
    sitemap: str = ""


VENDOR_SITES: dict[str, VendorSite] = {
    "dji": VendorSite(
        "dji",
        "DJI",
        ("https://www.dji.com/cn/mobile/camera-drones",),
        r"/(?:cn/)?[^?#]*(?:drone|mavic|mini|air|fpv|avata|inspire|matrice|neomax|flip|neo)",
    ),
    "insta360": VendorSite(
        "insta360",
        "Insta360",
        ("https://www.insta360.com/",),
        r"^/(?:cn/)?(?:product|specs)/",
        "https://www.insta360.com/sitemap.xml",
    ),
    "autel": VendorSite(
        "autel",
        "Autel Robotics",
        ("https://www.autelpilot.com/",),
        r"/(?:products?|collections|pages)/|(?:evo|max|nano|alpha|dragonfish)",
    ),
    "parrot": VendorSite(
        "parrot",
        "Parrot",
        ("https://www.parrot.com/en/drones",),
        r"/(?:en/)?(?:drones?|products?)/",
    ),
    "skydio": VendorSite(
        "skydio",
        "Skydio",
        ("https://www.skydio.com/",),
        r"/(?:products?|aircraft|drones?|x10)/",
    ),
    "hoverair": VendorSite(
        "hoverair",
        "HoverAir",
        ("https://hoverair.com/",),
        r"/(?:products?|pages)/|(?:x1|beacon|aqua)",
    ),
    "flyability": VendorSite(
        "flyability",
        "Flyability",
        ("https://www.flyability.com/",),
        r"/(?:products?|eli|drone|solutions?)/",
    ),
    "wingtra": VendorSite(
        "wingtra",
        "Wingtra",
        ("https://wingtra.com/",),
        r"/(?:products?|drones?|wingtraone|surveying)/",
    ),
    "freefly": VendorSite(
        "freefly",
        "Freefly Systems",
        ("https://freeflysystems.com/",),
        r"/(?:products?|astro|alta|drones?)/",
    ),
    "yuneec": VendorSite(
        "yuneec",
        "Yuneec",
        ("https://www.yuneec.com/",),
        r"/(?:products?|drones?|typhoon|h520|h850)/",
    ),
}


def vendor_choices() -> list[str]:
    return ["all", *sorted(VENDOR_SITES)]


def _normalize_url(base_url: str, value: str) -> str:
    value = (
        html.unescape(value.strip())
        .replace("\\/", "/")
        .replace("\\u0026", "&")
        .replace("\\u003d", "=")
        .replace("\\u003A", ":")
    )
    if not value or value.startswith(("data:", "blob:", "javascript:")):
        return ""
    if value.startswith("//"):
        value = f"https:{value}"
    return urljoin(base_url, value)


def _image_key(url: str) -> str:
    parsed = urlsplit(url)
    return f"{parsed.netloc.lower()}{parsed.path}"


def _image_score(url: str) -> int:
    widths = [int(value) for value in re.findall(r"[?&]w=(\d+)", url)]
    return max(widths, default=len(url))


def _prefer_vendor_cdn(url: str, page_url: str) -> str:
    """Route blocked Shopify media through the same vendor host when possible."""
    parsed = urlsplit(url)
    page_host = urlsplit(page_url).netloc
    if parsed.netloc.lower() != "cdn.shopify.com" or "/files/" not in parsed.path:
        return url
    filename = parsed.path.rsplit("/", 1)[-1]
    query = f"?{parsed.query}" if parsed.query else ""
    return f"https://{page_host}/cdn/shop/files/{filename}{query}"


def _page_title(page_html: str) -> str:
    match = re.search(r"<title[^>]*>(.*?)</title>", page_html, flags=re.I | re.S)
    if not match:
        return ""
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", match.group(1))).split())


def _srcset_choice(value: str) -> str:
    parts = [part.strip() for part in value.split(",") if part.strip()]
    if not parts:
        return ""
    best = parts[-1]
    best_width = -1
    for part in parts:
        fields = part.split()
        width = 0
        if len(fields) > 1 and fields[1].endswith("w"):
            try:
                width = int(fields[1][:-1])
            except ValueError:
                width = 0
        if width >= best_width:
            best_width = width
            best = part
    return best.split()[0]


def _extract_image_urls(page_html: str, page_url: str) -> list[str]:
    candidates: list[str] = []
    for tag in re.findall(r"<(?:img|source)\b[^>]*>", page_html, flags=re.I):
        attrs = {
            key.lower(): value
            for key, value in re.findall(
                r'([\w:-]+)\s*=\s*["\']([^"\']*)["\']', tag
            )
        }
        for key in ("srcset", "data-srcset"):
            if attrs.get(key):
                candidates.append(_normalize_url(page_url, _srcset_choice(attrs[key])))
        for key in ("src", "data-src", "data-original", "data-lazy-src", "poster"):
            if attrs.get(key):
                candidates.append(_normalize_url(page_url, attrs[key]))
    for meta_tag in re.findall(r"<meta\b[^>]*>", page_html, flags=re.I):
        attrs = {
            key.lower(): value
            for key, value in re.findall(
                r'([\w:-]+)\s*=\s*["\']([^"\']*)["\']', meta_tag
            )
        }
        if attrs.get("property") in {"og:image", "og:image:secure_url"}:
            candidates.append(_normalize_url(page_url, attrs.get("content", "")))

    decoded = html.unescape(html.unescape(page_html)).replace("\\/", "/")
    decoded = decoded.replace("\\u002F", "/").replace("\\u003A", ":")
    for match in re.finditer(
        r'(?:https?:)?//[^"\'<>\s]+?\.(?:jpe?g|png|webp|gif)(?:\?[^"\'<>\s]*)?',
        decoded,
        flags=re.I,
    ):
        candidates.append(_normalize_url(page_url, match.group(0)))

    selected: dict[str, str] = {}
    for raw_url in candidates:
        url = _normalize_url(page_url, raw_url)
        parsed = urlsplit(url)
        path = parsed.path.lower()
        if parsed.scheme not in {"http", "https"}:
            continue
        if path.endswith(".svg") or any(
            marker in path for marker in ("favicon", "sprite", "placeholder")
        ):
            continue
        key = _image_key(url)
        if key not in selected or _image_score(url) > _image_score(selected[key]):
            selected[key] = _prefer_vendor_cdn(url, page_url)
    return list(selected.values())


def _extract_links(page_html: str, page_url: str, pattern: re.Pattern[str], host: str) -> list[str]:
    links: list[str] = []
    seen: set[str] = set()
    for href in re.findall(r'<a\b[^>]+href\s*=\s*["\']([^"\']+)', page_html, flags=re.I):
        url = _normalize_url(page_url, href).split("#", 1)[0]
        parsed = urlsplit(url)
        if parsed.netloc.lower().removeprefix("www.") != host.removeprefix("www."):
            continue
        if url in seen or not pattern.search(parsed.path):
            continue
        seen.add(url)
        links.append(url)
    return links


def _discover_pages(
    site: VendorSite,
    max_pages: int,
    timeout: float,
) -> tuple[list[str], list[str]]:
    host = urlsplit(site.seeds[0]).netloc.lower()
    page_pattern = re.compile(site.page_pattern, flags=re.I)
    pages = list(site.seeds)
    seen = set(pages)
    failures: list[str] = []

    if site.sitemap:
        try:
            response = requests.get(
                site.sitemap,
                headers={"User-Agent": USER_AGENT},
                timeout=timeout,
            )
            response.raise_for_status()
            for url in re.findall(r"<loc>(.*?)</loc>", response.text):
                url = html.unescape(url.strip())
                parsed = urlsplit(url)
                if parsed.netloc.lower() == host and page_pattern.search(parsed.path):
                    if url not in seen:
                        seen.add(url)
                        pages.append(url)
        except requests.RequestException as exc:
            failures.append(f"{site.key} sitemap: {exc}")

    requested = 0
    for page_url in list(pages):
        if len(pages) >= max_pages or requested >= max_pages:
            break
        try:
            response = requests.get(
                page_url,
                headers={"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.8,zh-CN;q=0.7"},
                timeout=timeout,
            )
            response.raise_for_status()
            requested += 1
            for link in _extract_links(response.text, page_url, page_pattern, host):
                if link not in seen:
                    seen.add(link)
                    pages.append(link)
            time.sleep(0.15)
        except requests.RequestException as exc:
            failures.append(f"{site.key} {page_url}: {exc}")
    return pages[:max_pages], failures


def discover_vendor_candidates(
    vendor: str,
    max_pages: int,
    max_images: int,
    timeout: float,
) -> tuple[list[ImageCandidate], list[str], list[str]]:
    site = VENDOR_SITES[vendor]
    pages, failures = _discover_pages(site, max_pages, timeout)
    candidates: list[ImageCandidate] = []
    seen_images: set[str] = set()
    visited_pages: list[str] = []
    for page_index, page_url in enumerate(pages):
        try:
            response = requests.get(
                page_url,
                headers={"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.8,zh-CN;q=0.7"},
                timeout=timeout,
            )
            response.raise_for_status()
            visited_pages.append(page_url)
            title = _page_title(response.text)
            remaining_quota = max(1, max_images - len(candidates))
            page_quota = min(remaining_quota, max(6, max_images // max(1, len(pages))))
            page_start = len(candidates)
            for image_url in _extract_image_urls(response.text, page_url):
                if image_url in seen_images:
                    continue
                seen_images.add(image_url)
                candidates.append(
                    ImageCandidate(
                        image_url=image_url,
                        provider=site.key,
                        query=f"vendor:{site.name}",
                        group="target",
                        title=title,
                        description=f"{site.name} official website product image",
                        page_url=page_url,
                        extra={"vendor": site.name},
                    )
                )
                if len(candidates) - page_start >= page_quota:
                    break
            if len(candidates) >= max_images:
                return candidates, visited_pages, failures
        except requests.RequestException as exc:
            failures.append(f"{site.key} page {page_url}: {exc}")
    return candidates, visited_pages, failures


def crawl_vendors(
    vendors: Iterable[str],
    output_dir: Path,
    max_pages: int,
    max_images_per_vendor: int,
    max_images: int | None,
    workers: int,
    timeout: float,
    retries: int,
    max_bytes: int,
) -> int:
    output_dir = output_dir.resolve()
    manifest = Manifest(output_dir / "manifest.jsonl", output_dir / "failures.jsonl")
    known_candidates = manifest.known_candidates()
    manifest_stats = _read_manifest_stats(manifest.manifest_path)
    unique_hashes = manifest_stats["hashes"]
    assert isinstance(unique_hashes, set)

    all_candidates: list[ImageCandidate] = []
    searched_now: set[tuple[str, str]] = set()
    pages_by_vendor: Counter[str] = Counter()
    total_failures = 0
    for vendor in vendors:
        print(f"发现官网页面和图片: {VENDOR_SITES[vendor].name}")
        candidates, pages, failures = discover_vendor_candidates(
            vendor,
            max_pages,
            max_images_per_vendor,
            timeout,
        )
        pages_by_vendor[vendor] = len(pages)
        total_failures += len(failures)
        for failure in failures:
            manifest.append_failure(
                {
                    "type": "vendor_page",
                    "vendor": vendor,
                    "error": failure,
                    "failed_at": datetime.now(timezone.utc).isoformat(),
                }
            )
        accepted = 0
        for candidate in candidates:
            if candidate.identity in known_candidates or candidate.identity in searched_now:
                continue
            searched_now.add(candidate.identity)
            all_candidates.append(candidate)
            accepted += 1
        print(
            f"  {VENDOR_SITES[vendor].name}: {len(pages)} 个页面，"
            f"{len(candidates)} 个图片候选，新增 {accepted}"
        )

    if max_images is not None:
        all_candidates = all_candidates[:max_images]
    counts: Counter[str] = Counter()
    by_provider: Counter[str] = Counter()
    if all_candidates:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(
                    _download_candidate,
                    candidate,
                    output_dir / "images",
                    lambda text: re.sub(r"[^0-9A-Za-z_-]+", "-", text).strip("-")[:80]
                    or "vendor",
                    timeout,
                    retries,
                    max_bytes,
                ): candidate
                for candidate in all_candidates
            }
            completed = 0
            for future in as_completed(futures):
                completed += 1
                try:
                    result = future.result()
                except Exception as exc:
                    candidate = futures[future]
                    from image_data_builder.crawler import DownloadResult

                    result = DownloadResult("failed", candidate, error=str(exc))
                counts[result.status] += 1
                if result.status == "saved" and result.sha256 not in unique_hashes:
                    unique_hashes.add(result.sha256)
                    manifest.append(_manifest_row(result, output_dir))
                    by_provider[result.candidate.provider] += 1
                    print(f"[{completed}/{len(all_candidates)}] 保存 {result.local_path}")
                elif result.status == "saved":
                    Path(result.local_path).unlink(missing_ok=True)
                    counts["saved"] -= 1
                    counts["duplicate_file"] += 1
                elif result.status in {"failed", "skip"}:
                    manifest.append_failure(
                        {
                            "type": "vendor_download",
                            "provider": result.candidate.provider,
                            "image_url": result.candidate.image_url,
                            "page_url": result.candidate.page_url,
                            "error": result.error,
                            "failed_at": datetime.now(timezone.utc).isoformat(),
                        }
                    )

    final_stats = _read_manifest_stats(manifest.manifest_path)
    summary = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "vendors": list(vendors),
        "pages_by_vendor": dict(pages_by_vendor),
        "discovered_candidates": len(all_candidates),
        "saved_this_run": counts["saved"],
        "duplicate_this_run": counts["duplicate_file"],
        "failed_this_run": counts["failed"],
        "page_failures_this_run": total_failures,
        "saved_by_vendor": dict(by_provider),
        "unique_images_in_manifest": len(unique_hashes),
        "images_by_vendor_in_manifest": dict(final_stats["providers"]),
        "total_manifest_rows": final_stats["rows"],
        "output_dir": str(output_dir),
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"\n官网采集完成。新增 {counts['saved']} 张，重复 {counts['duplicate_file']} 张，"
        f"失败 {counts['failed']} 张。\n输出目录: {output_dir}"
    )
    return 0 if counts["failed"] == 0 and total_failures == 0 else 1

