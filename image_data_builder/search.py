"""Network providers used to discover candidate images."""

from __future__ import annotations

import html
import json
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

import requests


USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
WIKIMEDIA_USER_AGENT = (
    "ImageDataBuilder/0.1 "
    "(https://github.com/luohuayouyiliushuiwuqing/ImageDataBuilder; "
    "dataset collection)"
)


@dataclass(slots=True)
class ImageCandidate:
    image_url: str
    provider: str
    query: str
    group: str
    title: str = ""
    description: str = ""
    page_url: str = ""
    thumbnail_url: str = ""
    width: int | None = None
    height: int | None = None
    license: str = ""
    creator: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def identity(self) -> tuple[str, str]:
        return self.provider, self.image_url


def _valid_http_url(value: object) -> str:
    if not isinstance(value, str):
        return ""
    value = value.strip()
    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return ""
    return value


def _metadata_value(value: object) -> str:
    if isinstance(value, dict):
        value = value.get("value", "")
    if isinstance(value, str):
        return " ".join(value.split())
    return ""


def search_bing(
    query: str,
    group: str,
    max_results: int,
    timeout: float,
) -> list[ImageCandidate]:
    """Search Bing Images and extract the original image metadata."""
    response = requests.get(
        "https://www.bing.com/images/search",
        params={
            "q": query,
            "form": "HDRSC2",
            "first": 1,
            "adlt": "strict",
            "setlang": "en-us",
        },
        headers={
            "User-Agent": USER_AGENT,
            "Accept-Language": "en-US,en;q=0.9,zh-CN;q=0.7",
        },
        timeout=timeout,
    )
    response.raise_for_status()

    import re

    raw_items = re.findall(
        r'<a[^>]+class="[^"]*iusc[^"]*"[^>]+m="([^"]+)"',
        response.text,
    )
    candidates: list[ImageCandidate] = []
    for raw_item in raw_items:
        try:
            item = json.loads(html.unescape(raw_item))
        except (json.JSONDecodeError, TypeError):
            continue
        image_url = _valid_http_url(item.get("murl"))
        if not image_url:
            continue
        candidates.append(
            ImageCandidate(
                image_url=image_url,
                provider="bing",
                query=query,
                group=group,
                title=_metadata_value(item.get("t")),
                description=_metadata_value(item.get("desc")),
                page_url=_valid_http_url(item.get("purl")),
                thumbnail_url=_valid_http_url(item.get("turl")),
                extra={"bing_media_id": _metadata_value(item.get("mid"))},
            )
        )
        if len(candidates) >= max_results:
            break
    return candidates


def search_wikimedia(
    query: str,
    group: str,
    max_results: int,
    timeout: float,
) -> list[ImageCandidate]:
    """Search Wikimedia Commons for files with reusable metadata."""
    response = requests.get(
        "https://commons.wikimedia.org/w/api.php",
        params={
            "action": "query",
            "generator": "search",
            "gsrsearch": query,
            "gsrnamespace": 6,
            "gsrlimit": min(max_results, 50),
            "prop": "imageinfo",
            "iiprop": "url|mime|size|extmetadata",
            "iiurlwidth": 1280,
            "format": "json",
            "formatversion": 2,
        },
        headers={"User-Agent": WIKIMEDIA_USER_AGENT},
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()

    candidates: list[ImageCandidate] = []
    for page in payload.get("query", {}).get("pages", []):
        image_info = (page.get("imageinfo") or [{}])[0]
        original_url = _valid_http_url(image_info.get("url"))
        thumbnail_url = _valid_http_url(image_info.get("thumburl"))
        image_url = thumbnail_url or original_url
        mime = str(image_info.get("mime", ""))
        if not image_url or not original_url or not mime.startswith("image/"):
            continue
        metadata = image_info.get("extmetadata") or {}
        candidates.append(
            ImageCandidate(
                image_url=image_url,
                provider="wikimedia",
                query=query,
                group=group,
                title=_metadata_value(page.get("title")),
                description=_metadata_value(metadata.get("ImageDescription")),
                page_url=_valid_http_url(image_info.get("descriptionurl")),
                thumbnail_url=thumbnail_url,
                width=image_info.get("width"),
                height=image_info.get("height"),
                license=_metadata_value(metadata.get("LicenseShortName")),
                creator=_metadata_value(metadata.get("Artist")),
                extra={"mime": mime, "original_image_url": original_url},
            )
        )
        if len(candidates) >= max_results:
            break
    return candidates


def _decode_js_json(text: str, marker: str) -> dict[str, Any]:
    start = text.find(marker)
    if start < 0:
        raise ValueError(f"页面缺少数据标记: {marker}")
    start += len(marker)
    payload, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(payload, dict):
        raise ValueError("页面数据格式不是对象")
    return payload


def search_sogou(
    query: str,
    group: str,
    max_results: int,
    timeout: float,
) -> list[ImageCandidate]:
    """Search Sogou Images, which is useful for Chinese queries."""
    response = requests.get(
        "https://pic.sogou.com/pics",
        params={"query": query, "ie": "utf8"},
        headers={
            "User-Agent": USER_AGENT,
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.6",
        },
        timeout=timeout,
    )
    response.raise_for_status()
    payload = _decode_js_json(response.text, "window.__INITIAL_STATE__=")
    search_list = payload.get("searchList", {})
    raw_items = search_list.get("searchList", []) if isinstance(search_list, dict) else []

    candidates: list[ImageCandidate] = []
    if not isinstance(raw_items, list):
        return candidates
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        image_url = _valid_http_url(item.get("oriPicUrl"))
        if not image_url:
            image_url = _valid_http_url(item.get("thumbUrl"))
        if not image_url:
            continue
        candidates.append(
            ImageCandidate(
                image_url=image_url,
                provider="sogou",
                query=query,
                group=group,
                title=_metadata_value(item.get("title")),
                description=_metadata_value(item.get("content_major")),
                page_url=_valid_http_url(item.get("url")),
                thumbnail_url=_valid_http_url(item.get("thumbUrl")),
                width=item.get("width"),
                height=item.get("height"),
                extra={"site": _metadata_value(item.get("ch_site_name"))},
            )
        )
        if len(candidates) >= max_results:
            break
    return candidates


def search_google(
    query: str,
    group: str,
    max_results: int,
    timeout: float,
) -> list[ImageCandidate]:
    """Search Google Images from the public result page when reachable."""
    response = requests.get(
        "https://www.google.com/search",
        params={"tbm": "isch", "q": query, "safe": "active"},
        headers={
            "User-Agent": USER_AGENT,
            "Accept-Language": "en-US,en;q=0.9,zh-CN;q=0.6",
        },
        timeout=timeout,
    )
    response.raise_for_status()
    decoded = (
        response.text.replace("\\u003d", "=")
        .replace("\\u0026", "&")
        .replace("\\/", "/")
    )
    url_pattern = re.compile(
        r"https?://[^\"'\\\s<>]+?\.(?:jpe?g|png|webp|gif)(?:\?[^\"'\\\s<>]*)?",
        re.IGNORECASE,
    )
    candidates: list[ImageCandidate] = []
    seen: set[str] = set()
    for match in url_pattern.finditer(decoded):
        image_url = _valid_http_url(html.unescape(match.group(0)))
        if not image_url or image_url in seen:
            continue
        seen.add(image_url)
        candidates.append(
            ImageCandidate(
                image_url=image_url,
                provider="google",
                query=query,
                group=group,
            )
        )
        if len(candidates) >= max_results:
            break
    return candidates


def search(
    query: str,
    group: str,
    source: str,
    max_results: int,
    timeout: float,
) -> list[ImageCandidate]:
    provider_functions = {
        "bing": search_bing,
        "google": search_google,
        "sogou": search_sogou,
        "wikimedia": search_wikimedia,
    }
    providers = (
        ["bing", "sogou", "google", "wikimedia"]
        if source == "all"
        else [part.strip() for part in source.split(",") if part.strip()]
    )
    unknown = [provider for provider in providers if provider not in provider_functions]
    if unknown:
        raise ValueError(f"未知来源: {', '.join(unknown)}")
    candidates: list[ImageCandidate] = []
    failures: list[str] = []
    for provider_index, provider in enumerate(providers):
        try:
            provider_results = provider_functions[provider](
                query, group, max_results, timeout
            )
            candidates.extend(provider_results)
        except (requests.RequestException, ValueError) as exc:
            failures.append(f"{provider}: {exc}")
        if provider_index + 1 < len(providers):
            time.sleep(random.uniform(0.15, 0.35))
    if not candidates and failures:
        raise RuntimeError("; ".join(failures))
    return candidates

