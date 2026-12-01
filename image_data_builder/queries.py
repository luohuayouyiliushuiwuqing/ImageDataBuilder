"""Curated image-search queries for drone detection datasets."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class QuerySpec:
    query: str
    group: str


_TARGET_QUERIES = (
    "drone in flight photo",
    "drone flying against blue sky",
    "drone silhouette sunset sky",
    "quadcopter drone flying",
    "small quadcopter against clouds",
    "UAV airborne photography",
    "fixed wing UAV in flight",
    "VTOL UAV flying",
    "FPV drone in flight",
    "racing drone flying",
    "cinewhoop drone flying",
    "camera drone hovering",
    "mini drone in the sky",
    "toy drone in flight",
    "DJI drone airborne",
    "consumer drone product photo",
    "drone with camera close up",
    "drone propellers close up",
    "military reconnaissance drone",
    "loitering munition drone",
    "drone swarm in sky",
    "search and rescue drone",
    "police drone in flight",
    "agricultural spraying drone",
    "delivery drone flying",
    "drone flying above trees",
    "drone flying above water",
    "drone flying above city",
    "drone at far distance in sky",
    "small drone against overcast sky",
    "无人机 飞行",
    "小型 四旋翼 无人机",
    "大疆 无人机 空中",
    "穿越机 飞行",
    "固定翼 无人机",
    "军用 无人机 飞行",
    "无人机 天空 远距离",
    "无人机 剪影",
)

_SIMILAR_QUERIES = (
    "drone like object flying sky",
    "UAV shaped kite flying",
    "model airplane in flight sky",
    "radio controlled airplane flying",
    "toy helicopter flying outdoors",
    "eVTOL air taxi flying",
    "autonomous aerial vehicle concept",
    "robotic flying vehicle concept",
    "ornithopter in flight",
    "drone landing on ground",
    "drone takeoff close up",
    "drone attached camera gimbal",
    "无人机 模型 飞行",
    "遥控飞机 飞行",
)

_DISTRACTOR_QUERIES = (
    "small bird silhouette against sky",
    "bird flock distant sky",
    "kite flying against clouds",
    "helicopter distant in sky",
    "airplane small in distance sky",
    "balloon floating in sky",
    "insect flying macro sky background",
    "flying debris in cloudy sky",
    "street light silhouette sky",
    "power line insulator silhouette sky",
    "birds flying near drone",
    "unidentified flying object in sky",
    "sky clouds only photo",
    "飞鸟 天空 剪影",
    "风筝 天空 飞行",
    "远处 直升机 天空",
)


QUERY_SPECS: tuple[QuerySpec, ...] = tuple(
    [QuerySpec(query, "target") for query in _TARGET_QUERIES]
    + [QuerySpec(query, "similar") for query in _SIMILAR_QUERIES]
    + [QuerySpec(query, "distractor") for query in _DISTRACTOR_QUERIES]
)


def group_counts() -> dict[str, int]:
    return dict(Counter(spec.group for spec in QUERY_SPECS))


def select_queries(
    groups: list[str] | None = None,
    query_text: str | None = None,
    limit: int | None = None,
) -> list[QuerySpec]:
    selected_groups = set(groups or group_counts())
    needle = (query_text or "").strip().casefold()
    specs = [
        spec
        for spec in QUERY_SPECS
        if spec.group in selected_groups
        and (not needle or needle in spec.query.casefold())
    ]
    if limit is not None:
        specs = specs[:limit]
    return specs

