"""Utilitas geospasial untuk memvalidasi batas wilayah Kelurahan Sarijadi dan Sukarasa."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

DEFAULT_GEOJSON_PATH = Path(__file__).resolve().parent.parent / "data" / "wilayah_sarijadi_sukarasa.geojson"


@lru_cache(maxsize=4)
def load_region_boundaries(geojson_path: str | Path = DEFAULT_GEOJSON_PATH) -> dict[str, dict[str, Any]]:
    """Memuat batas poligon administratif Sarijadi dan Sukarasa dari file GeoJSON."""
    path = Path(geojson_path)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    boundaries: dict[str, dict[str, Any]] = {}
    for feature in data.get("features", []):
        props = feature.get("properties", {})
        wilayah = props.get("wilayah")
        if wilayah:
            boundaries[wilayah] = {
                "bbox": props.get("boundingbox"),
                "geometry": feature.get("geometry", {}),
            }
    return boundaries


def _point_in_ring(lat: float, lng: float, ring: list[list[float]]) -> bool:
    """Memeriksa apakah titik (lat, lng) berada di dalam cincin poligon [lng, lat]."""
    inside = False
    n = len(ring)
    if n < 3:
        return False

    j = n - 1
    for i in range(n):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        if ((yi > lat) != (yj > lat)) and (
            lng < (xj - xi) * (lat - yi) / ((yj - yi) or 1e-15) + xi
        ):
            inside = not inside
        j = i
    return inside


def _point_in_polygon_coords(lat: float, lng: float, rings: list[list[list[float]]]) -> bool:
    """Memeriksa kontainmen pada poligon GeoJSON (outer ring minus hole rings)."""
    if not rings or not _point_in_ring(lat, lng, rings[0]):
        return False
    return not any(_point_in_ring(lat, lng, hole) for hole in rings[1:])


def point_in_geometry(lat: float, lng: float, geometry: dict[str, Any]) -> bool:
    """Memeriksa apakah koordinat berada di dalam geometri GeoJSON Polygon/MultiPolygon."""
    geom_type = geometry.get("type")
    coords = geometry.get("coordinates", [])
    if geom_type == "Polygon":
        return _point_in_polygon_coords(lat, lng, coords)
    if geom_type == "MultiPolygon":
        return any(_point_in_polygon_coords(lat, lng, poly) for poly in coords)
    return False


def classify_wilayah(
    lat: Optional[float],
    lng: Optional[float],
    boundaries: Optional[dict[str, dict[str, Any]]] = None,
) -> Optional[str]:
    """Menentukan apakah titik berada di Kelurahan Sarijadi, Sukarasa, atau di luar keduanya."""
    if lat is None or lng is None:
        return None

    regions = boundaries if boundaries is not None else load_region_boundaries()
    for wilayah in ("Sarijadi", "Sukarasa"):
        region = regions.get(wilayah)
        if not region:
            continue
        bbox = region.get("bbox")
        if bbox and len(bbox) == 4:
            min_lat, max_lat, min_lng, max_lng = bbox
            if not (min_lat <= lat <= max_lat and min_lng <= lng <= max_lng):
                continue
        if point_in_geometry(lat, lng, region.get("geometry", {})):
            return wilayah
    return None


def generate_interior_grid(
    wilayah: str,
    rows: int = 4,
    cols: int = 3,
    boundaries: Optional[dict[str, dict[str, Any]]] = None,
) -> list[tuple[float, float]]:
    """Menghasilkan titik grid koordinat yang berada di dalam poligon kelurahan target."""
    regions = boundaries if boundaries is not None else load_region_boundaries()
    region = regions.get(wilayah)
    if not region:
        return []
    bbox = region.get("bbox")
    if not bbox or len(bbox) != 4:
        return []

    min_lat, max_lat, min_lng, max_lng = bbox
    points: list[tuple[float, float]] = []
    for r in range(rows):
        for c in range(cols):
            lat = min_lat + (max_lat - min_lat) * (r + 0.5) / rows
            lng = min_lng + (max_lng - min_lng) * (c + 0.5) / cols
            if point_in_geometry(lat, lng, region.get("geometry", {})):
                points.append((round(lat, 5), round(lng, 5)))
    return points
