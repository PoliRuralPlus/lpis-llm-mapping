"""Task 1 mapping language: target fields, execution and plausibility checks.

A mapping assigns each target field an entry
    {"attributes": [<source attribute names>], "transform": <transform>}
(plus "value" for transform "constant").

Transforms
    identity        value of the single attribute, unchanged
    concat          attributes joined with ":" (composite identifier)
    feature_id      the GeoJSON feature id (no attribute)
    m2_to_ha        value of the attribute divided by 10,000
    from_geometry   area computed from the polygon (no attribute)
    constant        a fixed value (campaign_year taken from a layer name)
    not_available   the source does not provide this field
"""

from __future__ import annotations

from typing import Any

from common import geometry_area_ha, median

TARGET_FIELDS: dict[str, str] = {
    "parcel_id": "Unique identifier of the parcel within the dataset.",
    "area_ha": "Parcel area in hectares.",
    "crop_or_land_use": "Declared crop or land-use class (code or label) as published.",
    "campaign_year": "Campaign or reference year of the record.",
}

TRANSFORMS: dict[str, set[str]] = {
    "parcel_id": {"identity", "concat", "feature_id", "not_available"},
    "area_ha": {"identity", "m2_to_ha", "from_geometry", "not_available"},
    "crop_or_land_use": {"identity", "not_available"},
    "campaign_year": {"identity", "constant", "not_available"},
}

NO_ATTRIBUTE_TRANSFORMS = {"feature_id", "from_geometry", "constant", "not_available"}


def normalise_entry(entry: Any) -> dict:
    """Coerce a model-produced entry into {attributes, transform, value?}."""
    if not isinstance(entry, dict):
        return {"attributes": [], "transform": "not_available"}
    attrs = entry.get("attributes", entry.get("attribute", []))
    if isinstance(attrs, str):
        attrs = [attrs] if attrs else []
    attrs = [str(a) for a in (attrs or []) if a not in (None, "")]
    transform = str(entry.get("transform", "identity")).strip().lower()
    out = {"attributes": attrs, "transform": transform}
    if "value" in entry:
        out["value"] = entry["value"]
    return out


def normalise_mapping(raw: Any) -> dict:
    raw = raw.get("mapping", raw) if isinstance(raw, dict) else {}
    return {field: normalise_entry(raw.get(field)) for field in TARGET_FIELDS}


def validate_mapping(mapping: dict, attribute_names: set[str]) -> list[str]:
    """Structural problems: unknown transform or attribute, wrong arity."""
    problems = []
    for field, entry in mapping.items():
        t = entry["transform"]
        if t not in TRANSFORMS[field]:
            problems.append(f"{field}: transform '{t}' is not allowed")
            continue
        missing = [a for a in entry["attributes"] if a not in attribute_names]
        if missing:
            problems.append(f"{field}: attributes not in the data: {missing}")
        if t in NO_ATTRIBUTE_TRANSFORMS and entry["attributes"]:
            problems.append(f"{field}: transform '{t}' takes no attributes")
        if t in {"identity", "m2_to_ha"} and len(entry["attributes"]) != 1:
            problems.append(f"{field}: transform '{t}' needs exactly one attribute")
        if t == "concat" and len(entry["attributes"]) < 2:
            problems.append(f"{field}: concat needs at least two attributes")
    return problems


def _to_float(value: Any) -> float | None:
    try:
        return float(str(value).replace(",", "."))
    except (TypeError, ValueError):
        return None


def apply_entry(field: str, entry: dict, feature: dict, bbox=None) -> Any:
    props = feature.get("properties") or {}
    t = entry["transform"]
    attrs = entry["attributes"]
    if t == "not_available":
        return None
    if t == "feature_id":
        return feature.get("id")
    if t == "constant":
        return entry.get("value")
    if t == "from_geometry":
        return geometry_area_ha(feature.get("geometry"), bbox)
    if t == "concat":
        return ":".join(str(props.get(a, "")) for a in attrs)
    value = props.get(attrs[0]) if attrs else None
    if t == "m2_to_ha":
        number = _to_float(value)
        return None if number is None else number / 10_000.0
    if field == "area_ha":
        return _to_float(value)
    return value


def execute(mapping: dict, features: list[dict], bbox=None) -> list[dict]:
    rows = []
    for feat in features:
        row = {}
        for field, entry in mapping.items():
            try:
                row[field] = apply_entry(field, entry, feat, bbox)
            except Exception:  # noqa: BLE001 - a broken mapping yields None
                row[field] = None
        row["_geometry_area_ha"] = geometry_area_ha(feat.get("geometry"), bbox)
        rows.append(row)
    return rows


def plausibility_checks(mapping: dict, rows: list[dict]) -> list[str]:
    """Checks the agentic loop uses as feedback. Returns failed-check messages."""
    failures: list[str] = []
    n = len(rows)
    if n == 0:
        return ["no sample features to check against"]

    if mapping["parcel_id"]["transform"] != "not_available":
        ids = [r["parcel_id"] for r in rows]
        empty = sum(1 for v in ids if v in (None, "", "None"))
        unique = len({v for v in ids if v not in (None, "", "None")})
        if empty:
            failures.append(f"parcel_id is empty for {empty} of {n} features")
        if unique < 0.95 * (n - empty):
            failures.append(
                f"parcel_id is not unique: {unique} distinct values for {n - empty} features"
            )

    if mapping["area_ha"]["transform"] not in {"not_available", "from_geometry"}:
        ratios = []
        for r in rows:
            mapped, geom = r["area_ha"], r["_geometry_area_ha"]
            if mapped is not None and geom:
                ratios.append(mapped / geom)
        med = median(ratios)
        if med is None:
            failures.append("area_ha produced no numeric values")
        elif not 0.7 <= med <= 1.4:
            failures.append(
                f"area_ha differs from the polygon area: median ratio mapped/geometry = {med:.4g} "
                "(about 10000 suggests square metres, about 0.0001 the reverse)"
            )

    if mapping["crop_or_land_use"]["transform"] != "not_available":
        filled = sum(1 for r in rows if r["crop_or_land_use"] not in (None, ""))
        if filled < 0.5 * n:
            failures.append(f"crop_or_land_use is empty for {n - filled} of {n} features")

    if mapping["campaign_year"]["transform"] != "not_available":
        years = [_to_float(str(r["campaign_year"])[:4]) for r in rows if r["campaign_year"] is not None]
        if not years or any(y is None or not 2000 <= y <= 2030 for y in years):
            failures.append("campaign_year does not look like a year between 2000 and 2030")
    return failures


# ── Prompt material ───────────────────────────────────────────────────────────

def sample_properties(features: list[dict], k: int) -> list[dict]:
    out = []
    for feat in features[:k]:
        geom = feat.get("geometry") or {}
        out.append({
            "feature_id": feat.get("id"),
            "geometry_type": geom.get("type"),
            "properties": feat.get("properties") or {},
        })
    return out


def attribute_names(features: list[dict]) -> set[str]:
    names: set[str] = set()
    for feat in features:
        names.update((feat.get("properties") or {}).keys())
    return names


# ── Field-level checks and identifier persistence (method "agent2") ───────────

def failures_by_field(messages: list[str]) -> dict[str, list[str]]:
    """Group check messages by the target field they start with."""
    out: dict[str, list[str]] = {}
    for msg in messages:
        field = next((f for f in TARGET_FIELDS if msg.startswith(f)), "_general")
        out.setdefault(field, []).append(msg)
    return out


def _outer_rings(geometry: dict | None) -> list[list]:
    if not geometry:
        return []
    coords = geometry.get("coordinates") or []
    if geometry.get("type") == "Polygon":
        return [coords[0]] if coords else []
    if geometry.get("type") == "MultiPolygon":
        return [poly[0] for poly in coords if poly]
    return []


def _ring_centroid(ring: list) -> tuple[float, float] | None:
    """Area-weighted centroid of a ring in its own coordinates (planar)."""
    a = cx = cy = 0.0
    for i in range(len(ring) - 1):
        x0, y0 = ring[i][0], ring[i][1]
        x1, y1 = ring[i + 1][0], ring[i + 1][1]
        cross = x0 * y1 - x1 * y0
        a += cross
        cx += (x0 + x1) * cross
        cy += (y0 + y1) * cross
    if abs(a) < 1e-18:
        return None
    return cx / (3 * a), cy / (3 * a)


def _point_in_ring(x: float, y: float, ring: list) -> bool:
    inside = False
    j = len(ring) - 1
    for i in range(len(ring)):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi + 1e-300) + xi:
            inside = not inside
        j = i
    return inside


def _centroid(geometry: dict | None) -> tuple[float, float] | None:
    rings = _outer_rings(geometry)
    if not rings:
        return None
    biggest = max(rings, key=lambda r: abs(_ring_centroid_area(r)))
    return _ring_centroid(biggest)


def _ring_centroid_area(ring: list) -> float:
    return sum(ring[i][0] * ring[i + 1][1] - ring[i + 1][0] * ring[i][1]
               for i in range(len(ring) - 1)) / 2.0


def match_parcels(current: list[dict], previous: list[dict], bbox=None,
                  area_tolerance: float = 0.2) -> list[tuple[dict, dict]]:
    """Pair features of two campaigns that describe the same parcel.

    A current feature matches a previous one when its centroid lies inside the
    previous polygon and both areas differ by at most ``area_tolerance``.
    Both campaigns come from the same service, so their axis order agrees.
    """
    prev = [(f, _outer_rings(f.get("geometry")), geometry_area_ha(f.get("geometry"), bbox),
             _centroid(f.get("geometry"))) for f in previous]
    pairs = []
    for feat in current:
        c = _centroid(feat.get("geometry"))
        area = geometry_area_ha(feat.get("geometry"), bbox)
        if c is None or not area:
            continue
        best, best_d = None, None
        for pf, rings, parea, pc in prev:
            if not parea or pc is None or abs(parea - area) / area > area_tolerance:
                continue
            if any(_point_in_ring(c[0], c[1], r) for r in rings):
                d = (pc[0] - c[0]) ** 2 + (pc[1] - c[1]) ** 2
                if best_d is None or d < best_d:
                    best, best_d = pf, d
        if best is not None:
            pairs.append((feat, best))
    return pairs


MIN_MATCHED_PARCELS = 5
MIN_PERSISTENCE = 0.5


def identifier_persistence(mapping: dict, current: list[dict], previous: list[dict] | None,
                           bbox=None) -> dict:
    """Does the mapped parcel_id stay the same for the same parcel across campaigns?

    status: not_applicable | no_previous_campaign | too_few_matches |
            persistent | not_persistent
    """
    entry = mapping["parcel_id"]
    if entry["transform"] == "not_available":
        return {"status": "not_applicable"}
    if not previous:
        return {"status": "no_previous_campaign"}
    pairs = match_parcels(current, previous, bbox)
    if len(pairs) < MIN_MATCHED_PARCELS:
        return {"status": "too_few_matches", "matched": len(pairs)}
    same = 0
    examples = []
    for cur, prev in pairs:
        a = apply_entry("parcel_id", entry, cur, bbox)
        b = apply_entry("parcel_id", entry, prev, bbox)
        if a not in (None, "") and str(a) == str(b):
            same += 1
        elif len(examples) < 3:
            examples.append(f"{a} -> {b}")
    rate = same / len(pairs)
    return {
        "status": "persistent" if rate >= MIN_PERSISTENCE else "not_persistent",
        "matched": len(pairs), "same": same, "rate": round(rate, 3), "examples": examples,
    }


def persistence_message(result: dict) -> str | None:
    if result.get("status") != "not_persistent":
        return None
    return (
        f"parcel_id is not persistent across campaign years: of {result['matched']} parcels "
        f"matched by geometry in the previous campaign, only {result['same']} keep the same "
        f"value (examples current -> previous: {'; '.join(result['examples'])})"
    )
