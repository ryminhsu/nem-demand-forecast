"""Build a small GeoJSON of Australian states tagged with NEM region codes.

Source: Natural Earth 1:50m admin-1 boundaries (public domain).
ACT and Jervis Bay are merged into NSW1, as in the NEM.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGION = {
    "New South Wales": "NSW1", "Australian Capital Territory": "NSW1", "Jervis Bay Territory": "NSW1",
    "Queensland": "QLD1", "Victoria": "VIC1", "South Australia": "SA1", "Tasmania": "TAS1",
    "Western Australia": "WA", "Northern Territory": "NT",
}


def simplify(ring):
    pts = []
    for x, y in ring:
        q = [round(x, 2), round(y, 2)]
        if not pts or q != pts[-1]:
            pts.append(q)
    if pts[0] != pts[-1]:
        pts.append(pts[0])
    return pts if len(pts) >= 4 else None


def polys(geom):
    return geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]


src = json.load(open(ROOT / "data/raw/ne50.geojson"))
merged = {}
for f in src["features"]:
    p = f["properties"]
    if p.get("adm0_a3") != "AUS" or p["name"] not in REGION:
        continue
    out = []
    for poly in polys(f["geometry"]):
        rings = [simplify(r) for r in poly]
        if rings[0] is None:
            continue
        # drop tiny islands
        xs = [x for x, _ in rings[0]]; ys = [y for _, y in rings[0]]
        if (max(xs) - min(xs)) * (max(ys) - min(ys)) < 0.02:
            continue
        out.append([r for r in rings if r])
    merged.setdefault(REGION[p["name"]], []).extend(out)

features = [{"type": "Feature", "properties": {"region": r},
             "geometry": {"type": "MultiPolygon", "coordinates": c}} for r, c in merged.items()]

dst = ROOT / "web/australia.geojson"
json.dump({"type": "FeatureCollection", "features": features}, open(dst, "w"), separators=(",", ":"))
print(dst, dst.stat().st_size // 1024, "KB", len(features), "features")
