#!/usr/bin/env python3
"""Download street-level reference photos (Mapillary) for the GLB's bounding box.

Needs a free Mapillary client token in the MAPILLARY_TOKEN environment variable
(https://www.mapillary.com/dashboard/developers). Without it the script exits 0 and says so.

To avoid thousands of near-duplicate frames, photos are thinned: at most N per
grid cell, preferring perspective photos over 360 panoramas, newest first, and
keeping views that face different directions.
"""
import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from glb_meta import bbox_wsen, read_meta  # noqa: E402

API = "https://graph.mapillary.com/images"
FIELDS = ("id,captured_at,compass_angle,computed_compass_angle,is_pano,computed_geometry,geometry,"
          "sequence,thumb_1024_url,thumb_2048_url")
UA = {"User-Agent": "accra-city-reference/1.0"}


def angle_diff(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


def query_cell(token, bbox, retries=4):
    """All images inside one small bbox (follows paging)."""
    params = {"access_token": token, "fields": FIELDS, "limit": 2000,
              "bbox": ",".join(f"{v:.6f}" for v in bbox)}
    url, out = API, []
    while url:
        for attempt in range(retries):
            r = requests.get(url, params=params if url == API else None, headers=UA, timeout=60)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2 * (attempt + 1))
                continue
            break
        r.raise_for_status()
        j = r.json()
        out += j.get("data", [])
        url = (j.get("paging") or {}).get("next")
    return out


def thin(images, cell_m, per_cell, lat0):
    """Keep a spatially even, direction-diverse subset."""
    m_per_deg_lat = 110574.0
    m_per_deg_lon = 111320.0 * math.cos(math.radians(lat0))
    buckets = {}
    # perspective first, then newest
    images = sorted(images, key=lambda i: (bool(i.get("is_pano")), -(i.get("captured_at") or 0)))
    for im in images:
        g = im.get("computed_geometry") or im.get("geometry")
        if not g:
            continue
        lon, lat = g["coordinates"]
        im["_lat"], im["_lon"] = lat, lon
        im["_dir"] = im.get("computed_compass_angle", im.get("compass_angle")) or 0
        key = (int(lat * m_per_deg_lat // cell_m), int(lon * m_per_deg_lon // cell_m))
        kept = buckets.setdefault(key, [])
        if len(kept) >= per_cell:
            continue
        if all(angle_diff(im["_dir"], k["_dir"]) >= 90 for k in kept):
            kept.append(im)
    return [im for kept in buckets.values() for im in kept]


def download(im, outdir, size):
    url = im.get(f"thumb_{size}_url") or im.get("thumb_1024_url")
    if not url:
        return None
    path = outdir / f"{im['id']}.jpg"
    if path.exists() and path.stat().st_size > 0:
        return path
    for attempt in range(4):
        try:
            r = requests.get(url, headers=UA, timeout=60)
            r.raise_for_status()
            path.write_bytes(r.content)
            return path
        except Exception:  # noqa: BLE001
            time.sleep(1.5 * (attempt + 1))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glb", required=True)
    ap.add_argument("--outdir", default="reference/street")
    ap.add_argument("--max-images", type=int, default=1500)
    ap.add_argument("--cell-m", type=float, default=30.0)
    ap.add_argument("--per-cell", type=int, default=2)
    ap.add_argument("--size", type=int, choices=(1024, 2048), default=1024)
    ap.add_argument("--splits", type=int, default=4, help="query the bbox as an NxN grid of small cells")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("MAPILLARY_TOKEN", "").strip()
    if not token:
        print("MAPILLARY_TOKEN is not set - skipping street photos. "
              "Add a free Mapillary client token as the repo secret MAPILLARY_TOKEN to enable them.")
        (outdir / "index.json").write_text(json.dumps({"skipped": "no token", "images": []}))
        return

    w, s, e, n = bbox_wsen(read_meta(args.glb))
    cells = []
    for i in range(args.splits):
        for j in range(args.splits):
            cells.append((w + (e - w) * i / args.splits, s + (n - s) * j / args.splits,
                          w + (e - w) * (i + 1) / args.splits, s + (n - s) * (j + 1) / args.splits))
    allimgs = {}
    for k, cell in enumerate(cells, 1):
        try:
            got = query_cell(token, cell)
        except Exception as exc:  # noqa: BLE001
            print(f"cell {k}/{len(cells)} FAILED: {type(exc).__name__}: {exc}")
            continue
        for im in got:
            allimgs[im["id"]] = im
        print(f"cell {k}/{len(cells)}: {len(got)} images (running total {len(allimgs)})")

    kept = thin(list(allimgs.values()), args.cell_m, args.per_cell, (s + n) / 2)
    kept.sort(key=lambda i: (bool(i.get("is_pano")), -(i.get("captured_at") or 0)))
    kept = kept[: args.max_images]
    print(f"{len(allimgs)} found -> {len(kept)} after thinning; downloading at {args.size}px")

    with ThreadPoolExecutor(8) as pool:
        paths = list(pool.map(lambda im: download(im, outdir, args.size), kept))

    index = []
    for im, p in zip(kept, paths):
        if p is None:
            continue
        index.append({"id": im["id"], "lat": im["_lat"], "lon": im["_lon"], "compass": im["_dir"],
                      "pano": bool(im.get("is_pano")), "captured_at": im.get("captured_at"),
                      "sequence": im.get("sequence"), "file": p.name})
    (outdir / "index.json").write_text(json.dumps({"count": len(index), "images": index}))
    (outdir / "CREDITS.txt").write_text("Street-level imagery (c) Mapillary contributors, CC BY-SA 4.0.\n")
    print(f"downloaded {len(index)} photos to {outdir}")


if __name__ == "__main__":
    main()
