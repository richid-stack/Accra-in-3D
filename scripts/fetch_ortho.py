#!/usr/bin/env python3
"""Build one aerial ortho image covering the GLB's bounding box.

Sources, best first:
  1. OpenAerialMap, legacy API   https://api.openaerialmap.org/meta
  2. OpenAerialMap, STAC API     https://api.imagery.hotosm.org/stac/search
  3. Sentinel-2 L2A (10 m)       https://earth-search.aws.element84.com/v1/search  (gap filler)

Candidates are painted finest-resolution first, so coarse imagery only fills
holes. The output is aligned exactly to the bbox in EPSG:4326, so the Blender
step can map it with a plain linear UV projection.

Everything is best-effort: a failed source is logged and skipped, and the script
always writes coverage.json describing what it found.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from glb_meta import bbox_wsen, read_meta  # noqa: E402

TIMEOUT = 60
UA = {"User-Agent": "accra-city-reference/1.0"}


# ----------------------------------------------------------------- discovery
def _get_json(url, **kw):
    r = requests.get(url, headers=UA, timeout=TIMEOUT, **kw)
    r.raise_for_status()
    return r.json()


def find_oam_legacy(bbox):
    w, s, e, n = bbox
    data = _get_json("https://api.openaerialmap.org/meta",
                     params={"bbox": f"{w},{s},{e},{n}", "limit": 100})
    out = []
    for r in data.get("results", []):
        href = r.get("uuid")
        if not href or not str(href).lower().endswith((".tif", ".tiff")):
            continue
        out.append({
            "source": "oam-legacy", "id": r.get("_id"), "title": r.get("title"),
            "href": href, "gsd": float(r.get("gsd") or 99),
            "date": (r.get("acquisition_end") or r.get("acquisition_start") or "")[:10],
            "bbox": r.get("bbox"),
        })
    return out


def find_oam_stac(bbox):
    w, s, e, n = bbox
    r = requests.post("https://api.imagery.hotosm.org/stac/search", headers=UA, timeout=TIMEOUT,
                      json={"bbox": [w, s, e, n], "limit": 100})
    r.raise_for_status()
    out = []
    for it in r.json().get("features", []):
        assets = it.get("assets", {})
        a = assets.get("visual") or assets.get("cog") or next(
            (v for v in assets.values() if "tiff" in (v.get("type") or "")), None)
        if not a:
            continue
        p = it.get("properties", {})
        out.append({
            "source": "oam-stac", "id": it.get("id"), "title": p.get("title") or it.get("id"),
            "href": a["href"], "gsd": float(p.get("gsd") or 99),
            "date": (p.get("datetime") or p.get("start_datetime") or "")[:10],
            "bbox": it.get("bbox"),
        })
    return out


def find_sentinel(bbox):
    w, s, e, n = bbox
    r = requests.post("https://earth-search.aws.element84.com/v1/search", headers=UA, timeout=TIMEOUT,
                      json={"collections": ["sentinel-2-l2a"], "bbox": [w, s, e, n], "limit": 1,
                            "query": {"eo:cloud_cover": {"lt": 8}},
                            "sortby": [{"field": "properties.datetime", "direction": "desc"}]})
    r.raise_for_status()
    out = []
    for it in r.json().get("features", []):
        a = it.get("assets", {}).get("visual")
        if a:
            out.append({"source": "sentinel-2", "id": it["id"], "title": it["id"], "href": a["href"],
                        "gsd": 10.0, "date": it["properties"]["datetime"][:10], "bbox": it.get("bbox")})
    return out


def discover(bbox, max_gsd):
    cands, log = [], []
    for name, fn in (("oam-legacy", find_oam_legacy), ("oam-stac", find_oam_stac)):
        try:
            found = fn(bbox)
            log.append(f"{name}: {len(found)} candidate(s)")
            cands += found
        except Exception as exc:  # noqa: BLE001 - network code, keep going
            log.append(f"{name}: FAILED {type(exc).__name__}: {exc}")
    cands = [c for c in cands if c["gsd"] <= max_gsd]
    # de-duplicate the same file seen through both APIs
    seen, uniq = set(), []
    for c in cands:
        if c["href"] not in seen:
            seen.add(c["href"])
            uniq.append(c)
    uniq.sort(key=lambda c: (round(c["gsd"], 2), "".join(chr(255 - ord(ch)) for ch in c["date"])))
    try:
        found = find_sentinel(bbox)
        log.append(f"sentinel-2: {len(found)} candidate(s)")
        uniq += found
    except Exception as exc:  # noqa: BLE001
        log.append(f"sentinel-2: FAILED {type(exc).__name__}: {exc}")
    return uniq, log


# ------------------------------------------------------------------- mosaic
def paint(candidate_path, dst_rgb, dst_filled, dst_transform):
    """Warp one raster into the destination grid; fill only still-empty pixels."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import reproject

    h, w = dst_filled.shape
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff",
                      GDAL_HTTP_MAX_RETRY="3", GDAL_HTTP_RETRY_DELAY="2"):
        with rasterio.open(candidate_path) as src:
            nb = src.count
            if nb < 3:
                raise ValueError(f"needs >=3 bands, has {nb}")
            tmp = np.zeros((3, h, w), np.uint8)
            for i in range(3):
                reproject(source=rasterio.band(src, i + 1), destination=tmp[i], dst_transform=dst_transform,
                          dst_crs="EPSG:4326", resampling=Resampling.bilinear)
            valid = np.zeros((h, w), np.uint8)
            if nb >= 4:  # alpha band
                reproject(source=rasterio.band(src, 4), destination=valid, dst_transform=dst_transform,
                          dst_crs="EPSG:4326", resampling=Resampling.nearest)
                valid = valid > 0
            else:
                ones = np.ones((src.height, src.width), np.uint8)
                reproject(source=ones, destination=valid, src_transform=src.transform, src_crs=src.crs,
                          dst_transform=dst_transform, dst_crs="EPSG:4326", resampling=Resampling.nearest)
                valid = (valid > 0) & (tmp.max(axis=0) > 0)  # pure black == nodata
    take = valid & ~dst_filled
    for i in range(3):
        dst_rgb[take, i] = tmp[i][take]
    dst_filled |= take
    return int(take.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glb", required=True)
    ap.add_argument("--out", default="reference/ortho.jpg")
    ap.add_argument("--resolution", type=float, default=0.5, help="metres per pixel")
    ap.add_argument("--max-gsd", type=float, default=1.0, help="ignore OAM imagery coarser than this (m)")
    ap.add_argument("--max-sources", type=int, default=12)
    ap.add_argument("--local-tif", action="append", default=[], help="use this raster instead of discovery (tests)")
    args = ap.parse_args()

    from PIL import Image
    from rasterio.transform import from_bounds

    meta = read_meta(args.glb)
    w, s, e, n = bbox_wsen(meta)
    metres_x = (e - w) * 111320.0 * np.cos(np.radians((s + n) / 2))
    metres_y = (n - s) * 110574.0
    W, H = int(round(metres_x / args.resolution)), int(round(metres_y / args.resolution))
    print(f"bbox W={w} S={s} E={e} N={n}  ->  {W}x{H}px at {args.resolution} m/px")
    dst_transform = from_bounds(w, s, e, n, W, H)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {"bbox": [w, s, e, n], "size_px": [W, H], "resolution_m": args.resolution, "discovery": [],
              "used": [], "failed": []}

    if args.local_tif:
        cands = [{"source": "local", "id": p, "title": p, "href": p, "gsd": 0, "date": ""} for p in args.local_tif]
    else:
        cands, report["discovery"] = discover((w, s, e, n), args.max_gsd)
    for line in report["discovery"]:
        print(" ", line)

    rgb = np.zeros((H, W, 3), np.uint8)
    filled = np.zeros((H, W), bool)
    for c in cands[: args.max_sources]:
        if filled.all():
            break
        try:
            n_new = paint(c["href"], rgb, filled, dst_transform)
        except Exception as exc:  # noqa: BLE001
            print(f"  skip {c['source']} {c['id']}: {type(exc).__name__}: {exc}")
            report["failed"].append({**c, "error": f"{type(exc).__name__}: {exc}"})
            continue
        print(f"  {c['source']:11s} gsd={c['gsd']:<5} {c['date']} +{n_new} px  {c['title']}")
        report["used"].append({**c, "new_pixels": n_new})

    cover = float(filled.mean())
    report["coverage_fraction"] = round(cover, 4)
    if cover == 0:
        print("NO IMAGERY FOUND for this area - the Blender step will fall back to flat colours.")
    else:
        rgb[~filled] = (158, 148, 128)  # neutral gap colour
        Image.fromarray(rgb).save(out, quality=92)
        Image.fromarray((filled * 255).astype(np.uint8)).save(out.with_name("ortho_mask.png"))
        print(f"wrote {out}  coverage {cover:.1%}")
    out.with_name("coverage.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
