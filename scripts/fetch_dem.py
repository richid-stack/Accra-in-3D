#!/usr/bin/env python3
"""Fetch real ground elevation for the GLB's bounding box.

Source: Copernicus GLO-30 (30 m, AWS open data), found through the Earth Search STAC API, with the
well-known tile name as a fallback. Output (north = first row):
    reference/dem.npy   float32 grid of metres above sea level, aligned exactly to the bbox
    reference/dem.json  bbox, grid size, min/max, source
    reference/dem_preview.png   shaded relief for the run report
GLO-30 is a surface model (it includes rooftops and tree canopy) at 30 m, so the grid is smoothed lightly.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from glb_meta import bbox_wsen, read_meta  # noqa: E402

UA = {"User-Agent": "accra-city-reference/1.0"}


def tile_url(lat, lon):
    la, lo = math.floor(lat), math.floor(lon)
    name = f"Copernicus_DSM_COG_10_{'N' if la >= 0 else 'S'}{abs(la):02d}_00_{'E' if lo >= 0 else 'W'}{abs(lo):03d}_00_DEM"
    return f"https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif"


def candidates(bbox):
    w, s, e, n = bbox
    out = []
    try:
        r = requests.post("https://earth-search.aws.element84.com/v1/search", headers=UA, timeout=60,
                          json={"collections": ["cop-dem-glo-30"], "bbox": [w, s, e, n], "limit": 4})
        r.raise_for_status()
        for it in r.json().get("features", []):
            href = (it.get("assets", {}).get("data") or {}).get("href")
            if href:
                if href.startswith("s3://"):
                    bucket, key = href[5:].split("/", 1)
                    href = f"https://{bucket}.s3.amazonaws.com/{key}"
                out.append(("earth-search", href))
    except Exception as exc:  # noqa: BLE001
        print(f"  STAC lookup failed: {type(exc).__name__}: {exc}")
    out.append(("tile-name", tile_url((s + n) / 2, (w + e) / 2)))
    return out


def read_grid(href, bbox, width, height):
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import from_bounds
    from rasterio.vrt import WarpedVRT

    w, s, e, n = bbox
    with rasterio.Env(AWS_NO_SIGN_REQUEST="YES", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="3",
                      GDAL_HTTP_RETRY_DELAY="2"):
        with rasterio.open(href) as src:
            with WarpedVRT(src, crs="EPSG:4326", transform=from_bounds(w, s, e, n, width, height), width=width,
                           height=height, resampling=Resampling.cubic) as vrt:
                arr = vrt.read(1, masked=True).astype(np.float32)
    return np.ma.filled(arr, np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glb", required=True)
    ap.add_argument("--out", default="reference")
    ap.add_argument("--cell-m", type=float, default=10.0)
    ap.add_argument("--smooth-cells", type=float, default=2.0)
    ap.add_argument("--local-tif", default="", help="use this raster instead of downloading (tests)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bbox = bbox_wsen(read_meta(args.glb))
    w, s, e, n = bbox
    width = int(round((e - w) * 111320.0 * math.cos(math.radians((s + n) / 2)) / args.cell_m))
    height = int(round((n - s) * 110574.0 / args.cell_m))
    print(f"grid {width}x{height} at ~{args.cell_m} m")

    srcs = [("local", args.local_tif)] if args.local_tif else candidates(bbox)
    dem, used = None, None
    for name, href in srcs:
        try:
            g = read_grid(href, bbox, width, height)
            if np.isfinite(g).mean() < 0.9:
                raise ValueError(f"only {np.isfinite(g).mean():.0%} valid pixels")
            dem, used = g, (name, href)
            break
        except Exception as exc:  # noqa: BLE001
            print(f"  {name} {href}: {type(exc).__name__}: {exc}")
    if dem is None:
        print("NO ELEVATION DATA - terrain stays flat.")
        (out / "dem.json").write_text(json.dumps({"error": "no data"}))
        return

    from scipy.ndimage import gaussian_filter

    fill = np.nanmean(dem)
    dem = np.where(np.isfinite(dem), dem, fill)
    if args.smooth_cells > 0:
        dem = gaussian_filter(dem, args.smooth_cells, mode="nearest")
    dem = np.clip(dem, 0.0, None).astype(np.float32)
    np.save(out / "dem.npy", dem)
    info = {"bbox": list(bbox), "shape": [height, width], "min_m": float(dem.min()), "max_m": float(dem.max()),
            "mean_m": float(dem.mean()), "source": used[0], "href": used[1]}
    (out / "dem.json").write_text(json.dumps(info, indent=2))

    from PIL import Image
    gy, gx = np.gradient(dem, args.cell_m)
    shade = np.clip(0.5 + 6.0 * (gx * -0.7 + gy * 0.7), 0, 1)
    rel = (dem - dem.min()) / max(float(np.ptp(dem)), 1e-6)
    rgb = np.stack([shade * (0.35 + 0.65 * rel), shade * (0.55 + 0.35 * (1 - rel)), shade * 0.45], axis=2)
    Image.fromarray((rgb * 255).astype(np.uint8)).resize((min(width * 3, 900), min(height * 3, 900))).save(out / "dem_preview.png")
    print(f"elevation {info['min_m']:.1f}..{info['max_m']:.1f} m (mean {info['mean_m']:.1f}) from {used[0]}")


if __name__ == "__main__":
    main()
