#!/usr/bin/env python3
"""Download geotagged photos from Wikimedia Commons inside the GLB's bounding box.

No token needed. Mostly landmarks (Black Star Square, the stadium, government buildings...), so it
complements the street-by-street Mapillary photos. Output: <outdir>/<n>.jpg + index.json + CREDITS.txt
(each photo's author and licence, from Commons metadata).
"""
import argparse
import html
import json
import re
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from glb_meta import bbox_wsen, read_meta  # noqa: E402

API = "https://commons.wikimedia.org/w/api.php"
UA = {"User-Agent": "accra-city-reference/1.0 (https://github.com/richid-stack/Accra-in-3D; reference images)"}


def api(**params):
    params.update(format="json", formatversion="2")
    for attempt in range(4):
        r = requests.get(API, params=params, headers=UA, timeout=60)
        if r.status_code in (429, 503):
            time.sleep(3 * (attempt + 1))
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError("Wikimedia API kept refusing")


def strip_html(s):
    return html.unescape(re.sub(r"<[^>]+>", "", s or "")).strip()


def geosearch(bbox, limit):
    w, s, e, n = bbox
    clat, clon = (s + n) / 2, (w + e) / 2
    data = api(action="query", list="geosearch", gscoord=f"{clat}|{clon}", gsradius=2500, gslimit=min(limit, 500),
               gsnamespace=6)
    out = []
    for g in data.get("query", {}).get("geosearch", []):
        if w <= g["lon"] <= e and s <= g["lat"] <= n:
            out.append(g)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glb", required=True)
    ap.add_argument("--outdir", default="reference/commons")
    ap.add_argument("--max-images", type=int, default=300)
    ap.add_argument("--width", type=int, default=1280)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    hits = geosearch(bbox_wsen(read_meta(args.glb)), 500)
    print(f"{len(hits)} geotagged Commons files inside the map area")
    hits = hits[: args.max_images]

    index, credits = [], []
    for i in range(0, len(hits), 40):
        chunk = hits[i:i + 40]
        info = api(action="query", prop="imageinfo", iiprop="url|mime|extmetadata", iiurlwidth=args.width,
                   titles="|".join(h["title"] for h in chunk))
        by_title = {p["title"]: p for p in info.get("query", {}).get("pages", [])}
        for h in chunk:
            ii = (by_title.get(h["title"], {}).get("imageinfo") or [None])[0]
            if not ii or not str(ii.get("mime", "")).startswith("image/jpeg"):
                continue
            n = len(index)
            path = outdir / f"{n:04d}.jpg"
            try:
                r = requests.get(ii.get("thumburl") or ii["url"], headers=UA, timeout=90)
                r.raise_for_status()
                path.write_bytes(r.content)
            except Exception as exc:  # noqa: BLE001
                print(f"  skip {h['title']}: {type(exc).__name__}: {exc}")
                continue
            md = ii.get("extmetadata", {})
            lic = strip_html(md.get("LicenseShortName", {}).get("value"))
            author = strip_html(md.get("Artist", {}).get("value"))
            index.append({"id": f"commons{n:04d}", "title": h["title"], "lat": h["lat"], "lon": h["lon"], "compass": 0,
                          "pano": False, "file": path.name, "license": lic, "author": author})
            credits.append(f"{path.name}: {h['title']} - {author} - {lic}")
            time.sleep(0.2)
    (outdir / "index.json").write_text(json.dumps({"count": len(index), "images": index}))
    (outdir / "CREDITS.txt").write_text("\n".join(credits) + "\n")
    print(f"downloaded {len(index)} photos to {outdir}")


if __name__ == "__main__":
    main()
