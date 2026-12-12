#!/usr/bin/env python3
"""Group the downloaded street photos by ~500 m area and tile them into contact sheets,
so a whole area can be skimmed in a single image."""
import argparse
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--street", default="reference/street")
    ap.add_argument("--out", default="reference/contact_sheets")
    ap.add_argument("--area-m", type=float, default=500.0)
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--thumb", type=int, default=300)
    args = ap.parse_args()

    street = Path(args.street)
    idx_path = street / "index.json"
    if not idx_path.exists():
        print("no street index - nothing to do")
        return
    images = json.loads(idx_path.read_text()).get("images", [])
    if not images:
        print("no street photos - nothing to do")
        return
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    lat0 = sum(i["lat"] for i in images) / len(images)
    mlat, mlon = 110574.0, 111320.0 * math.cos(math.radians(lat0))
    areas = {}
    for im in images:
        key = (int(im["lat"] * mlat // args.area_m), int(im["lon"] * mlon // args.area_m))
        areas.setdefault(key, []).append(im)

    per_sheet = args.cols * args.rows
    th = args.thumb
    n_sheets = 0
    for (ky, kx), items in sorted(areas.items(), reverse=True):
        items.sort(key=lambda i: (i["lat"], i["lon"]))
        for part in range(0, len(items), per_sheet):
            chunk = items[part: part + per_sheet]
            sheet = Image.new("RGB", (args.cols * th, args.rows * (th * 3 // 4)), (24, 24, 24))
            d = ImageDraw.Draw(sheet)
            for n, im in enumerate(chunk):
                try:
                    pic = Image.open(street / im["file"]).convert("RGB")
                except Exception:  # noqa: BLE001
                    continue
                pic.thumbnail((th, th * 3 // 4))
                x, y = (n % args.cols) * th, (n // args.cols) * (th * 3 // 4)
                sheet.paste(pic, (x, y))
                label = f"{im['id'][-6:]} {im['lat']:.5f},{im['lon']:.5f} {int(im['compass'])}deg"
                d.rectangle([x, y, x + th, y + 12], fill=(0, 0, 0))
                d.text((x + 2, y), label, fill=(255, 255, 255))
            name = f"area_{ky}_{kx}_{part // per_sheet:02d}.jpg"
            sheet.save(out / name, quality=82)
            n_sheets += 1
    print(f"wrote {n_sheets} contact sheet(s) to {out}")


if __name__ == "__main__":
    main()
