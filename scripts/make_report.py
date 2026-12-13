#!/usr/bin/env python3
"""Assemble a small, human-readable report of a pipeline run (logs, coverage, thumbnails).

It deliberately skips the full-size reference images; those stay in the short-lived
`reference-images` artifact. The report is force-pushed to the `run-reports` branch.
"""
import argparse
import json
import shutil
from pathlib import Path

from PIL import Image

Image.MAX_IMAGE_PIXELS = None  # the sharp ortho is >100 megapixels


def find_all(root, pattern):
    return sorted(Path(root).rglob(pattern)) if Path(root).exists() else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dl", default="dl")
    ap.add_argument("--out", default="report")
    ap.add_argument("--fetch", default="unknown")
    ap.add_argument("--build", default="unknown")
    ap.add_argument("--run-id", default="")
    ap.add_argument("--max-sheets", type=int, default=12)
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    (out / "logs").mkdir(parents=True)
    lines = [f"# Run {args.run_id}", "", f"- fetch job: **{args.fetch}**", f"- build job: **{args.build}**", ""]

    for log in find_all(args.dl, "*.log"):
        shutil.copy(log, out / "logs" / log.name)
    lines.append("Logs: " + ", ".join(sorted(p.name for p in (out / "logs").iterdir())) or "none")

    cov = find_all(args.dl, "coverage.json")
    if cov:
        shutil.copy(cov[0], out / "coverage.json")
        c = json.loads(cov[0].read_text())
        lines += ["", "## Aerial imagery",
                  f"- coverage of the area: **{c.get('coverage_fraction', 0):.1%}**",
                  f"- image size: {c.get('size_px')} px at {c.get('resolution_m')} m/px"]
        lines += [f"- discovery: {d}" for d in c.get("discovery", [])]
        lines += [f"- used: {u['source']} gsd={u['gsd']} {u['date']} (+{u['new_pixels']} px) {u.get('title')}" for u in c.get("used", [])]
        lines += [f"- failed: {f['source']} {f['id']}: {f['error']}" for f in c.get("failed", [])]
    else:
        lines += ["", "## Aerial imagery", "- no coverage.json produced"]

    for ortho in find_all(args.dl, "ortho.jpg"):
        im = Image.open(ortho).convert("RGB")
        full = im.size
        im.thumbnail((1600, 1600))
        im.save(out / "ortho_preview.jpg", quality=85)
        lines.append(f"- ortho preview saved (full size {full[0]}x{full[1]})")
        break

    dem_json = find_all(args.dl, "dem.json")
    if dem_json:
        d = json.loads(dem_json[0].read_text())
        shutil.copy(dem_json[0], out / "dem.json")
        lines += ["", "## Terrain relief (Copernicus DEM)"] + [f"- {k}: {v}" for k, v in d.items() if not isinstance(v, (list, dict))]
        for pv in find_all(args.dl, "dem_preview.png"):
            Image.open(pv).convert("RGB").save(out / "dem_preview.jpg", quality=88)
            break
    else:
        lines += ["", "## Terrain relief", "- no dem.json produced (terrain stays flat)"]

    com = [p for p in find_all(args.dl, "index.json") if "commons" in p.parts]
    if com:
        d = json.loads(com[0].read_text())
        lines += ["", "## Wikimedia Commons photos", f"- downloaded: **{len(d.get('images', []))}** photos inside the map area"]

    idx = [p for p in find_all(args.dl, "index.json") if "street" in p.parts]
    if idx:
        d = json.loads(idx[0].read_text())
        imgs = d.get("images", [])
        lines += ["", "## Street photos"]
        if d.get("skipped"):
            lines.append(f"- skipped: {d['skipped']}")
        else:
            times = [i["captured_at"] for i in imgs if i.get("captured_at")]
            lines += [f"- downloaded: **{len(imgs)}** photos ({sum(1 for i in imgs if i.get('pano'))} panoramas)",
                      f"- captured_at range (ms): {min(times) if times else '-'} .. {max(times) if times else '-'}"]
        (out / "street_index_summary.json").write_text(json.dumps({"count": len(imgs), "skipped": d.get("skipped")}))

    for sub in ("contact_sheets", "contact_sheets_commons"):
        sheets = sorted([p for p in find_all(args.dl, "area_*.jpg") if p.parent.name == sub],
                        key=lambda p: -p.stat().st_size)[: args.max_sheets]
        if sheets:
            (out / sub).mkdir()
            for s in sheets:
                shutil.copy(s, out / sub / s.name)
            lines.append(f"- {sub}: {len(sheets)} sheet(s) included (largest areas)")

    previews = find_all(args.dl, "preview_*.png")
    if previews:
        (out / "blender").mkdir()
        for p in previews:
            Image.open(p).convert("RGB").save(out / "blender" / (p.stem + ".jpg"), quality=88)
        lines += ["", "## Blender", f"- preview renders: {', '.join(p.name for p in previews)}"]
    blend = find_all(args.dl, "accra_city.blend")
    if blend:
        lines.append(f"- accra_city.blend: {blend[0].stat().st_size / 1e6:.1f} MB")

    lines += ["", "## Artifacts seen"]
    files = [p for p in sorted(Path(args.dl).rglob("*")) if p.is_file()] if Path(args.dl).exists() else []
    n_street = sum(1 for p in files if "street" in p.parts)
    for p in [p for p in files if "street" not in p.parts][:150]:
        lines.append(f"- {p.relative_to(args.dl)} ({p.stat().st_size / 1e6:.2f} MB)")
    if n_street:
        lines.append(f"- street/ ... {n_street} files not listed individually")
    (out / "RESULT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:60]))


if __name__ == "__main__":
    main()
