"""Offline tests for the fetch scripts (no network needed).  Run:  python tests/test_fetchers.py"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
GLB = ROOT / "model" / "accra.glb"

import fetch_mapillary  # noqa: E402
import fetch_ortho  # noqa: E402
from glb_meta import bbox_wsen, read_meta  # noqa: E402


def test_mosaic_alignment(tmp):
    """A fake UTM GeoTIFF with a red marker at the map centre must land at the centre of ortho.jpg,
    with north at the top and east on the right."""
    import rasterio
    from rasterio.transform import from_bounds
    from rasterio.warp import transform_bounds
    from PIL import Image

    w, s, e, n = bbox_wsen(read_meta(GLB))
    pad = 0.003
    x0, y0, x1, y1 = transform_bounds("EPSG:4326", "EPSG:32630", w - pad, s - pad, e + pad, n + pad)
    size = 1800
    tr = from_bounds(x0, y0, x1, y1, size, size)
    arr = np.zeros((3, size, size), np.uint8)
    xs = np.linspace(40, 215, size)[None, :].repeat(size, 0)       # red grows eastwards
    ys = np.linspace(215, 40, size)[:, None].repeat(size, 1)       # green grows northwards (row 0 = north)
    arr[0], arr[1], arr[2] = xs, ys, 90
    c = size // 2
    arr[:, c - 30:c + 30, c - 30:c + 30] = np.array([255, 0, 255], np.uint8)[:, None, None]
    tif = tmp / "fake_utm.tif"
    with rasterio.open(tif, "w", driver="GTiff", height=size, width=size, count=3, dtype="uint8",
                       crs="EPSG:32630", transform=tr) as dst:
        dst.write(arr)
    out = tmp / "ortho.jpg"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "fetch_ortho.py"), "--glb", str(GLB), "--out", str(out),
                    "--resolution", "3", "--local-tif", str(tif)], check=True, capture_output=True)
    img = np.asarray(Image.open(out).convert("RGB")).astype(int)
    h, wd, _ = img.shape
    centre = img[h // 2 - 3:h // 2 + 3, wd // 2 - 3:wd // 2 + 3].mean((0, 1))
    assert centre[0] > 200 and centre[1] < 60 and centre[2] > 200, f"marker not at centre: {centre}"
    assert img[:50, :, 1].mean() > img[-50:, :, 1].mean() + 20, "north is not at the top"
    assert img[:, -50:, 0].mean() > img[:, :50, 0].mean() + 20, "east is not on the right"
    cov = json.loads((tmp / "coverage.json").read_text())["coverage_fraction"]
    assert cov > 0.99, cov
    print(f"ok  mosaic alignment ({wd}x{h}px, coverage {cov:.1%}, marker at centre, N up, E right)")


def test_alpha_priority_and_fill(tmp):
    """Priority raster with transparent pixels must leave holes that a later raster fills;
    memory must not scale with source size (regression: 44 GiB allocation on a huge mosaic)."""
    import rasterio
    from rasterio.transform import from_bounds
    from rasterio.warp import transform_bounds
    from PIL import Image

    w, s, e, n = bbox_wsen(read_meta(GLB))
    x0, y0, x1, y1 = transform_bounds("EPSG:4326", "EPSG:32630", w - 0.003, s - 0.003, e + 0.003, n + 0.003)
    size = 1200
    tr = from_bounds(x0, y0, x1, y1, size, size)
    a = np.zeros((4, size, size), np.uint8)
    a[:3] = np.array([0, 200, 0], np.uint8)[:, None, None]
    a[3, :, : size // 2] = 255  # opaque only in the west half
    b = np.zeros((3, size, size), np.uint8)
    b[:] = np.array([0, 0, 200], np.uint8)[:, None, None]
    paths = []
    for name, arr in (("a.tif", a), ("b.tif", b)):
        p = tmp / name
        with rasterio.open(p, "w", driver="GTiff", height=size, width=size, count=arr.shape[0], dtype="uint8",
                           crs="EPSG:32630", transform=tr, photometric="RGB",
                           alpha="YES" if arr.shape[0] == 4 else None) as dst:
            dst.write(arr)
        paths.append(str(p))
    out = tmp / "ortho2.jpg"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "fetch_ortho.py"), "--glb", str(GLB), "--out", str(out),
                    "--resolution", "4", "--local-tif", paths[0], "--local-tif", paths[1]], check=True, capture_output=True)
    img = np.asarray(Image.open(out).convert("RGB")).astype(int)
    h, wd, _ = img.shape
    west, east = img[h // 2, wd // 4], img[h // 2, 3 * wd // 4]
    assert west[1] > 150 and west[2] < 60, f"west should come from the opaque green raster: {west}"
    assert east[2] > 150 and east[1] < 60, f"east should be filled from the second raster: {east}"
    print("ok  alpha raster leaves holes that the next-best raster fills")


def test_dem(tmp):
    """Synthetic elevation raster: rises to the north and to the east. Row 0 of dem.npy must be north."""
    import rasterio
    from rasterio.transform import from_bounds

    w, s, e, n = bbox_wsen(read_meta(GLB))
    pad = 0.002
    size = 400
    tr = from_bounds(w - pad, s - pad, e + pad, n + pad, size, size)
    lat = np.linspace(n + pad, s - pad, size)[:, None].repeat(size, 1)
    lon = np.linspace(w - pad, e + pad, size)[None, :].repeat(size, 0)
    arr = (10 + 1000 * (lat - s) + 500 * (lon - w)).astype(np.float32)
    tif = tmp / "dem.tif"
    with rasterio.open(tif, "w", driver="GTiff", height=size, width=size, count=1, dtype="float32", crs="EPSG:4326",
                       transform=tr) as dst:
        dst.write(arr, 1)
    out = tmp / "dem_out"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "fetch_dem.py"), "--glb", str(GLB), "--out", str(out),
                    "--local-tif", str(tif)], check=True, capture_output=True)
    dem = np.load(out / "dem.npy")
    h, wd = dem.shape
    assert abs(h - 300) <= 2 and abs(wd - 300) <= 2, dem.shape  # 3 km at 10 m cells
    assert dem[5:10, wd // 2].mean() > dem[-10:-5, wd // 2].mean() + 10, "row 0 should be the northern edge"
    assert dem[h // 2, -10:-5].mean() > dem[h // 2, 5:10].mean() + 5, "east should be higher than west"
    centre = float(dem[h // 2, wd // 2])
    expect = 10 + 1000 * ((n - s) / 2) + 500 * ((e - w) / 2)
    assert abs(centre - expect) < 1.5, (centre, expect)
    assert (out / "dem_preview.png").exists()
    print(f"ok  elevation grid {wd}x{h}: north-up, centre {centre:.1f} m (expected {expect:.1f})")


def test_commons(tmp):
    import fetch_commons

    w, s, e, n = bbox_wsen(read_meta(GLB))
    cx, cy = (w + e) / 2, (s + n) / 2

    def fake_api(**p):
        if p.get("list") == "geosearch":
            return {"query": {"geosearch": [
                {"title": "File:Black Star Square.jpg", "lat": cy, "lon": cx},
                {"title": "File:Stadium.jpg", "lat": cy + 0.001, "lon": cx},
                {"title": "File:The National Archives UK - CO 1069-38-17.jpg", "lat": cy, "lon": cx},
                {"title": "File:Far away.jpg", "lat": cy + 0.5, "lon": cx}]}}
        pages = [{"title": t, "imageinfo": [{"mime": "image/jpeg", "url": "https://x/" + t, "thumburl": "https://x/t/" + t,
                                             "extmetadata": {"LicenseShortName": {"value": "CC BY-SA 4.0"},
                                                             "Artist": {"value": "<a href='#'>Some Author</a>"}}}]}
                 for t in p["titles"].split("|")]
        return {"query": {"pages": pages}}

    class Resp:
        content = b"\xff\xd8\xff\xe0fakejpeg"
        def raise_for_status(self): pass

    argv = ["fetch_commons.py", "--glb", str(GLB), "--outdir", str(tmp / "commons")]
    with mock.patch.object(fetch_commons, "api", fake_api), mock.patch.object(fetch_commons.requests, "get",
                                                                            lambda *a, **k: Resp()), \
            mock.patch.object(fetch_commons.time, "sleep", lambda *_: None), mock.patch.object(sys, "argv", argv):
        fetch_commons.main()
    idx = json.loads((tmp / "commons" / "index.json").read_text())
    assert idx["count"] == 2, idx["count"]  # far-away file and the archive scan are filtered out
    assert idx["images"][0]["author"] == "Some Author" and idx["images"][0]["license"] == "CC BY-SA 4.0"
    assert (tmp / "commons" / "0000.jpg").exists() and "Some Author" in (tmp / "commons" / "CREDITS.txt").read_text()
    print("ok  commons: bbox filter, author/licence captured, files written")


def test_discovery_parsing():
    legacy = {"results": [
        {"_id": "a", "uuid": "https://x/a.tif", "gsd": 0.1, "title": "A", "acquisition_end": "2023-05-01T00:00:00Z"},
        {"_id": "b", "uuid": "https://x/b.tif", "gsd": 0.05, "title": "B", "acquisition_end": "2021-01-01T00:00:00Z"},
        {"_id": "c", "uuid": "https://x/c.tif", "gsd": 4.0, "title": "C too coarse", "acquisition_end": "2022-01-01T00:00:00Z"},
        {"_id": "d", "uuid": "not-a-tiff", "gsd": 0.1},
    ]}
    stac = {"features": [{"id": "b", "bbox": [0, 0, 1, 1], "properties": {"gsd": 0.05, "datetime": "2021-01-01T00:00:00Z"},
                          "assets": {"visual": {"href": "https://x/b.tif"}}},
                         {"id": "e", "bbox": [0, 0, 1, 1], "properties": {"gsd": 0.2, "datetime": "2024-01-01T00:00:00Z"},
                          "assets": {"cog": {"href": "https://x/e.tif"}}}]}
    sent = {"features": [{"id": "S2_1", "bbox": [0, 0, 1, 1], "properties": {"datetime": "2026-11-01T10:00:00Z"},
                          "assets": {"visual": {"href": "https://s2/visual.tif"}}}]}

    class R:
        def __init__(self, j): self.j = j
        def raise_for_status(self): pass
        def json(self): return self.j

    def fake_get(url, **kw): return R(legacy)

    def fake_post(url, **kw): return R(sent if "element84" in url else stac)

    with mock.patch.object(fetch_ortho.requests, "get", fake_get), mock.patch.object(fetch_ortho.requests, "post", fake_post):
        cands, log = fetch_ortho.discover((-0.21, 5.54, -0.18, 5.57), max_gsd=1.0)
    ids = [c["id"] for c in cands]
    assert ids == ["b", "a", "e", "S2_1"], ids  # finest first, duplicate b merged, coarse C dropped, Sentinel last
    print("ok  discovery: finest first, de-duplicated, coarse imagery dropped, Sentinel-2 as last resort")


def test_discovery_survives_failures():
    def boom(*a, **k): raise ConnectionError("blocked")

    with mock.patch.object(fetch_ortho.requests, "get", boom), mock.patch.object(fetch_ortho.requests, "post", boom):
        cands, log = fetch_ortho.discover((0, 0, 1, 1), max_gsd=1.0)
    assert cands == [] and len(log) == 3 and all("FAILED" in line for line in log)
    print("ok  discovery: every source failing is logged, not fatal")


def test_thinning():
    imgs = []
    for i in range(40):  # one 30 m cell, mixed directions and panos
        imgs.append({"id": str(i), "computed_geometry": {"coordinates": [-0.19690 + (i % 3) * 1e-6, 5.55602]},
                     "compass_angle": (i * 37) % 360, "is_pano": i % 4 == 0, "captured_at": 1000 + i})
    kept = fetch_mapillary.thin(imgs, cell_m=30, per_cell=2, lat0=5.556)
    assert 1 <= len(kept) <= 2, len(kept)
    if len(kept) == 2:
        assert fetch_mapillary.angle_diff(kept[0]["_dir"], kept[1]["_dir"]) >= 90
    assert not any(k["is_pano"] for k in kept), "perspective photos should win over panoramas"
    far = imgs + [{"id": "far", "computed_geometry": {"coordinates": [-0.1900, 5.5500]}, "compass_angle": 10, "captured_at": 1}]
    assert any(k["id"] == "far" for k in fetch_mapillary.thin(far, 30, 2, 5.556))
    print("ok  thinning: <=2 per cell, >=90 deg apart, perspective preferred, distant cells kept")


def test_contact_sheets(tmp):
    from PIL import Image
    street = tmp / "street"
    street.mkdir()
    items = []
    for i in range(30):
        Image.new("RGB", (1024, 768), (i * 8 % 255, 120, 200 - i * 5)).save(street / f"{i}.jpg")
        items.append({"id": f"id{i:04d}", "lat": 5.556 + (i % 5) * 1e-4, "lon": -0.197 + (i // 5) * 1e-4, "compass": i * 12,
                      "pano": False, "file": f"{i}.jpg"})
    (street / "index.json").write_text(json.dumps({"images": items}))
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_contact_sheets.py"), "--street", str(street),
                    "--out", str(tmp / "sheets")], check=True, capture_output=True)
    sheets = list((tmp / "sheets").glob("*.jpg"))
    assert len(sheets) == 2, sheets  # 30 photos, 24 per sheet
    print(f"ok  contact sheets: {len(sheets)} sheets for 30 photos")


def test_mapillary_without_token(tmp):
    env = {k: v for k, v in __import__("os").environ.items() if k != "MAPILLARY_TOKEN"}
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "fetch_mapillary.py"), "--glb", str(GLB),
                        "--outdir", str(tmp / "s2")], env=env, capture_output=True, text=True)
    assert r.returncode == 0 and "MAPILLARY_TOKEN is not set" in r.stdout
    print("ok  mapillary: no token -> clear message, exit 0")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        test_discovery_parsing()
        test_discovery_survives_failures()
        test_thinning()
        test_mosaic_alignment(d)
        test_alpha_priority_and_fill(d)
        test_dem(d)
        test_commons(d)
        test_contact_sheets(d)
        test_mapillary_without_token(d)
    print("ALL PASSED")
