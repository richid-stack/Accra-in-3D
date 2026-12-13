# Accra city: reference photos + Blender build

Takes the TerraPrinter Accra model (`model/accra.glb`, 3 km x 3 km of central Accra from OpenStreetMap)
and, on GitHub Actions:

1. **Downloads reference images** of the same area
   - aerial imagery from OpenAerialMap (Sentinel-2 10 m only as a gap filler); 0.3 m/pixel by default
   - real terrain heights from the Copernicus 30 m elevation model
   - street-level photos from Mapillary (needs a free token), thinned to a few per 30 m cell, plus Wikimedia Commons
     photos (no token; many are indoor shots), with contact sheets for quick skimming
2. **Builds the scene in real Blender** (the `bpy` module, headless) and saves `accra_city.blend`:
   - 1 unit = 1 metre, +X east, +Y north, ground at Z = 0, printable base removed
   - collections `01_Terrain` ... `07_Utilities`, objects named `ACC_*`, cameras and sun in `99_Setup`
   - terrain follows the real elevation; roads and other ground layers are draped on it, buildings stand on it
   - aerial image draped on ground, roads and roofs (with procedural grit for close-ups)
   - each of the ~8,700 buildings gets a procedural facade: windows, storeys, frames, per-building colour
   - the 899 tree positions become varied real-scale trees (7-14 m) instead of TerraPrinter's print symbols
   - physical sky and sun, AgX tone mapping, denoised Cycles renders
   - preview renders (top-down, oblique, eye-level street view) and a `.glb` copy (flat colours instead of procedural shaders)

## Run it

1. (Optional, for street photos) create a free token at <https://www.mapillary.com/dashboard/developers> and add it as the
   repository secret **`MAPILLARY_TOKEN`** (Settings -> Secrets and variables -> Actions). Without it the street step is skipped.
2. Actions tab -> **Accra reference photos + Blender build** -> Run workflow. (Pushing any commit to the `run-now`
   branch also starts it.) Each run overwrites the `run-reports` branch with a small report: logs, aerial coverage,
   a few contact sheets and preview renders, but never the full reference image set.
3. When it finishes, download two artifacts: `reference-images` (aerial + street photos + contact sheets, kept 3 days)
   and `accra-blender` (the `.blend`, `.glb`, previews; kept 14 days). Open `accra_city.blend` in Blender and refine by hand.
4. When you no longer need the photos: Actions -> **Delete reference images** -> Run workflow.

Nothing downloaded is committed to git; the images only live in the short-lived `reference-images` artifact.

## Check locally

    pip install -r requirements-fetch.txt -r requirements-blender.txt
    python tests/test_fetchers.py                                   # offline tests for the fetch scripts
    python scripts/build_city.py --glb model/accra.glb --out build  # real Blender build (flat colours if no --ortho)

## Known limits

- Building footprints and heights come from OpenStreetMap, so they are only as complete as the map. Roofs are flat.
- Terrain heights come from a 30 m model that also "sees" rooftops and treetops, so they are smoothed; centimetre-level
  street detail (kerbs, steps) does not exist.
- Facades are procedural (a plausible window grid, not each building's real windows or shopfronts). Street photos are
  downloaded as reference for modelling real facades; they are not projected onto walls automatically.
- Trees: OpenStreetMap lists only 899 individual trees, and they all get generic broadleaf shapes.
- Eye-level views are limited by the 0.3 m aerial photo; real street-level ground detail needs street photos.
- Aerial coverage depends on what OpenAerialMap holds for this area; `reference/coverage.json` lists what was used.

Data credits: Map data (c) OpenStreetMap contributors (ODbL); elevation Copernicus DEM GLO-30 / Mapzen; model made with TerraPrinter;
street imagery (c) Mapillary contributors (CC BY-SA 4.0).
