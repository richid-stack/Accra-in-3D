"""TEST ONLY: paint a stand-in 'aerial' image from the GLB's own layers, aligned to the map box,
so the Blender UV projection can be checked without network access."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from glb_meta import read_meta  # noqa: E402

layers = np.load(sys.argv[1])  # npz of non-indexed triangle positions in model units (glTF axes)
meta = read_meta(sys.argv[2])
HS = meta["groundMetresPerUnit"]
box = meta["mapBoxInModel"]
x0, x1 = box["xWest"] * HS, box["xEast"] * HS
y_n, y_s = -box["zNorth"] * HS, -box["zSouth"] * HS  # north = -Z in glTF -> +Y in Blender
px = 3000
fig = plt.figure(figsize=(px / 100, px / 100), dpi=100)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(x0, x1)
ax.set_ylim(y_s, y_n)
ax.axis("off")
ax.set_facecolor("#cdbf9c")
fig.patch.set_facecolor("#cdbf9c")


def draw(name, color, z):
    p = layers[name].reshape(-1, 3, 3)
    polys = np.stack([p[:, :, 0] * HS, -p[:, :, 2] * HS], axis=2)
    ax.add_collection(PolyCollection(polys, facecolors=color, edgecolors="none", zorder=z))


draw("Paved_areas", "#b8b2a4", 1)
draw("Trees", "#3f7d3a", 2)
draw("Water", "#4aa3df", 2)
draw("Roads", "#ff00ff", 3)  # magenta: any UV misalignment would be obvious
draw("Buildings", "#c0583a", 4)
fig.savefig(sys.argv[3], dpi=100)
print("wrote", sys.argv[3])
