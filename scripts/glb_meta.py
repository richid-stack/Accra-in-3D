"""Read the georeference metadata TerraPrinter embeds in a GLB (no Blender needed)."""
import json
import struct


def read_glb_json(path):
    with open(path, "rb") as f:
        magic, _version, _length = struct.unpack("<4sII", f.read(12))
        if magic != b"glTF":
            raise ValueError(f"{path} is not a GLB file")
        chunk_len, _chunk_type = struct.unpack("<II", f.read(8))
        return json.loads(f.read(chunk_len))


def read_meta(path):
    """Return the extras dict of the node that carries TerraPrinter metadata."""
    gltf = read_glb_json(path)
    for node in gltf.get("nodes", []):
        extras = node.get("extras") or {}
        if "bounds" in extras and "groundMetresPerUnit" in extras:
            return extras
    raise ValueError("No TerraPrinter georeference metadata found in the GLB")


def bbox_wsen(meta):
    b = meta["bounds"]
    return b["west"], b["south"], b["east"], b["north"]


if __name__ == "__main__":
    import sys

    m = read_meta(sys.argv[1])
    print(json.dumps({k: m[k] for k in ("bounds", "centre", "groundMetresPerUnit",
                                         "verticalExaggeration", "baseThicknessMm",
                                         "mapBoxInModel")}, indent=2))
