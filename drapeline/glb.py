"""Each garment piece's vertex positions from a FashionCraft `.glb` export.

FashionCraft writes the garment as a mesh named "garment", one primitive per piece, in the
pieces' order. Only the vertices a piece's triangles use are kept.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

_COMPONENTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
_DTYPES = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}


def piece_positions(path: Path) -> list[np.ndarray]:
    data = Path(path).read_bytes()
    if data[:4] != b"glTF":
        raise ValueError(f"{path} is not a binary glTF file")
    json_len = struct.unpack("<I", data[12:16])[0]
    doc = json.loads(data[20:20 + json_len])
    offset = 20 + json_len
    blob_len = struct.unpack("<I", data[offset:offset + 4])[0]
    blob = data[offset + 8:offset + 8 + blob_len]

    def accessor(i: int) -> np.ndarray:
        a = doc["accessors"][i]
        view = doc["bufferViews"][a["bufferView"]]
        k = _COMPONENTS[a["type"]]
        start = view.get("byteOffset", 0) + a.get("byteOffset", 0)
        values = np.frombuffer(blob, _DTYPES[a["componentType"]], a["count"] * k, start)
        return values.reshape(-1, k) if k > 1 else values

    meshes = [m for m in doc["meshes"] if m.get("name") == "garment"] or doc["meshes"][:1]
    pieces = []
    for primitive in meshes[0]["primitives"]:
        used = np.unique(accessor(primitive["indices"]))
        pieces.append(accessor(primitive["attributes"]["POSITION"])[used].astype(np.float64))
    return pieces
