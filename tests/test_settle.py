"""The settle loop and the GLB reader, without FashionCraft: a fake session stands in for it."""
import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from drapeline.glb import piece_positions
from drapeline.mcp import Result
from drapeline.settle import Settings, settle, speed_cm_s


class FakeSession:
    """Answers settle's calls. `speeds` (cm/s) say how fast the garment moves in each chunk;
    `open_gap_mm` is what check_garment reports for one seam (None: no open seams)."""

    def __init__(self, speeds, open_gap_mm=None, refuse_simulate=False):
        self.speeds = list(speeds)
        self.open_gap_mm = open_gap_mm
        self.refuse_simulate = refuse_simulate
        self.offset = 0.0
        self.chunks = 0

    def call(self, tool, **arguments):
        if tool == "simulate":
            if self.refuse_simulate:
                return Result(text="Not now: cloth starts inside other cloth", is_error=True)
            speed = self.speeds[min(self.chunks, len(self.speeds) - 1)]
            self.offset += speed / 100 * arguments["seconds"]
            self.chunks += 1
            return Result(text="{}")
        if tool == "export_garment":
            return Result(text=f"Exported /exports/{arguments['name']}.glb")
        if tool == "check_garment":
            gaps = [] if self.open_gap_mm is None else [{"seam": "s1", "gap_mm": self.open_gap_mm}]
            return Result(text=json.dumps({"seams": {"open": gaps}}))
        raise AssertionError(tool)

    def positions(self, _path):
        piece = np.zeros((4, 3))
        piece[:, 1] = self.offset
        return [piece, np.zeros((3, 3))]


class SettleTests(unittest.TestCase):
    def test_stops_once_still_after_the_minimum(self):
        s = FakeSession([5, 2, 0.4, 0.1])
        out = settle(s.call, "t", Settings(chunk_s=5, still_cm_s=0.5, min_s=15, max_s=60), s.positions)
        self.assertTrue(out.settled)
        self.assertEqual(out.simulated_s, 15)
        self.assertEqual(out.speeds_cm_s, [5.0, 2.0, 0.4])

    def test_still_before_the_minimum_keeps_going(self):
        s = FakeSession([0.1])
        out = settle(s.call, "t", Settings(chunk_s=5, min_s=15, max_s=60), s.positions)
        self.assertTrue(out.settled)
        self.assertEqual(out.simulated_s, 15)

    def test_never_still_stops_at_the_maximum(self):
        s = FakeSession([3])
        out = settle(s.call, "t", Settings(chunk_s=5, min_s=5, max_s=20), s.positions)
        self.assertFalse(out.settled)
        self.assertEqual(out.simulated_s, 20)
        self.assertIsNone(out.error)

    def test_a_seam_far_open_is_not_settled(self):
        s = FakeSession([0.1], open_gap_mm=45)
        out = settle(s.call, "t", Settings(chunk_s=5, min_s=5, max_s=20, max_open_mm=30), s.positions)
        self.assertFalse(out.settled)
        self.assertEqual(out.open_seams_mm, {"s1": 45.0})

    def test_a_refusal_is_an_error(self):
        s = FakeSession([1], refuse_simulate=True)
        out = settle(s.call, "t", Settings(), s.positions)
        self.assertFalse(out.settled)
        self.assertIn("simulate refused", out.error)

    def test_speed_is_the_fastest_pieces_median(self):
        a = [np.zeros((3, 3)), np.zeros((3, 3))]
        b = [np.full((3, 3), 0.0), np.array([[0, 0.01, 0], [0, 0.01, 0], [0, 0.5, 0]])]
        self.assertAlmostEqual(speed_cm_s(a, b, 1.0), 1.0)


class GlbTests(unittest.TestCase):
    def test_reads_each_pieces_used_vertices(self):
        positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [9, 9, 9], [2, 0, 0], [3, 0, 0], [2, 1, 0]], np.float32)
        indices = np.array([0, 1, 2, 4, 5, 6], np.uint32)  # vertex 3 is unused
        blob = positions.tobytes() + indices.tobytes()
        doc = {
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": len(blob)}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": positions.nbytes},
                            {"buffer": 0, "byteOffset": positions.nbytes, "byteLength": indices.nbytes}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": 7, "type": "VEC3"},
                          {"bufferView": 1, "componentType": 5125, "count": 3, "type": "SCALAR"},
                          {"bufferView": 1, "byteOffset": 12, "componentType": 5125, "count": 3, "type": "SCALAR"}],
            "meshes": [{"name": "garment", "primitives": [{"attributes": {"POSITION": 0}, "indices": 1},
                                                          {"attributes": {"POSITION": 0}, "indices": 2}]}],
        }
        text = json.dumps(doc).encode()
        text += b" " * (-len(text) % 4)
        glb = (b"glTF" + struct.pack("<II", 2, 12 + 8 + len(text) + 8 + len(blob))
               + struct.pack("<I", len(text)) + b"JSON" + text
               + struct.pack("<I", len(blob)) + b"BIN\x00" + blob)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "g.glb"
            path.write_bytes(glb)
            pieces = piece_positions(path)
        self.assertEqual([len(p) for p in pieces], [3, 3])
        self.assertEqual(pieces[1][:, 0].tolist(), [2, 3, 2])


if __name__ == "__main__":
    unittest.main()
