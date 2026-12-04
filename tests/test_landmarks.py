import sys
import types
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

if "mediapipe" not in sys.modules:
    mock_mp = types.ModuleType("mediapipe")
    mock_mp.solutions = SimpleNamespace(face_mesh=SimpleNamespace(FaceMesh=MagicMock()))
    sys.modules["mediapipe"] = mock_mp

from src.facial_landmarks import compute_ear, compute_mar


def _make_landmarks(overrides):
    landmarks = {i: SimpleNamespace(x=0.0, y=0.0) for i in range(470)}
    for idx, (x, y) in overrides.items():
        landmarks[idx] = SimpleNamespace(x=x, y=y)
    return landmarks


class TestFacialLandmarks(unittest.TestCase):
    def test_compute_ear_open_vs_closed(self):
        open_eye = {
            362: (0.0, 0.0), 385: (0.3, 0.2), 387: (0.7, 0.2), 263: (1.0, 0.0), 373: (0.7, -0.2), 380: (0.3, -0.2),
            33: (0.0, 0.0), 160: (0.3, 0.2), 158: (0.7, 0.2), 133: (1.0, 0.0), 153: (0.7, -0.2), 144: (0.3, -0.2),
        }
        closed_eye = {k: (x, y * 0.1) for k, (x, y) in open_eye.items()}

        ear_open = compute_ear(_make_landmarks(open_eye))
        ear_closed = compute_ear(_make_landmarks(closed_eye))

        self.assertAlmostEqual(ear_open, 0.4, places=4)
        self.assertAlmostEqual(ear_closed, 0.04, places=4)

    def test_compute_mar_closed_vs_yawn(self):
        closed_mouth = {
            61: (0.0, 0.0), 291: (1.0, 0.0),
            13: (0.5, 0.02), 14: (0.5, -0.02),
            81: (0.3, 0.02), 178: (0.3, -0.02),
            311: (0.7, 0.02), 402: (0.7, -0.02),
        }
        yawn_mouth = {
            61: (0.0, 0.0), 291: (1.0, 0.0),
            13: (0.5, 0.4), 14: (0.5, -0.4),
            81: (0.3, 0.35), 178: (0.3, -0.35),
            311: (0.7, 0.35), 402: (0.7, -0.35),
        }

        mar_closed = compute_mar(_make_landmarks(closed_mouth))
        mar_yawn = compute_mar(_make_landmarks(yawn_mouth))

        self.assertLess(mar_closed, 0.1)
        self.assertGreater(mar_yawn, 0.7)


if __name__ == "__main__":
    unittest.main()
