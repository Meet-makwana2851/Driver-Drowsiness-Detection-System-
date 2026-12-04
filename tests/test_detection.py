import sys
import types
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

import numpy as np

if "keras" not in sys.modules:
    mock_keras = types.ModuleType("keras")
    mock_keras.models = types.ModuleType("keras.models")
    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([[0.05, 0.10, 0.80, 0.05]], dtype=np.float32)
    mock_keras.models.load_model = MagicMock(return_value=mock_model)
    sys.modules["keras"] = mock_keras

if "mediapipe" not in sys.modules:
    mock_mp = types.ModuleType("mediapipe")
    mock_mp.solutions = SimpleNamespace(face_mesh=SimpleNamespace(FaceMesh=MagicMock()))
    sys.modules["mediapipe"] = mock_mp

from src.detection import DrowsinessConfig, DrowsinessDetector


class TestDrowsinessDetector(unittest.TestCase):
    def setUp(self):
        self.config = DrowsinessConfig(
            eye_closed_frames_required=2,
            drowsy_frames_required=4,
            alert_reset_frames=3,
        )
        self.detector = DrowsinessDetector("models/drowsiness_model.keras", config=self.config)

    def test_bgr_to_rgb_conversion(self):
        bgr_img = np.zeros((10, 10, 3), dtype=np.uint8)
        bgr_img[:, :, 2] = 255  # pure red in BGR
        self.detector._predict_image(bgr_img)
        passed_tensor = sys.modules["keras"].models.load_model.return_value.predict.call_args[0][0]
        self.assertEqual(passed_tensor[0, 0, 0, 0], 1.0)
        self.assertEqual(passed_tensor[0, 0, 0, 2], 0.0)

    def test_missing_crop_returns_none(self):
        self.assertIsNone(self.detector._predict_image(None))
        self.assertIsNone(self.detector._predict_image(np.array([])))

    def test_state_transitions_and_recovery(self):
        analyzer = MagicMock()
        analyzer.extract_eye_region.return_value = None
        analyzer.extract_mouth_region.return_value = None
        analyzer.compute_mouth_aspect_ratio.return_value = 0.2
        analyzer.compute_eye_aspect_ratio.return_value = 0.1

        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        landmarks = [SimpleNamespace(x=0.5, y=0.5)]

        for _ in range(2):
            result = self.detector.analyze_frame(frame, landmarks, analyzer)
        self.assertEqual(result["status"], "WARNING")

        for _ in range(2):
            result = self.detector.analyze_frame(frame, landmarks, analyzer)
        self.assertEqual(result["status"], "DROWSY")
        self.assertTrue(result["alarm"])

        analyzer.compute_eye_aspect_ratio.return_value = 0.35
        for _ in range(3):
            result = self.detector.analyze_frame(frame, landmarks, analyzer)
        self.assertEqual(result["status"], "ALERT")
        self.assertFalse(result["alarm"])


if __name__ == "__main__":
    unittest.main()
