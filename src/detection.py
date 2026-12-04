from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import keras
import numpy as np

from src.facial_landmarks import FaceMeshAnalyzer, extract_region


def compute_alert_score(probabilities, closed_class_index=0, yawn_class_index=3):
    if probabilities is None or len(probabilities) == 0:
        return 0.0
    return float(max(probabilities[closed_class_index], probabilities[yawn_class_index]))


@dataclass
class DrowsinessConfig:
    ear_threshold: float = 0.25
    ear_warning_threshold: float = 0.30
    mar_threshold: float = 0.58
    eye_closed_frames_required: int = 3
    yawn_frames_required: int = 2
    warning_frames_required: int = 6
    drowsy_frames_required: int = 10
    alert_reset_frames: int = 8
    model_confidence_threshold: float = 0.70
    closed_class_index: int = 0
    yawn_class_index: int = 3


@dataclass
class DrowsinessState:
    eye_closed_frames: int = 0
    yawn_frames: int = 0
    warning_frames: int = 0
    drowsy_frames: int = 0
    alert_frames: int = 0
    status: str = "ALERT"
    last_prediction: str = "ALERT"
    confidence: float = 0.0


class DrowsinessDetector:
    def __init__(self, model_path: str | Path, config: DrowsinessConfig | None = None):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        self.config = config or DrowsinessConfig()
        self.model = keras.models.load_model(str(self.model_path))
        self.class_names = sorted([entry.name for entry in self.model_path.parent.parent.joinpath("dataset", "train").iterdir() if entry.is_dir()]) if self.model_path.parent.parent.joinpath("dataset", "train").exists() else ["Closed_Eyes", "No_yawn", "Open_Eyes", "Yawn"]
        self.config.closed_class_index = self.class_names.index("Closed_Eyes") if "Closed_Eyes" in self.class_names else 0
        self.config.yawn_class_index = self.class_names.index("Yawn") if "Yawn" in self.class_names else 3
        self.state = DrowsinessState()

    def reset(self):
        self.state = DrowsinessState()

    def _predict_image(self, image: np.ndarray | None):
        if image is None or image.size == 0:
            return None

        if image.ndim == 2:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.shape[-1] == 4:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
        else:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        preprocessed = rgb_image.astype(np.float32) / 255.0
        if preprocessed.ndim == 3:
            preprocessed = np.expand_dims(preprocessed, axis=0)
        prediction = self.model.predict(preprocessed, verbose=0)
        return prediction[0]

    def analyze_frame(self, frame, landmarks, face_mesh_analyzer):
        if landmarks is None:
            return {
                "status": "NO_FACE",
                "confidence": 0.0,
                "ear": 0.0,
                "mar": 0.0,
                "eye_closed": False,
                "yawn": False,
                "alarm": False,
                "prediction": "Unknown",
            }

        ear = face_mesh_analyzer.compute_eye_aspect_ratio(landmarks)
        mar = face_mesh_analyzer.compute_mouth_aspect_ratio(landmarks)

        eye_region = face_mesh_analyzer.extract_eye_region(frame, landmarks)
        mouth_region = face_mesh_analyzer.extract_mouth_region(frame, landmarks)

        eye_prediction = self._predict_image(eye_region)
        mouth_prediction = self._predict_image(mouth_region)

        eye_top_class = int(np.argmax(eye_prediction)) if eye_prediction is not None else -1
        mouth_top_class = int(np.argmax(mouth_prediction)) if mouth_prediction is not None else -1
        eye_confidence = float(np.max(eye_prediction)) if eye_prediction is not None else 0.0
        mouth_confidence = float(np.max(mouth_prediction)) if mouth_prediction is not None else 0.0

        eye_closed = ear < self.config.ear_threshold or eye_top_class == self.config.closed_class_index
        yawn = mar > self.config.mar_threshold or mouth_top_class == self.config.yawn_class_index

        if eye_closed:
            self.state.eye_closed_frames += 1
        else:
            self.state.eye_closed_frames = max(0, self.state.eye_closed_frames - 1)

        if yawn:
            self.state.yawn_frames += 1
        else:
            self.state.yawn_frames = max(0, self.state.yawn_frames - 1)

        drowsy_score = max(
            compute_alert_score(eye_prediction, self.config.closed_class_index, self.config.yawn_class_index),
            compute_alert_score(mouth_prediction, self.config.closed_class_index, self.config.yawn_class_index),
        )

        if eye_closed or yawn:
            self.state.alert_frames = 0
            self.state.warning_frames += 1
            self.state.drowsy_frames += 1
        else:
            self.state.alert_frames += 1
            self.state.warning_frames = max(0, self.state.warning_frames - 1)
            self.state.drowsy_frames = max(0, self.state.drowsy_frames - 1)

        if (
            self.state.eye_closed_frames >= self.config.drowsy_frames_required
            or self.state.yawn_frames >= self.config.drowsy_frames_required
            or self.state.drowsy_frames >= self.config.drowsy_frames_required
            or (self.state.warning_frames >= self.config.warning_frames_required and drowsy_score >= self.config.model_confidence_threshold)
        ):
            self.state.status = "DROWSY"
            self.state.last_prediction = "DROWSY"
        elif (
            self.state.eye_closed_frames >= self.config.eye_closed_frames_required
            or self.state.yawn_frames >= self.config.yawn_frames_required
            or (0 < ear < self.config.ear_warning_threshold)
        ):
            if self.state.status != "DROWSY" or self.state.alert_frames >= self.config.alert_reset_frames:
                self.state.status = "WARNING"
                self.state.last_prediction = "WARNING"
        elif self.state.status != "DROWSY" or self.state.alert_frames >= self.config.alert_reset_frames:
            self.state.status = "ALERT"
            self.state.last_prediction = "ALERT"
            self.state.warning_frames = 0
            self.state.drowsy_frames = 0

        confidence = max(eye_confidence, mouth_confidence, drowsy_score)
        self.state.confidence = confidence

        alarm_on = self.state.status == "DROWSY"

        return {
            "status": self.state.status,
            "confidence": float(confidence * 100.0),
            "ear": float(ear),
            "mar": float(mar),
            "eye_closed": bool(eye_closed),
            "yawn": bool(yawn),
            "alarm": bool(alarm_on),
            "prediction": self.class_names[eye_top_class] if eye_top_class >= 0 else "Unknown",
            "eye_prediction": eye_prediction,
            "mouth_prediction": mouth_prediction,
        }
