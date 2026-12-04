from __future__ import annotations

from pathlib import Path
import time

import cv2
import streamlit as st

from src.alarm import AudioAlarm
from src.detection import DrowsinessConfig, DrowsinessDetector
from src.facial_landmarks import FaceMeshAnalyzer

st.set_page_config(
    page_title="Driver Drowsiness Protection System",
    page_icon="🚗",
    layout="wide",
)


@st.cache_resource
def load_resources(model_path: str, alarm_path: str):
    detector = DrowsinessDetector(model_path=Path(model_path))
    face_mesh = FaceMeshAnalyzer()
    alarm = AudioAlarm(alarm_path)
    return detector, face_mesh, alarm


def main():
    st.title("🚗 Driver Drowsiness Protection System")
    st.caption("Real-time eye closure, yawning, and CNN-based drowsiness monitoring.")

    model_path = Path("models/drowsiness_model.keras")
    alarm_path = Path("assets/alarm.wav")

    with st.sidebar:
        st.header("Settings")
        camera_index = st.number_input("Camera Index", min_value=0, max_value=5, value=0, step=1)
        ear_threshold = st.slider("EAR Threshold", min_value=0.10, max_value=0.40, value=0.25, step=0.01)
        mar_threshold = st.slider("MAR Threshold", min_value=0.30, max_value=0.90, value=0.58, step=0.01)
        drowsy_frames = st.slider("Drowsy Frames Required", min_value=3, max_value=30, value=10, step=1)
        show_landmarks = st.checkbox("Show Facial Landmarks", value=False)
        enable_alarm = st.checkbox("Enable Audio Alarm", value=True)

        if "monitoring" not in st.session_state:
            st.session_state.monitoring = False

        col_start, col_stop = st.columns(2)
        if col_start.button("Start", use_container_width=True, type="primary"):
            st.session_state.monitoring = True
        if col_stop.button("Stop", use_container_width=True):
            st.session_state.monitoring = False

    if not model_path.exists():
        st.error(f"Model not found at `{model_path}`. Train it first using `python train.py`.")
        return

    detector, face_mesh_analyzer, alarm = load_resources(str(model_path), str(alarm_path))
    detector.config = DrowsinessConfig(
        ear_threshold=ear_threshold,
        mar_threshold=mar_threshold,
        drowsy_frames_required=drowsy_frames,
        closed_class_index=detector.config.closed_class_index,
        yawn_class_index=detector.config.yawn_class_index,
    )

    video_col, metrics_col = st.columns([2, 1])
    with video_col:
        frame_placeholder = st.empty()
    with metrics_col:
        status_placeholder = st.empty()
        ear_metric = st.empty()
        mar_metric = st.empty()
        conf_metric = st.empty()
        counter_metric = st.empty()
        fps_metric = st.empty()

    if not st.session_state.monitoring:
        alarm.stop()
        detector.reset()
        frame_placeholder.info("Click **Start** in the sidebar to begin webcam monitoring.")
        status_placeholder.metric("Status", "IDLE")
        return

    cap = cv2.VideoCapture(int(camera_index))
    if not cap.isOpened():
        st.error(f"Could not open webcam at index {camera_index}.")
        st.session_state.monitoring = False
        return

    try:
        while st.session_state.monitoring:
            start = time.perf_counter()
            ret, frame = cap.read()
            if not ret:
                st.warning("Failed to read frame from webcam.")
                break

            frame = cv2.flip(frame, 1)
            landmarks = face_mesh_analyzer.detect(frame)

            if landmarks is not None:
                result = detector.analyze_frame(frame, landmarks, face_mesh_analyzer)
                status = result["status"]
                ear = result["ear"]
                mar = result["mar"]
                confidence = result["confidence"]
                alarm_on = result["alarm"]

                if enable_alarm and alarm_on:
                    alarm.play()
                else:
                    alarm.stop()

                if show_landmarks:
                    frame = face_mesh_analyzer.draw_landmarks(frame, landmarks)
            else:
                status = "NO FACE"
                ear = 0.0
                mar = 0.0
                confidence = 0.0
                detector.reset()
                alarm.stop()

            fps = 1.0 / max(time.perf_counter() - start, 1e-6)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)

            if status == "DROWSY":
                status_placeholder.error(f"Status: {status} ⚠️")
            elif status == "WARNING":
                status_placeholder.warning(f"Status: {status}")
            elif status == "NO FACE":
                status_placeholder.info("Status: NO FACE")
            else:
                status_placeholder.success(f"Status: {status}")

            ear_metric.metric("Eye Aspect Ratio (EAR)", f"{ear:.3f}")
            mar_metric.metric("Mouth Aspect Ratio (MAR)", f"{mar:.3f}")
            conf_metric.metric("Model Confidence", f"{confidence:.1f}%")
            counter_metric.metric("Drowsy Frames", f"{detector.state.drowsy_frames} / {drowsy_frames}")
            fps_metric.metric("FPS", f"{fps:.1f}")
    finally:
        cap.release()
        alarm.stop()


if __name__ == "__main__":
    main()
