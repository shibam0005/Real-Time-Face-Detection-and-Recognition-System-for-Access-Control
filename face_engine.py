from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence
from urllib.request import Request, urlopen

import cv2
import numpy as np


MODEL_SOURCES = {
    "face_detection_yunet_2023mar.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/"
        "face_detection_yunet/face_detection_yunet_2023mar.onnx",
        100_000,
    ),
    "face_recognition_sface_2021dec.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/"
        "face_recognition_sface/face_recognition_sface_2021dec.onnx",
        1_000_000,
    ),
}
EMBEDDING_SIZE = 128


@dataclass(frozen=True)
class FaceObservation:
    box: tuple[int, int, int, int]
    embedding: np.ndarray
    name: str | None
    similarity: float


def preprocess_frame(frame: np.ndarray) -> np.ndarray:
    """Apply local lighting correction and mild denoising to a BGR frame."""
    if frame is None or frame.size == 0 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Expected a non-empty BGR image with three color channels.")

    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    lightness, a_channel, b_channel = cv2.split(lab)
    corrected_lightness = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8),
    ).apply(lightness)
    corrected = cv2.cvtColor(
        cv2.merge((corrected_lightness, a_channel, b_channel)),
        cv2.COLOR_LAB2BGR,
    )
    return cv2.bilateralFilter(corrected, d=5, sigmaColor=35, sigmaSpace=35)


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    left_vector = np.asarray(left, dtype=np.float32).reshape(-1)
    right_vector = np.asarray(right, dtype=np.float32).reshape(-1)
    if left_vector.shape != right_vector.shape or left_vector.size == 0:
        raise ValueError("Face embeddings must have the same non-zero length.")
    denominator = float(np.linalg.norm(left_vector) * np.linalg.norm(right_vector))
    if denominator == 0.0:
        return 0.0
    return float(np.dot(left_vector, right_vector) / denominator)


def best_match(
    embedding: Sequence[float],
    gallery: Mapping[str, Sequence[Sequence[float]]],
) -> tuple[str | None, float]:
    best_name: str | None = None
    best_score = -1.0
    for name, samples in gallery.items():
        for sample in samples:
            score = cosine_similarity(embedding, sample)
            if score > best_score:
                best_name, best_score = name, score
    return best_name, best_score if best_name is not None else 0.0


def _ensure_model(model_dir: Path, filename: str, min_bytes: int) -> Path:
    model_path = model_dir / filename
    if model_path.is_file() and model_path.stat().st_size >= min_bytes:
        return model_path

    url, _ = MODEL_SOURCES[filename]
    model_dir.mkdir(parents=True, exist_ok=True)
    request = Request(url, headers={"User-Agent": "FaceAccessPrototype/1.0"})
    temporary_path: str | None = None
    try:
        with urlopen(request, timeout=60) as response:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=model_dir,
                prefix=f"{filename}.",
                suffix=".download",
                delete=False,
            ) as temporary_file:
                temporary_path = temporary_file.name
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    temporary_file.write(chunk)
        if os.path.getsize(temporary_path) < min_bytes:
            raise RuntimeError(
                f"Downloaded model {filename} is incomplete. "
                "Check the network connection and try again."
            )
        os.replace(temporary_path, model_path)
    except (OSError, RuntimeError) as error:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)
        raise RuntimeError(
            f"Unable to download OpenCV model {filename}: {error}"
        ) from error
    return model_path


class FaceEngine:
    def __init__(self, model_dir: Path | None = None) -> None:
        resolved_model_dir = model_dir or Path(__file__).parent / "models"
        detector_path = _ensure_model(
            resolved_model_dir,
            "face_detection_yunet_2023mar.onnx",
            MODEL_SOURCES["face_detection_yunet_2023mar.onnx"][1],
        )
        recognizer_path = _ensure_model(
            resolved_model_dir,
            "face_recognition_sface_2021dec.onnx",
            MODEL_SOURCES["face_recognition_sface_2021dec.onnx"][1],
        )
        try:
            self.detector = cv2.FaceDetectorYN.create(
                str(detector_path),
                "",
                (320, 320),
                0.8,
                0.3,
                5000,
            )
            self.recognizer = cv2.FaceRecognizerSF.create(str(recognizer_path), "")
        except cv2.error as error:
            raise RuntimeError(
                "OpenCV could not load its YuNet/SFace models. "
                "Install opencv-contrib-python-headless and retry."
            ) from error

    def analyze(
        self,
        frame: np.ndarray,
        gallery: Mapping[str, Sequence[Sequence[float]]],
        threshold: float,
    ) -> tuple[np.ndarray, list[FaceObservation]]:
        prepared = preprocess_frame(frame)
        height, width = prepared.shape[:2]
        self.detector.setInputSize((width, height))
        _, detections = self.detector.detect(prepared)
        annotated = prepared.copy()
        observations: list[FaceObservation] = []
        if detections is None:
            return annotated, observations

        for detection in detections:
            aligned = self.recognizer.alignCrop(prepared, detection)
            embedding = self.recognizer.feature(aligned).reshape(-1).astype(np.float32)
            matched_name, similarity = best_match(embedding, gallery)
            accepted_name = (
                matched_name
                if matched_name is not None and similarity >= threshold
                else None
            )
            x, y, box_width, box_height = (int(value) for value in detection[:4])
            observations.append(
                FaceObservation(
                    box=(x, y, box_width, box_height),
                    embedding=embedding,
                    name=accepted_name,
                    similarity=similarity,
                )
            )
            color = (40, 180, 40) if accepted_name else (30, 50, 220)
            label = accepted_name or "Unknown"
            cv2.rectangle(
                annotated,
                (x, y),
                (x + box_width, y + box_height),
                color,
                2,
            )
            cv2.putText(
                annotated,
                f"{label} {similarity:.2f}",
                (x, max(y - 8, 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )
        return annotated, observations
