"""Video object detection and frame-to-frame trajectory association."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from config import TrackingConfig


@dataclass
class Detection:
    x: float
    y: float
    area: float = 0.0


@dataclass
class TrackPoint:
    track_id: int
    frame: int
    x: float
    y: float
    distance_mm: float = 0.0
    speed_mm_s: float = 0.0
    angular_velocity_rad_s: float = 0.0
    behavior_label: str = "unknown"
    confidence: float = 0.0
    timestamp_sec: float | None = None
    x_mm: float | None = None
    y_mm: float | None = None
    heading_rad: float | None = None

    @property
    def x_px(self) -> float:
        """Pixel x-coordinate; `x` remains the backwards-compatible alias."""
        return self.x

    @property
    def y_px(self) -> float:
        """Pixel y-coordinate; `y` remains the backwards-compatible alias."""
        return self.y


class BaseDetector(ABC):
    """Replaceable frame detector interface."""

    @abstractmethod
    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Return object centroids for one frame."""


class BackgroundSubtractorDetector(BaseDetector):
    """MOG2 foreground detector with thresholding and contour filtering."""

    def __init__(self, config: TrackingConfig | None = None) -> None:
        self.config = config or TrackingConfig()
        self.subtractor = cv2.createBackgroundSubtractorMOG2(
            history=self.config.history,
            varThreshold=self.config.variance_threshold,
            detectShadows=False,
        )
        kernel_size = max(1, self.config.morphology_kernel)
        self.kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
        )

    def detect(self, frame: np.ndarray) -> list[Detection]:
        mask = self.subtractor.apply(
            frame, learningRate=self.config.background_learning_rate
        )
        _, mask = cv2.threshold(
            mask, self.config.foreground_threshold, 255, cv2.THRESH_BINARY
        )
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        detections: list[Detection] = []
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if not self.config.min_area <= area <= self.config.max_area:
                continue
            moments = cv2.moments(contour)
            if moments["m00"] == 0:
                continue
            detections.append(
                Detection(
                    x=float(moments["m10"] / moments["m00"]),
                    y=float(moments["m01"] / moments["m00"]),
                    area=area,
                )
            )
        return sorted(detections, key=lambda detection: (detection.y, detection.x))


class BaseTracker(ABC):
    """Replaceable trajectory association interface."""

    @abstractmethod
    def update(self, frame: int, detections: Iterable[Detection]) -> None:
        """Associate detections from a frame with tracks."""

    @abstractmethod
    def finish(self, total_frames: int) -> dict[int, list[TrackPoint]]:
        """Interpolate brief gaps and return all completed tracks."""


class NearestCentroidTracker(BaseTracker):
    """Greedy nearest-centroid matching with brief-gap interpolation."""

    def __init__(self, config: TrackingConfig | None = None) -> None:
        self.config = config or TrackingConfig()
        self._tracks: dict[int, list[TrackPoint]] = {}
        self._last_seen: dict[int, int] = {}
        self._next_id = 1

    def update(self, frame: int, detections: Iterable[Detection]) -> None:
        detections = list(detections)
        active = [
            track_id
            for track_id, last_frame in self._last_seen.items()
            if frame - last_frame <= self.config.max_missing_frames + 1
        ]
        candidates: list[tuple[float, int, int]] = []
        for track_id in active:
            last_point = self._tracks[track_id][-1]
            for index, detection in enumerate(detections):
                distance = float(np.hypot(detection.x - last_point.x, detection.y - last_point.y))
                if distance <= self.config.max_match_distance:
                    candidates.append((distance, track_id, index))
        candidates.sort()
        matched_tracks: set[int] = set()
        matched_detections: set[int] = set()
        for _, track_id, index in candidates:
            if track_id in matched_tracks or index in matched_detections:
                continue
            detection = detections[index]
            self._tracks[track_id].append(
                TrackPoint(track_id, frame, detection.x, detection.y)
            )
            self._last_seen[track_id] = frame
            matched_tracks.add(track_id)
            matched_detections.add(index)
        for index, detection in enumerate(detections):
            if index in matched_detections:
                continue
            track_id = self._next_id
            self._next_id += 1
            self._tracks[track_id] = [
                TrackPoint(track_id, frame, detection.x, detection.y)
            ]
            self._last_seen[track_id] = frame

    def finish(self, total_frames: int) -> dict[int, list[TrackPoint]]:
        completed: dict[int, list[TrackPoint]] = {}
        for track_id, observed in self._tracks.items():
            points: list[TrackPoint] = []
            for previous, current in zip(observed, observed[1:]):
                points.append(previous)
                gap = current.frame - previous.frame
                for step in range(1, gap):
                    fraction = step / gap
                    points.append(
                        TrackPoint(
                            track_id=track_id,
                            frame=previous.frame + step,
                            x=previous.x + (current.x - previous.x) * fraction,
                            y=previous.y + (current.y - previous.y) * fraction,
                        )
                    )
            if observed:
                points.append(observed[-1])
            if self.config.smoothing_window > 1 and len(points) > 2:
                radius = self.config.smoothing_window // 2
                smoothed = np.asarray([[p.x, p.y] for p in points], dtype=float)
                for index in range(len(points)):
                    start = max(0, index - radius)
                    end = min(len(points), index + radius + 1)
                    smoothed[index] = smoothed[start:end].mean(axis=0)
                points = [
                    TrackPoint(point.track_id, point.frame, float(x), float(y))
                    for point, (x, y) in zip(points, smoothed)
                ]
            completed[track_id] = points
        return completed


def track_video(
    video_path: str | Path,
    config: TrackingConfig | None = None,
    detector: BaseDetector | None = None,
    tracker: BaseTracker | None = None,
) -> tuple[float, int, int, int, dict[int, list[TrackPoint]]]:
    """Track a video, returning fps, dimensions, frame count, and trajectories."""
    config = config or TrackingConfig()
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise OSError(f"Could not open video: {video_path}")
    fps = config.fps or float(capture.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        capture.release()
        raise ValueError("Video FPS is unavailable; provide fps in TrackingConfig")
    frame_count = 0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    detector = detector or BackgroundSubtractorDetector(config)
    tracker = tracker or NearestCentroidTracker(config)
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            tracker.update(frame_count, detector.detect(frame))
            frame_count += 1
    finally:
        capture.release()
    return fps, width, height, frame_count, tracker.finish(frame_count)
