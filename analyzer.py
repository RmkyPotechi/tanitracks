"""Kinematic features and rule-based snail behavior labels."""

from __future__ import annotations

import csv
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from config import BehaviorConfig
from tracker import TrackPoint


@dataclass
class TrackSummary:
    track_id: int
    distance_mm: float
    mean_speed_mm_s: float
    max_speed_mm_s: float
    stationary_fraction: float
    convex_hull_area_mm2: float
    mean_squared_displacement: dict[str, float]
    occupancy_grid: list[list[int]]
    turning_distribution: list[float]


class TrajectoryAnalyzer:
    """Calculate per-frame movement features and per-individual summaries."""

    def __init__(
        self,
        fps: float,
        px_per_mm: float = 1.0,
        config: BehaviorConfig | None = None,
        frame_size: tuple[int, int] | None = None,
    ) -> None:
        if fps <= 0 or px_per_mm <= 0:
            raise ValueError("fps and px_per_mm must be positive")
        self.fps = fps
        self.px_per_mm = px_per_mm
        self.config = config or BehaviorConfig()
        self.frame_size = frame_size

    def analyze_track(self, points: Sequence[TrackPoint]) -> list[TrackPoint]:
        if not points:
            return []
        ordered = sorted(points, key=lambda point: point.frame)
        enriched: list[TrackPoint] = []
        previous_heading: float | None = None
        previous_frame: int | None = None
        for index, point in enumerate(ordered):
            distance = 0.0
            speed = 0.0
            angular_velocity = 0.0
            heading: float | None = None
            if index:
                previous = ordered[index - 1]
                frame_delta = max(1, point.frame - previous.frame)
                elapsed = frame_delta / self.fps
                dx = (point.x - previous.x) / self.px_per_mm
                dy = (point.y - previous.y) / self.px_per_mm
                distance = float(np.hypot(dx, dy))
                speed = distance / elapsed
                heading = float(np.arctan2(dy, dx))
                if previous_heading is not None and previous_frame is not None:
                    heading_delta = (heading - previous_heading + np.pi) % (2 * np.pi) - np.pi
                    heading_elapsed = (point.frame - previous_frame) / self.fps
                    angular_velocity = float(heading_delta / heading_elapsed)
                previous_heading = heading
                previous_frame = point.frame
            near_boundary = self._near_boundary(point.x, point.y)
            if near_boundary and speed < self.config.active_speed_mm_s:
                label = "boundary_stay"
                confidence = 0.85
            elif speed <= self.config.resting_speed_mm_s:
                label = "resting"
                confidence = max(0.5, 1.0 - speed / max(self.config.resting_speed_mm_s, 1e-9))
            elif speed < self.config.active_speed_mm_s:
                label = "slow_search"
                confidence = 0.75
            else:
                label = "active_move"
                confidence = min(1.0, 0.65 + speed / (5 * self.config.active_speed_mm_s))
            enriched.append(
                replace(
                    point,
                    distance_mm=distance,
                    speed_mm_s=speed,
                    angular_velocity_rad_s=angular_velocity,
                    behavior_label=label,
                    confidence=float(confidence),
                    timestamp_sec=point.frame / self.fps,
                    x_mm=point.x / self.px_per_mm,
                    y_mm=point.y / self.px_per_mm,
                    heading_rad=heading,
                )
            )
        return enriched

    def summarize(self, points: Sequence[TrackPoint]) -> TrackSummary:
        enriched = self.analyze_track(points)
        if not enriched:
            raise ValueError("Cannot summarize an empty trajectory")
        speeds = np.asarray([point.speed_mm_s for point in enriched], dtype=float)
        coordinates = np.asarray(
            [[point.x / self.px_per_mm, point.y / self.px_per_mm] for point in enriched],
            dtype=float,
        )
        msd: dict[str, float] = {}
        for lag in sorted({1, 2, 5, 10, max(1, len(coordinates) // 4)}):
            if lag < len(coordinates):
                delta = coordinates[lag:] - coordinates[:-lag]
                msd[str(lag)] = float(np.mean(np.sum(delta * delta, axis=1)))
        height, width = self.frame_size or (
            max(1, int(max(point.y for point in enriched)) + 1),
            max(1, int(max(point.x for point in enriched)) + 1),
        )
        grid_rows, grid_cols = self.config.occupancy_grid_shape
        occupancy = np.zeros((grid_rows, grid_cols), dtype=int)
        xs = np.clip((coordinates[:, 0] * self.px_per_mm / max(width, 1) * grid_cols).astype(int), 0, grid_cols - 1)
        ys = np.clip((coordinates[:, 1] * self.px_per_mm / max(height, 1) * grid_rows).astype(int), 0, grid_rows - 1)
        for row, col in zip(ys, xs):
            occupancy[row, col] += 1
        turns = np.asarray(
            [
                point.angular_velocity_rad_s
                * (point.frame - previous.frame)
                / self.fps
                for previous, point in zip(enriched[1:-1], enriched[2:])
            ],
            dtype=float,
        )
        histogram, _ = np.histogram(
            turns, bins=self.config.turning_histogram_bins, range=(-np.pi, np.pi)
        )
        hull_area = self._convex_hull_area(coordinates)
        return TrackSummary(
            track_id=enriched[0].track_id,
            distance_mm=float(sum(point.distance_mm for point in enriched)),
            mean_speed_mm_s=float(np.mean(speeds)),
            max_speed_mm_s=float(np.max(speeds)),
            stationary_fraction=float(
                np.mean(speeds <= self.config.resting_speed_mm_s)
            ),
            convex_hull_area_mm2=hull_area,
            mean_squared_displacement=msd,
            occupancy_grid=occupancy.tolist(),
            turning_distribution=histogram.astype(float).tolist(),
        )

    def _near_boundary(self, x: float, y: float) -> bool:
        if self.frame_size is None:
            return False
        height, width = self.frame_size
        margin = self.config.boundary_margin_px
        return x <= margin or y <= margin or x >= width - margin or y >= height - margin

    @staticmethod
    def _convex_hull_area(points: np.ndarray) -> float:
        unique = sorted(set(map(tuple, points.tolist())))
        if len(unique) < 3:
            return 0.0

        def cross(origin: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
            return (a[0] - origin[0]) * (b[1] - origin[1]) - (a[1] - origin[1]) * (b[0] - origin[0])

        lower: list[tuple[float, float]] = []
        for point in unique:
            while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
                lower.pop()
            lower.append(point)
        upper: list[tuple[float, float]] = []
        for point in reversed(unique):
            while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
                upper.pop()
            upper.append(point)
        hull = lower[:-1] + upper[:-1]
        area = 0.0
        for index, point in enumerate(hull):
            next_point = hull[(index + 1) % len(hull)]
            area += point[0] * next_point[1] - next_point[0] * point[1]
        return abs(area) / 2


def export_training_dataset(
    tracks: Mapping[int, Sequence[TrackPoint]],
    output_path: str | Path,
    fps: float,
    px_per_mm: float = 1.0,
) -> None:
    """Export labeled feature rows as CSV or NumPy X/y arrays as NPZ."""
    if fps <= 0 or px_per_mm <= 0:
        raise ValueError("fps and px_per_mm must be positive")
    feature_names = ("x", "y", "distance_mm", "speed_mm_s", "angular_velocity_rad_s", "frame")
    rows = [
        point
        for points in tracks.values()
        for point in points
    ]
    path = Path(output_path)
    if path.suffix.lower() == ".npz":
        features = np.asarray(
            [
                [p.x, p.y, p.distance_mm, p.speed_mm_s, p.angular_velocity_rad_s, p.frame / fps]
                for p in rows
            ],
            dtype=float,
        ).reshape((-1, len(feature_names)))
        labels = np.asarray([p.behavior_label for p in rows], dtype=str)
        np.savez_compressed(
            path,
            X=features,
            y=labels,
            feature_names=feature_names,
            timestamp_sec=np.asarray([point.frame / fps for point in rows]),
            x_px=np.asarray([point.x for point in rows]),
            y_px=np.asarray([point.y for point in rows]),
            x_mm=np.asarray([point.x / px_per_mm for point in rows]),
            y_mm=np.asarray([point.y / px_per_mm for point in rows]),
            heading_rad=np.asarray(
                [
                    np.nan if point.heading_rad is None else point.heading_rad
                    for point in rows
                ]
            ),
        )
        return
    if path.suffix.lower() != ".csv":
        raise ValueError("Training datasets must use a .csv or .npz extension")
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            (
                "track_id",
                *feature_names,
                "elapsed_seconds",
                "timestamp_sec",
                "x_px",
                "y_px",
                "x_mm",
                "y_mm",
                "heading_rad",
                "behavior_label",
                "confidence",
            )
        )
        for point in rows:
            writer.writerow(
                (
                    point.track_id,
                    point.x,
                    point.y,
                    point.distance_mm,
                    point.speed_mm_s,
                    point.angular_velocity_rad_s,
                    point.frame,
                    point.frame / fps,
                    point.frame / fps,
                    point.x,
                    point.y,
                    point.x / px_per_mm,
                    point.y / px_per_mm,
                    "" if point.heading_rad is None else point.heading_rad,
                    point.behavior_label,
                    point.confidence,
                )
            )
