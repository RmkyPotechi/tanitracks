"""SQLite persistence and tabular exports for trajectory data."""

from __future__ import annotations

import csv
import json
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, Iterator

from analyzer import TrackSummary
from tracker import TrackPoint


class Database:
    """Small SQLite repository for experiments, points, and summaries."""

    def __init__(self, path: str | Path = "snail_tracking.sqlite3") -> None:
        self.path = str(path)
        self.initialize()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                PRAGMA foreign_keys = ON;
                CREATE TABLE IF NOT EXISTS experiments (
                    id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    video_path TEXT NOT NULL,
                    fps REAL NOT NULL,
                    px_per_mm REAL NOT NULL,
                    frame_width INTEGER NOT NULL,
                    frame_height INTEGER NOT NULL,
                    tank_width_mm REAL,
                    tank_height_mm REAL,
                    tank_depth_mm REAL,
                    notes TEXT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS trajectories (
                    experiment_id INTEGER NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
                    track_id INTEGER NOT NULL,
                    frame INTEGER NOT NULL,
                    x REAL NOT NULL,
                    y REAL NOT NULL,
                    timestamp_sec REAL NOT NULL DEFAULT 0,
                    x_px REAL NOT NULL DEFAULT 0,
                    y_px REAL NOT NULL DEFAULT 0,
                    x_mm REAL NOT NULL DEFAULT 0,
                    y_mm REAL NOT NULL DEFAULT 0,
                    heading_rad REAL,
                    distance_mm REAL NOT NULL DEFAULT 0,
                    speed_mm_s REAL NOT NULL DEFAULT 0,
                    angular_velocity_rad_s REAL NOT NULL DEFAULT 0,
                    behavior_label TEXT NOT NULL DEFAULT 'unknown',
                    confidence REAL NOT NULL DEFAULT 0,
                    PRIMARY KEY (experiment_id, track_id, frame)
                );
                CREATE INDEX IF NOT EXISTS idx_trajectories_experiment_track
                    ON trajectories (experiment_id, track_id, frame);
                CREATE TABLE IF NOT EXISTS trajectory_summaries (
                    experiment_id INTEGER NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
                    track_id INTEGER NOT NULL,
                    distance_mm REAL NOT NULL,
                    mean_speed_mm_s REAL NOT NULL,
                    max_speed_mm_s REAL NOT NULL,
                    stationary_fraction REAL NOT NULL,
                    convex_hull_area_mm2 REAL NOT NULL,
                    mean_squared_displacement_json TEXT NOT NULL,
                    occupancy_grid_json TEXT NOT NULL,
                    turning_distribution_json TEXT NOT NULL,
                    PRIMARY KEY (experiment_id, track_id)
                );
                """
            )
            additions = {
                "experiments": {
                    "tank_width_mm": "REAL",
                    "tank_height_mm": "REAL",
                    "tank_depth_mm": "REAL",
                    "notes": "TEXT",
                },
                "trajectories": {
                    "timestamp_sec": "REAL NOT NULL DEFAULT 0",
                    "x_px": "REAL NOT NULL DEFAULT 0",
                    "y_px": "REAL NOT NULL DEFAULT 0",
                    "x_mm": "REAL NOT NULL DEFAULT 0",
                    "y_mm": "REAL NOT NULL DEFAULT 0",
                    "heading_rad": "REAL",
                },
            }
            for table, columns_to_add in additions.items():
                existing = {
                    row["name"]
                    for row in connection.execute(f"PRAGMA table_info({table})")
                }
                for column, definition in columns_to_add.items():
                    if column not in existing:
                        connection.execute(
                            f"ALTER TABLE {table} ADD COLUMN {column} {definition}"
                        )
            connection.execute(
                """UPDATE trajectories
                   SET timestamp_sec = COALESCE(
                       CAST(frame AS REAL) /
                       NULLIF((SELECT fps FROM experiments
                               WHERE id = trajectories.experiment_id), 0), 0),
                       x_px = x,
                       y_px = y,
                       x_mm = COALESCE(
                           x / NULLIF((SELECT px_per_mm FROM experiments
                                       WHERE id = trajectories.experiment_id), 0), 0),
                       y_mm = COALESCE(
                           y / NULLIF((SELECT px_per_mm FROM experiments
                                       WHERE id = trajectories.experiment_id), 0), 0)"""
            )
            connection.execute("PRAGMA user_version = 2")

    def create_experiment(
        self,
        name: str,
        video_path: str,
        fps: float,
        px_per_mm: float,
        frame_width: int,
        frame_height: int,
        tank_width_mm: float | None = None,
        tank_height_mm: float | None = None,
        tank_depth_mm: float | None = None,
        notes: str | None = None,
    ) -> int:
        if fps <= 0 or px_per_mm <= 0:
            raise ValueError("fps and px_per_mm must be positive")
        with self._connect() as connection:
            cursor = connection.execute(
                """INSERT INTO experiments
                   (name, video_path, fps, px_per_mm, frame_width, frame_height,
                    tank_width_mm, tank_height_mm, tank_depth_mm, notes)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    name,
                    video_path,
                    fps,
                    px_per_mm,
                    frame_width,
                    frame_height,
                    tank_width_mm,
                    tank_height_mm,
                    tank_depth_mm,
                    notes,
                ),
            )
            return int(cursor.lastrowid)

    def get_experiment(self, experiment_id: int) -> dict[str, object]:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM experiments WHERE id = ?", (experiment_id,)
            ).fetchone()
        if row is None:
            raise KeyError(f"Experiment {experiment_id} does not exist")
        return dict(row)

    def experiment_ids(self) -> list[int]:
        with self._connect() as connection:
            rows = connection.execute("SELECT id FROM experiments ORDER BY id").fetchall()
        return [int(row["id"]) for row in rows]

    def save_points(self, experiment_id: int, points: Iterable[TrackPoint]) -> None:
        with self._connect() as connection:
            experiment = connection.execute(
                "SELECT fps, px_per_mm FROM experiments WHERE id = ?",
                (experiment_id,),
            ).fetchone()
            if experiment is None:
                raise KeyError(f"Experiment {experiment_id} does not exist")
            fps = float(experiment["fps"])
            px_per_mm = float(experiment["px_per_mm"])
            rows = [
                (
                    experiment_id,
                    point.track_id,
                    point.frame,
                    point.x,
                    point.y,
                    point.frame / fps,
                    point.x,
                    point.y,
                    point.x / px_per_mm,
                    point.y / px_per_mm,
                    point.heading_rad,
                    point.distance_mm,
                    point.speed_mm_s,
                    point.angular_velocity_rad_s,
                    point.behavior_label,
                    point.confidence,
                )
                for point in points
            ]
            connection.executemany(
                """INSERT OR REPLACE INTO trajectories
                   (experiment_id, track_id, frame, x, y, timestamp_sec, x_px, y_px,
                    x_mm, y_mm, heading_rad, distance_mm, speed_mm_s,
                    angular_velocity_rad_s, behavior_label, confidence)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                rows,
            )

    def load_points(self, experiment_id: int) -> dict[int, list[TrackPoint]]:
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT track_id, frame, x, y, timestamp_sec, x_px, y_px,
                          x_mm, y_mm, heading_rad, distance_mm, speed_mm_s,
                          angular_velocity_rad_s, behavior_label, confidence
                   FROM trajectories WHERE experiment_id = ?
                   ORDER BY track_id, frame""",
                (experiment_id,),
            ).fetchall()
        tracks: dict[int, list[TrackPoint]] = {}
        for row in rows:
            point = TrackPoint(
                track_id=int(row["track_id"]),
                frame=int(row["frame"]),
                x=float(row["x"]),
                y=float(row["y"]),
                timestamp_sec=float(row["timestamp_sec"]),
                x_mm=float(row["x_mm"]),
                y_mm=float(row["y_mm"]),
                heading_rad=(
                    None if row["heading_rad"] is None else float(row["heading_rad"])
                ),
                distance_mm=float(row["distance_mm"]),
                speed_mm_s=float(row["speed_mm_s"]),
                angular_velocity_rad_s=float(row["angular_velocity_rad_s"]),
                behavior_label=str(row["behavior_label"]),
                confidence=float(row["confidence"]),
            )
            tracks.setdefault(point.track_id, []).append(point)
        return tracks

    def save_summaries(
        self, experiment_id: int, summaries: Iterable[TrackSummary]
    ) -> None:
        with self._connect() as connection:
            connection.executemany(
                """INSERT OR REPLACE INTO trajectory_summaries
                   (experiment_id, track_id, distance_mm, mean_speed_mm_s,
                    max_speed_mm_s, stationary_fraction, convex_hull_area_mm2,
                    mean_squared_displacement_json, occupancy_grid_json,
                    turning_distribution_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                [
                    (
                        experiment_id,
                        item.track_id,
                        item.distance_mm,
                        item.mean_speed_mm_s,
                        item.max_speed_mm_s,
                        item.stationary_fraction,
                        item.convex_hull_area_mm2,
                        json.dumps(item.mean_squared_displacement),
                        json.dumps(item.occupancy_grid),
                        json.dumps(item.turning_distribution),
                    )
                    for item in summaries
                ],
            )

    def load_summaries(self, experiment_id: int) -> list[dict[str, object]]:
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT * FROM trajectory_summaries
                   WHERE experiment_id = ? ORDER BY track_id""",
                (experiment_id,),
            ).fetchall()
        result: list[dict[str, object]] = []
        for row in rows:
            item = dict(row)
            for key in (
                "mean_squared_displacement_json",
                "occupancy_grid_json",
                "turning_distribution_json",
            ):
                item[key.removesuffix("_json")] = json.loads(item.pop(key))
            result.append(item)
        return result

    def export_csv(self, experiment_id: int, output_path: str | Path) -> None:
        """Export point-level labels and measurements in a portable CSV."""
        tracks = self.load_points(experiment_id)
        fieldnames = [*asdict(TrackPoint(0, 0, 0.0, 0.0)).keys(), "x_px", "y_px"]
        with Path(output_path).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            for points in tracks.values():
                for point in points:
                    row = asdict(point)
                    row.update(x_px=point.x_px, y_px=point.y_px)
                    writer.writerow(row)

    def export_parquet(self, experiment_id: int, output_path: str | Path) -> None:
        """Export point-level data to Parquet using pandas and an installed engine."""
        try:
            import pandas as pd
        except ImportError as exc:
            raise RuntimeError("Parquet export requires pandas and pyarrow or fastparquet") from exc
        rows = [
            {
                **asdict(point),
                "x_px": point.x_px,
                "y_px": point.y_px,
            }
            for points in self.load_points(experiment_id).values()
            for point in points
        ]
        try:
            pd.DataFrame(rows).to_parquet(output_path, index=False)
        except ImportError as exc:
            raise RuntimeError(
                "Parquet export requires an optional engine: install pyarrow or fastparquet"
            ) from exc
