from __future__ import annotations

import csv
import importlib.util
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np

from analyzer import TrajectoryAnalyzer, export_training_dataset
from config import BehaviorConfig, TrackingConfig
from db import Database
from tracker import Detection, NearestCentroidTracker, TrackPoint, track_video
from visualizer import render_video


class TrackerTests(unittest.TestCase):
    def test_association_interpolates_short_occlusion(self) -> None:
        tracker = NearestCentroidTracker(
            TrackingConfig(max_match_distance=20, max_missing_frames=2, smoothing_window=1)
        )
        tracker.update(0, [Detection(10, 10)])
        tracker.update(1, [])
        tracker.update(2, [Detection(14, 10)])
        result = tracker.finish(3)
        self.assertEqual(list(result), [1])
        self.assertEqual([point.frame for point in result[1]], [0, 1, 2])
        self.assertAlmostEqual(result[1][1].x, 12.0)


class AnalyzerTests(unittest.TestCase):
    def test_kinematics_labels_and_summary(self) -> None:
        points = [
            TrackPoint(1, frame, x, y)
            for frame, (x, y) in enumerate(((20, 20), (20, 20), (30, 20), (40, 20)))
        ]
        analyzer = TrajectoryAnalyzer(
            fps=10,
            px_per_mm=10,
            config=BehaviorConfig(resting_speed_mm_s=0.02, active_speed_mm_s=0.5),
            frame_size=(100, 100),
        )
        analyzed = analyzer.analyze_track(points)
        self.assertEqual(analyzed[0].behavior_label, "resting")
        self.assertAlmostEqual(analyzed[1].speed_mm_s, 0.0)
        self.assertAlmostEqual(analyzed[2].speed_mm_s, 10.0)
        self.assertEqual(analyzed[2].behavior_label, "active_move")
        summary = analyzer.summarize(points)
        self.assertAlmostEqual(summary.distance_mm, 2.0)
        self.assertEqual(summary.stationary_fraction, 0.5)
        self.assertEqual(len(summary.occupancy_grid), 20)
        self.assertTrue(summary.mean_squared_displacement)

    def test_boundary_and_dataset_export(self) -> None:
        points = [TrackPoint(3, 0, 2, 40), TrackPoint(3, 1, 2, 40)]
        analyzer = TrajectoryAnalyzer(1, frame_size=(100, 100))
        labeled = analyzer.analyze_track(points)
        self.assertEqual(labeled[0].behavior_label, "boundary_stay")
        self.assertEqual(analyzer.summarize(points).stationary_fraction, 1.0)
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "dataset.csv"
            export_training_dataset({3: labeled}, csv_path, 1)
            with csv_path.open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(rows[0]["behavior_label"], "boundary_stay")
            self.assertEqual(rows[0]["timestamp_sec"], "0.0")
            self.assertEqual(rows[0]["x_mm"], "2.0")
            npz_path = Path(directory) / "dataset.npz"
            export_training_dataset({3: labeled}, npz_path, 1, px_per_mm=2)
            with np.load(npz_path) as data:
                self.assertEqual(data["X"].shape, (2, 6))
                self.assertEqual(data["y"].tolist(), ["boundary_stay"] * 2)
                self.assertEqual(data["timestamp_sec"].tolist(), [0.0, 1.0])
                self.assertEqual(data["x_mm"].tolist(), [1.0, 1.0])


class DatabaseTests(unittest.TestCase):
    def test_round_trip_points_summaries_and_csv(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Database(Path(directory) / "test.sqlite3")
            experiment_id = database.create_experiment(
                "test",
                "test.mp4",
                10,
                2,
                100,
                80,
                tank_width_mm=300,
                tank_height_mm=200,
                tank_depth_mm=100,
                notes="LED lighting",
            )
            points = [TrackPoint(1, 0, 2, 3), TrackPoint(1, 1, 4, 3)]
            database.save_points(experiment_id, points)
            analyzer = TrajectoryAnalyzer(10, 2, frame_size=(80, 100))
            analyzed = analyzer.analyze_track(points)
            database.save_points(experiment_id, analyzed)
            summary = analyzer.summarize(points)
            database.save_summaries(experiment_id, [summary])
            loaded = database.load_points(experiment_id)[1]
            self.assertAlmostEqual(loaded[1].speed_mm_s, 10.0)
            self.assertAlmostEqual(loaded[1].timestamp_sec, 0.1)
            self.assertEqual((loaded[1].x_px, loaded[1].y_px), (4.0, 3.0))
            self.assertEqual((loaded[1].x_mm, loaded[1].y_mm), (2.0, 1.5))
            self.assertAlmostEqual(loaded[1].heading_rad, 0.0)
            experiment = database.get_experiment(experiment_id)
            self.assertEqual(
                (
                    experiment["tank_width_mm"],
                    experiment["tank_height_mm"],
                    experiment["tank_depth_mm"],
                ),
                (300, 200, 100),
            )
            self.assertEqual(experiment["notes"], "LED lighting")
            self.assertEqual(database.load_summaries(experiment_id)[0]["track_id"], 1)
            export_path = Path(directory) / "points.csv"
            database.export_csv(experiment_id, export_path)
            with export_path.open(encoding="utf-8", newline="") as file:
                exported = list(csv.DictReader(file))
            self.assertEqual(exported[1]["timestamp_sec"], "0.1")
            self.assertEqual(exported[1]["x_mm"], "2.0")
            self.assertEqual(exported[1]["heading_rad"], "0.0")

    def test_existing_database_is_migrated_and_backfilled(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.sqlite3"
            with closing(sqlite3.connect(path)) as connection:
                connection.executescript(
                    """
                    CREATE TABLE experiments (
                        id INTEGER PRIMARY KEY, name TEXT NOT NULL, video_path TEXT NOT NULL,
                        fps REAL NOT NULL, px_per_mm REAL NOT NULL,
                        frame_width INTEGER NOT NULL, frame_height INTEGER NOT NULL,
                        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                    );
                    CREATE TABLE trajectories (
                        experiment_id INTEGER NOT NULL, track_id INTEGER NOT NULL,
                        frame INTEGER NOT NULL, x REAL NOT NULL, y REAL NOT NULL,
                        distance_mm REAL NOT NULL DEFAULT 0,
                        speed_mm_s REAL NOT NULL DEFAULT 0,
                        angular_velocity_rad_s REAL NOT NULL DEFAULT 0,
                        behavior_label TEXT NOT NULL DEFAULT 'unknown',
                        confidence REAL NOT NULL DEFAULT 0,
                        PRIMARY KEY (experiment_id, track_id, frame)
                    );
                    INSERT INTO experiments
                        (id, name, video_path, fps, px_per_mm, frame_width, frame_height)
                    VALUES (1, 'legacy', 'old.mp4', 5, 4, 100, 80);
                    INSERT INTO trajectories (experiment_id, track_id, frame, x, y)
                    VALUES (1, 7, 25, 12, 8);
                    """
                )
                connection.commit()
            database = Database(path)
            experiment = database.get_experiment(1)
            point = database.load_points(1)[7][0]
            with closing(sqlite3.connect(path)) as connection:
                schema_version = connection.execute("PRAGMA user_version").fetchone()[0]
            self.assertEqual(schema_version, 2)
            self.assertIsNone(experiment["tank_width_mm"])
            self.assertAlmostEqual(point.timestamp_sec, 5.0)
            self.assertEqual((point.x_px, point.y_px), (12.0, 8.0))
            self.assertEqual((point.x_mm, point.y_mm), (3.0, 2.0))

    @unittest.skipUnless(
        importlib.util.find_spec("pyarrow") or importlib.util.find_spec("fastparquet"),
        "Parquet engine is not installed",
    )
    def test_parquet_export(self) -> None:
        import pandas as pd

        with tempfile.TemporaryDirectory() as directory:
            database = Database(Path(directory) / "test.sqlite3")
            experiment_id = database.create_experiment("test", "test.mp4", 10, 1, 100, 80)
            database.save_points(experiment_id, [TrackPoint(2, 0, 3, 4)])
            output_path = Path(directory) / "points.parquet"
            database.export_parquet(experiment_id, output_path)
            exported = pd.read_parquet(output_path)
            self.assertEqual(exported.loc[0, "track_id"], 2)
            self.assertTrue(
                {
                    "timestamp_sec",
                    "x_px",
                    "y_px",
                    "x_mm",
                    "y_mm",
                    "heading_rad",
                }.issubset(exported.columns)
            )


class VideoTests(unittest.TestCase):
    def test_track_video_detects_synthetic_moving_snail(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "moving_snail.avi"
            writer = cv2.VideoWriter(
                str(source), cv2.VideoWriter_fourcc(*"MJPG"), 10, (80, 60)
            )
            self.assertTrue(writer.isOpened(), "AVI encoder is unavailable")
            for frame_index in range(12):
                frame = np.zeros((60, 80, 3), dtype=np.uint8)
                if frame_index >= 3:
                    center = (15 + (frame_index - 3) * 2, 30)
                    cv2.ellipse(frame, center, (6, 4), 0, 0, 360, (255, 255, 255), -1)
                writer.write(frame)
            writer.release()
            result = track_video(
                source,
                TrackingConfig(
                    min_area=20,
                    max_area=500,
                    max_match_distance=12,
                    smoothing_window=1,
                ),
            )
            fps, width, height, frame_count, tracks = result
            self.assertEqual((fps, width, height, frame_count), (10.0, 80, 60, 12))
            self.assertTrue(any(len(points) >= 5 for points in tracks.values()))

    def test_render_writes_readable_synthetic_mp4(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.mp4"
            output = Path(directory) / "rendered.mp4"
            writer = cv2.VideoWriter(
                str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48)
            )
            self.assertTrue(writer.isOpened(), "MP4 encoder is unavailable")
            for _ in range(4):
                writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
            writer.release()
            tracks = {
                1: [
                    TrackPoint(1, 0, 10, 10, behavior_label="resting"),
                    TrackPoint(1, 1, 15, 12, behavior_label="slow_search"),
                    TrackPoint(1, 2, 20, 14, behavior_label="active_move"),
                ]
            }
            render_video(source, output, tracks, fps=10, history_frames=2)
            capture = cv2.VideoCapture(str(output))
            self.assertTrue(capture.isOpened())
            self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 4)
            ok, frame = capture.read()
            capture.release()
            self.assertTrue(ok)
            self.assertEqual(frame.shape[:2], (48, 64))


if __name__ == "__main__":
    unittest.main()
