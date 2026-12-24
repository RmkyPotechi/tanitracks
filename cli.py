"""Command-line tools for tracking, analysis, rendering, and dataset export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from analyzer import TrajectoryAnalyzer, export_training_dataset
from config import BehaviorConfig, TrackingConfig
from db import Database
from tracker import track_video
from visualizer import render_video, save_heatmap, save_timeline, save_trajectory_plot


def _database(path: str) -> Database:
    return Database(path)


def _add_database_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--db", default="snail_tracking.sqlite3", help="SQLite database path")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Track and analyze snail behavior in video")
    commands = parser.add_subparsers(dest="command", required=True)

    track = commands.add_parser("track", help="Detect individuals and store trajectories")
    track.add_argument("video", help="Input video file")
    track.add_argument("--name", default=None, help="Experiment name (defaults to video stem)")
    track.add_argument("--fps", type=float, help="Override video FPS")
    track.add_argument("--px-per-mm", type=float, default=1.0)
    track.add_argument("--min-area", type=float, default=20.0)
    track.add_argument("--max-area", type=float, default=10000.0)
    track.add_argument("--max-match-distance", type=float, default=30.0)
    track.add_argument("--max-missing-frames", type=int, default=8)
    track.add_argument("--tank-width-mm", type=float)
    track.add_argument("--tank-height-mm", type=float)
    track.add_argument("--tank-depth-mm", type=float)
    track.add_argument("--notes", help="Optional experiment notes")
    _add_database_argument(track)

    analyze = commands.add_parser("analyze", help="Calculate behavior labels and summaries")
    analyze.add_argument("experiment_id", type=int)
    analyze.add_argument("--resting-speed", type=float, default=0.02, help="Resting threshold (mm/s)")
    analyze.add_argument("--active-speed", type=float, default=0.20, help="Active movement threshold (mm/s)")
    _add_database_argument(analyze)

    render = commands.add_parser("render", help="Render analyzed trajectories over the source video")
    render.add_argument("experiment_id", type=int)
    render.add_argument("--output", required=True)
    render.add_argument("--history-frames", type=int, default=100)
    _add_database_argument(render)

    export = commands.add_parser(
        "export-dataset", help="Export labeled features to CSV, NPZ, or Parquet"
    )
    export.add_argument("experiment_id", type=int)
    export.add_argument(
        "--output", required=True, help="Output .csv, .npz, or .parquet file"
    )
    _add_database_argument(export)

    plots = commands.add_parser("plots", help="Save trajectory, occupancy, and timeline plots")
    plots.add_argument("experiment_id", type=int)
    plots.add_argument("--output-dir", required=True)
    _add_database_argument(plots)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    database = _database(args.db)
    if args.command == "track":
        config = TrackingConfig(
            fps=args.fps,
            px_per_mm=args.px_per_mm,
            min_area=args.min_area,
            max_area=args.max_area,
            max_match_distance=args.max_match_distance,
            max_missing_frames=args.max_missing_frames,
        )
        fps, width, height, frame_count, tracks = track_video(args.video, config)
        experiment_id = database.create_experiment(
            args.name or Path(args.video).stem,
            str(Path(args.video).resolve()),
            fps,
            args.px_per_mm,
            width,
            height,
            tank_width_mm=args.tank_width_mm,
            tank_height_mm=args.tank_height_mm,
            tank_depth_mm=args.tank_depth_mm,
            notes=args.notes,
        )
        database.save_points(
            experiment_id, (point for points in tracks.values() for point in points)
        )
        print(json.dumps({"experiment_id": experiment_id, "tracks": len(tracks), "frames": frame_count}))
    elif args.command == "analyze":
        experiment = database.get_experiment(args.experiment_id)
        tracks = database.load_points(args.experiment_id)
        analyzer = TrajectoryAnalyzer(
            fps=float(experiment["fps"]),
            px_per_mm=float(experiment["px_per_mm"]),
            config=BehaviorConfig(
                resting_speed_mm_s=args.resting_speed,
                active_speed_mm_s=args.active_speed,
            ),
            frame_size=(int(experiment["frame_height"]), int(experiment["frame_width"])),
        )
        analyzed = {track_id: analyzer.analyze_track(points) for track_id, points in tracks.items()}
        database.save_points(
            args.experiment_id,
            (point for points in analyzed.values() for point in points),
        )
        database.save_summaries(
            args.experiment_id,
            (analyzer.summarize(points) for points in tracks.values()),
        )
        print(json.dumps({"summarized_tracks": len(analyzed)}))
    elif args.command == "render":
        experiment = database.get_experiment(args.experiment_id)
        render_video(
            str(experiment["video_path"]),
            args.output,
            database.load_points(args.experiment_id),
            fps=float(experiment["fps"]),
            history_frames=args.history_frames,
        )
        print(args.output)
    elif args.command == "export-dataset":
        experiment = database.get_experiment(args.experiment_id)
        if Path(args.output).suffix.lower() == ".parquet":
            database.export_parquet(args.experiment_id, args.output)
        else:
            export_training_dataset(
                database.load_points(args.experiment_id),
                args.output,
                float(experiment["fps"]),
                float(experiment["px_per_mm"]),
            )
        print(args.output)
    elif args.command == "plots":
        experiment = database.get_experiment(args.experiment_id)
        tracks = database.load_points(args.experiment_id)
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        size = (int(experiment["frame_height"]), int(experiment["frame_width"]))
        save_trajectory_plot(tracks, output_dir / "trajectories.png")
        save_heatmap(tracks, output_dir / "occupancy_heatmap.png", size)
        save_timeline(tracks, output_dir / "behavior_timeline.png", float(experiment["fps"]))
        print(str(output_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
