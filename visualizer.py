"""Video overlays and trajectory diagnostic plots."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tracker import TrackPoint


def render_video(
    video_path: str | Path,
    output_path: str | Path,
    tracks: Mapping[int, Sequence[TrackPoint]],
    fps: float | None = None,
    history_frames: int = 100,
) -> None:
    """Save an MP4 overlay with IDs, recent paths, behavior, and elapsed time."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise OSError(f"Could not open video: {video_path}")
    source_fps = fps or float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if source_fps <= 0 or width <= 0 or height <= 0:
        capture.release()
        raise ValueError("Input video must report a valid FPS and frame dimensions")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), source_fps, (width, height)
    )
    if not writer.isOpened():
        capture.release()
        raise OSError(f"Could not create output video: {output_path}")
    by_frame: dict[int, list[TrackPoint]] = {}
    for points in tracks.values():
        for point in points:
            by_frame.setdefault(point.frame, []).append(point)
    colors = {
        track_id: (
            int((track_id * 73) % 255),
            int((track_id * 151) % 255),
            int((track_id * 199) % 255),
        )
        for track_id in tracks
    }
    frame_index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            for point in by_frame.get(frame_index, []):
                color = colors[point.track_id]
                history = [
                    item
                    for item in tracks[point.track_id]
                    if frame_index - history_frames <= item.frame <= frame_index
                ]
                for first, second in zip(history, history[1:]):
                    cv2.line(
                        frame,
                        (round(first.x), round(first.y)),
                        (round(second.x), round(second.y)),
                        color,
                        2,
                    )
                center = (round(point.x), round(point.y))
                cv2.circle(frame, center, 5, color, -1)
                label = f"ID {point.track_id} | {point.behavior_label} | {frame_index / source_fps:.1f}s"
                cv2.putText(
                    frame,
                    label,
                    (max(0, center[0] + 8), max(18, center[1] - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    1,
                    cv2.LINE_AA,
                )
            writer.write(frame)
            frame_index += 1
    finally:
        capture.release()
        writer.release()


def save_trajectory_plot(
    tracks: Mapping[int, Sequence[TrackPoint]], output_path: str | Path
) -> None:
    fig, axis = plt.subplots()
    for track_id, points in tracks.items():
        axis.plot([point.x for point in points], [point.y for point in points], label=f"ID {track_id}")
    axis.set(title="Snail trajectories", xlabel="x (pixels)", ylabel="y (pixels)")
    axis.invert_yaxis()
    if tracks:
        axis.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_heatmap(
    tracks: Mapping[int, Sequence[TrackPoint]],
    output_path: str | Path,
    frame_size: tuple[int, int],
    grid_shape: tuple[int, int] = (50, 50),
) -> None:
    height, width = frame_size
    heatmap = np.zeros(grid_shape, dtype=float)
    for points in tracks.values():
        for point in points:
            col = int(np.clip(point.x / max(width, 1) * grid_shape[1], 0, grid_shape[1] - 1))
            row = int(np.clip(point.y / max(height, 1) * grid_shape[0], 0, grid_shape[0] - 1))
            heatmap[row, col] += 1
    fig, axis = plt.subplots()
    image = axis.imshow(heatmap, origin="upper", extent=(0, width, height, 0), cmap="inferno")
    axis.set(title="Occupancy heatmap", xlabel="x (pixels)", ylabel="y (pixels)")
    fig.colorbar(image, ax=axis, label="observations")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_timeline(
    tracks: Mapping[int, Sequence[TrackPoint]], output_path: str | Path, fps: float
) -> None:
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 6))
    for track_id, points in tracks.items():
        times = [point.frame / fps for point in points]
        axes[0].plot(times, [point.speed_mm_s for point in points], label=f"ID {track_id}")
        labels = {name: index for index, name in enumerate(("resting", "slow_search", "active_move", "boundary_stay"))}
        axes[1].step(times, [labels.get(point.behavior_label, -1) for point in points], where="post", label=f"ID {track_id}")
    axes[0].set_ylabel("Speed (mm/s)")
    axes[0].set_title("Speed and behavior timeline")
    axes[1].set_yticks(range(4), ("resting", "slow_search", "active_move", "boundary_stay"))
    axes[1].set_xlabel("Elapsed time (s)")
    if tracks:
        axes[0].legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
