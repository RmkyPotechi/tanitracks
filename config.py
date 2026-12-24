"""Default configuration for snail tracking and behavior analysis."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TrackingConfig:
    """Video tracking thresholds; distances are in pixels unless noted."""

    fps: float | None = None
    px_per_mm: float = 1.0
    min_area: float = 20.0
    max_area: float = 10000.0
    foreground_threshold: int = 200
    history: int = 500
    variance_threshold: float = 16.0
    background_learning_rate: float = 0.001
    max_match_distance: float = 30.0
    max_missing_frames: int = 8
    smoothing_window: int = 3
    morphology_kernel: int = 3


@dataclass(frozen=True)
class BehaviorConfig:
    """Speed thresholds in mm/s and image-boundary settings in pixels."""

    resting_speed_mm_s: float = 0.02
    active_speed_mm_s: float = 0.20
    boundary_margin_px: int = 12
    occupancy_grid_shape: tuple[int, int] = (20, 20)
    turning_histogram_bins: int = 18
