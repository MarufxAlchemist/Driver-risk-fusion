"""Real-time sliding-window inference and replay engine (P3-D1)."""

from driverisk.inference.predictor import (
    CheckpointLoadError,
    CheckpointPredictor,
    Prediction,
    StubPredictor,
    WindowInput,
    WindowPredictor,
    load_predictor,
    save_checkpoint,
)
from driverisk.inference.replay import (
    ReplayConfig,
    ReplayEngine,
    ReplayResult,
    build_alert,
    compute_risky_segments,
    find_processed_trip,
    iter_windows,
    load_trip_frame,
)

__all__ = [
    "CheckpointLoadError",
    "CheckpointPredictor",
    "Prediction",
    "ReplayConfig",
    "ReplayEngine",
    "ReplayResult",
    "StubPredictor",
    "WindowInput",
    "WindowPredictor",
    "build_alert",
    "compute_risky_segments",
    "find_processed_trip",
    "iter_windows",
    "load_predictor",
    "load_trip_frame",
    "save_checkpoint",
]
