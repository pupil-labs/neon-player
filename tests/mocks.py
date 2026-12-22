from collections.abc import Iterable
from typing import SupportsFloat

import numpy as np
from pupil_labs.neon_recording.timeseries.events import EventArray
from pupil_labs.neon_recording.timeseries.gaze import GazeArray
from pupil_labs.neon_recording.timeseries.worn import WornArray


class MockBlinks:
    """Minimal stand-in for `NeonRecording.blinks` with start and stop times."""

    def __init__(self, start_time: list[int], stop_time: list[int]) -> None:
        self.start_time = np.array(start_time, dtype=np.int64)
        self.stop_time = np.array(stop_time, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.start_time)


def mock_event_timeseries(
    events_dict: dict[str, list[int]], sort: bool = True
) -> EventArray:
    all_events = []
    for event_name, timestamps in events_dict.items():
        all_events.extend((ts, event_name) for ts in timestamps)
    if sort:
        all_events = sorted(all_events, key=lambda x: x[0])

    data = np.array(
        [
            np.void(
                (ts, event_name), dtype=[("time", np.int64), ("event", np.str_, 50)]
            )
            for ts, event_name in all_events
        ]
    )
    data = data.view(EventArray)

    return data


def mock_gaze_timeseries(
    time: Iterable[SupportsFloat],
    point_x: Iterable[SupportsFloat],
    point_y: Iterable[SupportsFloat],
) -> GazeArray:
    data = np.array(
        [
            np.void(
                (ts, x, y),
                dtype=[
                    ("time", np.int64),
                    ("point_x", np.float64),
                    ("point_y", np.float64),
                ],
            )
            for ts, x, y in zip(time, point_x, point_y, strict=False)
        ]
    )
    data = data.view(GazeArray)

    return data


def mock_scene_timeseries(timestamps: Iterable[SupportsFloat]) -> np.ndarray:
    data = np.array(
        [
            np.void((ts, idx), dtype=[("time", np.int64), ("idx", np.int64)])
            for idx, ts in enumerate(timestamps)
        ]
    )

    return data


def mock_worn_timeseries(timestamps: np.ndarray, worn: np.ndarray) -> np.recarray:
    data = np.array(
        [
            np.void((ts, worn_datum), dtype=[("time", np.int64), ("worn", np.float64)])
            for ts, worn_datum in zip(timestamps, worn, strict=False)
        ]
    )
    data = data.view(WornArray)

    return data
