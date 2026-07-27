"""Forecasting trajectories and bounded causal training windows.

The state catalog produces one state per segmented event.  Forecasting first compresses
adjacent events assigned to the same state and then predicts the next *known* state that
differs from the current one.  UNKNOWN remains observable context, but is never a target.

The mathematical time target is intentionally kept unchanged:

    delta_t = target_event_start - current_run_last_event_finish

Temporal values are labels and output metadata only.  Transformer inputs contain state
IDs and causal positions, never the duration or finish time of the current run.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import TypedDict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from logan.domain import StateSequence


@dataclass(frozen=True)
class ForecastTrajectory:
    key: str
    states: np.ndarray
    run_start_seconds: np.ndarray
    run_finish_seconds: np.ndarray
    run_start_timestamps: tuple[pd.Timestamp, ...]
    run_finish_timestamps: tuple[pd.Timestamp, ...]
    raw_start_indices: np.ndarray
    raw_end_indices: np.ndarray
    target_states: np.ndarray
    target_positions: np.ndarray
    time_targets: np.ndarray
    valid_targets: np.ndarray
    raw_length: int
    raw_self_transitions: int
    raw_unknown_count: int
    skipped_unknown_transitions: int

    @property
    def compressed_length(self) -> int:
        return int(len(self.states))

    @property
    def target_count(self) -> int:
        return int(self.valid_targets.sum())


def _event_times(
    sequence: StateSequence,
) -> tuple[np.ndarray, np.ndarray, tuple[pd.Timestamp, ...], tuple[pd.Timestamp, ...]]:
    length = len(sequence.states)
    if sequence.start_timestamps and sequence.finish_timestamps:
        starts = tuple(pd.Timestamp(value) for value in sequence.start_timestamps)
        finishes = tuple(pd.Timestamp(value) for value in sequence.finish_timestamps)
        origin = starts[0] if starts else pd.Timestamp(0, unit="s", tz="UTC")
        start_seconds = np.asarray(
            [(value - origin).total_seconds() for value in starts], dtype=np.float64
        )
        finish_seconds = np.asarray(
            [(value - origin).total_seconds() for value in finishes], dtype=np.float64
        )
        return start_seconds, finish_seconds, starts, finishes

    starts_seconds = np.zeros(length, dtype=np.float64)
    for index in range(1, length):
        starts_seconds[index] = (
            starts_seconds[index - 1]
            + float(sequence.durations[index - 1])
            + float(sequence.gaps[index])
        )
    finishes_seconds = starts_seconds + np.asarray(sequence.durations, dtype=np.float64)
    return starts_seconds, finishes_seconds, (), ()


def compress_state_sequence(
    sequence: StateSequence,
    unknown_state: int = 0,
) -> ForecastTrajectory:
    """Run-length compress an event-state sequence and construct leak-free targets."""
    sequence.validate()
    raw_states = np.asarray(sequence.states, dtype=np.int64)
    if raw_states.size == 0:
        return ForecastTrajectory(
            sequence.key.serialized,
            raw_states,
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            (),
            (),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=bool),
            0,
            0,
            0,
            0,
        )

    starts, finishes, start_timestamps, finish_timestamps = _event_times(sequence)
    run_starts = np.r_[0, np.flatnonzero(raw_states[1:] != raw_states[:-1]) + 1]
    run_ends = np.r_[run_starts[1:], len(raw_states)]
    states = raw_states[run_starts]
    run_start_seconds = starts[run_starts]
    run_finish_seconds = finishes[run_ends - 1]
    run_start_stamps = (
        tuple(start_timestamps[int(index)] for index in run_starts) if start_timestamps else ()
    )
    run_finish_stamps = (
        tuple(finish_timestamps[int(index - 1)] for index in run_ends) if finish_timestamps else ()
    )

    target_states = np.full(len(states), -100, dtype=np.int64)
    target_positions = np.full(len(states), -1, dtype=np.int64)
    time_targets = np.zeros(len(states), dtype=np.float32)
    valid_targets = np.zeros(len(states), dtype=bool)
    # Each future suffix is represented by its first known state and the first later
    # known state that differs from it.  This finds the required target in O(runs),
    # including A, UNKNOWN, A, UNKNOWN, ..., B without a quadratic scan.
    first_position = -1
    first_state = -1
    second_different_position = -1
    for current in range(len(states) - 1, -1, -1):
        current_state = int(states[current])
        candidate = (
            first_position
            if first_position >= 0 and first_state != current_state
            else second_different_position
        )
        if candidate >= 0:
            delta = float(run_start_seconds[candidate] - run_finish_seconds[current])
            if delta < 0:
                raise ValueError(f"negative next-event delay in {sequence.key.serialized}: {delta}")
            target_states[current] = int(states[candidate])
            target_positions[current] = candidate
            time_targets[current] = delta
            valid_targets[current] = True
        if current_state != unknown_state:
            if first_position < 0:
                first_position = current
                first_state = current_state
            elif first_state == current_state:
                first_position = current
            else:
                second_different_position = first_position
                first_position = current
                first_state = current_state

    skipped_unknown = int(np.sum(states[1:] == unknown_state))

    return ForecastTrajectory(
        key=sequence.key.serialized,
        states=states,
        run_start_seconds=run_start_seconds,
        run_finish_seconds=run_finish_seconds,
        run_start_timestamps=run_start_stamps,
        run_finish_timestamps=run_finish_stamps,
        raw_start_indices=run_starts.astype(np.int64),
        raw_end_indices=run_ends.astype(np.int64),
        target_states=target_states,
        target_positions=target_positions,
        time_targets=time_targets,
        valid_targets=valid_targets,
        raw_length=len(raw_states),
        raw_self_transitions=int(np.sum(raw_states[1:] == raw_states[:-1])),
        raw_unknown_count=int(np.sum(raw_states == unknown_state)),
        skipped_unknown_transitions=skipped_unknown,
    )


def build_forecast_trajectories(
    sequences: Sequence[StateSequence], unknown_state: int = 0
) -> list[ForecastTrajectory]:
    return [compress_state_sequence(sequence, unknown_state) for sequence in sequences]


@dataclass(frozen=True)
class ForecastWindow:
    trajectory_index: int
    start: int
    stop: int

    @property
    def length(self) -> int:
        return self.stop - self.start


def causal_windows(
    trajectories: Sequence[ForecastTrajectory],
    maximum_context_length: int,
    window_stride: int,
) -> list[ForecastWindow]:
    if maximum_context_length < 1:
        raise ValueError("maximum_context_length must be positive")
    if not 1 <= window_stride <= maximum_context_length:
        raise ValueError("window_stride must lie in [1, maximum_context_length]")
    windows: list[ForecastWindow] = []
    for trajectory_index, trajectory in enumerate(trajectories):
        for start in range(0, trajectory.compressed_length, window_stride):
            stop = min(trajectory.compressed_length, start + maximum_context_length)
            if np.any(trajectory.valid_targets[start:stop]):
                windows.append(ForecastWindow(trajectory_index, start, stop))
    return windows


class ForecastItem(TypedDict):
    key: str
    incident_index: int
    window_start: int
    states: np.ndarray
    targets: np.ndarray
    time_targets: np.ndarray
    valid: np.ndarray
    target_weights: np.ndarray
    global_positions: np.ndarray


class ForecastBatch(TypedDict):
    keys: list[str]
    incident_indices: torch.Tensor
    window_starts: torch.Tensor
    states: torch.Tensor
    targets: torch.Tensor
    time_targets: torch.Tensor
    valid: torch.Tensor
    target_weights: torch.Tensor
    global_positions: torch.Tensor


class WindowedForecastDataset(Dataset[ForecastItem]):
    def __init__(
        self,
        trajectories: Sequence[ForecastTrajectory],
        maximum_context_length: int,
        window_stride: int,
    ):
        self.trajectories = list(trajectories)
        self.windows = causal_windows(self.trajectories, maximum_context_length, window_stride)
        if not self.windows:
            raise ValueError("forecast dataset has no valid next-state targets")
        multiplicities: Counter[tuple[int, int]] = Counter()
        for window in self.windows:
            trajectory = self.trajectories[window.trajectory_index]
            for position in range(window.start, window.stop):
                if bool(trajectory.valid_targets[position]):
                    multiplicities[(window.trajectory_index, position)] += 1
        self._multiplicities = multiplicities

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> ForecastItem:
        window = self.windows[index]
        trajectory = self.trajectories[window.trajectory_index]
        positions = np.arange(window.start, window.stop, dtype=np.int64)
        valid = trajectory.valid_targets[window.start : window.stop].copy()
        target_weights = np.zeros(window.length, dtype=np.float32)
        for local, position in enumerate(positions):
            if valid[local]:
                target_weights[local] = (
                    1.0 / self._multiplicities[(window.trajectory_index, int(position))]
                )
        return {
            "key": trajectory.key,
            "incident_index": window.trajectory_index,
            "window_start": window.start,
            "states": trajectory.states[window.start : window.stop],
            "targets": trajectory.target_states[window.start : window.stop],
            "time_targets": trajectory.time_targets[window.start : window.stop],
            "valid": valid,
            "target_weights": target_weights,
            "global_positions": positions,
        }

    def incident_chunk_counts(self) -> np.ndarray:
        result = np.zeros(len(self.trajectories), dtype=np.int64)
        for window in self.windows:
            result[window.trajectory_index] += 1
        return result

    def lengths(self) -> np.ndarray:
        return np.asarray([window.length for window in self.windows], dtype=np.int64)


def collate_windows(items: Sequence[ForecastItem], padding_state: int) -> ForecastBatch:
    maximum = max(len(item["states"]) for item in items)
    batch = len(items)
    states = torch.full((batch, maximum), padding_state, dtype=torch.long)
    targets = torch.full((batch, maximum), -100, dtype=torch.long)
    time_targets = torch.zeros((batch, maximum), dtype=torch.float32)
    valid = torch.zeros((batch, maximum), dtype=torch.bool)
    target_weights = torch.zeros((batch, maximum), dtype=torch.float32)
    global_positions = torch.full((batch, maximum), -1, dtype=torch.long)
    keys: list[str] = []
    incident_indices = torch.empty(batch, dtype=torch.long)
    window_starts = torch.empty(batch, dtype=torch.long)
    for row, item in enumerate(items):
        length = len(item["states"])
        states[row, :length] = torch.from_numpy(item["states"])
        targets[row, :length] = torch.from_numpy(item["targets"])
        time_targets[row, :length] = torch.from_numpy(item["time_targets"])
        valid[row, :length] = torch.from_numpy(item["valid"])
        target_weights[row, :length] = torch.from_numpy(item["target_weights"])
        global_positions[row, :length] = torch.from_numpy(item["global_positions"])
        keys.append(item["key"])
        incident_indices[row] = item["incident_index"]
        window_starts[row] = item["window_start"]
    return {
        "keys": keys,
        "incident_indices": incident_indices,
        "window_starts": window_starts,
        "states": states,
        "targets": targets,
        "time_targets": time_targets,
        "valid": valid,
        "target_weights": target_weights,
        "global_positions": global_positions,
    }


def iter_valid_positions(
    trajectory: ForecastTrajectory,
) -> Iterator[tuple[int, int, float]]:
    for position in np.flatnonzero(trajectory.valid_targets):
        yield (
            int(position),
            int(trajectory.target_states[position]),
            float(trajectory.time_targets[position]),
        )


def _distribution(values: Sequence[int]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "minimum": None,
            "mean": None,
            "p50": None,
            "p90": None,
            "p95": None,
            "p99": None,
            "maximum": None,
        }
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": len(values),
        "minimum": int(array.min()),
        "mean": float(array.mean()),
        "p50": float(np.quantile(array, 0.50)),
        "p90": float(np.quantile(array, 0.90)),
        "p95": float(np.quantile(array, 0.95)),
        "p99": float(np.quantile(array, 0.99)),
        "maximum": int(array.max()),
    }


def trajectory_diagnostics(
    trajectories: Sequence[ForecastTrajectory],
    dataset: WindowedForecastDataset,
    unknown_state: int = 0,
) -> dict[str, object]:
    raw_lengths = [trajectory.raw_length for trajectory in trajectories]
    compressed_lengths = [trajectory.compressed_length for trajectory in trajectories]
    raw_transitions = sum(max(0, length - 1) for length in raw_lengths)
    compressed_transitions = sum(max(0, length - 1) for length in compressed_lengths)
    raw_count = sum(raw_lengths)
    compressed_count = sum(compressed_lengths)
    valid_targets = sum(trajectory.target_count for trajectory in trajectories)
    target_frequencies: Counter[int] = Counter()
    compressed_unknown = 0
    unknown_destination_transitions = 0
    for trajectory in trajectories:
        target_frequencies.update(
            int(value) for value in trajectory.target_states[trajectory.valid_targets]
        )
        compressed_unknown += int(np.sum(trajectory.states == unknown_state))
        if trajectory.compressed_length > 1:
            unknown_destination_transitions += int(np.sum(trajectory.states[1:] == unknown_state))
    return {
        "incident_count": len(trajectories),
        "raw_trajectory_lengths": _distribution(raw_lengths),
        "compressed_trajectory_lengths": _distribution(compressed_lengths),
        "self_transition_share": (
            sum(value.raw_self_transitions for value in trajectories) / raw_transitions
            if raw_transitions
            else 0.0
        ),
        "compression_ratio_compressed_over_raw": (
            compressed_count / raw_count if raw_count else 0.0
        ),
        "chunk_count": len(dataset),
        "chunk_lengths": _distribution(dataset.lengths().tolist()),
        "unknown": {
            "raw_share": (
                sum(value.raw_unknown_count for value in trajectories) / raw_count
                if raw_count
                else 0.0
            ),
            "compressed_share": (
                compressed_unknown / compressed_count if compressed_count else 0.0
            ),
            "skipped_transition_count": unknown_destination_transitions,
            "skipped_transition_share": (
                unknown_destination_transitions / compressed_transitions
                if compressed_transitions
                else 0.0
            ),
        },
        "coverage": valid_targets / compressed_transitions if compressed_transitions else 0.0,
        "valid_target_count": valid_targets,
        "target_class_count": len(target_frequencies),
        "target_frequencies": {
            str(state): count for state, count in sorted(target_frequencies.items())
        },
    }
