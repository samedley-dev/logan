from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd

UNSEEN_ATOMIC_ID = 0


def timedelta_ns_to_seconds(values: np.ndarray) -> np.ndarray:
    nanoseconds = np.asarray(values, dtype=np.int64)
    if np.any(nanoseconds < 0):
        raise ValueError("negative timedelta")
    whole_seconds, remainder_ns = np.divmod(nanoseconds, 1_000_000_000)
    microseconds = remainder_ns // 1_000
    # Match pandas.Timedelta.total_seconds(), including its microsecond precision and
    # floating-point operation order, while retaining a vectorized runtime path.
    return whole_seconds.astype(np.float64) + microseconds.astype(np.float64) / 1_000_000.0


@dataclass(frozen=True, order=True)
class IncidentKey:
    dataset_id: str
    incident_id: str

    @property
    def serialized(self) -> str:
        return f"{self.dataset_id}::{self.incident_id}"


@dataclass(frozen=True)
class Incident:
    key: IncidentKey
    root_cause: str | None
    timestamps: tuple[pd.Timestamp, ...]
    original_positions: tuple[int, ...]
    content: tuple[str, ...]
    drain_messages: tuple[str, ...]
    drain_templates: tuple[str, ...]
    parameters: tuple[Any, ...]
    segmenter_atomic_ids: np.ndarray

    @property
    def messages(self) -> tuple[str, ...]:
        """Canonical message stream from ``Content`` of the selected source layout."""
        return self.content

    @property
    def atomic_ids(self) -> np.ndarray:
        """Backward-compatible view of fold-local segmenter symbols.

        These IDs are deliberately not a persistent event identity.  They depend on the
        train-only vocabulary fitted for the current fold.
        """
        return self.segmenter_atomic_ids

    @property
    def n_messages(self) -> int:
        return len(self.timestamps)

    def with_atomic_ids(self, atomic_ids: np.ndarray) -> Incident:
        values = np.asarray(atomic_ids, dtype=np.int64)
        if values.shape != (self.n_messages,):
            raise ValueError("atomic ID count does not match messages")
        return replace(self, segmenter_atomic_ids=values)

    def segmenter_view(self) -> SegmenterIncident:
        timestamp_ns = np.fromiter(
            (timestamp.value for timestamp in self.timestamps),
            dtype=np.int64,
            count=self.n_messages,
        )
        gap_nanoseconds = np.diff(timestamp_ns)
        if np.any(gap_nanoseconds < 0):
            raise ValueError(f"negative message gap in {self.key.serialized}")
        gaps_seconds = timedelta_ns_to_seconds(gap_nanoseconds)
        timestamp_ns.flags.writeable = False
        gaps_seconds.flags.writeable = False
        return SegmenterIncident(
            self.key,
            self.timestamps,
            self.original_positions,
            self.content,
            self.drain_messages,
            self.drain_templates,
            self.segmenter_atomic_ids,
            timestamp_ns,
            gaps_seconds,
        )


@dataclass(frozen=True)
class SegmenterIncident:
    key: IncidentKey
    timestamps: tuple[pd.Timestamp, ...]
    original_positions: tuple[int, ...]
    content: tuple[str, ...]
    drain_messages: tuple[str, ...]
    drain_templates: tuple[str, ...]
    segmenter_atomic_ids: np.ndarray
    timestamp_ns: np.ndarray
    gaps_seconds: np.ndarray

    @property
    def messages(self) -> tuple[str, ...]:
        """Canonical message stream from ``Content`` of the selected source layout."""
        return self.content

    @property
    def n_messages(self) -> int:
        return len(self.timestamps)

    @property
    def atomic_ids(self) -> np.ndarray:
        """Backward-compatible alias for fold-local segmentation symbols."""
        return self.segmenter_atomic_ids


class BoundaryProvenance(str, Enum):
    START = "START"
    END = "END"
    TIME = "TIME"
    VE = "VE"
    TIME_AND_VE = "TIME_AND_VE"


@dataclass(frozen=True)
class Boundary:
    position: int
    provenance: BoundaryProvenance
    score: float = 0.0


@dataclass(frozen=True)
class EventOccurrence:
    occurrence_id: int
    start_idx: int
    end_idx: int
    start_position: int
    end_position: int
    left_boundary_provenance: BoundaryProvenance

    @property
    def length(self) -> int:
        return self.end_idx - self.start_idx


@dataclass(frozen=True)
class SegmentationResult:
    incident_key: IncidentKey
    boundaries: tuple[Boundary, ...]
    occurrences: tuple[EventOccurrence, ...]

    def validate(self, n_messages: int) -> None:
        positions = [boundary.position for boundary in self.boundaries]
        if not positions or positions[0] != 0 or positions[-1] != n_messages:
            raise ValueError("segmentation boundaries must start at 0 and finish at N")
        if positions != sorted(set(positions)):
            raise ValueError("segmentation boundaries must be ordered and unique")
        if len(self.occurrences) != len(positions) - 1:
            raise ValueError("occurrences do not align with boundaries")
        cursor = 0
        for expected_id, occurrence in enumerate(self.occurrences):
            if occurrence.occurrence_id != expected_id:
                raise ValueError("occurrence IDs are not contiguous")
            if occurrence.start_idx != cursor or occurrence.end_idx <= occurrence.start_idx:
                raise ValueError("occurrences are not an exhaustive non-overlapping partition")
            cursor = occurrence.end_idx
        if cursor != n_messages:
            raise ValueError("final event was lost")


@dataclass(frozen=True)
class StateSequence:
    key: IncidentKey
    states: tuple[int, ...]
    durations: tuple[float, ...]
    gaps: tuple[float, ...]
    exact_signatures: tuple[str, ...] = ()
    start_timestamps: tuple[pd.Timestamp, ...] = ()
    finish_timestamps: tuple[pd.Timestamp, ...] = ()

    def validate(self) -> None:
        if not (len(self.states) == len(self.durations) == len(self.gaps)):
            raise ValueError("state sequence components do not align")
        if self.exact_signatures and len(self.exact_signatures) != len(self.states):
            raise ValueError("state sequence signatures do not align")
        for stamps in (self.start_timestamps, self.finish_timestamps):
            if stamps and len(stamps) != len(self.states):
                raise ValueError("state sequence timestamps do not align")
        if any(value < 0 for value in (*self.durations, *self.gaps)):
            raise ValueError("negative duration or gap")
