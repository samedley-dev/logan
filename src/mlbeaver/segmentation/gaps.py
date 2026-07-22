from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from typing_extensions import Self

from mlbeaver.domain import Boundary, BoundaryProvenance, SegmentationResult, SegmenterIncident
from mlbeaver.segmentation.base import Segmenter


def consecutive_gaps(incident: SegmenterIncident) -> tuple[float, ...]:
    if np.any(~np.isfinite(incident.gaps_seconds)):
        raise ValueError(f"non-finite message gap in {incident.key.serialized}")
    if np.any(incident.gaps_seconds < 0):
        raise ValueError(f"negative message gap in {incident.key.serialized}")
    return tuple(float(value) for value in incident.gaps_seconds)


@dataclass
class TimeGapSegmenter(Segmenter):
    threshold_seconds: float
    name: str = "time_gap"

    def __post_init__(self) -> None:
        if not math.isfinite(self.threshold_seconds) or self.threshold_seconds <= 0:
            raise ValueError("time-gap threshold must be finite and positive")

    def fit(self, train_incidents: Sequence[SegmenterIncident]) -> Self:
        return self

    def internal_boundaries(self, incident: SegmenterIncident) -> tuple[Boundary, ...]:
        return tuple(
            Boundary(int(index + 1), BoundaryProvenance.TIME, float(incident.gaps_seconds[index]))
            for index in np.flatnonzero(incident.gaps_seconds > self.threshold_seconds)
        )

    def state(self) -> dict[str, Any]:
        return {"name": self.name, "threshold_seconds": self.threshold_seconds}


@dataclass(frozen=True)
class WelfordSnapshot:
    count: int
    mean: float
    m2: float
    ddof: int = 1

    @property
    def std(self) -> float:
        if self.count <= self.ddof:
            return 0.0
        return math.sqrt(max(0.0, self.m2) / (self.count - self.ddof))


@dataclass
class WelfordAccumulator:
    count: int = 0
    mean: float = 0.0
    m2: float = 0.0
    ddof: int = 1

    @classmethod
    def from_snapshot(cls, snapshot: WelfordSnapshot) -> WelfordAccumulator:
        return cls(snapshot.count, snapshot.mean, snapshot.m2, snapshot.ddof)

    def update(self, value: float) -> None:
        if not math.isfinite(value):
            raise ValueError("Welford input must be finite")
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (value - self.mean)

    @property
    def std(self) -> float:
        return self.snapshot().std

    def snapshot(self) -> WelfordSnapshot:
        return WelfordSnapshot(self.count, self.mean, self.m2, self.ddof)


class SigmaTimeGapSegmenter(Segmenter):
    name = "sigma_time_gap"

    def __init__(self, epsilon: float, *, multiplier: float = 2.0, ddof: int = 1):
        if multiplier != 2.0:
            raise ValueError("sigma-time-gap multiplier is normatively fixed at 2")
        if ddof != 1:
            raise ValueError("sigma-time-gap ddof is fixed at 1 for this protocol")
        if not math.isfinite(epsilon) or epsilon < 0:
            raise ValueError("sigma-time-gap epsilon must be finite and nonnegative")
        self.multiplier = 2.0
        self.ddof = 1
        self.epsilon = float(epsilon)
        self.snapshot = WelfordSnapshot(0, 0.0, 0.0, self.ddof)
        self.incident_order: tuple[str, ...] = ()
        self.fitted = False

    def _boundaries(
        self,
        incident: SegmenterIncident,
        accumulator: WelfordAccumulator,
        *,
        update: bool,
    ) -> tuple[Boundary, ...]:
        result: list[Boundary] = []
        for position, gap in enumerate(consecutive_gaps(incident), start=1):
            threshold = accumulator.mean + self.multiplier * accumulator.std + self.epsilon
            if accumulator.count > accumulator.ddof and gap > threshold:
                scale = max(
                    accumulator.std,
                    self.epsilon,
                    float(np.finfo(np.float64).eps),
                )
                result.append(
                    Boundary(position, BoundaryProvenance.TIME, (gap - accumulator.mean) / scale)
                )
            if update:
                accumulator.update(gap)
        return tuple(result)

    def _render(
        self, incident: SegmenterIncident, boundaries: tuple[Boundary, ...]
    ) -> SegmentationResult:
        return self._build_result(incident, boundaries)

    def fit_transform(
        self, train_incidents: Sequence[SegmenterIncident]
    ) -> tuple[SegmentationResult, ...]:
        ordered = tuple(sorted(train_incidents, key=lambda incident: incident.key))
        if not ordered:
            raise ValueError("sigma-time-gap requires at least one training incident")
        accumulator = WelfordAccumulator(ddof=self.ddof)
        for gap in consecutive_gaps(ordered[0]):
            accumulator.update(gap)
        by_key: dict[object, SegmentationResult] = {}
        first_boundaries = self._boundaries(ordered[0], accumulator, update=False)
        by_key[ordered[0].key] = self._render(ordered[0], first_boundaries)
        for incident in ordered[1:]:
            boundaries = self._boundaries(incident, accumulator, update=True)
            by_key[incident.key] = self._render(incident, boundaries)
        self.snapshot = accumulator.snapshot()
        self.incident_order = tuple(incident.key.serialized for incident in ordered)
        self.fitted = True
        return tuple(by_key[incident.key] for incident in train_incidents)

    def fit(self, train_incidents: Sequence[SegmenterIncident]) -> Self:
        self.fit_transform(train_incidents)
        return self

    def transform_many(
        self, incidents: Sequence[SegmenterIncident]
    ) -> tuple[SegmentationResult, ...]:
        if not self.fitted:
            raise RuntimeError("sigma-time-gap has not been fitted")
        accumulator = WelfordAccumulator.from_snapshot(self.snapshot)
        ordered = tuple(sorted(incidents, key=lambda incident: incident.key))
        by_key = {
            incident.key: self._render(
                incident,
                self._boundaries(incident, accumulator, update=True),
            )
            for incident in ordered
        }
        return tuple(by_key[incident.key] for incident in incidents)

    def internal_boundaries(self, incident: SegmenterIncident) -> tuple[Boundary, ...]:
        if not self.fitted:
            raise RuntimeError("sigma-time-gap has not been fitted")
        accumulator = WelfordAccumulator.from_snapshot(self.snapshot)
        return self._boundaries(incident, accumulator, update=False)

    def state(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "count": self.snapshot.count,
            "mean": self.snapshot.mean,
            "M2": self.snapshot.m2,
            "std_definition": "sqrt(M2 / (count - ddof)) when count > ddof",
            "ddof": self.ddof,
            "multiplier": self.multiplier,
            "epsilon": self.epsilon,
            "incident_order": list(self.incident_order),
            "warmup": "first incident gaps added once, then resegmented without update",
            "transform_update_mode": "independent snapshot clone per split",
            "fitted": self.fitted,
        }
