"""Time-gap segmenters.

Both segmenters place a boundary *before* the message whose preceding gap
``g_ij = t_ij - t_i,j-1`` is judged large.  They differ in what "large" means:

* :class:`TimeGapSegmenter` compares the gap with a single global threshold
  ``Delta`` chosen on the training logs by maximising the incident-balanced
  mean Jaccard distance between adjacent events;
* :class:`SigmaTimeGapSegmenter` compares the gap with the running statistics of the
  gaps that precede it *inside the same log*: ``g_q > mu^-_q + 2 sigma^-_q``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from typing_extensions import Self

from logan.domain import Boundary, BoundaryProvenance, SegmenterIncident
from logan.segmentation.base import Segmenter

SIGMA_MULTIPLIER = 2.0
SIGMA_DDOF = 1


def consecutive_gaps(incident: SegmenterIncident) -> tuple[float, ...]:
    if np.any(~np.isfinite(incident.gaps_seconds)):
        raise ValueError(f"non-finite message gap in {incident.key.serialized}")
    if np.any(incident.gaps_seconds < 0):
        raise ValueError(f"negative message gap in {incident.key.serialized}")
    return tuple(float(value) for value in incident.gaps_seconds)


@dataclass
class TimeGapSegmenter(Segmenter):
    """Fixed threshold: a boundary is placed before message ``j`` when ``g_ij > Delta``."""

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


@dataclass
class WelfordAccumulator:
    """Running mean and standard deviation of the gaps seen so far in one log."""

    count: int = 0
    mean: float = 0.0
    m2: float = 0.0
    ddof: int = SIGMA_DDOF

    def update(self, value: float) -> None:
        if not math.isfinite(value):
            raise ValueError("Welford input must be finite")
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (value - self.mean)

    @property
    def defined(self) -> bool:
        return self.count > self.ddof

    @property
    def std(self) -> float:
        if not self.defined:
            return 0.0
        return math.sqrt(max(0.0, self.m2) / (self.count - self.ddof))


class SigmaTimeGapSegmenter(Segmenter):
    """Adaptive threshold, computed from the preceding gaps of the same incident.

    For gap ``g_q`` the statistics ``mu^-_q`` and ``sigma^-_q`` are taken over
    ``g_1 .. g_{q-1}`` of the *same* log, and the two-sigma rule
    ``g_q > mu^-_q + 2 sigma^-_q`` decides the boundary.  The current gap joins the
    statistics only after that decision, so the rule never sees its own value.

    The segmenter carries no fitted state: every incident is segmented independently,
    and the result does not depend on the order in which incidents are processed.
    """

    name = "sigma_time_gap"

    def __init__(self, *, multiplier: float = SIGMA_MULTIPLIER, ddof: int = SIGMA_DDOF):
        if multiplier != SIGMA_MULTIPLIER:
            raise ValueError("sigma-time-gap multiplier is normatively fixed at 2")
        if ddof != SIGMA_DDOF:
            raise ValueError("sigma-time-gap ddof is fixed at 1 for this protocol")
        self.multiplier = SIGMA_MULTIPLIER
        self.ddof = SIGMA_DDOF

    def fit(self, train_incidents: Sequence[SegmenterIncident]) -> Self:
        return self

    def internal_boundaries(self, incident: SegmenterIncident) -> tuple[Boundary, ...]:
        accumulator = WelfordAccumulator(ddof=self.ddof)
        result: list[Boundary] = []
        for position, gap in enumerate(consecutive_gaps(incident), start=1):
            if accumulator.defined:
                threshold = accumulator.mean + self.multiplier * accumulator.std
                if gap > threshold:
                    scale = max(accumulator.std, float(np.finfo(np.float64).eps))
                    result.append(
                        Boundary(
                            position,
                            BoundaryProvenance.TIME,
                            (gap - accumulator.mean) / scale,
                        )
                    )
            accumulator.update(gap)
        return tuple(result)

    def state(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "multiplier": self.multiplier,
            "ddof": self.ddof,
            "statistics_scope": "per_incident_prefix",
            "std_definition": "sqrt(M2 / (count - ddof)) when count > ddof",
            "current_gap_enters_statistics": "after the boundary decision",
        }
