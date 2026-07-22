from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from typing_extensions import Self

from mlbeaver.domain import (
    Boundary,
    BoundaryProvenance,
    EventOccurrence,
    SegmentationResult,
    SegmenterIncident,
)


class Segmenter(ABC):
    name: str

    @abstractmethod
    def fit(self, train_incidents: Sequence[SegmenterIncident]) -> Self:
        raise TypeError("abstract segmenter fit")

    @abstractmethod
    def internal_boundaries(self, incident: SegmenterIncident) -> tuple[Boundary, ...]:
        raise TypeError("abstract segmenter transform")

    def transform(self, incident: SegmenterIncident) -> SegmentationResult:
        if incident.n_messages <= 0:
            raise ValueError("cannot segment an empty incident")
        return self._build_result(incident, self.internal_boundaries(incident))

    def _build_result(
        self, incident: SegmenterIncident, internal: Sequence[Boundary]
    ) -> SegmentationResult:
        by_position: dict[int, Boundary] = {}
        for boundary in internal:
            if not 0 < boundary.position < incident.n_messages:
                raise ValueError(f"internal boundary outside incident: {boundary.position}")
            if boundary.position in by_position:
                raise ValueError(f"duplicate internal boundary: {boundary.position}")
            by_position[boundary.position] = boundary
        boundaries = (
            Boundary(0, BoundaryProvenance.START),
            *(by_position[position] for position in sorted(by_position)),
            Boundary(incident.n_messages, BoundaryProvenance.END),
        )
        occurrences = []
        for occurrence_id, (left, right) in enumerate(
            zip(boundaries[:-1], boundaries[1:], strict=True)
        ):
            occurrences.append(
                EventOccurrence(
                    occurrence_id=occurrence_id,
                    start_idx=left.position,
                    end_idx=right.position,
                    start_position=incident.original_positions[left.position],
                    end_position=incident.original_positions[right.position - 1],
                    left_boundary_provenance=left.provenance,
                )
            )
        result = SegmentationResult(incident.key, tuple(boundaries), tuple(occurrences))
        result.validate(incident.n_messages)
        return result

    def transform_many(
        self, incidents: Sequence[SegmenterIncident]
    ) -> tuple[SegmentationResult, ...]:
        return tuple(self.transform(incident) for incident in incidents)

    def fit_transform(
        self, train_incidents: Sequence[SegmenterIncident]
    ) -> tuple[SegmentationResult, ...]:
        self.fit(train_incidents)
        return self.transform_many(train_incidents)

    @abstractmethod
    def state(self) -> dict[str, Any]:
        raise TypeError("abstract segmenter state")
