"""Structural segmentation metrics.

Notation follows the concept note:

* ``A(E)``  -- the set of message *types* contained in event ``E``;
* ``d_J``   -- the Jaccard distance between two adjacent events;
* ``D_i``   -- the mean adjacent distance inside incident ``i``;
* ``D_adj`` -- ``D_i`` averaged over the incidents that have at least two events.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from logan.domain import SegmentationResult, SegmenterIncident

EventAlphabet = frozenset[str]
EventBunch = set[EventAlphabet]


def event_type_set(message_types: Sequence[str]) -> frozenset[str]:
    """``A(E)`` -- the set of message types occurring in an event.

    Message identity is the complete ``Content`` value from the source selected by
    ``layout_priority``. The values are not tokenized or replaced by Drain templates.
    """
    return frozenset(str(value) for value in message_types)


def jaccard_similarity(left: frozenset[str], right: frozenset[str]) -> float:
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def jaccard_distance(left: frozenset[str], right: frozenset[str]) -> float:
    """``d_J(E, E') = 1 - |A(E) & A(E')| / |A(E) | A(E')|``."""
    return 1.0 - jaccard_similarity(left, right)


def boundary_f1(left: Sequence[int], right: Sequence[int]) -> float:
    """``F1(B1, B2) = 2 |B1 & B2| / (|B1| + |B2|)`` on exact boundary positions."""
    left_set = set(left)
    right_set = set(right)
    denominator = len(left_set) + len(right_set)
    return 0.0 if denominator == 0 else 2.0 * len(left_set & right_set) / denominator


def event_type_sets(
    incident: SegmenterIncident, result: SegmentationResult
) -> tuple[frozenset[str], ...]:
    positions = [boundary.position for boundary in result.boundaries]
    return tuple(
        event_type_set(incident.messages[start:end])
        for start, end in zip(positions[:-1], positions[1:], strict=True)
    )


def incident_adjacent_distance(
    incident: SegmenterIncident, result: SegmentationResult
) -> float | None:
    """``D_i`` -- mean ``d_J`` over adjacent event pairs, or ``None`` when ``J_i < 2``."""
    sets = event_type_sets(incident, result)
    if len(sets) < 2:
        return None
    distances = [
        jaccard_distance(left, right) for left, right in zip(sets[:-1], sets[1:], strict=True)
    ]
    return float(np.mean(distances))


def _event_bunches(event_sets: Sequence[EventAlphabet]) -> tuple[EventBunch, ...]:
    """The legacy alphabeaver-ml grouping of unique events into event bunches."""
    bunches: list[EventBunch] = []
    seen: set[EventAlphabet] = set()
    for event in event_sets:
        if event in seen:
            continue
        seen.add(event)
        added = False
        for bunch in bunches:
            close_events = 0
            for existing in bunch:
                symmetric_difference = len(event ^ existing)
                if symmetric_difference > 3 or (len(event) == 1 and symmetric_difference >= 2):
                    break
                close_events += 1
            if close_events == len(bunch):
                bunch.add(event)
                added = True
                break
        if not added:
            bunches.append({event})
    return tuple(bunches)


def _mean_jaccard_distance_between_bunches(bunches: Sequence[EventBunch]) -> float:
    distances: list[float] = []
    for left_index, left_bunch in enumerate(bunches):
        for right_bunch in bunches[left_index + 1 :]:
            pair_distances = [
                jaccard_distance(left, right) for left in left_bunch for right in right_bunch
            ]
            distances.append(float(np.mean(pair_distances)))
    return float(np.mean(distances)) if distances else math.nan


def adjacent_distance(
    incidents: Sequence[SegmenterIncident],
    results: Sequence[SegmentationResult],
) -> float:
    """``D_adj`` -- ``D_i`` averaged over ``I_2 = {i : J_i >= 2}``.

    Averaging over incidents rather than over pairs keeps long logs with many events
    from dominating the objective, exactly as required by the concept note.
    """
    values = [
        value
        for incident, result in zip(incidents, results, strict=True)
        if (value := incident_adjacent_distance(incident, result)) is not None
    ]
    return float(np.mean(values)) if values else math.nan


def structural_metrics(
    incidents: Sequence[SegmenterIncident],
    results: Sequence[SegmentationResult],
) -> dict[str, float]:
    """Structural description of one candidate segmentation.

    Both Jaccard metrics use complete ``Content`` values from the source selected by
    ``layout_priority``. ``event_bunch_jaccard_distance`` and ``number_of_events``
    additionally match the legacy alphabeaver-ml ``event_info_src`` grouping protocol:
    unique events are grouped into order-sensitive bunches, and ``number_of_events`` is
    the number of those bunches.
    """
    if len(incidents) != len(results):
        raise ValueError("incidents and segmentation results must align")
    length_blocks: list[np.ndarray] = []
    incident_adjacent_means: list[float] = []
    legacy_events: list[EventAlphabet] = []
    internal_boundaries = 0
    possible_boundaries = 0
    within_gap_sum = 0.0
    within_gap_count = 0
    boundary_gap_sum = 0.0
    boundary_gap_count = 0

    for incident, result in zip(incidents, results, strict=True):
        result.validate(incident.n_messages)
        positions = np.fromiter(
            (boundary.position for boundary in result.boundaries),
            dtype=np.int64,
            count=len(result.boundaries),
        )
        lengths = np.diff(positions)
        length_blocks.append(lengths)
        legacy_events.extend(event_type_sets(incident, result))
        internal = positions[1:-1]
        internal_boundaries += int(internal.size)
        possible_boundaries += int(incident.gaps_seconds.size)

        boundary_mask = np.zeros(incident.gaps_seconds.size, dtype=bool)
        if internal.size:
            boundary_mask[internal - 1] = True
        boundary_values = incident.gaps_seconds[boundary_mask]
        within_values = incident.gaps_seconds[~boundary_mask]
        boundary_gap_sum += float(boundary_values.sum(dtype=np.float64))
        boundary_gap_count += int(boundary_values.size)
        within_gap_sum += float(within_values.sum(dtype=np.float64))
        within_gap_count += int(within_values.size)

        mean_distance = incident_adjacent_distance(incident, result)
        if mean_distance is not None:
            incident_adjacent_means.append(mean_distance)

    lengths = (
        np.concatenate(length_blocks).astype(np.int64, copy=False)
        if length_blocks
        else np.empty(0, dtype=np.int64)
    )
    event_occurrence_count = int(lengths.size)
    event_bunches = _event_bunches(legacy_events)
    events_per_incident = np.asarray([len(result.occurrences) for result in results])
    return {
        # alphabeaver-ml reported "Number of event bunches" as the event count.
        "number_of_events": float(len(event_bunches)),
        "event_occurrence_count": float(event_occurrence_count),
        "unique_event_count": float(len(set(legacy_events))),
        "event_length_mean": float(lengths.mean()) if event_occurrence_count else math.nan,
        "event_length_median": float(np.median(lengths)) if event_occurrence_count else math.nan,
        "event_length_p95": (
            float(np.quantile(lengths, 0.95)) if event_occurrence_count else math.nan
        ),
        # share of events consisting of exactly one message
        "singleton_share": (
            float(np.count_nonzero(lengths == 1) / event_occurrence_count)
            if event_occurrence_count
            else math.nan
        ),
        # share of message gaps promoted to boundaries; 1.0 means every message is an event
        "boundary_density": (
            internal_boundaries / possible_boundaries if possible_boundaries else 0.0
        ),
        # share of incidents that were split at all
        "multi_event_fraction": (
            float(np.mean(events_per_incident >= 2)) if events_per_incident.size else 0.0
        ),
        # share of incidents left as a single event
        "single_event_incident_share": (
            float(np.mean(events_per_incident == 1)) if events_per_incident.size else 0.0
        ),
        "adjacent_pair_count": float(len(incident_adjacent_means)),
        "adjacent_jaccard_distance": (
            float(np.mean(incident_adjacent_means)) if incident_adjacent_means else math.nan
        ),
        "event_bunch_jaccard_distance": _mean_jaccard_distance_between_bunches(event_bunches),
        "within_gap_mean": (within_gap_sum / within_gap_count if within_gap_count else math.nan),
        "boundary_gap_mean": (
            boundary_gap_sum / boundary_gap_count if boundary_gap_count else math.nan
        ),
    }
