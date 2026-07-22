from __future__ import annotations

import math
import re
from collections.abc import Sequence

import numpy as np

from mlbeaver.domain import SegmentationResult, SegmenterIncident

Partition = tuple[int, ...]
TOKEN_PATTERN = re.compile(r"\w+", flags=re.UNICODE)


def normalized_tokens(messages: Sequence[str]) -> frozenset[str]:
    return frozenset(
        token for message in messages for token in TOKEN_PATTERN.findall(str(message).casefold())
    )


def jaccard_similarity(left: frozenset[str], right: frozenset[str]) -> float:
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def boundary_f1(left: Sequence[int], right: Sequence[int]) -> float:
    left_set = set(left)
    right_set = set(right)
    denominator = len(left_set) + len(right_set)
    return 0.0 if denominator == 0 else 2.0 * len(left_set & right_set) / denominator


def boundary_positions(result: SegmentationResult) -> Partition:
    return tuple(boundary.position for boundary in result.boundaries)


def _interval_contingency(
    first: Sequence[int], second: Sequence[int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    first_values = np.asarray(first, dtype=np.int64)
    second_values = np.asarray(second, dtype=np.int64)
    if (
        first_values.ndim != 1
        or second_values.ndim != 1
        or first_values.size < 2
        or second_values.size < 2
        or first_values[0] != 0
        or second_values[0] != 0
        or first_values[-1] != second_values[-1]
        or np.any(np.diff(first_values) <= 0)
        or np.any(np.diff(second_values) <= 0)
    ):
        raise ValueError("partition boundaries must be ordered, exhaustive, and aligned")
    first_lengths = np.diff(first_values)
    second_lengths = np.diff(second_values)
    overlaps: list[int] = []
    first_index = 0
    second_index = 0
    while first_index < len(first_lengths) and second_index < len(second_lengths):
        left = max(first_values[first_index], second_values[second_index])
        first_end = first_values[first_index + 1]
        second_end = second_values[second_index + 1]
        right = min(first_end, second_end)
        if right > left:
            overlaps.append(int(right - left))
        if first_end <= second_end:
            first_index += 1
        if second_end <= first_end:
            second_index += 1
    return (
        first_lengths,
        second_lengths,
        np.asarray(overlaps, dtype=np.int64),
        int(first_values[-1]),
    )


def partition_agreement(first: Sequence[int], second: Sequence[int]) -> dict[str, float]:
    first_lengths, second_lengths, overlaps, total = _interval_contingency(first, second)
    if total == 0:
        return {"fmi": 1.0, "nmi": 1.0, "variation_information": 0.0}

    def pairs(values: np.ndarray) -> float:
        floats = values.astype(np.float64)
        return float(np.sum(floats * (floats - 1.0) / 2.0))

    true_positive = pairs(overlaps)
    first_pairs = pairs(first_lengths)
    second_pairs = pairs(second_lengths)
    denominator = math.sqrt(first_pairs * second_pairs)
    fmi = true_positive / denominator if denominator else 0.0

    probability_first = first_lengths.astype(np.float64) / total
    probability_second = second_lengths.astype(np.float64) / total
    entropy_first = -float(np.sum(probability_first * np.log(probability_first)))
    entropy_second = -float(np.sum(probability_second * np.log(probability_second)))

    mutual_information = 0.0
    first_index = 0
    second_index = 0
    overlap_index = 0
    first_values = np.asarray(first, dtype=np.int64)
    second_values = np.asarray(second, dtype=np.int64)
    while first_index < len(first_lengths) and second_index < len(second_lengths):
        left = max(first_values[first_index], second_values[second_index])
        first_end = first_values[first_index + 1]
        second_end = second_values[second_index + 1]
        right = min(first_end, second_end)
        if right > left:
            overlap = float(overlaps[overlap_index])
            overlap_index += 1
            probability = overlap / total
            mutual_information += probability * math.log(
                overlap
                * total
                / (float(first_lengths[first_index]) * float(second_lengths[second_index]))
            )
        if first_end <= second_end:
            first_index += 1
        if second_end <= first_end:
            second_index += 1

    average_entropy = 0.5 * (entropy_first + entropy_second)
    nmi = mutual_information / average_entropy if average_entropy else 1.0
    variation_information = entropy_first + entropy_second - 2.0 * mutual_information
    return {
        "fmi": float(fmi),
        "nmi": float(nmi),
        "variation_information": float(max(0.0, variation_information)),
    }


def structural_metrics(
    incidents: Sequence[SegmenterIncident],
    results: Sequence[SegmentationResult],
) -> dict[str, float]:
    if len(incidents) != len(results):
        raise ValueError("incidents and segmentation results must align")
    length_blocks: list[np.ndarray] = []
    adjacent_distances: list[float] = []
    incident_adjacent_means: list[float] = []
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

        token_sets = [
            normalized_tokens(incident.drain_messages[start:end])
            for start, end in zip(positions[:-1], positions[1:], strict=True)
        ]
        incident_distances: list[float] = []
        for left, right in zip(token_sets[:-1], token_sets[1:], strict=False):
            distance = 1.0 - jaccard_similarity(left, right)
            adjacent_distances.append(distance)
            incident_distances.append(distance)
        if incident_distances:
            incident_adjacent_means.append(float(np.mean(incident_distances)))

    lengths = (
        np.concatenate(length_blocks).astype(np.int64, copy=False)
        if length_blocks
        else np.empty(0, dtype=np.int64)
    )
    total_events = int(lengths.size)
    events_per_incident = np.asarray([len(result.occurrences) for result in results])
    return {
        "number_of_events": float(total_events),
        "event_length_mean": float(lengths.mean()) if total_events else math.nan,
        "event_length_median": float(np.median(lengths)) if total_events else math.nan,
        "event_length_p95": float(np.quantile(lengths, 0.95)) if total_events else math.nan,
        "singleton_share": (
            float(np.count_nonzero(lengths == 1) / total_events) if total_events else math.nan
        ),
        "boundary_density": (
            internal_boundaries / possible_boundaries if possible_boundaries else 0.0
        ),
        "multi_event_fraction": (
            float(np.mean(events_per_incident >= 2)) if events_per_incident.size else 0.0
        ),
        "single_event_incident_share": (
            float(np.mean(events_per_incident == 1)) if events_per_incident.size else 0.0
        ),
        "adjacent_pair_count": float(len(adjacent_distances)),
        "mean_adjacent_jaccard_distance_micro": (
            float(np.mean(adjacent_distances)) if adjacent_distances else math.nan
        ),
        "mean_adjacent_jaccard_distance_macro": (
            float(np.mean(incident_adjacent_means)) if incident_adjacent_means else math.nan
        ),
        "within_gap_mean": (within_gap_sum / within_gap_count if within_gap_count else math.nan),
        "boundary_gap_mean": (
            boundary_gap_sum / boundary_gap_count if boundary_gap_count else math.nan
        ),
    }
