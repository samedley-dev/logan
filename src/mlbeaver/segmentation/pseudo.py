from __future__ import annotations

import hashlib
import heapq
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from mlbeaver.segmentation.metrics import jaccard_similarity


@dataclass(frozen=True)
class PseudoClusterResult:
    labels: tuple[int, ...]
    clusters: tuple[tuple[int, ...], ...]


def _representative(signatures: Sequence[str], members: Sequence[int]) -> str:
    return min(hashlib.sha256(signatures[index].encode()).hexdigest() for index in members)


def complete_linkage_clusters(
    token_sets: Sequence[frozenset[str]],
    signatures: Sequence[str],
    *,
    threshold: float = 0.6,
    block_size: int = 512,
    progress_callback: Callable[[str, int, int], None] | None = None,
) -> PseudoClusterResult:
    """Deterministic complete-linkage cut with strict Jaccard similarity."""
    if len(token_sets) != len(signatures):
        raise ValueError("pseudo-cluster inputs do not align")
    if not 0.0 <= threshold < 1.0 or block_size < 1:
        raise ValueError("invalid complete-linkage configuration")
    size = len(token_sets)
    if size == 0:
        return PseudoClusterResult((), ())
    cut = 1.0 - threshold
    members: dict[int, tuple[int, ...]] = {index: (index,) for index in range(size)}
    representatives = {index: _representative(signatures, (index,)) for index in range(size)}
    active = set(range(size))
    distances: dict[tuple[int, int], float] = {}
    heap: list[tuple[float, str, str, int, int]] = []
    left_starts = tuple(range(0, size, block_size))
    pair_block_total = len(left_starts) * (len(left_starts) + 1) // 2
    pair_block_index = 0
    for left_start in left_starts:
        for right_start in range(left_start, size, block_size):
            left_stop = min(size, left_start + block_size)
            right_stop = min(size, right_start + block_size)
            for left in range(left_start, left_stop):
                for right in range(max(left + 1, right_start), right_stop):
                    distance = 1.0 - jaccard_similarity(token_sets[left], token_sets[right])
                    if distance < cut:
                        distances[(left, right)] = distance
                        first, second = sorted((representatives[left], representatives[right]))
                        heapq.heappush(heap, (distance, first, second, left, right))
            pair_block_index += 1
            if progress_callback is not None:
                progress_callback("pairwise_blocks", pair_block_index, pair_block_total)
    next_id = size
    merge_count = 0
    while heap:
        distance, _first, _second, left, right = heapq.heappop(heap)
        key = (min(left, right), max(left, right))
        if left not in active or right not in active or distances.get(key) != distance:
            continue
        active.remove(left)
        active.remove(right)
        merged = next_id
        next_id += 1
        members[merged] = tuple(sorted((*members[left], *members[right])))
        merge_count += 1
        if progress_callback is not None:
            progress_callback("agglomeration_merges", merge_count, max(0, size - 1))
        representatives[merged] = _representative(signatures, members[merged])
        active.add(merged)
        for other in sorted(active - {merged}):
            left_key = (min(left, other), max(left, other))
            right_key = (min(right, other), max(right, other))
            if left_key not in distances or right_key not in distances:
                continue
            updated = max(distances[left_key], distances[right_key])
            if updated >= cut:
                continue
            updated_key = (min(merged, other), max(merged, other))
            distances[updated_key] = updated
            first, second = sorted((representatives[merged], representatives[other]))
            heapq.heappush(heap, (updated, first, second, updated_key[0], updated_key[1]))
    if progress_callback is not None and merge_count == 0:
        progress_callback("agglomeration_merges", merge_count, max(0, size - 1))
    ordered = sorted(
        (members[index] for index in active),
        key=lambda value: _representative(signatures, value),
    )
    labels = np.empty(size, dtype=np.int64)
    for label, cluster in enumerate(ordered):
        labels[list(cluster)] = label
        for offset, left in enumerate(cluster):
            for right in cluster[offset + 1 :]:
                if jaccard_similarity(token_sets[left], token_sets[right]) <= threshold:
                    raise AssertionError("complete-linkage soundness invariant violated")
    return PseudoClusterResult(tuple(int(value) for value in labels), tuple(ordered))


def jaccard_silhouette(token_sets: Sequence[frozenset[str]], labels: Sequence[int]) -> float:
    if len(token_sets) != len(labels):
        raise ValueError("silhouette inputs do not align")
    clusters: dict[int, list[int]] = {}
    for index, label in enumerate(labels):
        clusters.setdefault(int(label), []).append(index)
    if len(clusters) < 2:
        return 0.0
    values: list[float] = []
    for index, label in enumerate(labels):
        own = clusters[int(label)]
        if len(own) == 1:
            values.append(0.0)
            continue
        a_value = float(
            np.mean(
                [
                    1.0 - jaccard_similarity(token_sets[index], token_sets[other])
                    for other in own
                    if other != index
                ]
            )
        )
        b_value = min(
            float(
                np.mean(
                    [
                        1.0 - jaccard_similarity(token_sets[index], token_sets[other])
                        for other in members
                    ]
                )
            )
            for other_label, members in clusters.items()
            if other_label != int(label)
        )
        denominator = max(a_value, b_value)
        values.append((b_value - a_value) / denominator if denominator else 0.0)
    return float(np.mean(values))
