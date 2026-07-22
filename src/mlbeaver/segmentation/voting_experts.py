from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from typing_extensions import Self

from mlbeaver.domain import Boundary, BoundaryProvenance, SegmenterIncident
from mlbeaver.segmentation.base import Segmenter

NGram = tuple[int, ...]


def _encode_ngram(gram: NGram) -> str:
    return ",".join(map(str, gram))


def _decode_ngram(value: str) -> NGram:
    return tuple(map(int, value.split(","))) if value else ()


@dataclass
class VotingExpertsSegmenter(Segmenter):
    window_size: int
    minimum_votes: int
    name: str = "voting_experts"
    counts: dict[NGram, int] = field(default_factory=dict)
    frequency_z: dict[NGram, float] = field(default_factory=dict)
    entropy_z: dict[NGram, float] = field(default_factory=dict)
    frequency_stats: dict[int, tuple[float, float]] = field(default_factory=dict)
    entropy_stats: dict[int, tuple[float, float]] = field(default_factory=dict)
    training_sequence_count: int = 0
    training_token_count: int = 0
    fitted: bool = False

    def __post_init__(self) -> None:
        if self.window_size < 2 or self.minimum_votes < 1:
            raise ValueError("invalid Voting Experts parameters")

    @staticmethod
    def _standardize(
        values: dict[int, list[tuple[NGram, float]]],
    ) -> tuple[dict[NGram, float], dict[int, tuple[float, float]]]:
        standardized: dict[NGram, float] = {}
        stats: dict[int, tuple[float, float]] = {}
        for length, items in values.items():
            array = np.asarray([value for _, value in items], dtype=np.float64)
            mean = float(array.mean())
            std = float(array.std(ddof=0))
            stats[length] = (mean, std)
            for gram, value in items:
                standardized[gram] = 0.0 if std == 0.0 else (value - mean) / std
        return standardized, stats

    def fit_sequences(self, sequences: Sequence[Sequence[int]]) -> Self:
        counts: Counter[NGram] = Counter()
        successors: dict[NGram, Counter[int]] = defaultdict(Counter)
        self.training_sequence_count = len(sequences)
        self.training_token_count = sum(len(sequence) for sequence in sequences)
        for sequence in sequences:
            values = tuple(int(value) for value in sequence)
            for start in range(len(values)):
                maximum = min(self.window_size, len(values) - start)
                for length in range(1, maximum + 1):
                    gram = values[start : start + length]
                    counts[gram] += 1
                    if start + length < len(values):
                        successors[gram][values[start + length]] += 1
        frequency_values: dict[int, list[tuple[NGram, float]]] = defaultdict(list)
        entropy_values: dict[int, list[tuple[NGram, float]]] = defaultdict(list)
        for gram, count in counts.items():
            frequency_values[len(gram)].append((gram, float(count)))
        for gram, continuation in successors.items():
            extension_values = np.asarray(list(continuation.values()), dtype=np.float64)
            probabilities = extension_values / extension_values.sum()
            entropy = float(-(probabilities * np.log2(probabilities)).sum())
            entropy_values[len(gram)].append((gram, entropy))
        self.counts = dict(counts)
        self.frequency_z, self.frequency_stats = self._standardize(frequency_values)
        self.entropy_z, self.entropy_stats = self._standardize(entropy_values)
        self.fitted = True
        return self

    def fit(self, train_incidents: Sequence[SegmenterIncident]) -> Self:
        return self.fit_sequences([incident.atomic_ids.tolist() for incident in train_incidents])

    def frequency_score(self, gram: NGram) -> float:
        if not gram:
            return 0.0
        if gram in self.frequency_z:
            return self.frequency_z[gram]
        stats = self.frequency_stats.get(len(gram))
        if stats is None or stats[1] == 0.0:
            return 0.0
        return -stats[0] / stats[1]

    def frequency_offset(self, window: Sequence[int]) -> int:
        scored = []
        for offset in range(1, len(window) + 1):
            left = tuple(window[:offset])
            right = tuple(window[offset:])
            scored.append((self.frequency_score(left) + self.frequency_score(right), offset))
        return max(scored, key=lambda item: (item[0], item[1]))[1]

    def entropy_offset(self, window: Sequence[int]) -> int | None:
        scored = [
            (self.entropy_z[left], offset)
            for offset in range(1, len(window) + 1)
            if (left := tuple(window[:offset])) in self.entropy_z
        ]
        return max(scored, key=lambda item: (item[0], item[1]))[1] if scored else None

    def expert_vote_counts(self, sequence: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
        if not self.fitted:
            raise RuntimeError("Voting Experts has not been fitted")
        size = len(sequence)
        frequency = np.zeros(size + 1, dtype=np.int64)
        entropy = np.zeros(size + 1, dtype=np.int64)
        if size < self.window_size:
            return frequency, entropy
        for start in range(size - self.window_size + 1):
            window = sequence[start : start + self.window_size]
            frequency_position = start + self.frequency_offset(window)
            if 0 < frequency_position < size:
                frequency[frequency_position] += 1
            entropy_choice = self.entropy_offset(window)
            if entropy_choice is not None:
                entropy_position = start + entropy_choice
                if 0 < entropy_position < size:
                    entropy[entropy_position] += 1
        return frequency, entropy

    @staticmethod
    def local_maxima(votes: np.ndarray, minimum_votes: int) -> tuple[int, ...]:
        selected: list[int] = []
        position = 1
        last = len(votes) - 1
        while position < last:
            right = position
            while right + 1 < last and votes[right + 1] == votes[position]:
                right += 1
            if (
                votes[position] >= minimum_votes
                and votes[position] > votes[position - 1]
                and votes[right] > votes[right + 1]
            ):
                selected.append((position + right) // 2)
            position = right + 1
        return tuple(selected)

    def boundaries_for_sequence(
        self, sequence: Sequence[int], offset: int = 0
    ) -> tuple[Boundary, ...]:
        frequency, entropy = self.expert_vote_counts(sequence)
        votes = frequency + entropy
        return tuple(
            Boundary(offset + position, BoundaryProvenance.VE, float(votes[position]))
            for position in self.local_maxima(votes, self.minimum_votes)
        )

    def internal_boundaries(self, incident: SegmenterIncident) -> tuple[Boundary, ...]:
        return self.boundaries_for_sequence(incident.atomic_ids.tolist())

    def state(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "window_size": self.window_size,
            "minimum_votes": self.minimum_votes,
            "counts": {_encode_ngram(key): value for key, value in self.counts.items()},
            "frequency_z": {_encode_ngram(key): value for key, value in self.frequency_z.items()},
            "entropy_z": {_encode_ngram(key): value for key, value in self.entropy_z.items()},
            "frequency_stats": {
                str(key): list(value) for key, value in self.frequency_stats.items()
            },
            "entropy_stats": {str(key): list(value) for key, value in self.entropy_stats.items()},
            "training_sequence_count": self.training_sequence_count,
            "training_token_count": self.training_token_count,
            "fitted": self.fitted,
        }

    def with_minimum_votes(self, minimum_votes: int) -> VotingExpertsSegmenter:
        if not self.fitted:
            raise RuntimeError("cannot reuse unfitted Voting Experts statistics")
        model = VotingExpertsSegmenter(self.window_size, minimum_votes)
        model.counts = self.counts
        model.frequency_z = self.frequency_z
        model.entropy_z = self.entropy_z
        model.frequency_stats = self.frequency_stats
        model.entropy_stats = self.entropy_stats
        model.training_sequence_count = self.training_sequence_count
        model.training_token_count = self.training_token_count
        model.fitted = True
        return model

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> VotingExpertsSegmenter:
        model = cls(int(state["window_size"]), int(state["minimum_votes"]))
        model.counts = {_decode_ngram(key): int(value) for key, value in state["counts"].items()}
        model.frequency_z = {
            _decode_ngram(key): float(value) for key, value in state["frequency_z"].items()
        }
        model.entropy_z = {
            _decode_ngram(key): float(value) for key, value in state["entropy_z"].items()
        }
        model.frequency_stats = {
            int(key): (float(value[0]), float(value[1]))
            for key, value in state["frequency_stats"].items()
        }
        model.entropy_stats = {
            int(key): (float(value[0]), float(value[1]))
            for key, value in state["entropy_stats"].items()
        }
        model.training_sequence_count = int(state["training_sequence_count"])
        model.training_token_count = int(state["training_token_count"])
        model.fitted = bool(state["fitted"])
        return model
