from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from mlbeaver.domain import StateSequence


class StateForecaster(Protocol):
    state_count: int

    def probabilities(self, history: Sequence[int]) -> np.ndarray: ...


class UniformForecaster:
    def __init__(self, state_count: int):
        self.state_count = state_count

    def fit(self, sequences: Sequence[StateSequence]) -> UniformForecaster:
        del sequences
        return self

    def probabilities(self, history: Sequence[int]) -> np.ndarray:
        del history
        return np.full(self.state_count, 1.0 / self.state_count, dtype=np.float64)


class UnigramForecaster:
    def __init__(self, state_count: int, alpha: float = 1.0):
        self.state_count = state_count
        self.alpha = alpha
        self.counts = np.zeros(state_count, dtype=np.float64)

    def fit(self, sequences: Sequence[StateSequence]) -> UnigramForecaster:
        for sequence in sequences:
            for target in sequence.states[1:]:
                self.counts[target] += 1
        return self

    def probabilities(self, history: Sequence[int]) -> np.ndarray:
        del history
        return (self.counts + self.alpha) / (self.counts.sum() + self.alpha * self.state_count)

    def state(self) -> dict[str, object]:
        return {
            "state_count": self.state_count,
            "alpha": self.alpha,
            "counts": self.counts.tolist(),
        }


class PersistenceForecaster:
    def __init__(self, state_count: int, epsilon: float = 1e-6):
        self.state_count = state_count
        self.epsilon = epsilon

    def fit(self, sequences: Sequence[StateSequence]) -> PersistenceForecaster:
        del sequences
        return self

    def probabilities(self, history: Sequence[int]) -> np.ndarray:
        if not history:
            return np.full(self.state_count, 1.0 / self.state_count, dtype=np.float64)
        values = np.full(self.state_count, self.epsilon, dtype=np.float64)
        values[int(history[-1])] = 1.0
        return values / values.sum()


class MarkovForecaster:
    def __init__(self, state_count: int, alpha: float = 1.0):
        self.state_count = state_count
        self.alpha = alpha
        self.counts = np.zeros((state_count, state_count), dtype=np.float64)
        self.unigram = np.zeros(state_count, dtype=np.float64)

    def fit(self, sequences: Sequence[StateSequence]) -> MarkovForecaster:
        for sequence in sequences:
            for state in sequence.states:
                self.unigram[state] += 1
            for left, right in zip(sequence.states[:-1], sequence.states[1:], strict=False):
                self.counts[left, right] += 1
        return self

    def probabilities(self, history: Sequence[int]) -> np.ndarray:
        counts = self.counts[int(history[-1])] if history else self.unigram
        return (counts + self.alpha) / (counts.sum() + self.alpha * self.state_count)

    def state(self) -> dict[str, object]:
        return {
            "state_count": self.state_count,
            "alpha": self.alpha,
            "counts": self.counts.tolist(),
            "unigram": self.unigram.tolist(),
        }


class StateNGramForecaster:
    def __init__(self, state_count: int, order: int = 3, alpha: float = 1.0):
        if order < 2:
            raise ValueError("state n-gram order must be at least two")
        self.state_count = state_count
        self.order = order
        self.alpha = alpha
        self.context_counts: dict[tuple[int, ...], Counter[int]] = defaultdict(Counter)

    def fit(self, sequences: Sequence[StateSequence]) -> StateNGramForecaster:
        for sequence in sequences:
            for target_index in range(1, len(sequence.states)):
                target = sequence.states[target_index]
                self.context_counts[()][target] += 1
                for length in range(1, min(self.order - 1, target_index) + 1):
                    context = tuple(sequence.states[target_index - length : target_index])
                    self.context_counts[context][target] += 1
        return self

    def probabilities(self, history: Sequence[int]) -> np.ndarray:
        maximum = min(self.order - 1, len(history))
        context: tuple[int, ...] = ()
        for length in range(maximum, 0, -1):
            candidate = tuple(int(value) for value in history[-length:])
            if candidate in self.context_counts:
                context = candidate
                break
        counts = self.context_counts.get(context, Counter())
        values = np.asarray(
            [counts.get(state, 0) for state in range(self.state_count)], dtype=np.float64
        )
        return (values + self.alpha) / (values.sum() + self.alpha * self.state_count)

    def state(self) -> dict[str, object]:
        return {
            "state_count": self.state_count,
            "order": self.order,
            "alpha": self.alpha,
            "contexts": {
                ",".join(map(str, context)): {
                    str(state): int(count) for state, count in counts.items()
                }
                for context, counts in self.context_counts.items()
            },
        }


def baseline_predictions(
    model: StateForecaster,
    sequences: Sequence[StateSequence],
    model_name: str,
    chunk_size: int,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for chunk in iter_baseline_chunks(model, sequences, model_name, chunk_size=chunk_size):
        dataset_id, incident_id = chunk.key.split("::", maxsplit=1)
        for offset, probabilities in enumerate(chunk.probabilities):
            rows.append(
                {
                    "dataset_id": dataset_id,
                    "incident_id": incident_id,
                    "prefix_length": chunk.prefix_start + offset,
                    "model": model_name,
                    "true_next_state": int(chunk.targets[offset]),
                    "predicted_next_state": int(np.argmax(probabilities)),
                    "confidence": float(probabilities.max()),
                    "probabilities": probabilities.tolist(),
                }
            )
    return rows


@dataclass(frozen=True)
class BaselineChunk:
    key: str
    prefix_start: int
    probabilities: np.ndarray
    targets: np.ndarray


def iter_baseline_chunks(
    model: StateForecaster,
    sequences: Sequence[StateSequence],
    model_name: str,
    chunk_size: int,
) -> Iterator[BaselineChunk]:
    del model_name
    for sequence in sequences:
        target_count = len(sequence.states) - 1
        for start in range(0, target_count, chunk_size):
            stop = min(start + chunk_size, target_count)
            if isinstance(model, MarkovForecaster):
                left = np.asarray(sequence.states[start:stop], dtype=np.int64)
                counts = model.counts[left]
                denominator = counts.sum(axis=1, keepdims=True) + model.alpha * model.state_count
                probabilities = (counts + model.alpha) / denominator
            elif isinstance(model, StateNGramForecaster):
                values = []
                history_size = model.order - 1
                for index in range(start, stop):
                    history_start = max(0, index + 1 - history_size)
                    values.append(model.probabilities(sequence.states[history_start : index + 1]))
                probabilities = np.asarray(values, dtype=np.float64)
            else:
                probabilities = np.asarray(
                    [
                        model.probabilities(sequence.states[: index + 1])
                        for index in range(start, stop)
                    ],
                    dtype=np.float64,
                )
            yield BaselineChunk(
                sequence.key.serialized,
                start + 1,
                probabilities,
                np.asarray(sequence.states[start + 1 : stop + 1], dtype=np.int64),
            )
