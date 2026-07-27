"""Incident-balanced forecasting baselines over compressed state trajectories."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from logan.forecasting.dataset import ForecastTrajectory, iter_valid_positions

Context = tuple[int, ...]


def _weighted_median(values: Sequence[tuple[float, float]], fallback: float = 0.0) -> float:
    if not values:
        return fallback
    ordered = sorted(values)
    total = sum(weight for _value, weight in ordered)
    threshold = total / 2.0
    cumulative = 0.0
    for value, weight in ordered:
        cumulative += weight
        if cumulative >= threshold:
            return float(value)
    return float(ordered[-1][0])


def _probabilities(counts: np.ndarray | Mapping[int, float], fallback: np.ndarray) -> np.ndarray:
    if isinstance(counts, np.ndarray):
        total = float(counts.sum())
        if total <= 0:
            return fallback.copy()
        return counts / total
    total = float(sum(counts.values()))
    if total <= 0:
        return fallback.copy()
    result = np.zeros_like(fallback)
    for state, count in counts.items():
        result[int(state)] = float(count) / total
    return result


@dataclass(frozen=True)
class BaselinePrediction:
    probabilities: np.ndarray
    delta_seconds: float


class ForecastBaselines:
    """Most-frequent, first-order Markov, and suffix state n-gram models."""

    model_names = ("most_frequent", "markov", "state_ngram")

    def __init__(self, state_count: int, ngram_order: int = 3, unknown_state: int = 0):
        if state_count <= 1:
            raise ValueError("forecasting requires at least one known state")
        if ngram_order < 1:
            raise ValueError("ngram_order must be positive")
        self.state_count = state_count
        self.ngram_order = ngram_order
        self.unknown_state = unknown_state
        self.global_counts = np.zeros(state_count, dtype=np.float64)
        self.markov_counts: dict[int, dict[int, float]] = {}
        self.ngram_counts: dict[Context, dict[int, float]] = {}
        self.global_time = 0.0
        self.markov_time: dict[int, float] = {}
        self.ngram_time: dict[Context, float] = {}
        self._fitted = False

    def fit(self, trajectories: Sequence[ForecastTrajectory]) -> ForecastBaselines:
        markov_counts: defaultdict[int, dict[int, float]] = defaultdict(dict)
        ngram_counts: defaultdict[Context, dict[int, float]] = defaultdict(dict)
        global_times: list[tuple[float, float]] = []
        markov_times: defaultdict[int, list[tuple[float, float]]] = defaultdict(list)
        ngram_times: defaultdict[Context, list[tuple[float, float]]] = defaultdict(list)

        for trajectory in trajectories:
            if trajectory.target_count == 0:
                continue
            incident_weight = 1.0 / trajectory.target_count
            for position, target, delta in iter_valid_positions(trajectory):
                if target == self.unknown_state:
                    raise ValueError("UNKNOWN_STATE cannot be a forecasting target")
                self.global_counts[target] += incident_weight
                current = int(trajectory.states[position])
                markov_counts[current][target] = (
                    markov_counts[current].get(target, 0.0) + incident_weight
                )
                global_times.append((delta, incident_weight))
                markov_times[current].append((delta, incident_weight))
                maximum_order = min(self.ngram_order, position + 1)
                for order in range(1, maximum_order + 1):
                    context = tuple(
                        int(value)
                        for value in trajectory.states[position - order + 1 : position + 1]
                    )
                    ngram_counts[context][target] = (
                        ngram_counts[context].get(target, 0.0) + incident_weight
                    )
                    ngram_times[context].append((delta, incident_weight))

        if float(self.global_counts.sum()) <= 0:
            raise ValueError("baselines have no known next-state targets")
        self.global_counts[self.unknown_state] = 0.0
        self.markov_counts = dict(markov_counts)
        self.ngram_counts = dict(ngram_counts)
        self.global_time = _weighted_median(global_times)
        self.markov_time = {
            state: _weighted_median(values, self.global_time)
            for state, values in markov_times.items()
        }
        self.ngram_time = {
            context: _weighted_median(values, self.markov_time.get(context[-1], self.global_time))
            for context, values in ngram_times.items()
        }
        self._fitted = True
        return self

    @property
    def global_probabilities(self) -> np.ndarray:
        result = _probabilities(
            self.global_counts, np.full(self.state_count, 1.0 / self.state_count)
        )
        result[self.unknown_state] = 0.0
        return result / result.sum()

    def predict(self, model_name: str, history: Sequence[int]) -> BaselinePrediction:
        if not self._fitted:
            raise RuntimeError("forecast baselines have not been fitted")
        if len(history) == 0:
            raise ValueError("forecasting requires non-empty state history")
        fallback = self.global_probabilities
        if model_name == "most_frequent":
            return BaselinePrediction(fallback, self.global_time)
        current = int(history[-1])
        markov_probability = _probabilities(
            self.markov_counts.get(current, {}),
            fallback,
        )
        if model_name == "markov":
            return BaselinePrediction(
                markov_probability,
                self.markov_time.get(current, self.global_time),
            )
        if model_name != "state_ngram":
            raise ValueError(f"unknown forecasting baseline: {model_name}")
        for order in range(min(self.ngram_order, len(history)), 0, -1):
            context = tuple(int(value) for value in history[-order:])
            if context in self.ngram_counts:
                return BaselinePrediction(
                    _probabilities(self.ngram_counts[context], markov_probability),
                    self.ngram_time.get(context, self.markov_time.get(current, self.global_time)),
                )
        return BaselinePrediction(
            markov_probability, self.markov_time.get(current, self.global_time)
        )

    def artifact(self) -> dict[str, object]:
        if not self._fitted:
            raise RuntimeError("forecast baselines have not been fitted")

        def sparse_counts(
            values: Mapping[Any, Mapping[int, float]],
        ) -> dict[str, dict[str, float]]:
            return {
                repr(key): {
                    str(index): float(count) for index, count in counts.items() if count > 0
                }
                for key, counts in values.items()
            }

        return {
            "schema_version": 1,
            "state_count": self.state_count,
            "unknown_state_id": self.unknown_state,
            "ngram_order": self.ngram_order,
            "global_counts": self.global_counts.tolist(),
            "global_time_median_seconds": self.global_time,
            "markov_counts": sparse_counts(self.markov_counts),
            "markov_time_median_seconds": {
                str(key): value for key, value in self.markov_time.items()
            },
            "ngram_counts": sparse_counts(self.ngram_counts),
            "ngram_time_median_seconds": {
                repr(key): value for key, value in self.ngram_time.items()
            },
            "aggregation": "each incident contributes total weight one",
        }


def baseline_predictions(
    fitted: ForecastBaselines,
    trajectories: Sequence[ForecastTrajectory],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for trajectory in trajectories:
        dataset_id, incident_id = trajectory.key.split("::", maxsplit=1)
        for position, target, delta in iter_valid_positions(trajectory):
            for model_name in fitted.model_names:
                prediction = fitted.predict(
                    model_name,
                    [int(value) for value in trajectory.states[: position + 1]],
                )
                probability = prediction.probabilities
                predicted_state = int(probability.argmax())
                row: dict[str, object] = {
                    "dataset_id": dataset_id,
                    "incident_id": incident_id,
                    "compressed_position": position,
                    "prefix_length": position + 1,
                    "raw_prefix_length": int(trajectory.raw_start_indices[position]) + 1,
                    "current_state": int(trajectory.states[position]),
                    "model": model_name,
                    "true_next_state": target,
                    "predicted_next_state": predicted_state,
                    "predicted_state_probability": float(probability[predicted_state]),
                    "true_state_probability": float(probability[target]),
                    "true_delta_seconds": delta,
                    "predicted_delta_seconds": prediction.delta_seconds,
                    "predicted_log_delay": float(np.log1p(prediction.delta_seconds)),
                    "probabilities": probability.tolist(),
                }
                if trajectory.run_finish_timestamps:
                    finish = trajectory.run_finish_timestamps[position]
                    row["current_event_finish"] = finish
                    row["predicted_next_start"] = finish + np.timedelta64(
                        int(round(prediction.delta_seconds * 1_000_000)), "us"
                    )
                    row["time_status"] = "materialized"
                else:
                    row["current_event_finish"] = None
                    row["predicted_next_start"] = None
                    row["time_status"] = "awaiting_current_event_finish"
                rows.append(row)
    return rows
