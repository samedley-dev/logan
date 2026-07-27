"""Incident-balanced forecasting metrics."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np
from sklearn.metrics import f1_score


def forecasting_metrics(
    rows: Sequence[Mapping[str, Any]],
    state_count: int,
    *,
    top_k_cutoffs: Sequence[int] = (1, 3),
    probability_floor: float = 1e-12,
    probability_sum_tolerance: float = 1e-6,
) -> dict[str, object]:
    if not rows:
        raise ValueError("forecasting metrics require at least one prediction")
    by_incident: defaultdict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        key = f"{row['dataset_id']}::{row['incident_id']}"
        by_incident[key].append(row)

    incident_rows: list[dict[str, float | int]] = []
    for key_rows in by_incident.values():
        true = np.asarray([int(row["true_next_state"]) for row in key_rows])
        predicted = np.asarray([int(row["predicted_next_state"]) for row in key_rows])
        probabilities = np.asarray([row["probabilities"] for row in key_rows], dtype=np.float64)
        if probabilities.shape != (len(key_rows), state_count):
            raise ValueError("invalid forecasting probability shape")
        if not np.isfinite(probabilities).all():
            raise ValueError("non-finite forecasting probabilities")
        if not np.allclose(
            probabilities.sum(axis=1),
            1.0,
            atol=probability_sum_tolerance,
            rtol=probability_sum_tolerance,
        ):
            raise ValueError("forecast probabilities do not sum to one")
        if np.any(true == 0):
            raise ValueError("UNKNOWN_STATE cannot appear in forecasting metrics")
        ranking = np.argsort(-probabilities, axis=1)
        target_probability = np.clip(
            probabilities[np.arange(len(true)), true], probability_floor, 1.0
        )
        target = np.asarray([float(row["true_delta_seconds"]) for row in key_rows])
        time_prediction = np.asarray([float(row["predicted_delta_seconds"]) for row in key_rows])
        absolute_error = np.abs(target - time_prediction)
        labels = np.unique(true)
        result: dict[str, float | int] = {
            "target_count": len(key_rows),
            "macro_f1": float(
                f1_score(
                    true,
                    predicted,
                    labels=labels,
                    average="macro",
                    zero_division=0,
                )
            ),
            "nll": float(-np.log(target_probability).mean()),
            "mae_seconds": float(absolute_error.mean()),
            "median_absolute_error_seconds": float(np.median(absolute_error)),
        }
        for cutoff in top_k_cutoffs:
            result[f"top_{cutoff}_accuracy"] = float(
                np.mean(
                    [
                        target_state in options[: min(int(cutoff), state_count - 1)]
                        for target_state, options in zip(true, ranking, strict=True)
                    ]
                )
            )
        incident_rows.append(result)

    metric_names = [
        "macro_f1",
        "nll",
        "mae_seconds",
        "median_absolute_error_seconds",
        *(f"top_{value}_accuracy" for value in top_k_cutoffs),
    ]
    aggregate: dict[str, object] = {
        name: float(np.mean([float(cast(float | int, row[name])) for row in incident_rows]))
        for name in metric_names
    }
    aggregate["perplexity"] = math.exp(float(cast(float | int, aggregate["nll"])))
    aggregate["incident_count"] = len(incident_rows)
    aggregate["target_count"] = len(rows)
    aggregate["aggregation"] = "metric within incident, arithmetic mean across incidents"
    aggregate["per_incident_target_count"] = {
        "minimum": min(int(row["target_count"]) for row in incident_rows),
        "median": float(np.median([int(row["target_count"]) for row in incident_rows])),
        "maximum": max(int(row["target_count"]) for row in incident_rows),
    }
    return aggregate
