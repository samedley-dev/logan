from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize

from mlbeaver.domain import IncidentKey, StateSequence
from mlbeaver.rca import CosineKNNRCA
from mlbeaver.representations import StateRepresentation


def soft_project_vector(
    representation: StateRepresentation,
    prefix: Sequence[int],
    probabilities: np.ndarray,
    transition_weight: float,
) -> sparse.csr_matrix:
    """Project a prefix without access to the true next state or time."""
    if not prefix:
        raise ValueError("projected RCA requires a non-empty prefix")
    values = np.asarray(probabilities, dtype=np.float64)
    if values.shape != (representation.state_count,) or np.any(values < 0):
        raise ValueError("invalid next-state distribution")
    if not np.isclose(values.sum(), 1.0):
        raise ValueError("next-state distribution must sum to one")
    counts = np.bincount(prefix, minlength=representation.state_count).astype(np.float64)
    projected_counts = counts + values
    state_values = projected_counts / (len(prefix) + 1) * representation.idf
    state_row = normalize(sparse.csr_matrix(state_values.reshape(1, -1)), norm="l2")
    transitions = np.zeros((representation.state_count, representation.state_count))
    for left, right in zip(prefix[:-1], prefix[1:], strict=False):
        transitions[int(left), int(right)] += 1.0
    transitions[int(prefix[-1]), :] += values
    transitions /= len(prefix)
    return representation.combine(
        state_row,
        sparse.csr_matrix(transitions.reshape(1, -1)),
        transition_weight,
    )


def run_projected_rca(
    representation: StateRepresentation,
    reference: CosineKNNRCA,
    sequences: Sequence[StateSequence],
    labels: dict[IncidentKey, str],
    probabilities: dict[tuple[str, int], np.ndarray],
    transition_weight: float,
    *,
    hard_ablation: bool,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    rows: list[dict[str, object]] = []
    for sequence in sequences:
        if sequence.key not in labels:
            continue
        for target_index in range(1, len(sequence.states)):
            prefix = sequence.states[:target_index]
            key = (sequence.key.serialized, target_index)
            distribution = probabilities[key]
            current_vector = representation.transform_prefix(prefix, transition_weight)
            oracle_distribution = np.zeros(representation.state_count)
            oracle_distribution[int(sequence.states[target_index])] = 1.0
            oracle_vector = soft_project_vector(
                representation, prefix, oracle_distribution, transition_weight
            )
            predicted_vector = soft_project_vector(
                representation, prefix, distribution, transition_weight
            )
            if not (
                current_vector.shape
                == oracle_vector.shape
                == predicted_vector.shape
                == (1, reference.reference_matrix.shape[1])
            ):
                raise AssertionError("projected RCA representation dimensions diverged")
            current = reference.infer(current_vector, sequence.key)
            oracle = reference.infer(oracle_vector, sequence.key)
            predicted = reference.infer(predicted_vector, sequence.key)
            row = {
                "dataset_id": sequence.key.dataset_id,
                "incident_id": sequence.key.incident_id,
                "cut_point": target_index,
                "true_root_cause": labels[sequence.key],
                "current_prediction": current.predicted_root_cause,
                "oracle_prediction": oracle.predicted_root_cause,
                "predicted_prediction": predicted.predicted_root_cause,
                "predicted_confidence": float(distribution.max()),
            }
            if hard_ablation:
                hard = np.zeros_like(distribution)
                hard[int(distribution.argmax())] = 1.0
                row["hard_prediction"] = reference.infer(
                    soft_project_vector(representation, prefix, hard, transition_weight),
                    sequence.key,
                ).predicted_root_cause
            rows.append(row)
    if not rows:
        raise ValueError("projected RCA has no valid cut points")
    metrics: dict[str, object] = {}
    for mode in ("current", "oracle", "predicted"):
        metrics[mode] = {
            "accuracy": float(
                np.mean([row[f"{mode}_prediction"] == row["true_root_cause"] for row in rows])
            )
        }
    current_accuracy = float(
        np.mean([row["current_prediction"] == row["true_root_cause"] for row in rows])
    )
    oracle_accuracy = float(
        np.mean([row["oracle_prediction"] == row["true_root_cause"] for row in rows])
    )
    predicted_accuracy = float(
        np.mean([row["predicted_prediction"] == row["true_root_cause"] for row in rows])
    )
    metrics["interpretation"] = {
        "oracle_signal_present": oracle_accuracy > current_accuracy,
        "predictor_recovers_oracle_signal": predicted_accuracy > current_accuracy,
    }
    return rows, metrics
