"""Classification alerting: cosine kNN over incident representations.

For a new log the classifier retrieves the ``k`` most similar completed incidents by
cosine similarity.  Similarity is used *only* to choose the neighbours; every neighbour
then casts one vote for its own known class and the answer is the majority class

    y_hat = mode(y^(1), ..., y^(k)).

The reported quality ``Q`` is a classification metric -- macro F1 decides, accuracy is
reported alongside it -- and the protocol claim is ``max_{r in R1} Q(r) > Q(r0)``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import normalize

from logan.domain import IncidentKey

ABSTAIN = "__abstain__"
QUALITY_METRICS = ("macro_f1", "accuracy")
DECISIVE_METRIC = "macro_f1"


@dataclass(frozen=True)
class Neighbor:
    key: IncidentKey
    label: str
    similarity: float


@dataclass(frozen=True)
class RCAPrediction:
    query_key: IncidentKey
    predicted_root_cause: str | None
    neighbors: tuple[Neighbor, ...]
    k_effective: int
    vote_k_effective: int
    vote_rule: str = "majority"
    abstained: bool = False


def majority_vote(labels: Sequence[str]) -> str:
    """``mode`` with a deterministic, similarity-free tie-break.

    Ties are resolved by the fixed lexicographic order of the class names, so the
    similarity values never influence the vote itself.
    """
    if not labels:
        raise ValueError("majority vote requires at least one neighbour")
    votes = Counter(labels)
    return min(votes, key=lambda label: (-votes[label], label))


class CosineKNNRCA:
    def __init__(self, retrieval_depth: int = 5, vote_k: int = 5):
        if retrieval_depth < 1 or not 1 <= vote_k <= retrieval_depth:
            raise ValueError("invalid RCA neighbor configuration")
        self.retrieval_depth = retrieval_depth
        self.vote_k = vote_k
        self.reference_matrix = sparse.csr_matrix((0, 0), dtype=np.float64)
        self.reference_keys: tuple[IncidentKey, ...] = ()
        self.reference_labels: tuple[str, ...] = ()
        self.reference_nonzero = np.empty(0, dtype=bool)

    def fit(
        self,
        matrix: sparse.spmatrix,
        keys: Sequence[IncidentKey],
        labels: Sequence[str],
    ) -> CosineKNNRCA:
        if not (matrix.shape[0] == len(keys) == len(labels)) or not keys:
            raise ValueError("RCA references do not align")
        values = sparse.csr_matrix(matrix, dtype=np.float64)
        if not np.isfinite(values.data).all():
            raise ValueError("RCA reference matrix contains non-finite values")
        self.reference_nonzero = np.asarray(values.getnnz(axis=1) > 0).reshape(-1)
        self.reference_matrix = normalize(values, norm="l2", copy=False).tocsr()
        self.reference_keys = tuple(keys)
        self.reference_labels = tuple(map(str, labels))
        return self

    def infer(self, query: sparse.spmatrix, query_key: IncidentKey) -> RCAPrediction:
        row = sparse.csr_matrix(query, dtype=np.float64)
        if row.shape[0] != 1:
            raise ValueError("RCA inference accepts one query row")
        if row.nnz == 0:
            return RCAPrediction(query_key, None, (), 0, 0, abstained=True)
        row = normalize(row, norm="l2", copy=False)
        similarities = (row @ self.reference_matrix.T).toarray().reshape(-1)
        return self.infer_similarities(similarities, query_key)

    def infer_similarities(self, similarities: np.ndarray, query_key: IncidentKey) -> RCAPrediction:
        values = np.asarray(similarities, dtype=np.float64).reshape(-1)
        if values.shape != (len(self.reference_keys),) or not np.isfinite(values).all():
            raise ValueError("invalid RCA similarity vector")
        available = [
            index
            for index, key in enumerate(self.reference_keys)
            if key != query_key and self.reference_nonzero[index]
        ]
        if not available:
            return RCAPrediction(query_key, None, (), 0, 0, abstained=True)
        ranked = sorted(
            available, key=lambda index: (-float(values[index]), self.reference_keys[index])
        )[: self.retrieval_depth]
        neighbors = tuple(
            Neighbor(self.reference_keys[index], self.reference_labels[index], float(values[index]))
            for index in ranked
        )
        vote_neighbors = neighbors[: self.vote_k]
        predicted = majority_vote([neighbor.label for neighbor in vote_neighbors])
        return RCAPrediction(
            query_key, predicted, neighbors, len(neighbors), len(vote_neighbors), abstained=False
        )

    def infer_many(
        self, matrix: sparse.spmatrix, keys: Sequence[IncidentKey]
    ) -> list[RCAPrediction]:
        if matrix.shape[0] != len(keys):
            raise ValueError("RCA queries do not align")
        return [self.infer(matrix[index], key) for index, key in enumerate(keys)]


def classification_quality(
    true_labels: Sequence[str],
    predicted_labels: Sequence[str],
    label_space: Sequence[str],
) -> dict[str, float]:
    """``Q``: macro F1 (decisive) and accuracy over a fixed label space.

    Abstentions are encoded as a sentinel class that matches no true label, so they
    count as errors instead of silently shrinking the evaluation set.  Keeping the
    label space fixed makes the values comparable across representations and across
    bootstrap resamples.
    """
    if len(true_labels) != len(predicted_labels):
        raise ValueError("quality inputs do not align")
    if not true_labels:
        raise ValueError("quality requires at least one query")
    labels = list(label_space)
    return {
        "macro_f1": float(
            f1_score(
                list(true_labels),
                list(predicted_labels),
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),
        "accuracy": float(accuracy_score(list(true_labels), list(predicted_labels))),
    }


def evaluate_rca(
    predictions: Sequence[RCAPrediction],
    true_labels: Sequence[str],
    label_space: Sequence[str],
) -> tuple[list[dict[str, object]], dict[str, object]]:
    if len(predictions) != len(true_labels):
        raise ValueError("RCA predictions and labels do not align")
    rows: list[dict[str, object]] = []
    for prediction, true_label in zip(predictions, true_labels, strict=True):
        rows.append(
            {
                "dataset_id": prediction.query_key.dataset_id,
                "incident_id": prediction.query_key.incident_id,
                "true_root_cause": true_label,
                "predicted_root_cause": prediction.predicted_root_cause,
                "abstained": prediction.abstained,
                "k_effective": prediction.k_effective,
                "vote_k_effective": prediction.vote_k_effective,
                "neighbor_keys": [neighbor.key.serialized for neighbor in prediction.neighbors],
                "neighbor_similarities": [neighbor.similarity for neighbor in prediction.neighbors],
            }
        )
    observed = [str(row["true_root_cause"]) for row in rows]
    guessed = [
        ABSTAIN if row["predicted_root_cause"] is None else str(row["predicted_root_cause"])
        for row in rows
    ]
    quality = classification_quality(observed, guessed, label_space)
    quality["coverage"] = float(np.mean([not bool(row["abstained"]) for row in rows]))
    quality["query_count"] = float(len(rows))
    return rows, {"macro": quality}


def _quality_by_key(rows: Sequence[Mapping[str, object]]) -> dict[str, tuple[str, str]]:
    result: dict[str, tuple[str, str]] = {}
    for row in rows:
        key = f"{row['dataset_id']}::{row['incident_id']}"
        predicted = row["predicted_root_cause"]
        result[key] = (
            str(row["true_root_cause"]),
            ABSTAIN if predicted is None else str(predicted),
        )
    return result


def paired_bootstrap_quality(
    left_rows: Sequence[Mapping[str, object]],
    right_rows: Sequence[Mapping[str, object]],
    label_space: Sequence[str],
    *,
    metric: str,
    samples: int,
    seed: int,
    confidence_level: float,
) -> dict[str, object]:
    """Paired bootstrap on ``Q(left) - Q(right)`` over the shared incidents.

    ``Q`` is not decomposable per incident, so each resample draws incidents with
    replacement and recomputes ``Q`` for both representations on exactly the same draw.
    """
    if metric not in QUALITY_METRICS:
        raise ValueError(f"unsupported quality metric: {metric}")
    left = _quality_by_key(left_rows)
    right = _quality_by_key(right_rows)
    keys = sorted(set(left) & set(right))
    if not keys:
        raise ValueError("paired bootstrap has no aligned incidents")
    labels = list(label_space)
    left_true = [left[key][0] for key in keys]
    left_predicted = [left[key][1] for key in keys]
    right_true = [right[key][0] for key in keys]
    right_predicted = [right[key][1] for key in keys]
    observed = classification_quality(left_true, left_predicted, labels)[metric] - (
        classification_quality(right_true, right_predicted, labels)[metric]
    )
    rng = np.random.default_rng(seed)
    estimates = np.empty(samples, dtype=np.float64)
    for index in range(samples):
        draw = rng.integers(0, len(keys), len(keys))
        estimates[index] = classification_quality(
            [left_true[position] for position in draw],
            [left_predicted[position] for position in draw],
            labels,
        )[metric] - (
            classification_quality(
                [right_true[position] for position in draw],
                [right_predicted[position] for position in draw],
                labels,
            )[metric]
        )
    tail = (1.0 - confidence_level) / 2.0
    low, high = np.quantile(estimates, [tail, 1.0 - tail])
    return {
        "metric": metric,
        "mean_difference": float(observed),
        "ci_low": float(low),
        "ci_high": float(high),
        "confirmed": bool(low > 0.0),
        "paired_incidents": len(keys),
        "samples": samples,
        "seed": seed,
    }
