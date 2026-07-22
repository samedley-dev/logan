from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from scipy import sparse
from sklearn.metrics import f1_score
from sklearn.preprocessing import normalize

from mlbeaver.domain import IncidentKey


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
        votes = Counter(neighbor.label for neighbor in vote_neighbors)
        similarity_sums: dict[str, float] = defaultdict(float)
        for neighbor in vote_neighbors:
            similarity_sums[neighbor.label] += neighbor.similarity
        predicted = min(votes, key=lambda label: (-votes[label], -similarity_sums[label], label))
        return RCAPrediction(
            query_key, predicted, neighbors, len(neighbors), len(vote_neighbors), abstained=False
        )

    def infer_many(
        self, matrix: sparse.spmatrix, keys: Sequence[IncidentKey]
    ) -> list[RCAPrediction]:
        if matrix.shape[0] != len(keys):
            raise ValueError("RCA queries do not align")
        return [self.infer(matrix[index], key) for index, key in enumerate(keys)]


def retrieval_values(
    prediction: RCAPrediction,
    true_label: str,
    reference_labels: Sequence[str],
    self_in_reference: bool,
    metric_cutoffs: Sequence[int],
) -> dict[str, float]:
    relevance = np.asarray(
        [neighbor.label == true_label for neighbor in prediction.neighbors], dtype=np.float64
    )
    total_relevant = sum(label == true_label for label in reference_labels) - int(self_in_reference)
    values: dict[str, float] = {}
    for cutoff in metric_cutoffs:
        observed = relevance[:cutoff]
        hits = float(observed.sum())
        values[f"HitRate@{cutoff}"] = float(hits > 0)
        values[f"Recall@{cutoff}"] = hits / total_relevant if total_relevant > 0 else 0.0
        discounts = 1.0 / np.log2(np.arange(2, len(observed) + 2))
        dcg = float(np.sum(observed * discounts))
        ideal_length = min(cutoff, total_relevant, len(prediction.neighbors))
        idcg = float(np.sum(1.0 / np.log2(np.arange(2, ideal_length + 2))))
        values[f"nDCG@{cutoff}"] = dcg / idcg if idcg else 0.0
    return values


def evaluate_rca(
    predictions: Sequence[RCAPrediction],
    true_labels: Sequence[str],
    reference_labels: Sequence[str],
    reference_keys: Sequence[IncidentKey],
    metric_cutoffs: Sequence[int],
) -> tuple[list[dict[str, object]], dict[str, object]]:
    if len(predictions) != len(true_labels):
        raise ValueError("RCA predictions and labels do not align")
    rows: list[dict[str, object]] = []
    reference_key_set = set(reference_keys)
    for prediction, true_label in zip(predictions, true_labels, strict=True):
        values = retrieval_values(
            prediction,
            true_label,
            reference_labels,
            prediction.query_key in reference_key_set,
            metric_cutoffs,
        )
        rows.append(
            {
                "dataset_id": prediction.query_key.dataset_id,
                "incident_id": prediction.query_key.incident_id,
                "true_root_cause": true_label,
                "predicted_root_cause": prediction.predicted_root_cause,
                "abstained": prediction.abstained,
                "k_effective": prediction.k_effective,
                **values,
                "neighbor_keys": [neighbor.key.serialized for neighbor in prediction.neighbors],
                "neighbor_similarities": [neighbor.similarity for neighbor in prediction.neighbors],
            }
        )
    metric_names = [
        f"{name}@{cutoff}" for name in ("HitRate", "Recall", "nDCG") for cutoff in metric_cutoffs
    ]
    valid = [row for row in rows if not bool(row["abstained"])]
    macro = {
        metric: float(np.mean([float(cast(Any, row[metric])) for row in rows])) if rows else 0.0
        for metric in metric_names
    }
    macro["coverage"] = len(valid) / len(rows) if rows else 0.0
    macro["valid_queries"] = len(valid)
    macro["query_count"] = len(rows)
    if valid:
        macro["macro_f1"] = float(
            f1_score(
                [str(row["true_root_cause"]) for row in valid],
                [str(row["predicted_root_cause"]) for row in valid],
                average="macro",
                zero_division=0,
            )
        )
    else:
        macro["macro_f1"] = 0.0
    return rows, {"macro": macro}


def paired_bootstrap_difference(
    left: Mapping[str, float],
    right: Mapping[str, float],
    *,
    samples: int,
    seed: int,
    confidence_level: float,
) -> dict[str, object]:
    keys = sorted(set(left) & set(right))
    if not keys:
        raise ValueError("paired bootstrap has no aligned incidents")
    differences = np.asarray([left[key] - right[key] for key in keys], dtype=np.float64)
    rng = np.random.default_rng(seed)
    estimates = np.empty(samples, dtype=np.float64)
    for index in range(samples):
        estimates[index] = float(np.mean(differences[rng.integers(0, len(keys), len(keys))]))
    tail = (1.0 - confidence_level) / 2.0
    low, high = np.quantile(estimates, [tail, 1.0 - tail])
    return {
        "mean_difference": float(np.mean(differences)),
        "ci_low": float(low),
        "ci_high": float(high),
        "confirmed": bool(low > 0.0),
        "metric": "nDCG@5",
        "paired_incidents": len(keys),
        "samples": samples,
        "seed": seed,
    }
