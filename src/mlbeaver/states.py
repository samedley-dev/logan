from __future__ import annotations

import hashlib
import json
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any, cast

import hdbscan
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

from mlbeaver.config import StateConfig
from mlbeaver.domain import EventOccurrence, Incident, SegmentationResult, StateSequence
from mlbeaver.identity import exact_event_signature

UNKNOWN_STATE = 0
STATE_ARTIFACT_SCHEMA_VERSION = 3
STATE_ASSIGNMENT_SEMANTICS = "frozen-hdbscan-approximate-predict-v3"


def event_signature(incident: Incident, start_idx: int, end_idx: int) -> str:
    return exact_event_signature(incident, start_idx, end_idx)


def signature_hash(signature: str) -> str:
    if len(signature) != 64 or any(value not in "0123456789abcdef" for value in signature):
        raise ValueError("invalid exact event signature")
    return signature


def event_text(incident: Incident, start_idx: int, end_idx: int) -> str:
    return "\n".join(incident.drain_messages[start_idx:end_idx])


@dataclass(frozen=True)
class UniqueEvent:
    signature: str
    text: str
    occurrence_count: int
    incident_keys: tuple[str, ...]

    @property
    def incident_support(self) -> int:
        return len(self.incident_keys)


@dataclass(frozen=True)
class AssignmentStats:
    occurrence_count: int
    unique_signature_count: int
    unique_assignment_count: int
    batch_transform_calls: int
    exact_train_hits: int = 0
    unseen_signature_count: int = 0
    unknown_occurrence_count: int = 0


def select_catalog_candidate(
    rows: Sequence[dict[str, Any]], silhouette_epsilon: float
) -> dict[str, Any]:
    valid = [row for row in rows if bool(row["valid"])]
    if not valid:
        raise ValueError("all HDBSCAN configurations failed state-catalog guardrails")
    best_silhouette = max(float(row["silhouette"]) for row in valid)
    near_silhouette = [
        row for row in valid if float(row["silhouette"]) >= best_silhouette - silhouette_epsilon
    ]
    return min(
        near_silhouette,
        key=lambda row: (
            int(row["clusters"]),
            float(row["runtime_seconds"]),
            int(row["min_cluster_size"]),
            int(row["min_samples"]),
        ),
    )


class StateCatalog:
    def __init__(self, config: StateConfig):
        self.config = config
        self.vectorizer: TfidfVectorizer | None = None
        self.clusterer: hdbscan.HDBSCAN | None = None
        self.train_matrix = sparse.csr_matrix((0, 0), dtype=np.float64)
        self.raw_label_to_state_id: dict[int, int] = {}
        self.exact_train_signature_to_state_id: dict[str, int] = {}
        self.catalog_rows: list[dict[str, object]] = []
        self.membership_strength = 0.0
        self.fit_diagnostics: dict[str, object] = {}
        self.fit_timings: dict[str, float] = {}
        self.state_layout_fingerprint = ""
        self.last_assignment_stats = AssignmentStats(0, 0, 0, 0)
        self._fitted = False

    @property
    def unknown_state_id(self) -> int:
        return UNKNOWN_STATE

    @property
    def n_known_states(self) -> int:
        return len(self.raw_label_to_state_id)

    @property
    def state_count_with_unknown(self) -> int:
        return self.n_known_states + 1

    @staticmethod
    def _collect_unique(
        incidents: Sequence[Incident], segmentations: Sequence[SegmentationResult]
    ) -> list[UniqueEvent]:
        if len(incidents) != len(segmentations):
            raise ValueError("incidents and segmentations must align")
        texts: dict[str, str] = {}
        counts: Counter[str] = Counter()
        support: dict[str, set[str]] = defaultdict(set)
        for incident, segmentation in zip(incidents, segmentations, strict=True):
            for occurrence in segmentation.occurrences:
                signature = event_signature(incident, occurrence.start_idx, occurrence.end_idx)
                if signature not in texts:
                    texts[signature] = event_text(
                        incident, occurrence.start_idx, occurrence.end_idx
                    )
                counts[signature] += 1
                support[signature].add(incident.key.serialized)
        return [
            UniqueEvent(
                signature, texts[signature], counts[signature], tuple(sorted(support[signature]))
            )
            for signature in sorted(texts)
        ]

    def _dense(self, matrix: sparse.spmatrix) -> np.ndarray:
        required = int(matrix.shape[0] * matrix.shape[1] * np.dtype(np.float64).itemsize)
        if required > self.config.maximum_dense_bytes:
            raise MemoryError(
                f"HDBSCAN prediction_data requires {required} dense bytes; "
                f"configured limit is {self.config.maximum_dense_bytes}"
            )
        dense = np.asarray(matrix.toarray(), dtype=np.float64)
        if not np.isfinite(dense).all():
            raise ValueError("event TF-IDF contains non-finite values")
        return dense

    @staticmethod
    def _stable_remap(labels: np.ndarray, unique: Sequence[UniqueEvent]) -> dict[int, int]:
        clusters = sorted(set(int(value) for value in labels) - {-1})
        ordered = sorted(
            clusters,
            key=lambda raw: min(unique[index].signature for index in np.flatnonzero(labels == raw)),
        )
        return {raw: state_id for state_id, raw in enumerate(ordered, start=1)}

    def _candidate_diagnostics(
        self,
        labels: np.ndarray,
        unique: Sequence[UniqueEvent],
        matrix: np.ndarray,
    ) -> dict[str, object]:
        known = labels >= 0
        raw_clusters = sorted(set(int(value) for value in labels[known]))
        unique_coverage = float(np.mean(known))
        total_occurrences = sum(event.occurrence_count for event in unique)
        known_occurrences = sum(
            event.occurrence_count
            for event, accepted in zip(unique, known, strict=True)
            if accepted
        )
        occurrence_coverage = known_occurrences / max(1, total_occurrences)
        occurrence_by_cluster = {
            raw: sum(unique[index].occurrence_count for index in np.flatnonzero(labels == raw))
            for raw in raw_clusters
        }
        dominance = max(occurrence_by_cluster.values(), default=0) / max(1, known_occurrences)
        supports = {
            raw: len(
                {
                    incident
                    for index in np.flatnonzero(labels == raw)
                    for incident in unique[index].incident_keys
                }
            )
            for raw in raw_clusters
        }
        silhouette = -1.0
        if len(raw_clusters) >= 2 and int(np.count_nonzero(known)) > len(raw_clusters):
            silhouette = float(silhouette_score(matrix[known], labels[known], metric="euclidean"))
        valid = (
            len(raw_clusters) >= 2
            and unique_coverage >= self.config.minimum_unique_coverage
            and occurrence_coverage >= self.config.minimum_occurrence_coverage
            and 1.0 - unique_coverage <= self.config.maximum_noise_share
            and dominance <= self.config.maximum_dominant_state_share
            and min(supports.values(), default=0) >= self.config.minimum_incident_support
        )
        return {
            "valid": valid,
            "clusters": len(raw_clusters),
            "silhouette": silhouette,
            "unique_coverage": unique_coverage,
            "occurrence_coverage": occurrence_coverage,
            "noise_share": 1.0 - unique_coverage,
            "dominance": dominance,
            "incident_support": supports,
            "cluster_occurrence_sizes": occurrence_by_cluster,
        }

    def fit(
        self,
        incidents: Sequence[Incident],
        segmentations: Sequence[SegmentationResult],
    ) -> StateCatalog:
        started = time.perf_counter()
        unique = self._collect_unique(incidents, segmentations)
        if len(unique) < min(self.config.min_cluster_sizes):
            raise ValueError("too few unique train events for HDBSCAN grid")
        self.vectorizer = TfidfVectorizer(
            lowercase=False,
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, self.config.tfidf_ngram_max),
            sublinear_tf=True,
            norm="l2",
        )
        self.train_matrix = normalize(
            self.vectorizer.fit_transform([event.text for event in unique]), norm="l2", copy=False
        ).tocsr()
        dense = self._dense(self.train_matrix)
        candidates: list[dict[str, Any]] = []
        fitted: dict[tuple[int, int], tuple[hdbscan.HDBSCAN, np.ndarray]] = {}
        for min_cluster_size, min_samples in product(
            self.config.min_cluster_sizes, self.config.min_samples
        ):
            candidate_started = time.perf_counter()
            model = hdbscan.HDBSCAN(
                min_cluster_size=min_cluster_size,
                min_samples=min_samples,
                metric="euclidean",
                algorithm="generic",
                cluster_selection_method="eom",
                prediction_data=True,
            )
            labels = np.asarray(model.fit_predict(dense), dtype=np.int64)
            row = self._candidate_diagnostics(labels, unique, dense)
            row.update(
                {
                    "min_cluster_size": min_cluster_size,
                    "min_samples": min_samples,
                    "runtime_seconds": time.perf_counter() - candidate_started,
                }
            )
            candidates.append(row)
            fitted[(min_cluster_size, min_samples)] = (model, labels)
        selected = select_catalog_candidate(candidates, self.config.silhouette_epsilon)
        key = (int(selected["min_cluster_size"]), int(selected["min_samples"]))
        self.clusterer, labels = fitted[key]
        self.raw_label_to_state_id = self._stable_remap(labels, unique)
        self.exact_train_signature_to_state_id = {
            event.signature: (
                UNKNOWN_STATE
                if int(labels[index]) == -1
                else self.raw_label_to_state_id[int(labels[index])]
            )
            for index, event in enumerate(unique)
        }
        predicted_labels, strengths = hdbscan.approximate_predict(self.clusterer, dense)
        valid_strengths = [
            alpha
            for alpha in self.config.membership_strengths
            if float(np.mean((predicted_labels >= 0) & (strengths >= alpha)))
            >= self.config.minimum_unique_coverage
        ]
        self.membership_strength = max(
            valid_strengths, default=min(self.config.membership_strengths)
        )
        self.catalog_rows = []
        for raw_label, state_id in sorted(
            self.raw_label_to_state_id.items(), key=lambda item: item[1]
        ):
            indices = np.flatnonzero(labels == raw_label)
            medoid_signature = min(unique[index].signature for index in indices)
            self.catalog_rows.append(
                {
                    "state_id": state_id,
                    "raw_hdbscan_label": raw_label,
                    "canonical_signature": medoid_signature,
                    "unique_signature_support": len(indices),
                    "occurrence_support": sum(unique[index].occurrence_count for index in indices),
                    "incident_support": len(
                        {incident for index in indices for incident in unique[index].incident_keys}
                    ),
                }
            )
        self.fit_diagnostics = {
            "selected": selected,
            "candidates": candidates,
            "unique_train_events": len(unique),
            "membership_strength": self.membership_strength,
            "unknown_state_id": UNKNOWN_STATE,
        }
        self.fit_timings = {"total_seconds": time.perf_counter() - started}
        fingerprint_payload = {
            "schema": STATE_ARTIFACT_SCHEMA_VERSION,
            "mapping": sorted(self.exact_train_signature_to_state_id.items()),
            "raw_remap": sorted(self.raw_label_to_state_id.items()),
            "alpha": self.membership_strength,
        }
        self.state_layout_fingerprint = hashlib.sha256(
            json.dumps(fingerprint_payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        self._fitted = True
        return self

    def assign_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not self._fitted or self.vectorizer is None or self.clusterer is None:
            raise RuntimeError("state catalog has not been fitted")
        if not texts:
            return np.empty(0, dtype=np.int64)
        matrix = normalize(self.vectorizer.transform(list(texts)), norm="l2", copy=False).tocsr()
        nonzero = np.asarray(matrix.getnnz(axis=1) > 0).reshape(-1)
        result = np.zeros(len(texts), dtype=np.int64)
        if np.any(nonzero):
            dense = self._dense(matrix[nonzero])
            labels, strengths = hdbscan.approximate_predict(self.clusterer, dense)
            assigned = np.asarray(
                [
                    self.raw_label_to_state_id.get(int(label), UNKNOWN_STATE)
                    if int(label) >= 0 and float(strength) >= self.membership_strength
                    else UNKNOWN_STATE
                    for label, strength in zip(labels, strengths, strict=True)
                ],
                dtype=np.int64,
            )
            result[nonzero] = assigned
        return result

    def assign_text(self, text: str) -> int:
        return int(self.assign_texts([text])[0])

    def _prepare_assignments(
        self, incidents: Sequence[Incident], segmentations: Sequence[SegmentationResult]
    ) -> tuple[list[list[tuple[EventOccurrence, str]]], dict[str, int]]:
        prepared: list[list[tuple[EventOccurrence, str]]] = []
        unseen_texts: dict[str, str] = {}
        signatures: set[str] = set()
        for incident, segmentation in zip(incidents, segmentations, strict=True):
            events = []
            for occurrence in segmentation.occurrences:
                signature = event_signature(incident, occurrence.start_idx, occurrence.end_idx)
                signatures.add(signature)
                if signature not in self.exact_train_signature_to_state_id:
                    unseen_texts.setdefault(
                        signature, event_text(incident, occurrence.start_idx, occurrence.end_idx)
                    )
                events.append((occurrence, signature))
            prepared.append(events)
        unseen = sorted(unseen_texts)
        assigned = self.assign_texts([unseen_texts[value] for value in unseen])
        mapping = dict(self.exact_train_signature_to_state_id)
        mapping.update(dict(zip(unseen, map(int, assigned), strict=True)))
        occurrence_count = sum(len(events) for events in prepared)
        self.last_assignment_stats = AssignmentStats(
            occurrence_count,
            len(signatures),
            len(unseen),
            int(bool(unseen)),
            occurrence_count - sum(1 for events in prepared for _, sig in events if sig in unseen),
            len(unseen),
            sum(mapping[sig] == UNKNOWN_STATE for events in prepared for _, sig in events),
        )
        return prepared, mapping

    def transform_many(
        self,
        incidents: Sequence[Incident],
        segmentations: Sequence[SegmentationResult],
        *,
        include_rows: bool = True,
        **_ignored: object,
    ) -> tuple[list[StateSequence], pd.DataFrame]:
        prepared, mapping = self._prepare_assignments(incidents, segmentations)
        sequences: list[StateSequence] = []
        rows: list[dict[str, object]] = []
        for incident, events in zip(incidents, prepared, strict=True):
            states: list[int] = []
            durations: list[float] = []
            gaps: list[float] = []
            signatures: list[str] = []
            previous_end: pd.Timestamp | None = None
            for occurrence, signature in events:
                start = incident.timestamps[occurrence.start_idx]
                end = incident.timestamps[occurrence.end_idx - 1]
                duration = (end - start).total_seconds()
                gap = 0.0 if previous_end is None else (start - previous_end).total_seconds()
                if duration < 0 or gap < 0:
                    raise ValueError(f"negative event time in {incident.key.serialized}")
                state_id = mapping[signature]
                states.append(state_id)
                durations.append(duration)
                gaps.append(gap)
                signatures.append(signature)
                if include_rows:
                    rows.append(
                        {
                            "dataset_id": incident.key.dataset_id,
                            "incident_id": incident.key.incident_id,
                            "occurrence_id": occurrence.occurrence_id,
                            "exact_event_signature": signature,
                            "state_id": state_id,
                            "assignment_source": (
                                "exact_train_hdbscan"
                                if signature in self.exact_train_signature_to_state_id
                                else "hdbscan_approximate_predict"
                            ),
                            "start_timestamp": start,
                            "finish_timestamp": end,
                            "duration_seconds": duration,
                            "gap_seconds": gap,
                            "state_layout_fingerprint": self.state_layout_fingerprint,
                        }
                    )
                previous_end = end
            sequence = StateSequence(
                incident.key, tuple(states), tuple(durations), tuple(gaps), tuple(signatures)
            )
            sequence.validate()
            sequences.append(sequence)
        return sequences, pd.DataFrame(rows)

    def transform(
        self, incident: Incident, segmentation: SegmentationResult
    ) -> tuple[StateSequence, list[dict[str, object]]]:
        sequences, rows = self.transform_many([incident], [segmentation])
        return sequences[0], cast(list[dict[str, object]], rows.to_dict("records"))

    def catalog_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.catalog_rows)

    def save(self, model_dir: Path) -> None:
        if not self._fitted or self.vectorizer is None or self.clusterer is None:
            raise RuntimeError("cannot save an unfitted state catalog")
        model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.vectorizer, model_dir / "event_vectorizer.joblib")
        joblib.dump(self.clusterer, model_dir / "hdbscan.joblib")
        payload = {
            "schema_version": STATE_ARTIFACT_SCHEMA_VERSION,
            "assignment_semantics": STATE_ASSIGNMENT_SEMANTICS,
            "unknown_state_id": UNKNOWN_STATE,
            "membership_strength": self.membership_strength,
            "raw_label_to_state_id": self.raw_label_to_state_id,
            "exact_train_signature_to_state_id": self.exact_train_signature_to_state_id,
            "state_layout_fingerprint": self.state_layout_fingerprint,
        }
        (model_dir / "state_assignment.json").write_text(
            json.dumps(payload, sort_keys=True, allow_nan=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, model_dir: Path, config: StateConfig) -> StateCatalog:
        payload = json.loads((model_dir / "state_assignment.json").read_text(encoding="utf-8"))
        if (
            payload.get("schema_version") != STATE_ARTIFACT_SCHEMA_VERSION
            or payload.get("assignment_semantics") != STATE_ASSIGNMENT_SEMANTICS
        ):
            raise ValueError("legacy or incompatible state catalog")
        result = cls(config)
        result.vectorizer = joblib.load(model_dir / "event_vectorizer.joblib")
        result.clusterer = joblib.load(model_dir / "hdbscan.joblib")
        result.membership_strength = float(payload["membership_strength"])
        result.raw_label_to_state_id = {
            int(key): int(value) for key, value in payload["raw_label_to_state_id"].items()
        }
        result.exact_train_signature_to_state_id = {
            str(key): int(value)
            for key, value in payload["exact_train_signature_to_state_id"].items()
        }
        result.state_layout_fingerprint = str(payload["state_layout_fingerprint"])
        result._fitted = True
        return result
