from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from mlbeaver.domain import Incident, IncidentKey, SegmentationResult, StateSequence
from mlbeaver.states import StateCatalog, event_text


class WholeLogTfidf:
    def __init__(self, ngram_max: int = 2):
        self.vectorizer = TfidfVectorizer(
            lowercase=False,
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, ngram_max),
            sublinear_tf=True,
            norm="l2",
        )
        self.fitted = False

    @staticmethod
    def _documents(incidents: Sequence[Incident]) -> list[str]:
        return ["\n".join(incident.drain_messages) for incident in incidents]

    def fit(self, incidents: Sequence[Incident]) -> WholeLogTfidf:
        self.vectorizer.fit(self._documents(incidents))
        self.fitted = True
        return self

    def transform(self, incidents: Sequence[Incident]) -> sparse.csr_matrix:
        if not self.fitted:
            raise RuntimeError("whole-log vectorizer has not been fitted")
        return self.vectorizer.transform(self._documents(incidents)).tocsr()


class StateRepresentation:
    def __init__(self, state_count: int):
        if state_count < 3:
            raise ValueError("state representation requires UNKNOWN and at least two states")
        self.state_count = state_count
        self.idf = np.empty(0, dtype=np.float64)
        self.fitted = False

    def fit(self, sequences: Sequence[StateSequence]) -> StateRepresentation:
        if not sequences:
            raise ValueError("state IDF requires training sequences")
        document_frequency = np.zeros(self.state_count, dtype=np.float64)
        for sequence in sequences:
            for state in set(sequence.states):
                if not 0 <= state < self.state_count:
                    raise ValueError("state outside fixed catalog layout")
                document_frequency[state] += 1
        self.idf = np.log((1.0 + len(sequences)) / (1.0 + document_frequency)) + 1.0
        self.fitted = True
        return self

    def state_histogram(self, sequences: Sequence[StateSequence]) -> sparse.csr_matrix:
        rows: list[int] = []
        columns: list[int] = []
        values: list[float] = []
        for row, sequence in enumerate(sequences):
            denominator = len(sequence.states)
            if denominator == 0:
                continue
            for state, count in Counter(sequence.states).items():
                rows.append(row)
                columns.append(int(state))
                values.append(count / denominator)
        return sparse.csr_matrix(
            (values, (rows, columns)),
            shape=(len(sequences), self.state_count),
            dtype=np.float64,
        )

    def state_matrix(self, sequences: Sequence[StateSequence]) -> sparse.csr_matrix:
        if not self.fitted:
            raise RuntimeError("state representation has not been fitted")
        weighted = self.state_histogram(sequences).multiply(self.idf)
        return normalize(weighted, norm="l2", copy=False).tocsr()

    def transition_matrix(self, sequences: Sequence[StateSequence]) -> sparse.csr_matrix:
        rows: list[int] = []
        columns: list[int] = []
        values: list[float] = []
        for row, sequence in enumerate(sequences):
            denominator = max(1, len(sequence.states) - 1)
            counts = Counter(zip(sequence.states[:-1], sequence.states[1:], strict=False))
            for (left, right), count in counts.items():
                if not 0 <= left < self.state_count or not 0 <= right < self.state_count:
                    raise ValueError("transition outside fixed catalog layout")
                rows.append(row)
                columns.append(int(left) * self.state_count + int(right))
                values.append(count / denominator)
        return sparse.csr_matrix(
            (values, (rows, columns)),
            shape=(len(sequences), self.state_count**2),
            dtype=np.float64,
        )

    @staticmethod
    def combine(
        states: sparse.spmatrix,
        transitions: sparse.spmatrix,
        transition_weight: float,
    ) -> sparse.csr_matrix:
        if states.shape[0] != transitions.shape[0]:
            raise ValueError("state and transition blocks must align")
        if transition_weight < 0 or not np.isfinite(transition_weight):
            raise ValueError("transition weight must be finite and nonnegative")
        combined = sparse.hstack(
            [states, transitions * transition_weight], format="csr", dtype=np.float64
        )
        combined = normalize(combined, norm="l2", copy=False).tocsr()
        combined.eliminate_zeros()
        return combined

    def transform(
        self, sequences: Sequence[StateSequence], transition_weight: float = 0.5
    ) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
        states = self.state_matrix(sequences)
        transitions = self.transition_matrix(sequences)
        return states, self.combine(states, transitions, transition_weight)

    def transform_prefix(
        self, states: Sequence[int], transition_weight: float = 0.5
    ) -> sparse.csr_matrix:
        sequence = StateSequence(
            IncidentKey("__query__", "__prefix__"),
            tuple(map(int, states)),
            tuple(0.0 for _ in states),
            tuple(0.0 for _ in states),
        )
        return self.combine(
            self.state_matrix([sequence]),
            self.transition_matrix([sequence]),
            transition_weight,
        )

    def save_layout(self, path: Path) -> None:
        path.write_text(
            json.dumps(
                {"state_count": self.state_count, "idf": self.idf.tolist()},
                sort_keys=True,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

    @classmethod
    def from_layout(cls, path: str | Path) -> StateRepresentation:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        result = cls(int(payload["state_count"]))
        result.idf = np.asarray(payload["idf"], dtype=np.float64)
        if result.idf.shape != (result.state_count,):
            raise ValueError("saved state IDF does not match state count")
        result.fitted = True
        return result


def event_pooling(
    catalog: StateCatalog,
    incidents: Sequence[Incident],
    segmentations: Sequence[SegmentationResult],
) -> sparse.csr_matrix:
    if catalog.vectorizer is None:
        raise RuntimeError("event pooling requires a frozen event vectorizer")
    rows: list[sparse.csr_matrix] = []
    for incident, segmentation in zip(incidents, segmentations, strict=True):
        texts = [
            event_text(incident, occurrence.start_idx, occurrence.end_idx)
            for occurrence in segmentation.occurrences
        ]
        if not texts:
            rows.append(sparse.csr_matrix((1, len(catalog.vectorizer.vocabulary_))))
            continue
        vectors = catalog.vectorizer.transform(texts).tocsr()
        pooled = sparse.csr_matrix(vectors.mean(axis=0))
        rows.append(normalize(pooled, norm="l2", copy=False).tocsr())
    return sparse.vstack(rows, format="csr")


def shuffled_sequences(sequences: Sequence[StateSequence], seed: int) -> tuple[StateSequence, ...]:
    rng = np.random.default_rng(seed)
    shuffled: list[StateSequence] = []
    for sequence in sequences:
        values = np.asarray(sequence.states, dtype=np.int64)
        permutation = rng.permutation(len(values))
        shuffled.append(
            StateSequence(
                sequence.key,
                tuple(int(value) for value in values[permutation]),
                sequence.durations,
                sequence.gaps,
                sequence.exact_signatures,
            )
        )
    return tuple(shuffled)


@dataclass(frozen=True)
class RepresentationMatrices:
    keys: tuple[IncidentKey, ...]
    whole_log_tfidf: sparse.csr_matrix
    event_pooling: sparse.csr_matrix
    state_histogram: sparse.csr_matrix
    state_tfidf: sparse.csr_matrix
    state_tfidf_transitions: sparse.csr_matrix
    shuffle_control: sparse.csr_matrix

    def by_name(self, name: str) -> sparse.csr_matrix:
        allowed = {
            "whole_log_tfidf": self.whole_log_tfidf,
            "event_pooling": self.event_pooling,
            "state_histogram": self.state_histogram,
            "state_tfidf": self.state_tfidf,
            "state_tfidf_transitions": self.state_tfidf_transitions,
            "shuffle_control": self.shuffle_control,
        }
        if name not in allowed:
            raise KeyError(f"unknown incident representation: {name}")
        return allowed[name]


def build_representation_bundle(
    incidents: Sequence[Incident],
    segmentations: Sequence[SegmentationResult],
    sequences: Sequence[StateSequence],
    whole: WholeLogTfidf,
    state: StateRepresentation,
    catalog: StateCatalog,
    transition_weight: float,
    shuffle_seed: int,
) -> RepresentationMatrices:
    state_tfidf = state.state_matrix(sequences)
    transitions = state.transition_matrix(sequences)
    shuffled = shuffled_sequences(sequences, shuffle_seed)
    shuffled_transitions = state.transition_matrix(shuffled)
    return RepresentationMatrices(
        tuple(incident.key for incident in incidents),
        whole.transform(incidents),
        event_pooling(catalog, incidents, segmentations),
        state.state_histogram(sequences),
        state_tfidf,
        state.combine(state_tfidf, transitions, transition_weight),
        state.combine(state_tfidf, shuffled_transitions, transition_weight),
    )
