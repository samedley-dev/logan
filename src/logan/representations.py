"""The four incident representations compared by the protocol.

``r0`` -- ``whole_log_tfidf``   : TF-IDF of the whole log (the baseline);
``r1`` -- ``event_pooling``     : average pooling over the event TF-IDF vectors;
``r2`` -- ``state_histogram``   : the share of each state in the log;
``r3`` -- ``state_tfidf``       : TF-IDF over states.

The method is considered to work when at least one of ``r1, r2, r3`` beats ``r0``.
No further representations are built: the comparison set ``R1`` is exactly these three.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from logan.domain import Incident, IncidentKey, SegmentationResult, StateSequence
from logan.events import event_text

if TYPE_CHECKING:  # pragma: no cover - import cycle only matters for type checking
    from logan.states import StateCatalog

BASELINE_REPRESENTATION = "whole_log_tfidf"
ALTERNATIVE_REPRESENTATIONS = ("event_pooling", "state_histogram", "state_tfidf")
ALL_REPRESENTATIONS = (BASELINE_REPRESENTATION, *ALTERNATIVE_REPRESENTATIONS)


class WholeLogTfidf:
    """``r0``: one TF-IDF vector per incident, built from the whole message stream."""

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
        return ["\n".join(incident.messages) for incident in incidents]

    def fit(self, incidents: Sequence[Incident]) -> WholeLogTfidf:
        self.vectorizer.fit(self._documents(incidents))
        self.fitted = True
        return self

    def transform(self, incidents: Sequence[Incident]) -> sparse.csr_matrix:
        if not self.fitted:
            raise RuntimeError("whole-log vectorizer has not been fitted")
        return self.vectorizer.transform(self._documents(incidents)).tocsr()


class StateRepresentation:
    """``r2`` and ``r3``: state frequencies and TF-IDF over states.

    ``tf_ic = n_ic / J_i``,
    ``idf_c = log((N + 1) / (1 + df_c)) + 1``,
    ``v_i = (tf_ic * idf_c)_c``,
    ``r_i = v_i / ||v_i||_2``.

    ``idf_c`` is estimated on the historical incidents once and then reused unchanged
    for new logs.
    """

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
        """``r2``: ``n_ic / J_i`` without IDF weighting."""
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
        """``r3``: the L2-normalised TF-IDF vector over states."""
        if not self.fitted:
            raise RuntimeError("state representation has not been fitted")
        weighted = self.state_histogram(sequences).multiply(self.idf)
        return normalize(sparse.csr_matrix(weighted), norm="l2", copy=False).tocsr()

    def transform_prefix(self, states: Sequence[int]) -> sparse.csr_matrix:
        """``r3`` for a partially observed incident, used by the online alert."""
        sequence = StateSequence(
            IncidentKey("__query__", "__prefix__"),
            tuple(map(int, states)),
            tuple(0.0 for _ in states),
            tuple(0.0 for _ in states),
        )
        return self.state_matrix([sequence])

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
    catalog: "StateCatalog",
    incidents: Sequence[Incident],
    segmentations: Sequence[SegmentationResult],
) -> sparse.csr_matrix:
    """``r1``: the average of the event TF-IDF vectors of one incident."""
    if catalog.vectorizer is None:
        raise RuntimeError("event pooling requires a frozen event vectorizer")
    rows: list[sparse.csr_matrix] = []
    width = len(catalog.vectorizer.vocabulary_)
    for incident, segmentation in zip(incidents, segmentations, strict=True):
        texts = [
            event_text(incident, occurrence.start_idx, occurrence.end_idx)
            for occurrence in segmentation.occurrences
        ]
        if not texts:
            rows.append(sparse.csr_matrix((1, width)))
            continue
        vectors = catalog.vectorizer.transform(texts).tocsr()
        pooled = sparse.csr_matrix(vectors.mean(axis=0))
        rows.append(normalize(pooled, norm="l2", copy=False).tocsr())
    return sparse.vstack(rows, format="csr")


@dataclass(frozen=True)
class RepresentationMatrices:
    keys: tuple[IncidentKey, ...]
    whole_log_tfidf: sparse.csr_matrix
    event_pooling: sparse.csr_matrix
    state_histogram: sparse.csr_matrix
    state_tfidf: sparse.csr_matrix

    def by_name(self, name: str) -> sparse.csr_matrix:
        allowed = {
            "whole_log_tfidf": self.whole_log_tfidf,
            "event_pooling": self.event_pooling,
            "state_histogram": self.state_histogram,
            "state_tfidf": self.state_tfidf,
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
    catalog: "StateCatalog",
) -> RepresentationMatrices:
    return RepresentationMatrices(
        tuple(incident.key for incident in incidents),
        whole.transform(incidents),
        event_pooling(catalog, incidents, segmentations),
        state.state_histogram(sequences),
        state.state_matrix(sequences),
    )
