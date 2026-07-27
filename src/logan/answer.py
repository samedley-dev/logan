"""The answer returned by the program.

    A(I, H_j) = ( y_hat, N_k(I), c_hat_{j+1}, p_c, t^st_{j+1} )

* ``y_hat``        -- the root-cause class chosen by majority vote among the k nearest
                      historical incidents;
* ``N_k(I)``       -- those k incidents together with their cosine similarities;
* ``c_hat_{j+1}``  -- the most likely next state;
* ``p_c``          -- its probability;
* ``t^st_{j+1}``   -- the predicted start of the next event, materialized as
                      ``t^fn_j + dt_hat_j`` once ``t^fn_j`` is known.

The similarity values are a measure of closeness only; they are not read as the
probability of a root cause.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from logan.domain import IncidentKey, StateSequence
from logan.forecasting.dataset import ForecastTrajectory
from logan.rca import CosineKNNRCA, Neighbor
from logan.representations import StateRepresentation


@dataclass(frozen=True)
class Answer:
    incident: IncidentKey
    prefix_length: int
    predicted_root_cause: str | None
    neighbors: tuple[Neighbor, ...]
    next_state: int
    next_state_probability: float
    predicted_delay_seconds: float
    current_event_finish: pd.Timestamp | None
    predicted_next_start: pd.Timestamp | None
    time_status: str

    def payload(self) -> dict[str, object]:
        return {
            "dataset_id": self.incident.dataset_id,
            "incident_id": self.incident.incident_id,
            "prefix_length": self.prefix_length,
            "predicted_root_cause": self.predicted_root_cause,
            "neighbors": [
                {
                    "incident": neighbor.key.serialized,
                    "root_cause": neighbor.label,
                    "cosine_similarity": neighbor.similarity,
                }
                for neighbor in self.neighbors
            ],
            "next_state": self.next_state,
            "next_state_probability": self.next_state_probability,
            "predicted_delay_seconds": self.predicted_delay_seconds,
            "current_event_finish": (
                self.current_event_finish.isoformat()
                if self.current_event_finish is not None
                else None
            ),
            "predicted_next_start": (
                self.predicted_next_start.isoformat()
                if self.predicted_next_start is not None
                else None
            ),
            "time_status": self.time_status,
            "similarity_semantics": "closeness only, not a root-cause probability",
        }


def delay_from_log(log_delay: float) -> float:
    """``dt_hat_j = exp(z_j) - 1``, floored at zero."""
    return float(max(0.0, np.expm1(float(log_delay))))


def build_answer(
    key: IncidentKey,
    prefix_states: Sequence[int],
    current_event_finish: pd.Timestamp | None,
    next_state_probabilities: np.ndarray,
    log_delay: float,
    rca: CosineKNNRCA,
    representation: StateRepresentation,
) -> Answer:
    """Assemble ``A(I, H_j)`` from an observed prefix ``H_j``."""
    if not prefix_states:
        raise ValueError("an answer requires a non-empty state history")
    probabilities = np.asarray(next_state_probabilities, dtype=np.float64)
    if probabilities.ndim != 1 or probabilities.size == 0:
        raise ValueError("next-state distribution must be a non-empty vector")
    if not np.isclose(probabilities.sum(), 1.0):
        raise ValueError("next-state distribution must sum to one")
    prediction = rca.infer(representation.transform_prefix(prefix_states), key)
    next_state = int(probabilities.argmax())
    delay = delay_from_log(log_delay)
    finish = pd.Timestamp(current_event_finish) if current_event_finish is not None else None
    return Answer(
        incident=key,
        prefix_length=len(prefix_states),
        predicted_root_cause=prediction.predicted_root_cause,
        neighbors=prediction.neighbors,
        next_state=next_state,
        next_state_probability=float(probabilities[next_state]),
        predicted_delay_seconds=delay,
        current_event_finish=finish,
        predicted_next_start=(finish + pd.Timedelta(seconds=delay) if finish is not None else None),
        time_status=("materialized" if finish is not None else "awaiting_current_event_finish"),
    )


def answers_for_sequence(
    sequence: StateSequence,
    probabilities_by_prefix: dict[int, np.ndarray],
    log_delay_by_prefix: dict[int, float],
    rca: CosineKNNRCA,
    representation: StateRepresentation,
) -> list[Answer]:
    """One answer per observed prefix of a single incident."""
    if not sequence.finish_timestamps:
        raise ValueError("absolute answers require event timestamps on the state sequence")
    answers: list[Answer] = []
    for prefix_length in sorted(probabilities_by_prefix):
        if prefix_length not in log_delay_by_prefix:
            raise ValueError(f"missing delay prediction for prefix {prefix_length}")
        answers.append(
            build_answer(
                sequence.key,
                sequence.states[:prefix_length],
                sequence.finish_timestamps[prefix_length - 1],
                probabilities_by_prefix[prefix_length],
                log_delay_by_prefix[prefix_length],
                rca,
                representation,
            )
        )
    return answers


def answers_for_trajectory(
    trajectory: ForecastTrajectory,
    raw_sequence: StateSequence,
    probabilities_by_position: dict[int, np.ndarray],
    log_delay_by_position: dict[int, float],
    rca: CosineKNNRCA,
    representation: StateRepresentation,
) -> list[Answer]:
    """Build offline answers for compressed positions without changing RCA features.

    Forecasting uses the compressed state history, while RCA retains its original raw
    state-prefix representation.  ``raw_start_indices`` maps the forecast made on entry
    to a run back to the first raw event assigned to that run.
    """
    if raw_sequence.key.serialized != trajectory.key:
        raise ValueError("raw and compressed trajectories refer to different incidents")
    answers: list[Answer] = []
    for position in sorted(probabilities_by_position):
        if position not in log_delay_by_position:
            raise ValueError(f"missing delay prediction for position {position}")
        raw_prefix_length = int(trajectory.raw_start_indices[position]) + 1
        finish = (
            trajectory.run_finish_timestamps[position] if trajectory.run_finish_timestamps else None
        )
        answers.append(
            build_answer(
                raw_sequence.key,
                raw_sequence.states[:raw_prefix_length],
                finish,
                probabilities_by_position[position],
                log_delay_by_position[position],
                rca,
                representation,
            )
        )
    return answers
