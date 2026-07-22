from __future__ import annotations

from collections.abc import Sequence

from mlbeaver.domain import StateSequence


def compress_state_trajectory(
    sequence: StateSequence,
    unknown_state_id: int,
) -> StateSequence:
    """Build semi-Markov episodes without conflating heterogeneous unknown events.

    Known consecutive occurrences merge when their state IDs match.  Unknown occurrences
    merge only when their stable exact signatures also match.  Prediction is assumed to
    happen after the current episode finishes, so the next episode's incoming gap is the
    time-to-next-state target.
    """
    sequence.validate()
    if not sequence.states:
        return sequence
    if not sequence.exact_signatures:
        raise ValueError("trajectory compression requires exact event signatures")
    states: list[int] = []
    durations: list[float] = []
    gaps: list[float] = []
    signatures: list[str] = []
    for state, duration, gap, signature in zip(
        sequence.states,
        sequence.durations,
        sequence.gaps,
        sequence.exact_signatures,
        strict=True,
    ):
        merge = bool(states) and state == states[-1]
        if merge and state == unknown_state_id:
            merge = signature == signatures[-1]
        if merge:
            durations[-1] += gap + duration
            continue
        states.append(int(state))
        durations.append(float(duration))
        gaps.append(float(gap))
        signatures.append(signature)
    result = StateSequence(
        sequence.key,
        tuple(states),
        tuple(durations),
        tuple(gaps),
        tuple(signatures),
    )
    result.validate()
    return result


def compress_trajectories(
    sequences: Sequence[StateSequence], unknown_state_id: int
) -> list[StateSequence]:
    return [compress_state_trajectory(sequence, unknown_state_id) for sequence in sequences]


def next_distinct_known_trajectory(sequence: StateSequence, unknown_state_id: int) -> StateSequence:
    """Remove open-set episodes while preserving elapsed time to the next known state."""
    episodes = compress_state_trajectory(sequence, unknown_state_id)
    states: list[int] = []
    durations: list[float] = []
    gaps: list[float] = []
    signatures: list[str] = []
    pending_unknown_time = 0.0
    for state, duration, gap, signature in zip(
        episodes.states,
        episodes.durations,
        episodes.gaps,
        episodes.exact_signatures,
        strict=True,
    ):
        if state == unknown_state_id:
            pending_unknown_time += gap + duration
            continue
        incoming_gap = gap + pending_unknown_time
        pending_unknown_time = 0.0
        if states and state == states[-1]:
            durations[-1] += incoming_gap + duration
            continue
        states.append(state)
        durations.append(duration)
        gaps.append(incoming_gap)
        signatures.append(signature)
    result = StateSequence(
        sequence.key,
        tuple(states),
        tuple(durations),
        tuple(gaps),
        tuple(signatures),
    )
    result.validate()
    return result


def next_distinct_known_trajectories(
    sequences: Sequence[StateSequence], unknown_state_id: int
) -> list[StateSequence]:
    return [next_distinct_known_trajectory(sequence, unknown_state_id) for sequence in sequences]


def trajectory_summary(
    raw: Sequence[StateSequence], compressed: Sequence[StateSequence]
) -> dict[str, object]:
    if len(raw) != len(compressed):
        raise ValueError("raw and compressed trajectory collections do not align")
    rows = []
    for raw_sequence, compressed_sequence in zip(raw, compressed, strict=True):
        if raw_sequence.key != compressed_sequence.key:
            raise ValueError("raw and compressed trajectory keys do not align")
        rows.append(
            {
                "dataset_id": raw_sequence.key.dataset_id,
                "incident_id": raw_sequence.key.incident_id,
                "raw_length": len(raw_sequence.states),
                "compressed_length": len(compressed_sequence.states),
                "raw_targets": max(0, len(raw_sequence.states) - 1),
                "compressed_targets": max(0, len(compressed_sequence.states) - 1),
            }
        )
    return {"incidents": rows}
