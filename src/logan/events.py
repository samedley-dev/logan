"""Event-level helpers shared by the state catalog and the representations."""

from __future__ import annotations

from logan.domain import Incident


def event_text(incident: Incident, start_idx: int, end_idx: int) -> str:
    """The text of one event from the selected layout's ``Content`` stream."""
    if not 0 <= start_idx < end_idx <= incident.n_messages:
        raise ValueError("invalid event range")
    return "\n".join(incident.messages[start_idx:end_idx])
