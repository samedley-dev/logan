from __future__ import annotations

import hashlib
from collections.abc import Iterable

from mlbeaver.domain import Incident, SegmenterIncident


def _update_length_prefixed(digest: object, value: str) -> None:
    encoded = value.encode("utf-8")
    digest.update(len(encoded).to_bytes(8, byteorder="big", signed=False))  # type: ignore[attr-defined]
    digest.update(encoded)  # type: ignore[attr-defined]


def ordered_identity(parts: Iterable[str]) -> str:
    """SHA-256 identity for an unambiguous ordered sequence of canonical messages."""
    digest = hashlib.sha256()
    count = 0
    for message in parts:
        digest.update(b"\x01")
        _update_length_prefixed(digest, message)
        count += 1
    digest.update(b"\xff")
    digest.update(count.to_bytes(8, byteorder="big", signed=False))
    return digest.hexdigest()


def exact_event_signature(incident: Incident, start_idx: int, end_idx: int) -> str:
    if not 0 <= start_idx < end_idx <= incident.n_messages:
        raise ValueError("invalid event range for exact signature")
    return ordered_identity(incident.drain_messages[start_idx:end_idx])


def stable_atomic_identities(incident: SegmenterIncident) -> tuple[str, ...]:
    """Stable per-message identities used only by structural diagnostics."""
    return tuple(ordered_identity((message,)) for message in incident.drain_messages)
