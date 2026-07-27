from __future__ import annotations

import json
import re
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from tqdm.auto import tqdm

from logan.config import DataConfig, ExperimentConfig
from logan.domain import UNSEEN_ATOMIC_ID, Incident, IncidentKey

NATIVE_COLUMNS = {
    "timestamp": "Date",
    "original_position": "LineId",
    "content": "Content",
    "drain_message": "drain_message",
    "drain_template": "EventTemplate",
    "parameters": "Parameters",
}
CANONICAL_COLUMNS = tuple(NATIVE_COLUMNS)
CORE_COLUMNS = ("timestamp", "original_position", "content")
TEXT_COLUMNS = ("content", "drain_message", "drain_template")


@dataclass(frozen=True)
class IncidentSource:
    key: IncidentKey
    root_cause: str | None
    path: Path
    layout: str
    row_count: int
    columns: tuple[str, ...]


@dataclass(frozen=True)
class Discovery:
    selected: tuple[IncidentSource, ...]
    duplicate_paths: tuple[str, ...]
    excluded_root_cause_incidents: int
    total_rows: int

class SplitPayload(TypedDict):
    seed: int
    validation_share: float
    train: list[str]
    validation: list[str]
    split_hash: str


class AtomicEncoder:
    def __init__(self) -> None:
        self.token_to_id: dict[str, int] = {}

    def fit(self, incidents: Sequence[Incident]) -> AtomicEncoder:
        tokens = sorted({message for incident in incidents for message in incident.messages})
        self.token_to_id = {token: index + 1 for index, token in enumerate(tokens)}
        return self

    def transform(self, incident: Incident) -> Incident:
        if not self.token_to_id:
            raise RuntimeError("atomic encoder has not been fitted")
        ids = np.fromiter(
            (self.token_to_id.get(message, UNSEEN_ATOMIC_ID) for message in incident.messages),
            dtype=np.int64,
            count=incident.n_messages,
        )
        return incident.with_atomic_ids(ids)

    def transform_many(self, incidents: Sequence[Incident]) -> list[Incident]:
        return [self.transform(incident) for incident in incidents]

    def state(self) -> dict[str, object]:
        return {
            "unseen_atomic_id": UNSEEN_ATOMIC_ID,
            "token_to_id": self.token_to_id,
            "semantics": "fold_local_segmenter_symbols_not_persistent_event_identity",
        }

    @classmethod
    def from_state(cls, state: dict[str, object]) -> AtomicEncoder:
        encoder = cls()
        raw = state["token_to_id"]
        if not isinstance(raw, dict):
            raise ValueError("invalid atomic encoder state")
        encoder.token_to_id = {str(key): int(value) for key, value in raw.items()}
        return encoder


def _available_column_mapping(columns: Iterable[str]) -> dict[str, str]:
    available = set(columns)
    mapping: dict[str, str] = {}
    for name, native_name in NATIVE_COLUMNS.items():
        if name in available:
            mapping[name] = name
        elif native_name in available:
            mapping[name] = native_name
    return mapping


def _missing_core_columns(columns: Iterable[str]) -> list[str]:
    mapping = _available_column_mapping(columns)
    return sorted(name for name in CORE_COLUMNS if name not in mapping)


def _normalise_label(value: object, null_tokens: set[str]) -> str | None:
    if value is None:
        return None
    label = str(value).strip()
    return None if label.casefold() in null_tokens else label


def discover_messages(config: DataConfig) -> Discovery:
    root = config.logs_dir.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"logs directory does not exist: {root}")
    basename = config.incident_parquet_basename
    pattern = re.compile(config.incident_dir_regex)
    priorities = {name: index for index, name in enumerate(config.layout_priority)}
    null_tokens = {token.strip().casefold() for token in config.null_root_cause_tokens}
    excluded_labels = {label.strip().casefold() for label in config.excluded_root_causes}
    grouped: dict[IncidentKey, list[IncidentSource]] = {}
    for path in sorted(root.rglob(basename)):
        resolved = path.resolve()
        if not resolved.is_file() or not resolved.is_relative_to(root):
            raise ValueError(f"unsafe or non-file incident source: {path}")
        relative = resolved.relative_to(root)
        if len(relative.parts) < 4:
            continue
        dataset_id, layout, incident_id = relative.parts[0], relative.parts[-3], relative.parts[-2]
        if dataset_id not in config.include_datasets:
            continue
        match = pattern.fullmatch(incident_id)
        if match is None:
            raise ValueError(f"incident directory does not match configured pattern: {incident_id}")
        groups = match.groupdict()
        label = _normalise_label(groups.get("root_cause"), null_tokens)
        identity_parts = [
            groups.get("ordinal", ""),
            groups.get("source", ""),
            groups.get("stream", ""),
        ]
        if not all(identity_parts):
            raise ValueError("incident regex must expose ordinal, source, and stream groups")
        key = IncidentKey(dataset_id, "::".join(identity_parts))
        parquet = pq.ParquetFile(resolved)
        columns = tuple(parquet.schema_arrow.names)
        source = IncidentSource(
            key,
            label,
            resolved,
            layout,
            parquet.metadata.num_rows,
            columns,
        )
        grouped.setdefault(source.key, []).append(source)
    if not grouped:
        raise ValueError(f"no {basename} incidents discovered under {root}")
    selected: list[IncidentSource] = []
    duplicate_paths: list[str] = []
    excluded_count = 0
    for key in sorted(grouped):
        candidates = sorted(
            grouped[key],
            key=lambda item: (priorities.get(item.layout, len(priorities)), str(item.path)),
        )
        if len(candidates) > 1 and candidates[0].layout == candidates[1].layout:
            raise ValueError(f"ambiguous duplicate source for {key.serialized}")
        chosen = candidates[0]
        if chosen.root_cause is not None and chosen.root_cause.casefold() in excluded_labels:
            excluded_count += 1
            continue
        missing_core = _missing_core_columns(chosen.columns)
        if missing_core:
            raise ValueError(
                f"{chosen.path} lacks mandatory fields; missing={missing_core}; "
                "drain_message, drain_template, and parameters are optional and "
                "derived from content when absent"
            )
        selected.append(chosen)
        duplicate_paths.extend(str(candidate.path) for candidate in candidates[1:])
    return Discovery(
        tuple(selected),
        tuple(duplicate_paths),
        excluded_count,
        sum(source.row_count for source in selected),
    )


def load_incident(source: IncidentSource) -> Incident:
    frame = pd.read_parquet(source.path)
    mapping = _available_column_mapping(frame.columns)
    missing_core = _missing_core_columns(frame.columns)
    if missing_core:
        raise ValueError(f"{source.key.serialized} lacks mandatory fields: {missing_core}")
    canonical = pd.DataFrame({name: frame[column] for name, column in mapping.items()})
    if "drain_message" not in canonical:
        canonical["drain_message"] = canonical["content"]
    if "drain_template" not in canonical:
        canonical["drain_template"] = canonical["drain_message"]
    if "parameters" not in canonical:
        canonical["parameters"] = [{} for _ in range(len(canonical))]
    if canonical.empty:
        raise ValueError(f"empty incident: {source.key.serialized}")
    timestamps = pd.to_datetime(canonical["timestamp"], errors="coerce", utc=True, format="mixed")
    invalid = int(timestamps.isna().sum())
    if invalid:
        raise ValueError(f"{source.key.serialized} has {invalid} invalid timestamps")
    positions = pd.to_numeric(canonical["original_position"], errors="coerce")
    if positions.isna().any():
        raise ValueError(f"{source.key.serialized} has invalid original positions")
    canonical["timestamp"] = timestamps
    canonical["original_position"] = positions.astype(np.int64)
    canonical["_input_order"] = np.arange(len(canonical), dtype=np.int64)
    canonical = canonical.sort_values(
        ["timestamp", "original_position", "_input_order"], kind="mergesort"
    )
    for column in TEXT_COLUMNS:
        if canonical[column].isna().any():
            raise ValueError(f"{source.key.serialized} has null {column}")
        canonical[column] = canonical[column].astype(str)
    ordered_timestamps = tuple(pd.Timestamp(value) for value in canonical["timestamp"])
    for previous, current in zip(ordered_timestamps[:-1], ordered_timestamps[1:], strict=False):
        if current < previous:
            raise ValueError(f"negative next-event gap in {source.key.serialized}")
    return Incident(
        key=source.key,
        root_cause=source.root_cause,
        timestamps=ordered_timestamps,
        original_positions=tuple(int(value) for value in canonical["original_position"]),
        content=tuple(canonical["content"]),
        drain_messages=tuple(canonical["drain_message"]),
        drain_templates=tuple(canonical["drain_template"]),
        parameters=tuple(canonical["parameters"]),
        segmenter_atomic_ids=np.empty(0, dtype=np.int64),
    )


def load_incidents(
    sources: Iterable[IncidentSource],
    *,
    progress_enabled: bool = False,
    mininterval: float = 0.5,
    description: str = "load incidents",
) -> list[Incident]:
    selected = tuple(sources)
    progress = tqdm(
        selected,
        desc=description,
        unit="incident",
        disable=not progress_enabled,
        mininterval=mininterval,
        dynamic_ncols=sys.stderr.isatty(),
        leave=False,
    )
    return [load_incident(source) for source in progress]


def make_splits(config: ExperimentConfig, discovery: Discovery) -> SplitPayload:
    keys = np.asarray(sorted(source.key.serialized for source in discovery.selected), dtype=object)
    if len(keys) < 2:
        raise ValueError("at least two incidents are required for train/validation")
    rng = np.random.default_rng(config.run.seed)
    shuffled = keys[rng.permutation(len(keys))]
    validation_size = max(1, int(round(len(keys) * config.split.validation_share)))
    if validation_size >= len(keys):
        raise ValueError("configured split leaves no training incidents")
    validation = sorted(str(value) for value in shuffled[:validation_size])
    train = sorted(str(value) for value in shuffled[validation_size:])
    import hashlib

    payload = {"train": train, "validation": validation}
    split_hash = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {
        "seed": config.run.seed,
        "validation_share": config.split.validation_share,
        "train": train,
        "validation": validation,
        "split_hash": split_hash,
    }


def data_quality_payload(discovery: Discovery, config: ExperimentConfig) -> dict[str, object]:
    return {
        "incident_parquet_basename": config.data.incident_parquet_basename,
        "selected_incidents": len(discovery.selected),
        "total_message_rows": discovery.total_rows,
        "duplicate_sources_ignored": list(discovery.duplicate_paths),
        "excluded_root_cause_incidents": discovery.excluded_root_cause_incidents,
        "excluded_root_causes": config.data.excluded_root_causes,
        "layout_priority": config.data.layout_priority,
        "null_root_cause_tokens": config.data.null_root_cause_tokens,
        "root_cause_usage": "configured exclusion, then retrieval and RCA evaluation only",
        "source_files_modified": False,
    }
