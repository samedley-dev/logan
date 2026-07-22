from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypedDict

import numpy as np
import torch
from torch.utils.data import Dataset

from mlbeaver.domain import StateSequence


@dataclass(frozen=True)
class NumericScaler:
    duration_mean: float
    duration_std: float
    gap_mean: float
    gap_std: float

    @classmethod
    def fit(cls, sequences: Sequence[StateSequence]) -> NumericScaler:
        count = 0
        duration_sum = 0.0
        duration_square_sum = 0.0
        gap_sum = 0.0
        gap_square_sum = 0.0
        for sequence in sequences:
            duration_values = np.log1p(np.asarray(sequence.durations[:-1], dtype=np.float64))
            gap_values = np.log1p(np.asarray(sequence.gaps[:-1], dtype=np.float64))
            count += len(duration_values)
            duration_sum += float(duration_values.sum())
            duration_square_sum += float(np.square(duration_values).sum())
            gap_sum += float(gap_values.sum())
            gap_square_sum += float(np.square(gap_values).sum())
        if count == 0:
            raise ValueError("forecast training has no next-state examples")
        duration_mean = duration_sum / count
        gap_mean = gap_sum / count
        duration_variance = max(0.0, duration_square_sum / count - duration_mean**2)
        gap_variance = max(0.0, gap_square_sum / count - gap_mean**2)
        return cls(
            duration_mean,
            math.sqrt(duration_variance) or 1.0,
            gap_mean,
            math.sqrt(gap_variance) or 1.0,
        )

    def transform_duration(self, values: Sequence[float]) -> np.ndarray:
        return (np.log1p(np.asarray(values, dtype=np.float32)) - self.duration_mean) / (
            self.duration_std
        )

    def transform_gap(self, values: Sequence[float]) -> np.ndarray:
        return (np.log1p(np.asarray(values, dtype=np.float32)) - self.gap_mean) / self.gap_std

    def state(self) -> dict[str, float]:
        return {
            "duration_mean": self.duration_mean,
            "duration_std": self.duration_std,
            "gap_mean": self.gap_mean,
            "gap_std": self.gap_std,
        }


class ForecastItem(TypedDict):
    key: str
    states: np.ndarray
    durations: np.ndarray
    gaps: np.ndarray
    targets: np.ndarray
    time_targets: np.ndarray


class ForecastBatch(TypedDict):
    keys: list[str]
    states: torch.Tensor
    durations: torch.Tensor
    gaps: torch.Tensor
    targets: torch.Tensor
    time_targets: torch.Tensor
    valid: torch.Tensor


class IncidentForecastDataset(Dataset[ForecastItem]):
    def __init__(self, sequences: Sequence[StateSequence], scaler: NumericScaler):
        self.sequences = [sequence for sequence in sequences if len(sequence.states) >= 2]
        self.scaler = scaler
        if not self.sequences:
            raise ValueError("forecast dataset has no incidents with a next state")

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int) -> ForecastItem:
        sequence = self.sequences[index]
        return {
            "key": sequence.key.serialized,
            "states": np.asarray(sequence.states[:-1], dtype=np.int64),
            "durations": self.scaler.transform_duration(sequence.durations[:-1]),
            "gaps": self.scaler.transform_gap(sequence.gaps[:-1]),
            "targets": np.asarray(sequence.states[1:], dtype=np.int64),
            "time_targets": np.asarray(sequence.gaps[1:], dtype=np.float32),
        }


def collate_incidents(items: Sequence[ForecastItem], padding_state: int) -> ForecastBatch:
    maximum = max(len(item["states"]) for item in items)
    batch = len(items)
    states = torch.full((batch, maximum), padding_state, dtype=torch.long)
    durations = torch.zeros((batch, maximum), dtype=torch.float32)
    gaps = torch.zeros((batch, maximum), dtype=torch.float32)
    targets = torch.full((batch, maximum), -100, dtype=torch.long)
    time_targets = torch.zeros((batch, maximum), dtype=torch.float32)
    valid = torch.zeros((batch, maximum), dtype=torch.bool)
    keys: list[str] = []
    for row, item in enumerate(items):
        length = len(item["states"])
        states[row, :length] = torch.from_numpy(item["states"])
        durations[row, :length] = torch.from_numpy(item["durations"])
        gaps[row, :length] = torch.from_numpy(item["gaps"])
        targets[row, :length] = torch.from_numpy(item["targets"])
        time_targets[row, :length] = torch.from_numpy(item["time_targets"])
        valid[row, :length] = True
        keys.append(str(item["key"]))
    return {
        "keys": keys,
        "states": states,
        "durations": durations,
        "gaps": gaps,
        "targets": targets,
        "time_targets": time_targets,
        "valid": valid,
    }
