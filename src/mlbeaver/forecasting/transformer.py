from __future__ import annotations

import copy
import math
import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from mlbeaver.config import ForecastConfig
from mlbeaver.domain import StateSequence
from mlbeaver.forecasting.dataset import IncidentForecastDataset, NumericScaler, collate_incidents
from mlbeaver.forecasting.finite import (
    NonFiniteError,
    require_finite_gradients,
    require_finite_parameters,
    require_finite_tensor,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(
        "cuda"
        if requested == "auto" and torch.cuda.is_available()
        else requested
        if requested != "auto"
        else "cpu"
    )


def sinusoidal_positions(
    length: int, width: int, device: torch.device, frequency_base: float = 10000.0
) -> torch.Tensor:
    position = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    divisor = torch.exp(
        torch.arange(0, width, 2, device=device, dtype=torch.float32)
        * (-math.log(frequency_base) / width)
    )
    result = torch.zeros((length, width), device=device)
    result[:, 0::2] = torch.sin(position * divisor)
    result[:, 1::2] = torch.cos(position * divisor[: result[:, 1::2].shape[1]])
    return result


class CausalLinearAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, epsilon: float = 1e-6):
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = n_heads
        self.head_size = d_model // n_heads
        self.epsilon = epsilon
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)
        self.output = nn.Linear(d_model, d_model)

    @staticmethod
    def _feature(values: torch.Tensor) -> torch.Tensor:
        return F.elu(values) + 1.0

    def forward(self, values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        batch, length, width = values.shape
        shape = (batch, length, self.n_heads, self.head_size)
        queries = self._feature(self.query(values).reshape(shape).transpose(1, 2)).float()
        keys = self._feature(self.key(values).reshape(shape).transpose(1, 2)).float()
        projected = self.value(values).reshape(shape).transpose(1, 2).float()
        key_mask = valid[:, None, :, None].float()
        keys = keys * key_mask
        projected = projected * key_mask
        key_prefix = torch.cumsum(keys, dim=2)
        kv_prefix = torch.cumsum(keys.unsqueeze(-1) * projected.unsqueeze(-2), dim=2)
        numerator = torch.einsum("bhld,bhlde->bhle", queries, kv_prefix)
        denominator = torch.einsum("bhld,bhld->bhl", queries, key_prefix).unsqueeze(-1)
        attended = numerator / denominator.clamp_min(self.epsilon)
        attended = attended.transpose(1, 2).reshape(batch, length, width).to(values.dtype)
        attended = attended * valid.unsqueeze(-1)
        return self.output(attended)


class CausalLinearLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float,
        attention_epsilon: float,
        feedforward_multiplier: int,
    ):
        super().__init__()
        self.norm_attention = nn.LayerNorm(d_model)
        self.attention = CausalLinearAttention(d_model, n_heads, attention_epsilon)
        self.dropout_attention = nn.Dropout(dropout)
        self.norm_feedforward = nn.LayerNorm(d_model)
        self.feedforward = nn.Sequential(
            nn.Linear(d_model, d_model * feedforward_multiplier),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * feedforward_multiplier, d_model),
        )
        self.dropout_feedforward = nn.Dropout(dropout)

    def forward(self, values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        values = values + self.dropout_attention(self.attention(self.norm_attention(values), valid))
        values = values + self.dropout_feedforward(self.feedforward(self.norm_feedforward(values)))
        return values * valid.unsqueeze(-1)


class CausalStateTransformer(nn.Module):
    def __init__(
        self,
        state_count: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        dropout: float,
        attention_epsilon: float = 1e-6,
        feedforward_multiplier: int = 4,
        position_frequency_base: float = 10000.0,
    ):
        super().__init__()
        self.state_count = state_count
        self.padding_state = state_count
        self.d_model = d_model
        self.position_frequency_base = position_frequency_base
        self.state_embedding = nn.Embedding(state_count + 1, d_model, padding_idx=state_count)
        self.layers = nn.ModuleList(
            CausalLinearLayer(d_model, n_heads, dropout, attention_epsilon, feedforward_multiplier)
            for _ in range(n_layers)
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.output = nn.Linear(d_model, state_count)

    def forward(
        self,
        states: torch.Tensor,
        durations: torch.Tensor | None = None,
        gaps: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del durations, gaps
        if states.ndim != 2:
            raise ValueError("Transformer states must be [batch, length]")
        if padding_mask is None:
            padding_mask = states.eq(self.padding_state)
        if padding_mask.shape != states.shape:
            raise ValueError("padding mask does not align with states")
        valid = ~padding_mask
        hidden = self.state_embedding(states) + sinusoidal_positions(
            states.shape[1], self.d_model, states.device, self.position_frequency_base
        ).unsqueeze(0)
        hidden = hidden * valid.unsqueeze(-1)
        for layer in self.layers:
            hidden = layer(hidden, valid)
        hidden = self.final_norm(hidden) * valid.unsqueeze(-1)
        return self.output(hidden), hidden


@dataclass(frozen=True)
class TransformerFit:
    model: CausalStateTransformer
    scaler: NumericScaler
    device: str
    best_epoch: int
    validation_nll: float | None
    stopped_epoch: int
    epochs_ran: int
    optimizer_steps: int
    processed_targets: int
    history: tuple[dict[str, float | int | None], ...]


def _loader(
    sequences: Sequence[StateSequence],
    scaler: NumericScaler,
    padding_state: int,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    dataset = IncidentForecastDataset(sequences, scaler)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        collate_fn=lambda items: collate_incidents(items, padding_state),
    )


@torch.no_grad()
def _validation_nll(
    model: CausalStateTransformer,
    loader: DataLoader,
    device: torch.device,
) -> float:
    model.eval()
    total = 0.0
    count = 0
    for batch in loader:
        states = batch["states"].to(device)
        durations = batch["durations"].to(device)
        gaps = batch["gaps"].to(device)
        targets = batch["targets"].to(device)
        time_targets = batch["time_targets"].to(device)
        valid = batch["valid"].to(device)
        require_finite_tensor(states.float(), "transformer.validation.inputs")
        require_finite_tensor(durations, "transformer.validation.durations")
        require_finite_tensor(gaps, "transformer.validation.gaps")
        require_finite_tensor(time_targets, "transformer.validation.time_targets")
        require_finite_tensor(valid.float(), "transformer.validation.mask")
        if not bool(valid.any()):
            raise ValueError("validation batch has no targets")
        valid_targets = targets[valid]
        if torch.any((valid_targets < 0) | (valid_targets >= model.state_count)):
            raise ValueError("validation target is outside the frozen state catalog")
        logits, _hidden = model(states, padding_mask=~valid)
        require_finite_tensor(logits, "transformer.validation.logits")
        loss = F.cross_entropy(
            logits.reshape(-1, model.state_count),
            targets.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        require_finite_tensor(loss, "transformer.validation.loss")
        total += float(loss)
        count += int(valid.sum())
    if count == 0:
        raise ValueError("validation has no next-state targets")
    value = total / count
    if not math.isfinite(value):
        raise NonFiniteError("transformer.validation.metric")
    return value


def train_transformer(
    sequences: Sequence[StateSequence],
    config: ForecastConfig,
    state_count: int,
    epochs: int,
    seed: int,
    validation_sequences: Sequence[StateSequence] | None = None,
    **_ignored: object,
) -> TransformerFit:
    seed_everything(seed)
    device = resolve_device(config.device)
    for sequence in (*sequences, *(validation_sequences or ())):
        temporal = np.asarray((*sequence.durations, *sequence.gaps), dtype=np.float64)
        if not np.isfinite(temporal).all():
            raise NonFiniteError("transformer.input.timestamps")
    scaler = NumericScaler.fit(sequences)
    model = CausalStateTransformer(
        state_count,
        config.d_model,
        config.n_heads,
        config.n_layers,
        config.dropout,
        config.attention_epsilon,
        config.feedforward_multiplier,
        config.position_frequency_base,
    ).to(device)
    require_finite_parameters(model.parameters(), "transformer.initial")
    train_loader = _loader(sequences, scaler, model.padding_state, config.batch_size, True, seed)
    validation_loader = (
        _loader(validation_sequences, scaler, model.padding_state, config.batch_size, False, seed)
        if validation_sequences
        else None
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    history: list[dict[str, float | int | None]] = []
    best_state: dict[str, torch.Tensor] | None = None
    best_nll = math.inf
    best_epoch = 0
    stale = 0
    optimizer_steps = 0
    processed_targets = 0
    stopped_epoch = 0
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_targets = 0
        optimizer.zero_grad(set_to_none=True)
        for batch_index, batch in enumerate(train_loader, start=1):
            states = batch["states"].to(device)
            durations = batch["durations"].to(device)
            gaps = batch["gaps"].to(device)
            targets = batch["targets"].to(device)
            time_targets = batch["time_targets"].to(device)
            valid = batch["valid"].to(device)
            require_finite_tensor(states.float(), "transformer.train.inputs")
            require_finite_tensor(durations, "transformer.train.durations")
            require_finite_tensor(gaps, "transformer.train.gaps")
            require_finite_tensor(time_targets, "transformer.train.time_targets")
            require_finite_tensor(valid.float(), "transformer.train.mask")
            target_count = int(valid.sum())
            if target_count == 0:
                raise ValueError("training batch has no targets")
            valid_targets = targets[valid]
            if torch.any((valid_targets < 0) | (valid_targets >= state_count)):
                raise ValueError("training target is outside the frozen state catalog")
            logits, _hidden = model(states, padding_mask=~valid)
            require_finite_tensor(logits, "transformer.train.logits")
            loss_sum = F.cross_entropy(
                logits.reshape(-1, state_count),
                targets.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
            require_finite_tensor(loss_sum, "transformer.train.batch_loss")
            loss = loss_sum / target_count / config.gradient_accumulation_steps
            loss.backward()
            require_finite_gradients(model.parameters(), "transformer.backward")
            total_loss += float(loss_sum.detach())
            total_targets += target_count
            processed_targets += target_count
            if batch_index % config.gradient_accumulation_steps == 0 or batch_index == len(
                train_loader
            ):
                gradient_norm = nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
                require_finite_tensor(torch.as_tensor(gradient_norm), "transformer.gradient_norm")
                optimizer.step()
                require_finite_parameters(model.parameters(), "transformer.optimizer_step")
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1
        train_nll = total_loss / total_targets
        if not math.isfinite(train_nll):
            raise NonFiniteError("transformer.train.accumulated_loss")
        validation_nll = (
            _validation_nll(model, validation_loader, device) if validation_loader else None
        )
        history.append(
            {
                "epoch": epoch,
                "train_micro_nll": train_nll,
                "validation_micro_nll": validation_nll,
                "optimizer_steps_cumulative": optimizer_steps,
                "processed_targets_cumulative": processed_targets,
            }
        )
        score = validation_nll if validation_nll is not None else train_nll
        if score < best_nll:
            best_nll = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        stopped_epoch = epoch
        if validation_loader is not None and stale >= config.early_stopping_patience:
            break
    if best_state is None:
        raise RuntimeError("Transformer produced no valid checkpoint")
    model.load_state_dict(best_state)
    require_finite_parameters(model.parameters(), "transformer.checkpoint")
    return TransformerFit(
        model,
        scaler,
        str(device),
        best_epoch,
        None if validation_loader is None else best_nll,
        stopped_epoch,
        len(history),
        optimizer_steps,
        processed_targets,
        tuple(history),
    )


@dataclass(frozen=True)
class TransformerChunk:
    key: str
    prefix_start: int
    logits: torch.Tensor
    hidden: torch.Tensor
    targets: torch.Tensor
    time_targets: torch.Tensor


@torch.no_grad()
def iter_transformer_chunks(
    fitted: TransformerFit,
    sequences: Sequence[StateSequence],
    chunk_size: int,
) -> Iterator[TransformerChunk]:
    device = torch.device(fitted.device)
    fitted.model.eval()
    for sequence in sequences:
        if len(sequence.states) < 2:
            continue
        states = torch.tensor(sequence.states[:-1], dtype=torch.long, device=device).unsqueeze(0)
        logits, hidden = fitted.model(states)
        require_finite_tensor(logits, "transformer.inference.logits")
        targets = torch.tensor(sequence.states[1:], dtype=torch.long, device=device)
        time_targets = torch.tensor(sequence.gaps[1:], dtype=torch.float32, device=device)
        for start in range(0, len(targets), chunk_size):
            stop = min(len(targets), start + chunk_size)
            yield TransformerChunk(
                sequence.key.serialized,
                start + 1,
                logits[0, start:stop],
                hidden[0, start:stop],
                targets[start:stop],
                time_targets[start:stop],
            )


@torch.no_grad()
def transformer_predictions(
    fitted: TransformerFit,
    sequences: Sequence[StateSequence],
    chunk_size: int,
) -> tuple[list[dict[str, object]], dict[tuple[str, int], np.ndarray]]:
    rows: list[dict[str, object]] = []
    hidden_rows: dict[tuple[str, int], np.ndarray] = {}
    for chunk in iter_transformer_chunks(fitted, sequences, chunk_size=chunk_size):
        probabilities = torch.softmax(chunk.logits, dim=-1)
        require_finite_tensor(probabilities, "transformer.inference.probabilities")
        values = probabilities.cpu().numpy()
        hidden = chunk.hidden.cpu().numpy()
        dataset_id, incident_id = chunk.key.split("::", maxsplit=1)
        for offset, probability in enumerate(values):
            prefix_length = chunk.prefix_start + offset
            rows.append(
                {
                    "dataset_id": dataset_id,
                    "incident_id": incident_id,
                    "prefix_length": prefix_length,
                    "model": "transformer",
                    "true_next_state": int(chunk.targets[offset]),
                    "predicted_next_state": int(probability.argmax()),
                    "true_state_probability": float(probability[int(chunk.targets[offset])]),
                    "probabilities": probability.tolist(),
                }
            )
            hidden_rows[(chunk.key, prefix_length)] = hidden[offset]
    return rows, hidden_rows
