"""Windowed joint next-distinct-state and next-event-gap Transformer."""

from __future__ import annotations

import copy
import math
import random
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Sampler

from logan.config import ForecastConfig
from logan.forecasting.dataset import (
    ForecastTrajectory,
    WindowedForecastDataset,
    collate_windows,
)
from logan.forecasting.finite import (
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
    length: int,
    width: int,
    device: torch.device,
    frequency_base: float = 10000.0,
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
        # Prefix sums stay in FP32 under autocast: bounded windows make this cheap and
        # avoid numerical failures on long or strongly imbalanced trajectories.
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
    """State-only causal encoder with known-state classification and gap heads."""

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
        if state_count <= 1:
            raise ValueError("Transformer requires at least one known state")
        self.state_count = state_count
        self.known_state_count = state_count - 1
        self.unknown_state = 0
        self.padding_state = state_count
        self.d_model = d_model
        self.position_frequency_base = position_frequency_base
        self.state_embedding = nn.Embedding(
            state_count + 1, d_model, padding_idx=self.padding_state
        )
        self.layers = nn.ModuleList(
            CausalLinearLayer(
                d_model,
                n_heads,
                dropout,
                attention_epsilon,
                feedforward_multiplier,
            )
            for _ in range(n_layers)
        )
        self.final_norm = nn.LayerNorm(d_model)
        # Class index k represents catalog state k + 1. UNKNOWN_STATE=0 is absent.
        self.state_output = nn.Linear(d_model, self.known_state_count)
        self.time_output = nn.Linear(d_model, 1)

    def forward(
        self,
        states: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if states.ndim != 2:
            raise ValueError("Transformer states must be [batch, length]")
        if padding_mask is None:
            padding_mask = states.eq(self.padding_state)
        if padding_mask.shape != states.shape:
            raise ValueError("padding mask does not align with states")
        valid = ~padding_mask
        hidden = self.state_embedding(states) + sinusoidal_positions(
            states.shape[1],
            self.d_model,
            states.device,
            self.position_frequency_base,
        ).unsqueeze(0)
        hidden = hidden * valid.unsqueeze(-1)
        for layer in self.layers:
            hidden = layer(hidden, valid)
        hidden = self.final_norm(hidden) * valid.unsqueeze(-1)
        return self.state_output(hidden), self.time_output(hidden).squeeze(-1), hidden


def _element_losses(
    logits: torch.Tensor,
    log_delay: torch.Tensor,
    targets: torch.Tensor,
    time_targets: torch.Tensor,
    valid: torch.Tensor,
    state_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if logits.shape[-1] != state_count - 1:
        raise ValueError("known-state logits do not match the state catalog")
    valid_targets = targets[valid]
    if valid_targets.numel() == 0:
        raise ValueError("batch has no targets")
    if torch.any((valid_targets <= 0) | (valid_targets >= state_count)):
        raise ValueError("UNKNOWN or out-of-catalog forecasting target")
    state = F.cross_entropy(logits[valid], valid_targets - 1, reduction="none")
    observed = torch.log1p(time_targets[valid])
    time = torch.square(log_delay[valid] - observed)
    return state, time


def joint_loss(
    logits: torch.Tensor,
    log_delay: torch.Tensor,
    targets: torch.Tensor,
    time_targets: torch.Tensor,
    valid: torch.Tensor,
    state_count: int,
    time_weight: float,
    target_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Incident/window-weighted version of the concept-note joint objective."""
    state_values, time_values = _element_losses(
        logits, log_delay, targets, time_targets, valid, state_count
    )
    weights = (
        torch.ones_like(state_values)
        if target_weights is None
        else target_weights[valid].to(state_values.dtype)
    )
    denominator = weights.sum()
    if not bool(denominator > 0):
        raise ValueError("batch target weights sum to zero")
    state_loss = torch.sum(state_values * weights) / denominator
    time_loss = torch.sum(time_values * weights) / denominator
    return state_loss + time_weight * time_loss, state_loss, time_loss


def expected_delay_seconds(log_delay: torch.Tensor | np.ndarray) -> np.ndarray:
    values = (
        log_delay.detach().cpu().numpy()
        if isinstance(log_delay, torch.Tensor)
        else np.asarray(log_delay)
    )
    return np.maximum(0.0, np.expm1(np.asarray(values, dtype=np.float64)))


class TokenBatchSampler(Sampler[list[int]]):
    """Length-aware batches with optional incident-balanced chunk sampling."""

    def __init__(
        self,
        dataset: WindowedForecastDataset,
        batch_size: int,
        maximum_tokens: int,
        *,
        balanced: bool,
        shuffle: bool,
        seed: int,
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.maximum_tokens = maximum_tokens
        self.balanced = balanced
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _indices(self, generator: torch.Generator) -> list[int]:
        if not self.balanced:
            return list(range(len(self.dataset)))
        incident_counts = self.dataset.incident_chunk_counts()
        weights = torch.as_tensor(
            [1.0 / incident_counts[window.trajectory_index] for window in self.dataset.windows],
            dtype=torch.double,
        )
        return torch.multinomial(
            weights,
            len(self.dataset),
            replacement=True,
            generator=generator,
        ).tolist()

    def _batches(self) -> list[list[int]]:
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        indices = self._indices(generator)
        lengths = self.dataset.lengths()
        if self.shuffle:
            permutation = torch.randperm(len(indices), generator=generator).tolist()
            indices = [indices[index] for index in permutation]
        pool_size = max(self.batch_size * 32, self.batch_size)
        ordered: list[int] = []
        for start in range(0, len(indices), pool_size):
            pool = indices[start : start + pool_size]
            pool.sort(key=lambda index: int(lengths[index]))
            ordered.extend(pool)

        batches: list[list[int]] = []
        batch: list[int] = []
        maximum_length = 0
        for index in ordered:
            length = int(lengths[index])
            proposed_maximum = max(maximum_length, length)
            exceeds = (
                len(batch) >= self.batch_size
                or proposed_maximum * (len(batch) + 1) > self.maximum_tokens
            )
            if batch and exceeds:
                batches.append(batch)
                batch = []
                maximum_length = 0
            batch.append(index)
            maximum_length = max(maximum_length, length)
        if batch:
            batches.append(batch)
        if self.shuffle and batches:
            permutation = torch.randperm(len(batches), generator=generator).tolist()
            batches = [batches[index] for index in permutation]
        return batches

    def __iter__(self) -> Iterator[list[int]]:
        return iter(self._batches())

    def __len__(self) -> int:
        return len(self._batches())


@dataclass(frozen=True)
class TransformerFit:
    model: CausalStateTransformer
    device: str
    time_weight: float
    best_epoch: int
    validation_loss: float | None
    stopped_epoch: int
    epochs_ran: int
    optimizer_steps: int
    skipped_amp_steps: int
    processed_targets: int
    history: tuple[dict[str, float | int | None], ...]
    maximum_context_length: int
    window_stride: int
    batch_size: int
    maximum_tokens_per_batch: int
    mixed_precision: bool


def _loader(
    trajectories: Sequence[ForecastTrajectory],
    padding_state: int,
    config: ForecastConfig,
    *,
    balanced: bool,
    shuffle: bool,
    seed: int,
) -> tuple[DataLoader, TokenBatchSampler, WindowedForecastDataset]:
    dataset = WindowedForecastDataset(
        trajectories,
        config.maximum_context_length,
        config.window_stride,
    )
    sampler = TokenBatchSampler(
        dataset,
        config.batch_size,
        config.maximum_tokens_per_batch,
        balanced=balanced,
        shuffle=shuffle,
        seed=seed,
    )
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        pin_memory=torch.cuda.is_available(),
        collate_fn=lambda items: collate_windows(items, padding_state),
    )
    return loader, sampler, dataset


@torch.no_grad()
def _validation_loss(
    model: CausalStateTransformer,
    loader: DataLoader,
    device: torch.device,
    time_weight: float,
    mixed_precision: bool,
) -> dict[str, float]:
    model.eval()
    totals: defaultdict[str, dict[str, float]] = defaultdict(
        lambda: {"state": 0.0, "time": 0.0, "weight": 0.0}
    )
    for batch in loader:
        states = batch["states"].to(device, non_blocking=True)
        targets = batch["targets"].to(device, non_blocking=True)
        time_targets = batch["time_targets"].to(device, non_blocking=True)
        valid = batch["valid"].to(device, non_blocking=True)
        weights = batch["target_weights"].to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=mixed_precision):
            logits, log_delay, _hidden = model(states, padding_mask=states.eq(model.padding_state))
            state_values, time_values = _element_losses(
                logits,
                log_delay,
                targets,
                time_targets,
                valid,
                model.state_count,
            )
        require_finite_tensor(logits, "transformer.validation.logits")
        require_finite_tensor(log_delay, "transformer.validation.log_delay")
        flat_state = state_values.float()
        flat_time = time_values.float()
        cursor = 0
        for row, key in enumerate(batch["keys"]):
            count = int(valid[row].sum())
            row_weights = weights[row][valid[row]].float()
            totals[key]["state"] += float(
                torch.sum(flat_state[cursor : cursor + count] * row_weights)
            )
            totals[key]["time"] += float(
                torch.sum(flat_time[cursor : cursor + count] * row_weights)
            )
            totals[key]["weight"] += float(row_weights.sum())
            cursor += count
    if not totals:
        raise ValueError("validation has no next-state targets")
    incident_state = []
    incident_time = []
    for values in totals.values():
        if values["weight"] <= 0:
            continue
        incident_state.append(values["state"] / values["weight"])
        incident_time.append(values["time"] / values["weight"])
    state_loss = float(np.mean(incident_state))
    time_loss = float(np.mean(incident_time))
    result = {
        "loss": state_loss + time_weight * time_loss,
        "state_nll": state_loss,
        "time_mse": time_loss,
    }
    if not all(math.isfinite(value) for value in result.values()):
        raise NonFiniteError("transformer.validation.metric")
    return result


def train_transformer(
    trajectories: Sequence[ForecastTrajectory],
    config: ForecastConfig,
    state_count: int,
    epochs: int,
    seed: int,
    validation_trajectories: Sequence[ForecastTrajectory] | None = None,
) -> TransformerFit:
    seed_everything(seed)
    device = resolve_device(config.device)
    use_amp = bool(config.mixed_precision and device.type == "cuda")
    time_weight = float(config.time_loss_weight)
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
    train_loader, train_sampler, _train_dataset = _loader(
        trajectories,
        model.padding_state,
        config,
        balanced=True,
        shuffle=True,
        seed=seed,
    )
    validation_loader = (
        _loader(
            validation_trajectories,
            model.padding_state,
            config,
            balanced=False,
            shuffle=False,
            seed=seed,
        )[0]
        if validation_trajectories
        else None
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp, init_scale=4096.0, growth_interval=2000)
    history: list[dict[str, float | int | None]] = []
    best_state: dict[str, torch.Tensor] | None = None
    best_loss = math.inf
    best_epoch = 0
    stale = 0
    optimizer_steps = 0
    skipped_amp_steps = 0
    processed_targets = 0
    stopped_epoch = 0

    for epoch in range(1, epochs + 1):
        train_sampler.set_epoch(epoch)
        model.train()
        totals = {"loss": 0.0, "state_nll": 0.0, "time_mse": 0.0}
        total_weight = 0.0
        optimizer.zero_grad(set_to_none=True)
        loader_length = len(train_loader)
        for batch_index, batch in enumerate(train_loader):
            states = batch["states"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            time_targets = batch["time_targets"].to(device, non_blocking=True)
            valid = batch["valid"].to(device, non_blocking=True)
            weights = batch["target_weights"].to(device, non_blocking=True)
            require_finite_tensor(time_targets, "transformer.train.time_targets")
            accumulation_start = (
                batch_index // config.gradient_accumulation_steps
            ) * config.gradient_accumulation_steps
            accumulation_size = min(
                config.gradient_accumulation_steps,
                loader_length - accumulation_start,
            )
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits, log_delay, _hidden = model(
                    states, padding_mask=states.eq(model.padding_state)
                )
                loss, state_loss, time_loss = joint_loss(
                    logits,
                    log_delay,
                    targets,
                    time_targets,
                    valid,
                    state_count,
                    time_weight,
                    weights,
                )
            require_finite_tensor(logits, "transformer.train.logits")
            require_finite_tensor(log_delay, "transformer.train.log_delay")
            require_finite_tensor(loss, "transformer.train.batch_loss")
            scaler.scale(loss / accumulation_size).backward()
            batch_weight = float(weights[valid].sum())
            totals["loss"] += float(loss.detach()) * batch_weight
            totals["state_nll"] += float(state_loss.detach()) * batch_weight
            totals["time_mse"] += float(time_loss.detach()) * batch_weight
            total_weight += batch_weight
            processed_targets += int(valid.sum())
            should_step = (
                batch_index + 1
            ) % config.gradient_accumulation_steps == 0 or batch_index + 1 == loader_length
            if should_step:
                scaler.unscale_(optimizer)
                gradients_finite = all(
                    parameter.grad is not None and bool(torch.isfinite(parameter.grad).all())
                    for parameter in model.parameters()
                    if parameter.requires_grad
                )
                if use_amp and not gradients_finite:
                    # unscale_ has recorded the overflow.  scaler.step deliberately
                    # skips the optimizer update and update() lowers the scale.
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    skipped_amp_steps += 1
                    continue
                require_finite_gradients(model.parameters(), "transformer.backward")
                gradient_norm = nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
                require_finite_tensor(torch.as_tensor(gradient_norm), "transformer.gradient_norm")
                scaler.step(optimizer)
                scaler.update()
                require_finite_parameters(model.parameters(), "transformer.optimizer_step")
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1
        if total_weight <= 0:
            raise ValueError("training epoch has no target weight")
        train_metrics = {name: value / total_weight for name, value in totals.items()}
        if not all(math.isfinite(value) for value in train_metrics.values()):
            raise NonFiniteError("transformer.train.accumulated_loss")
        validation_metrics = (
            _validation_loss(
                model,
                validation_loader,
                device,
                time_weight,
                use_amp,
            )
            if validation_loader
            else None
        )
        history.append(
            {
                "epoch": epoch,
                "train_joint_loss": train_metrics["loss"],
                "train_state_nll": train_metrics["state_nll"],
                "train_time_mse": train_metrics["time_mse"],
                "validation_joint_loss": (
                    validation_metrics["loss"] if validation_metrics else None
                ),
                "validation_state_nll": (
                    validation_metrics["state_nll"] if validation_metrics else None
                ),
                "validation_time_mse": (
                    validation_metrics["time_mse"] if validation_metrics else None
                ),
                "optimizer_steps_cumulative": optimizer_steps,
                "processed_targets_cumulative": processed_targets,
            }
        )
        score = validation_metrics["loss"] if validation_metrics else train_metrics["loss"]
        if score < best_loss:
            best_loss = score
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
        model=model,
        device=str(device),
        time_weight=time_weight,
        best_epoch=best_epoch,
        validation_loss=None if validation_loader is None else best_loss,
        stopped_epoch=stopped_epoch,
        epochs_ran=len(history),
        optimizer_steps=optimizer_steps,
        skipped_amp_steps=skipped_amp_steps,
        processed_targets=processed_targets,
        history=tuple(history),
        maximum_context_length=config.maximum_context_length,
        window_stride=config.window_stride,
        batch_size=config.batch_size,
        maximum_tokens_per_batch=config.maximum_tokens_per_batch,
        mixed_precision=use_amp,
    )


@torch.no_grad()
def transformer_predictions(
    fitted: TransformerFit,
    trajectories: Sequence[ForecastTrajectory],
) -> list[dict[str, object]]:
    """Run bounded-window inference and retain one maximal-context prediction per target."""
    device = torch.device(fitted.device)
    fitted.model.eval()

    class _InferenceConfig:
        maximum_context_length = fitted.maximum_context_length
        window_stride = fitted.window_stride
        batch_size = fitted.batch_size
        maximum_tokens_per_batch = fitted.maximum_tokens_per_batch

    loader, _sampler, _dataset = _loader(
        trajectories,
        fitted.model.padding_state,
        _InferenceConfig(),  # type: ignore[arg-type]
        balanced=False,
        shuffle=False,
        seed=0,
    )
    selected: dict[tuple[int, int], tuple[int, dict[str, Any]]] = {}
    for batch in loader:
        states = batch["states"].to(device, non_blocking=True)
        padding_mask = states.eq(fitted.model.padding_state)
        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=fitted.mixed_precision,
        ):
            logits, log_delay, _hidden = fitted.model(states, padding_mask=padding_mask)
        probabilities = torch.softmax(logits.float(), dim=-1)
        require_finite_tensor(probabilities, "transformer.inference.probabilities")
        require_finite_tensor(log_delay, "transformer.inference.log_delay")
        for row_index in range(states.shape[0]):
            incident_index = int(batch["incident_indices"][row_index])
            trajectory = trajectories[incident_index]
            row_valid = batch["valid"][row_index]
            for local in torch.nonzero(row_valid, as_tuple=False).flatten().tolist():
                position = int(batch["global_positions"][row_index, local])
                context_length = local + 1
                key = (incident_index, position)
                if key in selected and selected[key][0] >= context_length:
                    continue
                selected[key] = (
                    context_length,
                    {
                        "known_probability": probabilities[row_index, local].detach().cpu().numpy(),
                        "log_delay": float(log_delay[row_index, local].detach().cpu()),
                        "trajectory": trajectory,
                    },
                )

    rows: list[dict[str, object]] = []
    for (incident_index, position), (_context_length, prediction) in sorted(selected.items()):
        trajectory = trajectories[incident_index]
        known_probability = np.asarray(prediction["known_probability"], dtype=np.float64)
        probability = np.zeros(fitted.model.state_count, dtype=np.float64)
        probability[1:] = known_probability
        log_delay = float(prediction["log_delay"])
        delay = float(expected_delay_seconds(np.asarray([log_delay]))[0])
        target = int(trajectory.target_states[position])
        predicted_state = int(probability.argmax())
        dataset_id, incident_id = trajectory.key.split("::", maxsplit=1)
        prediction_row: dict[str, object] = {
            "dataset_id": dataset_id,
            "incident_id": incident_id,
            "compressed_position": position,
            "prefix_length": position + 1,
            "raw_prefix_length": int(trajectory.raw_start_indices[position]) + 1,
            "current_state": int(trajectory.states[position]),
            "model": "transformer",
            "true_next_state": target,
            "predicted_next_state": predicted_state,
            "predicted_state_probability": float(probability[predicted_state]),
            "true_state_probability": float(probability[target]),
            "true_delta_seconds": float(trajectory.time_targets[position]),
            "predicted_log_delay": log_delay,
            "predicted_delta_seconds": delay,
            "probabilities": probability.tolist(),
        }
        if trajectory.run_finish_timestamps:
            finish = trajectory.run_finish_timestamps[position]
            prediction_row["current_event_finish"] = finish
            prediction_row["predicted_next_start"] = finish + pd.Timedelta(seconds=delay)
            prediction_row["time_status"] = "materialized"
        else:
            prediction_row["current_event_finish"] = None
            prediction_row["predicted_next_start"] = None
            prediction_row["time_status"] = "awaiting_current_event_finish"
        rows.append(prediction_row)
    return rows
