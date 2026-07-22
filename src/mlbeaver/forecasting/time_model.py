from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from scipy.special import ndtr, ndtri
from torch import nn
from torch.nn import functional as F

from mlbeaver.config import ForecastConfig
from mlbeaver.domain import StateSequence
from mlbeaver.forecasting.finite import (
    NonFiniteError,
    require_finite_gradients,
    require_finite_parameters,
    require_finite_tensor,
)
from mlbeaver.forecasting.transformer import (
    TransformerChunk,
    TransformerFit,
    iter_transformer_chunks,
    seed_everything,
)

LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


class ConditionalTruncatedNormalTimeHead(nn.Module):
    def __init__(self, d_model: int, hidden_size: int, sigma_min: float):
        super().__init__()
        self.sigma_min = sigma_min
        self.network = nn.Sequential(
            nn.Linear(d_model * 2, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, 2),
        )

    def forward(
        self, history_hidden: torch.Tensor, next_state_embedding: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self.network(torch.cat([history_hidden, next_state_embedding], dim=-1))
        mu = raw[..., 0]
        sigma = F.softplus(raw[..., 1]) + self.sigma_min
        return mu, sigma


def truncated_normal_log_prob(
    values: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor
) -> torch.Tensor:
    if torch.any(values < 0):
        raise ValueError("truncated-Normal target must be nonnegative")
    require_finite_tensor(values, "time.target")
    require_finite_tensor(mu, "time.mu")
    require_finite_tensor(sigma, "time.sigma")
    if torch.any(sigma <= 0):
        raise ValueError("truncated-Normal scale must be positive")
    standardized = (values - mu) / sigma
    result = (
        -0.5 * standardized.square()
        - LOG_SQRT_2PI
        - torch.log(sigma)
        - torch.special.log_ndtr(mu / sigma)
    )
    require_finite_tensor(result, "time.log_prob")
    return result


def truncated_lognormal_expectation(
    mu: np.ndarray | torch.Tensor, sigma: np.ndarray | torch.Tensor
) -> np.ndarray:
    mean = np.asarray(mu, dtype=np.float64)
    scale = np.asarray(sigma, dtype=np.float64)
    if np.any(scale <= 0) or not np.isfinite(mean).all() or not np.isfinite(scale).all():
        raise ValueError("invalid truncated-Normal parameters")
    mean_t = torch.from_numpy(mean)
    scale_t = torch.from_numpy(scale)
    log_expectation = (
        mean_t
        + 0.5 * scale_t.square()
        + torch.special.log_ndtr(mean_t / scale_t + scale_t)
        - torch.special.log_ndtr(mean_t / scale_t)
    )
    require_finite_tensor(log_expectation, "time.expected_delta_log")
    result = torch.expm1(log_expectation)
    require_finite_tensor(result, "time.expected_delta")
    return result.numpy()


def truncated_normal_quantile(mu: np.ndarray, sigma: np.ndarray, probability: float) -> np.ndarray:
    if not 0.0 < probability < 1.0:
        raise ValueError("quantile probability must lie in (0, 1)")
    lower_mass = ndtr(-mu / sigma)
    target = lower_mass + probability * ndtr(mu / sigma)
    return np.maximum(0.0, mu + sigma * ndtri(target))


def truncated_normal_cdf(z: float, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    lower = ndtr(-mu / sigma)
    return np.clip((ndtr((z - mu) / sigma) - lower) / ndtr(mu / sigma), 0.0, 1.0)


def mixture_quantile(
    probabilities: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    quantile: float,
    tolerance: float,
    iterations: int,
    initial_upper: float = 1.0,
    sigma_span: float = 8.0,
    expansion_factor: float = 2.0,
) -> float:
    if not np.isclose(probabilities.sum(), 1.0, atol=tolerance, rtol=tolerance):
        raise ValueError("mixture probabilities do not sum to one")
    low = 0.0
    high = max(initial_upper, float(np.max(mu + sigma_span * sigma)))
    while float(np.dot(probabilities, truncated_normal_cdf(high, mu, sigma))) < quantile:
        high *= expansion_factor
        if not math.isfinite(high):
            raise NonFiniteError("time.mixture_interval_upper")
    for _ in range(iterations):
        middle = 0.5 * (low + high)
        cdf = float(np.dot(probabilities, truncated_normal_cdf(middle, mu, sigma)))
        if cdf < quantile:
            low = middle
        else:
            high = middle
        if high - low <= tolerance:
            break
    return 0.5 * (low + high)


@dataclass(frozen=True)
class TimeFit:
    model: ConditionalTruncatedNormalTimeHead
    device: str
    best_epoch: int
    validation_nll: float | None
    stopped_epoch: int
    epochs_ran: int
    history: tuple[dict[str, float | int | None], ...]


def _conditional_parameters(
    transformer: TransformerFit,
    model: ConditionalTruncatedNormalTimeHead,
    hidden: torch.Tensor,
    states: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    embeddings = transformer.model.state_embedding(states)
    return model(hidden, embeddings)


def _validation_nll(
    transformer: TransformerFit,
    model: ConditionalTruncatedNormalTimeHead,
    sequences: Sequence[StateSequence],
    chunk_size: int,
) -> float:
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for chunk in iter_transformer_chunks(transformer, sequences, chunk_size):
            mu, sigma = _conditional_parameters(transformer, model, chunk.hidden, chunk.targets)
            values = torch.log1p(chunk.time_targets)
            log_prob = truncated_normal_log_prob(values, mu, sigma)
            total -= float(log_prob.sum())
            count += len(values)
    if count == 0:
        raise ValueError("time validation has no targets")
    result = total / count
    if not math.isfinite(result):
        raise NonFiniteError("time.validation.metric")
    return result


def train_time_head(
    transformer: TransformerFit,
    sequences: Sequence[StateSequence],
    config: ForecastConfig,
    epochs: int,
    seed: int,
    validation_sequences: Sequence[StateSequence] | None = None,
    **_ignored: object,
) -> TimeFit:
    seed_everything(seed)
    device = torch.device(transformer.device)
    transformer.model.eval()
    for parameter in transformer.model.parameters():
        parameter.requires_grad_(False)
    model = ConditionalTruncatedNormalTimeHead(
        transformer.model.d_model, config.time_hidden_size, config.sigma_min
    ).to(device)
    require_finite_parameters(model.parameters(), "time.initial")
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.time_learning_rate)
    best_state: dict[str, torch.Tensor] | None = None
    best_nll = math.inf
    best_epoch = 0
    stale = 0
    stopped_epoch = 0
    history: list[dict[str, float | int | None]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        count = 0
        for chunk in iter_transformer_chunks(transformer, sequences, config.chunk_size):
            values = torch.log1p(chunk.time_targets)
            require_finite_tensor(values, "time.train.targets")
            mu, sigma = _conditional_parameters(transformer, model, chunk.hidden, chunk.targets)
            loss = -truncated_normal_log_prob(values, mu, sigma).mean()
            require_finite_tensor(loss, "time.train.loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            require_finite_gradients(model.parameters(), "time.backward")
            gradient_norm = nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
            require_finite_tensor(torch.as_tensor(gradient_norm), "time.gradient_norm")
            optimizer.step()
            require_finite_parameters(model.parameters(), "time.optimizer_step")
            total += float(loss.detach()) * len(values)
            count += len(values)
        if count == 0:
            raise ValueError("time training has no targets")
        train_nll = total / count
        if not math.isfinite(train_nll):
            raise NonFiniteError("time.train.accumulated_loss")
        validation_nll = (
            _validation_nll(transformer, model, validation_sequences, config.chunk_size)
            if validation_sequences
            else None
        )
        history.append(
            {
                "epoch": epoch,
                "train_time_nll": train_nll,
                "validation_time_nll": validation_nll,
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
        if validation_sequences and stale >= config.early_stopping_patience:
            break
    if best_state is None:
        raise RuntimeError("time model produced no valid checkpoint")
    model.load_state_dict(best_state)
    require_finite_parameters(model.parameters(), "time.checkpoint")
    return TimeFit(
        model,
        str(device),
        best_epoch,
        None if validation_sequences is None else best_nll,
        stopped_epoch,
        len(history),
        tuple(history),
    )


def _all_state_parameters(
    transformer: TransformerFit,
    time_fit: TimeFit,
    chunk: TransformerChunk,
) -> tuple[torch.Tensor, torch.Tensor]:
    target_count = len(chunk.hidden)
    state_count = transformer.model.state_count
    states = torch.arange(state_count, device=chunk.hidden.device).repeat(target_count)
    hidden = chunk.hidden.repeat_interleave(state_count, dim=0)
    mu, sigma = _conditional_parameters(transformer, time_fit.model, hidden, states)
    return mu.reshape(target_count, state_count), sigma.reshape(target_count, state_count)


@torch.no_grad()
def time_predictions(
    transformer: TransformerFit,
    time_fit: TimeFit,
    sequences: Sequence[StateSequence],
    config: ForecastConfig,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    lower_probability = (1.0 - config.interval_level) / 2.0
    upper_probability = 1.0 - lower_probability
    time_fit.model.eval()
    for chunk in iter_transformer_chunks(transformer, sequences, config.chunk_size):
        state_probabilities = torch.softmax(chunk.logits, dim=-1)
        require_finite_tensor(state_probabilities, "time.inference.state_probabilities")
        all_mu, all_sigma = _all_state_parameters(transformer, time_fit, chunk)
        values = torch.log1p(chunk.time_targets)
        conditional_log_prob = truncated_normal_log_prob(
            values.unsqueeze(1).expand_as(all_mu), all_mu, all_sigma
        )
        mixture_log_prob = torch.logsumexp(
            torch.log(state_probabilities) + conditional_log_prob, dim=1
        )
        require_finite_tensor(mixture_log_prob, "time.inference.mixture_log_prob")
        probabilities = state_probabilities.cpu().numpy()
        mus = all_mu.cpu().numpy()
        sigmas = all_sigma.cpu().numpy()
        expected = truncated_lognormal_expectation(mus, sigmas)
        hard_states = probabilities.argmax(axis=1)
        true_states = chunk.targets.cpu().numpy()
        dataset_id, incident_id = chunk.key.split("::", maxsplit=1)
        for offset in range(len(true_states)):
            oracle = int(true_states[offset])
            hard = int(hard_states[offset])
            mixture_mean = float(np.dot(probabilities[offset], expected[offset]))
            mixture_low = math.expm1(
                mixture_quantile(
                    probabilities[offset],
                    mus[offset],
                    sigmas[offset],
                    lower_probability,
                    config.mixture_bisection_tolerance,
                    config.mixture_bisection_iterations,
                    config.mixture_initial_upper,
                    config.mixture_sigma_span,
                    config.mixture_expansion_factor,
                )
            )
            mixture_high = math.expm1(
                mixture_quantile(
                    probabilities[offset],
                    mus[offset],
                    sigmas[offset],
                    upper_probability,
                    config.mixture_bisection_tolerance,
                    config.mixture_bisection_iterations,
                    config.mixture_initial_upper,
                    config.mixture_sigma_span,
                    config.mixture_expansion_factor,
                )
            )
            row = {
                "dataset_id": dataset_id,
                "incident_id": incident_id,
                "prefix_length": chunk.prefix_start + offset,
                "true_next_state": oracle,
                "hard_next_state": hard,
                "true_delta_seconds": float(chunk.time_targets[offset]),
                "oracle_delta_mean": float(expected[offset, oracle]),
                "hard_delta_mean": float(expected[offset, hard]),
                "mixture_delta_mean": mixture_mean,
                "oracle_nll": float(-conditional_log_prob[offset, oracle]),
                "hard_nll": float(-conditional_log_prob[offset, hard]),
                "mixture_nll": float(-mixture_log_prob[offset]),
                "mixture_interval_low": mixture_low,
                "mixture_interval_high": mixture_high,
            }
            for mode, state in (("oracle", oracle), ("hard", hard)):
                conditional_mu = np.asarray([mus[offset, state]])
                conditional_sigma = np.asarray([sigmas[offset, state]])
                row[f"{mode}_interval_low"] = float(
                    np.expm1(
                        truncated_normal_quantile(
                            conditional_mu, conditional_sigma, lower_probability
                        )[0]
                    )
                )
                row[f"{mode}_interval_high"] = float(
                    np.expm1(
                        truncated_normal_quantile(
                            conditional_mu, conditional_sigma, upper_probability
                        )[0]
                    )
                )
            if not all(
                math.isfinite(float(value)) for value in row.values() if isinstance(value, float)
            ):
                raise NonFiniteError("time.inference.row")
            rows.append(row)
    return rows
