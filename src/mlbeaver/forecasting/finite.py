from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import nn


class NonFiniteError(RuntimeError):
    status = "model_failed_nonfinite"

    def __init__(self, location: str):
        super().__init__(f"non-finite value detected at {location}")
        self.location = location


def require_finite_tensor(value: torch.Tensor, location: str) -> None:
    if not torch.isfinite(value).all():
        raise NonFiniteError(location)


def require_finite_parameters(parameters: Iterable[nn.Parameter], location: str) -> None:
    for index, parameter in enumerate(parameters):
        require_finite_tensor(parameter, f"{location}.parameter[{index}]")


def require_finite_gradients(parameters: Iterable[nn.Parameter], location: str) -> None:
    observed = 0
    for index, parameter in enumerate(parameters):
        if not parameter.requires_grad:
            continue
        if parameter.grad is None:
            raise RuntimeError(f"missing gradient at {location}.gradient[{index}]")
        require_finite_tensor(parameter.grad, f"{location}.gradient[{index}]")
        observed += 1
    if observed == 0:
        raise RuntimeError(f"no trainable gradients at {location}")
