"""Muon and Comet matrix updates. These functions mutate only the optimizer state."""

from __future__ import annotations

from functools import partial

import torch
from torch import Tensor

from .projections import balanced_polar, polar_express
from .transforms import equilibrate_update


def new_second_momentum_buffer(param: Tensor) -> Tensor:
    """Create the factored second-moment state for a matrix parameter."""
    if param.ndim != 2:
        raise ValueError(f"expected a 2D tensor, got {tuple(param.shape)}")
    shape = (param.size(-2), 1) if param.size(-2) >= param.size(-1) else (1, param.size(-1))
    return torch.zeros(shape, dtype=param.dtype, device=param.device)


def factored_variance_reduction(
    update: Tensor,
    second_momentum_buffer: Tensor,
    beta2: float = 0.9,
) -> Tensor:
    """Apply Muon/NorMuon-style factored second-moment normalization."""
    red_dim = -1 if update.size(-2) >= update.size(-1) else -2
    v_mean = update.float().square().mean(dim=red_dim, keepdim=True)
    red_dim_size = update.size(red_dim)
    v_norm_sq = v_mean.sum(dim=(-2, -1), keepdim=True) * red_dim_size
    v_norm = v_norm_sq.sqrt()
    second_momentum_buffer.lerp_(v_mean.to(dtype=second_momentum_buffer.dtype), 1 - beta2)
    # The 1e-10 floor underflows in float16, producing 0 * inf for zero rows.
    variance = second_momentum_buffer
    if variance.dtype == torch.float16:
        variance = variance.float()
    step_size = variance.clamp_min(1e-10).rsqrt()
    scaled_sq_sum = (v_mean * red_dim_size) * step_size.float().square()
    v_norm_new = scaled_sq_sum.sum(dim=(-2, -1), keepdim=True).sqrt()
    final_scale = step_size * (v_norm / v_norm_new.clamp_min(1e-10))
    return update * final_scale.to(device=update.device, dtype=update.dtype)


def muon_update(
    grad: Tensor,
    momentum_buffer: Tensor,
    second_momentum_buffer: Tensor,
    momentum: float = 0.95,
    beta2: float = 0.9,
    ns_steps: int = 5,
) -> Tensor:
    """Return a Muon-style update for a single matrix gradient."""
    if grad.ndim != 2:
        raise ValueError(f"Muon expects 2D tensors, got {tuple(grad.shape)}")

    momentum_buffer.lerp_(grad, 1 - momentum)
    update = grad.lerp(momentum_buffer, momentum)
    update = polar_express(update, ns_steps)
    return factored_variance_reduction(update, second_momentum_buffer, beta2=beta2)


def comet_projection(
    update: Tensor,
    ns_steps: int,
    pp_iterations: int,
    pp_beta: float,
    pp_blend: float,
    rectangular_balance: bool = False,
) -> Tensor:
    """Blend the Muon direction with a row-balanced direction for tall matrices."""
    rows, cols = update.shape
    if rows == cols or (rows < cols and not rectangular_balance):
        return polar_express(update, ns_steps)

    # In rectangular mode, balance the columns of wide matrices by transposing.
    tall = update.float().mT if rows < cols else update.float()
    polar = partial(polar_express, steps=ns_steps)
    if pp_blend == 0:
        result = polar(tall)
    else:
        result = balanced_polar(tall, polar, pp_iterations, pp_beta)
        if pp_blend < 1:
            result = polar(tall).lerp(result, pp_blend)
    return result.mT if rows < cols else result


def comet_update(
    grad: Tensor,
    momentum_buffer: Tensor,
    second_momentum_buffer: Tensor,
    momentum: float = 0.95,
    beta2: float = 0.9,
    ns_steps: int = 5,
    pp_iterations: int = 2,
    pp_beta: float = 0.6,
    pp_blend: float = 0.10,
    equilibration_mode: str = "none",
    equilibration_strength: float = 1.0,
    rectangular_balance: bool = False,
) -> Tensor:
    """Return a Comet update for a single matrix gradient."""
    if grad.ndim != 2:
        raise ValueError(f"Comet expects 2D tensors, got {tuple(grad.shape)}")
    if pp_iterations < 1:
        raise ValueError("pp_iterations must be >= 1")
    if pp_beta <= 0:
        raise ValueError("pp_beta must be positive")
    if not 0.0 <= pp_blend <= 1.0:
        raise ValueError("pp_blend must be in [0, 1]")

    momentum_buffer.lerp_(grad, 1 - momentum)
    update = grad.lerp(momentum_buffer, momentum)
    update = equilibrate_update(update, mode=equilibration_mode, strength=equilibration_strength)

    update = comet_projection(
        update, ns_steps, pp_iterations, pp_beta, pp_blend, rectangular_balance
    )
    return factored_variance_reduction(update, second_momentum_buffer, beta2=beta2)
