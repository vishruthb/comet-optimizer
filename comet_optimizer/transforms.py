"""Optional gradient transforms, step scaling, and linear schedules."""

from __future__ import annotations

from torch import Tensor


def equilibrate_update(
    update: Tensor, mode: str = "none", strength: float = 1.0, eps: float = 1e-8
) -> Tensor:
    """MuonEq-style marginal RMS balancing before polar projection."""
    if mode not in {"none", "row", "column", "row_column"}:
        raise ValueError(f"unknown equilibration mode: {mode}")
    if not 0.0 <= strength <= 1.0:
        raise ValueError("equilibration strength must be in [0, 1]")
    if mode == "none" or strength == 0.0:
        return update

    y = update.float()
    target = y.square().mean(dim=(-2, -1), keepdim=True).sqrt().clamp_min(eps)
    if mode in {"row", "row_column"}:
        row_rms = y.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(eps)
        y = y * (target / row_rms).pow(strength)
    if mode in {"column", "row_column"}:
        col_rms = y.square().mean(dim=-2, keepdim=True).sqrt().clamp_min(eps)
        y = y * (target / col_rms).pow(strength)
    return y.to(dtype=update.dtype)


def row_tangent_projection(update: Tensor, param: Tensor, eps: float = 1e-12) -> Tensor:
    """Project row updates onto the orthogonal complement of the current rows."""
    if update.shape != param.shape:
        raise ValueError(
            f"update and param shapes must match, got {tuple(update.shape)} and {tuple(param.shape)}"
        )
    u32 = update.float()
    p32 = param.float()
    denom = p32.square().sum(dim=-1, keepdim=True).clamp_min(eps)
    radial = (u32 * p32).sum(dim=-1, keepdim=True) / denom
    return (u32 - radial * p32).to(dtype=update.dtype)


def trust_clip_update(
    update: Tensor, rms_buffer: Tensor, trust_clip: float | None, trust_beta: float = 0.99
) -> Tensor:
    """Clip update RMS to a moving trust region, leaving the first step unclipped."""
    if trust_clip is None:
        return update
    if trust_clip <= 0:
        raise ValueError("trust_clip must be positive or None")
    if not 0.0 <= trust_beta < 1.0:
        raise ValueError("trust_beta must be in [0, 1)")

    rms = update.float().square().mean().sqrt()
    if rms_buffer.item() == 0:
        rms_buffer.copy_(rms.detach().to(device=rms_buffer.device, dtype=rms_buffer.dtype))
        return update
    limit = rms_buffer * trust_clip
    scale = (limit / rms.clamp_min(1e-12)).clamp_max(1.0)
    update = update * scale.to(dtype=update.dtype, device=update.device)
    rms_buffer.lerp_(
        rms.detach().to(device=rms_buffer.device, dtype=rms_buffer.dtype), 1 - trust_beta
    )
    return update


def adago_step_ratio(
    grad: Tensor,
    accumulator: Tensor,
    gamma: float | None = None,
    eps: float = 1e-12,
) -> Tensor:
    """Return AdaGO's scalar norm-adaptive step ratio for one matrix gradient."""
    if gamma is not None and gamma <= 0:
        raise ValueError("adago_gamma must be positive or None")
    if eps <= 0:
        raise ValueError("eps must be positive")
    grad_norm = grad.float().norm()
    clamped_norm = grad_norm if gamma is None else grad_norm.clamp_max(gamma)
    accumulator.add_(
        clamped_norm.detach().square().to(device=accumulator.device, dtype=accumulator.dtype)
    )
    return clamped_norm / accumulator.sqrt().clamp_min(eps).to(
        device=grad.device, dtype=clamped_norm.dtype
    )


def scheduled_pp_blend(
    pp_blend: float, pp_blend_final: float | None, pp_blend_steps: int | None, step: int
) -> float:
    """Resolve the Comet tall-matrix blend for an optimizer step."""
    if not 0.0 <= pp_blend <= 1.0:
        raise ValueError("pp_blend must be in [0, 1]")
    if pp_blend_final is None:
        return pp_blend
    if not 0.0 <= pp_blend_final <= 1.0:
        raise ValueError("pp_blend_final must be in [0, 1] or None")
    if pp_blend_steps is None or pp_blend_steps <= 0:
        raise ValueError("pp_blend_steps must be positive when pp_blend_final is set")
    progress = min(max(step, 0), pp_blend_steps) / pp_blend_steps
    return pp_blend * (1.0 - progress) + pp_blend_final * progress


def scheduled_equilibration_strength(
    strength: float,
    strength_final: float | None,
    strength_steps: int | None,
    step: int,
) -> float:
    """Resolve a linear schedule for MuonEq-style pre-polar equilibration."""
    if not 0.0 <= strength <= 1.0:
        raise ValueError("equilibration strength must be in [0, 1]")
    if strength_final is None:
        return strength
    if not 0.0 <= strength_final <= 1.0:
        raise ValueError("equilibration_strength_final must be in [0, 1] or None")
    if strength_steps is None or strength_steps <= 0:
        raise ValueError(
            "equilibration_strength_steps must be positive when equilibration_strength_final is set"
        )
    progress = min(max(step, 0), strength_steps) / strength_steps
    return strength * (1.0 - progress) + strength_final * progress
