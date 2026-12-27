"""Experimental matrix update rules and their auxiliary state."""

from __future__ import annotations

from functools import partial

import torch
from torch import Tensor

from .core import comet_projection, factored_variance_reduction
from .projections import balanced_polar, polar_express, simple_quintic_polar


def _aurora_direction(
    grad: Tensor,
    momentum_buffer: Tensor,
    momentum: float,
    nesterov: bool,
    pp_iterations: int,
    pp_beta: float,
    eps: float,
) -> Tensor:
    if grad.ndim != 2:
        raise ValueError(f"Aurora expects 2D tensors, got {tuple(grad.shape)}")
    if not 0.0 < momentum < 1.0:
        raise ValueError("momentum must be in (0, 1)")
    if pp_iterations < 1:
        raise ValueError("pp_iterations must be >= 1")
    if pp_beta <= 0:
        raise ValueError("pp_beta must be positive")
    if eps <= 0:
        raise ValueError("eps must be positive")

    momentum_buffer.lerp_(grad, 1 - momentum)
    update = grad.lerp(momentum_buffer, momentum) if nesterov else momentum_buffer.clone()
    rows, cols = update.size(-2), update.size(-1)
    if rows == cols:
        return simple_quintic_polar(update, eps=eps)

    tall = update.mT if rows < cols else update
    result = balanced_polar(
        tall.float(), partial(simple_quintic_polar, eps=eps), pp_iterations, pp_beta, eps
    )
    return result.mT if rows < cols else result


def aurora_update(
    grad: Tensor,
    momentum_buffer: Tensor,
    momentum: float = 0.95,
    nesterov: bool = True,
    pp_iterations: int = 2,
    pp_beta: float = 0.5,
    eps: float = 1e-7,
) -> Tensor:
    """Return an Aurora-release-style update for a single matrix gradient.

    This keeps Aurora's Nesterov momentum, leverage-uniform polar projection,
    simple-quintic polar routine, and aspect-ratio scaling. It intentionally
    does not apply Comet's post-projection factored variance reduction.
    """
    update = _aurora_direction(
        grad, momentum_buffer, momentum, nesterov, pp_iterations, pp_beta, eps
    )
    update = update * max(1.0, grad.size(-2) / grad.size(-1)) ** 0.5
    return update.to(dtype=grad.dtype)


def aurora_vr_update(
    grad: Tensor,
    momentum_buffer: Tensor,
    second_momentum_buffer: Tensor,
    momentum: float = 0.95,
    beta2: float = 0.9,
    nesterov: bool = True,
    pp_iterations: int = 2,
    pp_beta: float = 0.5,
    eps: float = 1e-7,
) -> Tensor:
    """Return Aurora's row-balanced direction with factored variance reduction.

    Unlike `aurora_update`, this intentionally omits Aurora's internal
    aspect-ratio scaling so the optimizer's normal Muon/Comet step path can
    apply scaling and cautious matrix weight decay consistently.
    """
    update = _aurora_direction(
        grad, momentum_buffer, momentum, nesterov, pp_iterations, pp_beta, eps
    )
    return factored_variance_reduction(
        update.to(dtype=grad.dtype), second_momentum_buffer, beta2=beta2
    )


def mano_update(
    grad: Tensor,
    param: Tensor,
    momentum_buffer: Tensor,
    step: int,
    momentum: float = 0.95,
    eps: float = 1e-8,
    scale: float = 0.2,
) -> Tensor:
    """Return a Mano-style rotational oblique-manifold update.

    Mano projects momentum onto the tangent space of the current parameter,
    alternates column/row normalization each step, and does Euclidean descent.
    """
    if grad.ndim != 2:
        raise ValueError(f"Mano expects 2D tensors, got {tuple(grad.shape)}")
    if grad.shape != param.shape:
        raise ValueError(
            f"grad and param shapes must match, got {tuple(grad.shape)} and {tuple(param.shape)}"
        )
    if step < 1:
        raise ValueError("step must be >= 1")
    if not 0.0 <= momentum < 1.0:
        raise ValueError("momentum must be in [0, 1)")
    if eps <= 0:
        raise ValueError("mano_eps must be positive")
    if scale <= 0:
        raise ValueError("mano_scale must be positive")

    momentum_buffer.mul_(momentum).add_(grad)
    normalize_dim = -2 if step % 2 == 1 else -1
    dim_size = param.size(normalize_dim)
    p_hat = param.float() / param.float().norm(dim=normalize_dim, keepdim=True).clamp_min(eps)
    update = momentum_buffer.float()
    tangent = update - p_hat * (update * p_hat).sum(dim=normalize_dim, keepdim=True)
    tangent = tangent / tangent.norm(dim=normalize_dim, keepdim=True).clamp_min(eps)
    tangent = tangent * (scale * dim_size**0.5)
    return tangent.to(dtype=grad.dtype)


def triangular_decorrelation(update: Tensor, passes: int = 1, eps: float = 1e-6) -> Tensor:
    """MUD-style triangular Gram decorrelation along the smaller matrix dimension."""
    if update.ndim != 2:
        raise ValueError(f"MUD expects a 2D tensor, got {tuple(update.shape)}")
    if passes < 1:
        raise ValueError("mud_passes must be >= 1")
    if eps <= 0:
        raise ValueError("mud_eps must be positive")

    x = update.float()
    transposed = x.size(-2) > x.size(-1)
    if transposed:
        x = x.mT
    eye = torch.eye(x.size(-2), dtype=x.dtype, device=x.device)
    for _ in range(passes):
        x = x / (x.norm(dim=-1, keepdim=True) + eps)
        gram = x @ x.mT
        tri = torch.tril(gram) + eps * eye
        x = torch.linalg.solve_triangular(tri, x, upper=False)
        x = x / (x.norm(dim=-1, keepdim=True) + eps)
    if transposed:
        x = x.mT
    return x.to(dtype=update.dtype)


def mud_update(
    grad: Tensor,
    momentum_buffer: Tensor,
    second_momentum_buffer: Tensor,
    momentum: float = 0.95,
    beta2: float = 0.9,
    passes: int = 1,
    eps: float = 1e-6,
) -> Tensor:
    """Return a MUD-style update using triangular Gram decorrelation."""
    if grad.ndim != 2:
        raise ValueError(f"MUD expects 2D tensors, got {tuple(grad.shape)}")
    momentum_buffer.lerp_(grad, 1 - momentum)
    update = grad.lerp(momentum_buffer, momentum)
    update = triangular_decorrelation(update, passes=passes, eps=eps)
    return factored_variance_reduction(update, second_momentum_buffer, beta2=beta2)


def new_muon2_preconditioner(param: Tensor) -> Tensor:
    """Create the full second-moment buffer for Muon2 preconditioning."""
    if param.ndim != 2:
        raise ValueError(f"expected a 2D tensor, got {tuple(param.shape)}")
    return torch.zeros_like(param)


def muon2_update(
    grad: Tensor,
    momentum_buffer: Tensor,
    second_momentum_buffer: Tensor,
    preconditioner: Tensor,
    momentum: float = 0.95,
    beta2: float = 0.9,
    pre_beta2: float = 0.95,
    pre_eps: float = 1e-8,
    ns_steps: int = 3,
) -> Tensor:
    """Return a Muon2-style update using full pre-polar second-moment scaling."""
    if grad.ndim != 2:
        raise ValueError(f"Muon2 expects 2D tensors, got {tuple(grad.shape)}")
    if not 0.0 <= pre_beta2 < 1.0:
        raise ValueError("pre_beta2 must be in [0, 1)")
    if pre_eps <= 0:
        raise ValueError("pre_eps must be positive")

    momentum_buffer.lerp_(grad, 1 - momentum)
    update = grad.lerp(momentum_buffer, momentum)
    preconditioner.lerp_(grad.square(), 1 - pre_beta2)
    update = update / (preconditioner.sqrt() + pre_eps)
    update = polar_express(update, ns_steps)
    return factored_variance_reduction(update, second_momentum_buffer, beta2=beta2)


def comet2_update(
    grad: Tensor,
    momentum_buffer: Tensor,
    second_momentum_buffer: Tensor,
    preconditioner: Tensor,
    momentum: float = 0.95,
    beta2: float = 0.9,
    pre_beta2: float = 0.95,
    pre_eps: float = 1e-8,
    ns_steps: int = 5,
    pp_iterations: int = 2,
    pp_beta: float = 0.6,
    pp_blend: float = 0.10,
) -> Tensor:
    """Return a Comet2 update: Muon2 full preconditioning before Comet projection."""
    if grad.ndim != 2:
        raise ValueError(f"Comet2 expects 2D tensors, got {tuple(grad.shape)}")
    if not 0.0 <= pre_beta2 < 1.0:
        raise ValueError("pre_beta2 must be in [0, 1)")
    if pre_eps <= 0:
        raise ValueError("pre_eps must be positive")
    if pp_iterations < 1:
        raise ValueError("pp_iterations must be >= 1")
    if pp_beta <= 0:
        raise ValueError("pp_beta must be positive")
    if not 0.0 <= pp_blend <= 1.0:
        raise ValueError("pp_blend must be in [0, 1]")

    momentum_buffer.lerp_(grad, 1 - momentum)
    update = grad.lerp(momentum_buffer, momentum)
    preconditioner.lerp_(grad.square(), 1 - pre_beta2)
    update = update / (preconditioner.sqrt() + pre_eps)

    update = comet_projection(update, ns_steps, pp_iterations, pp_beta, pp_blend)
    return factored_variance_reduction(update, second_momentum_buffer, beta2=beta2)


def new_muon2f_preconditioners(param: Tensor) -> tuple[Tensor, Tensor]:
    """Create row/column second-moment buffers for Muon2-F preconditioning."""
    if param.ndim != 2:
        raise ValueError(f"expected a 2D tensor, got {tuple(param.shape)}")
    row = torch.zeros(param.size(-2), 1, dtype=torch.float32, device=param.device)
    col = torch.zeros(1, param.size(-1), dtype=torch.float32, device=param.device)
    return row, col


def muon2f_update(
    grad: Tensor,
    momentum_buffer: Tensor,
    second_momentum_buffer: Tensor,
    row_preconditioner: Tensor,
    col_preconditioner: Tensor,
    momentum: float = 0.95,
    beta2: float = 0.9,
    pre_beta2: float = 0.95,
    pre_eps: float = 1e-8,
    ns_steps: int = 3,
) -> Tensor:
    """Return a Muon2-F-style update using factorized pre-polar preconditioning."""
    if grad.ndim != 2:
        raise ValueError(f"Muon2-F expects 2D tensors, got {tuple(grad.shape)}")
    if not 0.0 <= pre_beta2 < 1.0:
        raise ValueError("pre_beta2 must be in [0, 1)")
    if pre_eps <= 0:
        raise ValueError("pre_eps must be positive")

    momentum_buffer.lerp_(grad, 1 - momentum)
    update = grad.lerp(momentum_buffer, momentum)
    grad_sq = grad.float().square()
    row_preconditioner.lerp_(grad_sq.mean(dim=-1, keepdim=True), 1 - pre_beta2)
    col_preconditioner.lerp_(grad_sq.mean(dim=-2, keepdim=True), 1 - pre_beta2)
    row = row_preconditioner.clamp_min(1e-30)
    col = col_preconditioner.clamp_min(1e-30)
    mean = row.mean().clamp_min(1e-30)
    v_hat = (row * col / mean).clamp_min(1e-30)
    update = update.float() / (v_hat.sqrt() + pre_eps)
    update = polar_express(update, ns_steps)
    return factored_variance_reduction(
        update.to(dtype=grad.dtype), second_momentum_buffer, beta2=beta2
    )


def new_namo_buffer(param: Tensor, diagonal: bool = False) -> Tensor:
    """Create NAMO/NAMO-D norm-adaptation state for one matrix parameter."""
    if param.ndim != 2:
        raise ValueError(f"expected a 2D tensor, got {tuple(param.shape)}")
    if diagonal:
        return torch.zeros(1, param.size(-1), dtype=torch.float32, device=param.device)
    return torch.zeros((), dtype=torch.float32, device=param.device)


def namo_update(
    grad: Tensor,
    momentum_buffer: Tensor,
    norm_buffer: Tensor,
    step: int,
    momentum: float = 0.95,
    beta2: float = 0.95,
    eps: float = 1e-8,
    ns_steps: int = 5,
    diagonal: bool = False,
    clamp: float = 0.9,
) -> Tensor:
    """Return a NAMO/NAMO-D orthogonalized update with norm adaptation.

    NAMO applies Adam-style norm adaptation to the orthogonalized momentum.
    NAMO-D replaces the scalar norm with column-wise norms and clamps the
    column factors around their mean to preserve a well-conditioned direction.
    """
    if grad.ndim != 2:
        raise ValueError(f"NAMO expects 2D tensors, got {tuple(grad.shape)}")
    if step < 1:
        raise ValueError("step must be >= 1")
    if not 0.0 <= momentum < 1.0:
        raise ValueError("momentum must be in [0, 1)")
    if not 0.0 <= beta2 < 1.0:
        raise ValueError("namo_beta2 must be in [0, 1)")
    if eps <= 0:
        raise ValueError("namo_eps must be positive")
    if diagonal and not 0.0 < clamp <= 1.0:
        raise ValueError("namo_clamp must be in (0, 1]")

    momentum_buffer.lerp_(grad, 1 - momentum)
    bias1 = max(1.0 - momentum**step, 1e-12)
    bias2_sqrt = max(1.0 - beta2**step, 1e-12) ** 0.5
    update = polar_express(momentum_buffer, ns_steps)

    if diagonal:
        grad_norm_sq = grad.float().square().sum(dim=-2, keepdim=True)
        norm_buffer.lerp_(grad_norm_sq, 1 - beta2)
        momentum_norm = momentum_buffer.float().norm(dim=-2, keepdim=True)
        scale = (bias2_sqrt / bias1) * momentum_norm / (norm_buffer.sqrt() + eps)
        mean_scale = scale.mean(dim=-1, keepdim=True)
        scale = scale.clamp(min=mean_scale * clamp, max=mean_scale / clamp)
        return update * scale.to(device=update.device, dtype=update.dtype)

    grad_norm_sq = grad.float().square().sum()
    norm_buffer.lerp_(grad_norm_sq, 1 - beta2)
    momentum_norm = momentum_buffer.float().norm()
    scale = (bias2_sqrt / bias1) * momentum_norm / (norm_buffer.sqrt() + eps)
    return update * scale.to(device=update.device, dtype=update.dtype)


def new_trasmuon_buffers(param: Tensor) -> tuple[Tensor, Tensor]:
    """Create TrasMuon scalar trust-reference and update-RMS buffers."""
    if param.ndim != 2:
        raise ValueError(f"expected a 2D tensor, got {tuple(param.shape)}")
    ref = torch.zeros(1, 1, dtype=torch.float32, device=param.device)
    rms = torch.zeros(1, 1, dtype=torch.float32, device=param.device)
    return ref, rms


def trasmuon_update(
    grad: Tensor,
    momentum_buffer: Tensor,
    second_momentum_buffer: Tensor,
    energy_ref_buffer: Tensor,
    rms_buffer: Tensor,
    momentum: float = 0.95,
    beta2: float = 0.9,
    ns_steps: int = 5,
    trust_beta: float = 0.99,
    trust_tau: float = 4.0,
    trust_alpha: float = 0.5,
    trust_cmin: float = 0.25,
    rms_clip: float = 2.0,
) -> Tensor:
    """Return a TrasMuon-style update with RMS calibration and energy damping."""
    if grad.ndim != 2:
        raise ValueError(f"TrasMuon expects 2D tensors, got {tuple(grad.shape)}")
    if not 0.0 <= trust_beta < 1.0:
        raise ValueError("trasmuon_trust_beta must be in [0, 1)")
    if trust_tau <= 0:
        raise ValueError("trasmuon_trust_tau must be positive")
    if trust_alpha < 0:
        raise ValueError("trasmuon_trust_alpha must be non-negative")
    if not 0.0 < trust_cmin <= 1.0:
        raise ValueError("trasmuon_trust_cmin must be in (0, 1]")
    if rms_clip < 1.0:
        raise ValueError("trasmuon_rms_clip must be >= 1")

    momentum_buffer.lerp_(grad, 1 - momentum)
    raw = grad.lerp(momentum_buffer, momentum)
    update = polar_express(raw, ns_steps)
    update = factored_variance_reduction(update, second_momentum_buffer, beta2=beta2)

    update_rms = update.float().square().mean().sqrt().clamp_min(1e-12)
    old_rms = torch.where(rms_buffer > 0, rms_buffer, update_rms.reshape_as(rms_buffer))
    new_rms = old_rms * trust_beta + update_rms.reshape_as(rms_buffer) * (1 - trust_beta)
    rms_buffer.copy_(new_rms)
    calibration = (new_rms / update_rms).clamp(min=1 / rms_clip, max=rms_clip)
    update = update * calibration.to(device=update.device, dtype=update.dtype)

    col_energy = raw.float().square().mean(dim=-2, keepdim=True)
    robust_ref = col_energy.median(dim=-1, keepdim=True).values.clamp_min(1e-12)
    old_ref = torch.where(energy_ref_buffer > 0, energy_ref_buffer, robust_ref)
    new_ref = old_ref * trust_beta + robust_ref * (1 - trust_beta)
    energy_ref_buffer.copy_(new_ref)
    excess = (col_energy / (new_ref * trust_tau).clamp_min(1e-12)).clamp_min(1.0)
    damping = (1.0 / (1.0 + trust_alpha * excess.log())).clamp_min(trust_cmin)
    return update * damping.to(device=update.device, dtype=update.dtype)


def new_vamuon_variance_buffer(param: Tensor) -> Tensor:
    """Create the full variance buffer for Variance-Adaptive Muon."""
    if param.ndim != 2:
        raise ValueError(f"expected a 2D tensor, got {tuple(param.shape)}")
    return torch.zeros_like(param)


def vamuon_update(
    grad: Tensor,
    momentum_buffer: Tensor,
    variance_buffer: Tensor,
    second_momentum_buffer: Tensor,
    step: int,
    momentum: float = 0.95,
    beta2: float = 0.9,
    gamma: float = 1.0,
    eps: float = 1e-8,
    ns_steps: int = 5,
    mode: str = "vs",
) -> Tensor:
    """Return a Variance-Adaptive Muon update.

    `mode="vs"` uses variance scaling; `mode="nsr"` uses the noise-to-signal
    denominator. Both apply the scaling before polar projection.
    """
    if grad.ndim != 2:
        raise ValueError(f"VAMuon expects 2D tensors, got {tuple(grad.shape)}")
    if step < 1:
        raise ValueError("step must be >= 1")
    if not 0.0 <= momentum < 1.0:
        raise ValueError("momentum must be in [0, 1)")
    if gamma <= 0:
        raise ValueError("vamuon_gamma must be positive")
    if eps <= 0:
        raise ValueError("vamuon_eps must be positive")
    if mode not in {"vs", "nsr"}:
        raise ValueError(f"unknown VAMuon mode: {mode}")

    delta = momentum_buffer - grad
    variance_buffer.mul_(momentum).add_(delta.square() * (momentum * (1.0 - momentum)))
    momentum_buffer.lerp_(grad, 1 - momentum)
    bias = max(1.0 - momentum**step, 1e-12)
    momentum_hat = momentum_buffer / bias
    variance_hat = variance_buffer / bias
    update = grad + (momentum / max(1.0 - momentum, 1e-12)) * momentum_hat
    if mode == "nsr":
        denom = (update.square() + gamma * variance_hat + eps).sqrt()
    else:
        denom = (gamma * variance_hat + eps).sqrt()
    update = update / denom.clamp_min(1e-12)
    update = polar_express(update, ns_steps)
    return factored_variance_reduction(update, second_momentum_buffer, beta2=beta2)
