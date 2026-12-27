"""Standalone Comet optimizer.

Comet applies Muon-style momentum to matrix parameters, uses Polar Express for
the matrix polar update, applies Aurora-inspired row balancing only to tall
matrices, then reuses Muon's factored variance reduction. Non-matrix parameters
can be optimized by a separate AdamW optimizer in the training script.
"""

from __future__ import annotations

import torch
from torch import Tensor


POLAR_EXPRESS_COEFFS = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]


def polar_express(x: Tensor, steps: int = 5) -> Tensor:
    """Approximate the polar factor using Polar Express-style matmul iterations."""
    if x.ndim < 2:
        raise ValueError("polar_express expects a matrix or batched matrices")
    wide = x.size(-2) <= x.size(-1)
    y = x
    if not wide:
        y = y.mT
    y = y / (y.norm(dim=(-2, -1), keepdim=True) * 1.01 + 1e-6)
    for a, b, c in POLAR_EXPRESS_COEFFS[:steps]:
        gram = y @ y.mT
        poly = b * gram + c * (gram @ gram)
        y = a * y + poly @ y
    if not wide:
        y = y.mT
    return y


def simple_quintic_polar(x: Tensor, steps: int = 12, eps: float = 1e-7) -> Tensor:
    """Approximate the polar factor with Aurora's simple-quintic iteration."""
    if x.ndim < 2:
        raise ValueError("simple_quintic_polar expects a matrix or batched matrices")
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if eps <= 0:
        raise ValueError("eps must be positive")

    transposed = x.size(-2) > x.size(-1)
    y = x.float()
    if transposed:
        y = y.mT
    y = y / (y.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        gram = y @ y.mT
        poly = -1.5 * gram + 0.5 * (gram @ gram)
        y = 2.0 * y + poly @ y
    if transposed:
        y = y.mT
    return y.to(dtype=x.dtype)


def equilibrate_update(update: Tensor, mode: str = "none", strength: float = 1.0, eps: float = 1e-8) -> Tensor:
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
        raise ValueError(f"update and param shapes must match, got {tuple(update.shape)} and {tuple(param.shape)}")
    u32 = update.float()
    p32 = param.float()
    denom = p32.square().sum(dim=-1, keepdim=True).clamp_min(eps)
    radial = (u32 * p32).sum(dim=-1, keepdim=True) / denom
    return (u32 - radial * p32).to(dtype=update.dtype)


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
        raise ValueError(f"grad and param shapes must match, got {tuple(grad.shape)} and {tuple(param.shape)}")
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
    accumulator.add_(clamped_norm.detach().square().to(device=accumulator.device, dtype=accumulator.dtype))
    return clamped_norm / accumulator.sqrt().clamp_min(eps).to(device=grad.device, dtype=clamped_norm.dtype)


def new_second_momentum_buffer(param: Tensor) -> Tensor:
    """Create the factored second-moment state for a matrix parameter."""
    if param.ndim != 2:
        raise ValueError(f"expected a 2D tensor, got {tuple(param.shape)}")
    shape = (param.size(-2), 1) if param.size(-2) >= param.size(-1) else (1, param.size(-1))
    return torch.zeros(shape, dtype=param.dtype, device=param.device)


def new_muon2f_preconditioners(param: Tensor) -> tuple[Tensor, Tensor]:
    """Create row/column second-moment buffers for Muon2-F preconditioning."""
    if param.ndim != 2:
        raise ValueError(f"expected a 2D tensor, got {tuple(param.shape)}")
    row = torch.zeros(param.size(-2), 1, dtype=torch.float32, device=param.device)
    col = torch.zeros(1, param.size(-1), dtype=torch.float32, device=param.device)
    return row, col


def new_muon2_preconditioner(param: Tensor) -> Tensor:
    """Create the full second-moment buffer for Muon2 preconditioning."""
    if param.ndim != 2:
        raise ValueError(f"expected a 2D tensor, got {tuple(param.shape)}")
    return torch.zeros_like(param)


def new_vamuon_variance_buffer(param: Tensor) -> Tensor:
    """Create the full variance buffer for Variance-Adaptive Muon."""
    if param.ndim != 2:
        raise ValueError(f"expected a 2D tensor, got {tuple(param.shape)}")
    return torch.zeros_like(param)


def new_namo_buffer(param: Tensor, diagonal: bool = False) -> Tensor:
    """Create NAMO/NAMO-D norm-adaptation state for one matrix parameter."""
    if param.ndim != 2:
        raise ValueError(f"expected a 2D tensor, got {tuple(param.shape)}")
    if diagonal:
        return torch.zeros(1, param.size(-1), dtype=torch.float32, device=param.device)
    return torch.zeros((), dtype=torch.float32, device=param.device)


def new_trasmuon_buffers(param: Tensor) -> tuple[Tensor, Tensor]:
    """Create TrasMuon scalar trust-reference and update-RMS buffers."""
    if param.ndim != 2:
        raise ValueError(f"expected a 2D tensor, got {tuple(param.shape)}")
    ref = torch.zeros(1, 1, dtype=torch.float32, device=param.device)
    rms = torch.zeros(1, 1, dtype=torch.float32, device=param.device)
    return ref, rms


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
        update = simple_quintic_polar(update, eps=eps)
    else:
        transposed = rows < cols
        if transposed:
            update = update.mT
            rows, cols = cols, rows
        g32 = update.float()
        target_row_sq = cols / rows
        d = g32.norm(dim=-1, keepdim=True).clamp_min(eps).reciprocal()
        u = g32
        for k in range(pp_iterations):
            u = simple_quintic_polar(d * g32, eps=eps)
            if k < pp_iterations - 1:
                row_sq = u.float().square().sum(dim=-1, keepdim=True).clamp_min(eps * eps)
                d = d * (target_row_sq / row_sq).pow(pp_beta)
        update = u.mT if transposed else u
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
    if grad.ndim != 2:
        raise ValueError(f"Aurora-VR expects 2D tensors, got {tuple(grad.shape)}")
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
        update = simple_quintic_polar(update, eps=eps)
    else:
        transposed = rows < cols
        if transposed:
            update = update.mT
            rows, cols = cols, rows
        g32 = update.float()
        target_row_sq = cols / rows
        d = g32.norm(dim=-1, keepdim=True).clamp_min(eps).reciprocal()
        u = g32
        for k in range(pp_iterations):
            u = simple_quintic_polar(d * g32, eps=eps)
            if k < pp_iterations - 1:
                row_sq = u.float().square().sum(dim=-1, keepdim=True).clamp_min(eps * eps)
                d = d * (target_row_sq / row_sq).pow(pp_beta)
        update = u.mT if transposed else u
    return factored_variance_reduction(update.to(dtype=grad.dtype), second_momentum_buffer, beta2=beta2)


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
    return factored_variance_reduction(update.to(dtype=grad.dtype), second_momentum_buffer, beta2=beta2)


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

    if update.size(-2) <= update.size(-1):
        update = polar_express(update, ns_steps)
    else:
        g32 = update.float()
        if pp_blend <= 0.0:
            update = polar_express(g32, ns_steps)
        else:
            muon_proj = polar_express(g32, ns_steps) if pp_blend < 1.0 else None
            target_row_sq = update.size(-1) / update.size(-2)
            d = g32.norm(dim=-1, keepdim=True).clamp_min(1e-7).reciprocal()
            u = g32
            for k in range(pp_iterations):
                u = polar_express(d * g32, ns_steps)
                if k < pp_iterations - 1:
                    row_sq = u.float().square().sum(dim=-1, keepdim=True).clamp_min(1e-14)
                    d = d * (target_row_sq / row_sq).pow(pp_beta)
            if muon_proj is not None:
                u = muon_proj.lerp(u.to(dtype=muon_proj.dtype), pp_blend)
            update = u

    return factored_variance_reduction(update, second_momentum_buffer, beta2=beta2)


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

    is_square = update.size(-2) == update.size(-1)
    is_wide = update.size(-2) < update.size(-1)
    if is_square or (is_wide and not rectangular_balance):
        update = polar_express(update, ns_steps)
    else:
        transposed = is_wide
        g32 = update.float().mT if transposed else update.float()
        if pp_blend <= 0.0:
            update = polar_express(g32, ns_steps)
        else:
            muon_update = polar_express(g32, ns_steps) if pp_blend < 1.0 else None
            target_row_sq = g32.size(-1) / g32.size(-2)
            d = g32.norm(dim=-1, keepdim=True).clamp_min(1e-7).reciprocal()
            u = g32
            for k in range(pp_iterations):
                u = polar_express(d * g32, ns_steps)
                if k < pp_iterations - 1:
                    row_sq = u.float().square().sum(dim=-1, keepdim=True).clamp_min(1e-14)
                    d = d * (target_row_sq / row_sq).pow(pp_beta)
            if muon_update is not None:
                u = muon_update.lerp(u.to(dtype=muon_update.dtype), pp_blend)
            update = u
        if transposed:
            update = update.mT

    return factored_variance_reduction(update, second_momentum_buffer, beta2=beta2)


def trust_clip_update(update: Tensor, rms_buffer: Tensor, trust_clip: float | None, trust_beta: float = 0.99) -> Tensor:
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
    rms_buffer.lerp_(rms.detach().to(device=rms_buffer.device, dtype=rms_buffer.dtype), 1 - trust_beta)
    return update


def scheduled_pp_blend(pp_blend: float, pp_blend_final: float | None, pp_blend_steps: int | None, step: int) -> float:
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
        raise ValueError("equilibration_strength_steps must be positive when equilibration_strength_final is set")
    progress = min(max(step, 0), strength_steps) / strength_steps
    return strength * (1.0 - progress) + strength_final * progress


class Comet(torch.optim.Optimizer):
    """Optimizer for 2D hidden matrix parameters.

    Use AdamW or another standard optimizer for embeddings, heads, biases, and
    scalar/vector parameters.
    """

    def __init__(
        self,
        params,
        lr: float = 0.02,
        momentum: float = 0.95,
        weight_decay: float = 0.0,
        ns_steps: int = 5,
        beta2: float = 0.9,
        pp_iterations: int = 2,
        pp_beta: float = 0.6,
        pp_blend: float = 0.10,
        pp_blend_final: float | None = None,
        pp_blend_steps: int | None = None,
        equilibration_mode: str = "none",
        equilibration_strength: float = 1.0,
        equilibration_strength_final: float | None = None,
        equilibration_strength_steps: int | None = None,
        row_tangent: bool = False,
        trust_clip: float | None = None,
        trust_beta: float = 0.99,
        adago: bool = False,
        adago_gamma: float | None = None,
        adago_eps: float = 0.0,
        adago_v0: float = 0.0,
        update_mode: str = "comet",
        muon2f_beta2: float = 0.95,
        muon2f_eps: float = 1e-8,
        muon2f_ns_steps: int = 3,
        muon2_beta2: float = 0.95,
        muon2_eps: float = 1e-8,
        muon2_ns_steps: int = 3,
        mud_passes: int = 1,
        mud_eps: float = 1e-6,
        mano_eps: float = 1e-8,
        mano_scale: float = 0.2,
        vamuon_gamma: float = 1.0,
        vamuon_eps: float = 1e-8,
        namo_beta2: float = 0.95,
        namo_eps: float = 1e-8,
        namo_clamp: float = 0.9,
        namo_ns_steps: int = 5,
        trasmuon_trust_beta: float = 0.99,
        trasmuon_trust_tau: float = 4.0,
        trasmuon_trust_alpha: float = 0.5,
        trasmuon_trust_cmin: float = 0.25,
        trasmuon_rms_clip: float = 2.0,
        cautious_weight_decay: bool = True,
    ):
        scheduled_pp_blend(pp_blend, pp_blend_final, pp_blend_steps, 0)
        equilibrate_update(torch.zeros(1, 1), mode=equilibration_mode, strength=equilibration_strength)
        scheduled_equilibration_strength(
            equilibration_strength,
            equilibration_strength_final,
            equilibration_strength_steps,
            0,
        )
        if trust_clip is not None and trust_clip <= 0:
            raise ValueError("trust_clip must be positive or None")
        if not 0.0 <= trust_beta < 1.0:
            raise ValueError("trust_beta must be in [0, 1)")
        if adago_gamma is not None and adago_gamma <= 0:
            raise ValueError("adago_gamma must be positive or None")
        if adago_eps < 0:
            raise ValueError("adago_eps must be non-negative")
        if adago_v0 < 0:
            raise ValueError("adago_v0 must be non-negative")
        if update_mode not in {"comet", "comet_rect", "muon", "aurora", "aurora_vr", "mano", "namo", "namo_d", "trasmuon", "muon2f", "muon2", "mud", "comet2", "vamuon_vs", "vamuon_nsr"}:
            raise ValueError(f"unknown update_mode: {update_mode}")
        if not 0.0 <= muon2f_beta2 < 1.0:
            raise ValueError("muon2f_beta2 must be in [0, 1)")
        if muon2f_eps <= 0:
            raise ValueError("muon2f_eps must be positive")
        if muon2f_ns_steps < 1:
            raise ValueError("muon2f_ns_steps must be >= 1")
        if not 0.0 <= muon2_beta2 < 1.0:
            raise ValueError("muon2_beta2 must be in [0, 1)")
        if muon2_eps <= 0:
            raise ValueError("muon2_eps must be positive")
        if muon2_ns_steps < 1:
            raise ValueError("muon2_ns_steps must be >= 1")
        if mud_passes < 1:
            raise ValueError("mud_passes must be >= 1")
        if mud_eps <= 0:
            raise ValueError("mud_eps must be positive")
        if mano_eps <= 0:
            raise ValueError("mano_eps must be positive")
        if mano_scale <= 0:
            raise ValueError("mano_scale must be positive")
        if vamuon_gamma <= 0:
            raise ValueError("vamuon_gamma must be positive")
        if vamuon_eps <= 0:
            raise ValueError("vamuon_eps must be positive")
        if not 0.0 <= namo_beta2 < 1.0:
            raise ValueError("namo_beta2 must be in [0, 1)")
        if namo_eps <= 0:
            raise ValueError("namo_eps must be positive")
        if not 0.0 < namo_clamp <= 1.0:
            raise ValueError("namo_clamp must be in (0, 1]")
        if namo_ns_steps < 1:
            raise ValueError("namo_ns_steps must be >= 1")
        if not 0.0 <= trasmuon_trust_beta < 1.0:
            raise ValueError("trasmuon_trust_beta must be in [0, 1)")
        if trasmuon_trust_tau <= 0:
            raise ValueError("trasmuon_trust_tau must be positive")
        if trasmuon_trust_alpha < 0:
            raise ValueError("trasmuon_trust_alpha must be non-negative")
        if not 0.0 < trasmuon_trust_cmin <= 1.0:
            raise ValueError("trasmuon_trust_cmin must be in (0, 1]")
        if trasmuon_rms_clip < 1.0:
            raise ValueError("trasmuon_rms_clip must be >= 1")
        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
            beta2=beta2,
            pp_iterations=pp_iterations,
            pp_beta=pp_beta,
            pp_blend=pp_blend,
            pp_blend_final=pp_blend_final,
            pp_blend_steps=pp_blend_steps,
            equilibration_mode=equilibration_mode,
            equilibration_strength=equilibration_strength,
            equilibration_strength_final=equilibration_strength_final,
            equilibration_strength_steps=equilibration_strength_steps,
            row_tangent=row_tangent,
            trust_clip=trust_clip,
            trust_beta=trust_beta,
            adago=adago,
            adago_gamma=adago_gamma,
            adago_eps=adago_eps,
            adago_v0=adago_v0,
            update_mode=update_mode,
            muon2f_beta2=muon2f_beta2,
            muon2f_eps=muon2f_eps,
            muon2f_ns_steps=muon2f_ns_steps,
            muon2_beta2=muon2_beta2,
            muon2_eps=muon2_eps,
            muon2_ns_steps=muon2_ns_steps,
            mud_passes=mud_passes,
            mud_eps=mud_eps,
            mano_eps=mano_eps,
            mano_scale=mano_scale,
            vamuon_gamma=vamuon_gamma,
            vamuon_eps=vamuon_eps,
            namo_beta2=namo_beta2,
            namo_eps=namo_eps,
            namo_clamp=namo_clamp,
            namo_ns_steps=namo_ns_steps,
            trasmuon_trust_beta=trasmuon_trust_beta,
            trasmuon_trust_tau=trasmuon_trust_tau,
            trasmuon_trust_alpha=trasmuon_trust_alpha,
            trasmuon_trust_cmin=trasmuon_trust_cmin,
            trasmuon_rms_clip=trasmuon_rms_clip,
            cautious_weight_decay=cautious_weight_decay,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            step_index = group.setdefault("_comet_step", 0) + 1
            pp_blend = scheduled_pp_blend(
                group["pp_blend"],
                group["pp_blend_final"],
                group["pp_blend_steps"],
                step_index,
            )
            group["_comet_last_pp_blend"] = pp_blend
            equilibration_strength = scheduled_equilibration_strength(
                group["equilibration_strength"],
                group["equilibration_strength_final"],
                group["equilibration_strength_steps"],
                step_index,
            )
            group["_comet_last_equilibration_strength"] = equilibration_strength
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.ndim != 2:
                    raise ValueError(f"Comet only handles 2D parameters, got {tuple(p.shape)}")
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                if group["update_mode"] not in {"aurora", "mano", "namo", "namo_d"} and "second_momentum_buffer" not in state:
                    state["second_momentum_buffer"] = new_second_momentum_buffer(p)
                grad = p.grad
                if group["row_tangent"]:
                    grad = row_tangent_projection(grad, p)
                step_lr = torch.as_tensor(lr, dtype=torch.float32, device=p.device)
                if group["adago"]:
                    if "adago_accumulator" not in state:
                        v0 = group["adago_v0"]
                        state["adago_accumulator"] = torch.full((), v0 * v0, dtype=torch.float32, device=p.device)
                    ratio = adago_step_ratio(grad, state["adago_accumulator"], gamma=group["adago_gamma"])
                    step_lr = step_lr * ratio
                    if group["adago_eps"] > 0:
                        step_lr = step_lr.clamp_min(group["adago_eps"])
                if group["update_mode"] == "aurora":
                    update = aurora_update(
                        grad,
                        state["momentum_buffer"],
                        momentum=group["momentum"],
                        pp_iterations=group["pp_iterations"],
                        pp_beta=group["pp_beta"],
                    )
                elif group["update_mode"] == "aurora_vr":
                    update = aurora_vr_update(
                        grad,
                        state["momentum_buffer"],
                        state["second_momentum_buffer"],
                        momentum=group["momentum"],
                        beta2=group["beta2"],
                        pp_iterations=group["pp_iterations"],
                        pp_beta=group["pp_beta"],
                    )
                elif group["update_mode"] == "mano":
                    update = mano_update(
                        grad,
                        p,
                        state["momentum_buffer"],
                        step_index,
                        momentum=group["momentum"],
                        eps=group["mano_eps"],
                        scale=group["mano_scale"],
                    )
                elif group["update_mode"] == "muon":
                    update = muon_update(
                        grad,
                        state["momentum_buffer"],
                        state["second_momentum_buffer"],
                        momentum=group["momentum"],
                        beta2=group["beta2"],
                        ns_steps=group["ns_steps"],
                    )
                elif group["update_mode"] in {"namo", "namo_d"}:
                    diagonal = group["update_mode"] == "namo_d"
                    if "namo_buffer" not in state:
                        state["namo_buffer"] = new_namo_buffer(p, diagonal=diagonal)
                    state["namo_step"] = state.get("namo_step", 0) + 1
                    update = namo_update(
                        grad,
                        state["momentum_buffer"],
                        state["namo_buffer"],
                        state["namo_step"],
                        momentum=group["momentum"],
                        beta2=group["namo_beta2"],
                        eps=group["namo_eps"],
                        ns_steps=group["namo_ns_steps"],
                        diagonal=diagonal,
                        clamp=group["namo_clamp"],
                    )
                elif group["update_mode"] == "trasmuon":
                    if "trasmuon_energy_ref" not in state:
                        energy_ref, rms = new_trasmuon_buffers(p)
                        state["trasmuon_energy_ref"] = energy_ref
                        state["trasmuon_rms_buffer"] = rms
                    update = trasmuon_update(
                        grad,
                        state["momentum_buffer"],
                        state["second_momentum_buffer"],
                        state["trasmuon_energy_ref"],
                        state["trasmuon_rms_buffer"],
                        momentum=group["momentum"],
                        beta2=group["beta2"],
                        ns_steps=group["ns_steps"],
                        trust_beta=group["trasmuon_trust_beta"],
                        trust_tau=group["trasmuon_trust_tau"],
                        trust_alpha=group["trasmuon_trust_alpha"],
                        trust_cmin=group["trasmuon_trust_cmin"],
                        rms_clip=group["trasmuon_rms_clip"],
                    )
                elif group["update_mode"] in {"vamuon_vs", "vamuon_nsr"}:
                    if "vamuon_variance_buffer" not in state:
                        state["vamuon_variance_buffer"] = new_vamuon_variance_buffer(p)
                    state["vamuon_step"] = state.get("vamuon_step", 0) + 1
                    update = vamuon_update(
                        grad,
                        state["momentum_buffer"],
                        state["vamuon_variance_buffer"],
                        state["second_momentum_buffer"],
                        state["vamuon_step"],
                        momentum=group["momentum"],
                        beta2=group["beta2"],
                        gamma=group["vamuon_gamma"],
                        eps=group["vamuon_eps"],
                        ns_steps=group["ns_steps"],
                        mode="nsr" if group["update_mode"] == "vamuon_nsr" else "vs",
                    )
                elif group["update_mode"] == "muon2f":
                    if "muon2f_row_preconditioner" not in state:
                        row, col = new_muon2f_preconditioners(p)
                        state["muon2f_row_preconditioner"] = row
                        state["muon2f_col_preconditioner"] = col
                    update = muon2f_update(
                        grad,
                        state["momentum_buffer"],
                        state["second_momentum_buffer"],
                        state["muon2f_row_preconditioner"],
                        state["muon2f_col_preconditioner"],
                        momentum=group["momentum"],
                        beta2=group["beta2"],
                        pre_beta2=group["muon2f_beta2"],
                        pre_eps=group["muon2f_eps"],
                        ns_steps=group["muon2f_ns_steps"],
                    )
                elif group["update_mode"] == "muon2":
                    if "muon2_preconditioner" not in state:
                        state["muon2_preconditioner"] = new_muon2_preconditioner(p)
                    update = muon2_update(
                        grad,
                        state["momentum_buffer"],
                        state["second_momentum_buffer"],
                        state["muon2_preconditioner"],
                        momentum=group["momentum"],
                        beta2=group["beta2"],
                        pre_beta2=group["muon2_beta2"],
                        pre_eps=group["muon2_eps"],
                        ns_steps=group["muon2_ns_steps"],
                    )
                elif group["update_mode"] == "mud":
                    update = mud_update(
                        grad,
                        state["momentum_buffer"],
                        state["second_momentum_buffer"],
                        momentum=group["momentum"],
                        beta2=group["beta2"],
                        passes=group["mud_passes"],
                        eps=group["mud_eps"],
                    )
                elif group["update_mode"] == "comet2":
                    if "comet2_preconditioner" not in state:
                        state["comet2_preconditioner"] = new_muon2_preconditioner(p)
                    update = comet2_update(
                        grad,
                        state["momentum_buffer"],
                        state["second_momentum_buffer"],
                        state["comet2_preconditioner"],
                        momentum=group["momentum"],
                        beta2=group["beta2"],
                        pre_beta2=group["muon2_beta2"],
                        pre_eps=group["muon2_eps"],
                        ns_steps=group["muon2_ns_steps"],
                        pp_iterations=group["pp_iterations"],
                        pp_beta=group["pp_beta"],
                        pp_blend=pp_blend,
                    )
                else:
                    update = comet_update(
                        grad,
                        state["momentum_buffer"],
                        state["second_momentum_buffer"],
                        momentum=group["momentum"],
                        beta2=group["beta2"],
                        ns_steps=group["ns_steps"],
                        pp_iterations=group["pp_iterations"],
                        pp_beta=group["pp_beta"],
                        pp_blend=pp_blend,
                        equilibration_mode=group["equilibration_mode"],
                        equilibration_strength=equilibration_strength,
                        rectangular_balance=group["update_mode"] == "comet_rect",
                    )
                if group["trust_clip"] is not None:
                    if "trust_rms_buffer" not in state:
                        state["trust_rms_buffer"] = torch.zeros((), dtype=torch.float32, device=p.device)
                    update = trust_clip_update(
                        update,
                        state["trust_rms_buffer"],
                        group["trust_clip"],
                        trust_beta=group["trust_beta"],
                    )
                if group["update_mode"] == "aurora":
                    step_lr_param = step_lr.to(dtype=p.dtype)
                    if wd:
                        p.mul_(1 - step_lr_param * wd)
                    p.add_(update * step_lr_param, alpha=-1.0)
                    continue
                if group["update_mode"] == "mano":
                    step_lr_param = step_lr.to(dtype=p.dtype)
                    if wd:
                        p.sub_(step_lr_param * update + step_lr_param * wd * p)
                    else:
                        p.add_(update * step_lr_param, alpha=-1.0)
                    continue
                update = update * max(1.0, p.size(-2) / p.size(-1)) ** 0.5
                if wd:
                    if group["cautious_weight_decay"]:
                        mask = (update * p) >= 0
                        p.sub_(step_lr.to(dtype=update.dtype) * update + lr * wd * p * mask)
                    else:
                        p.mul_(1 - lr * wd)
                        p.add_(update * step_lr.to(dtype=update.dtype), alpha=-1.0)
                else:
                    p.add_(update * step_lr.to(dtype=update.dtype), alpha=-1.0)
            group["_comet_step"] = step_index
        return loss
