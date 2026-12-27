"""PyTorch optimizer for hidden weight matrices."""

from __future__ import annotations

import torch
from torch import Tensor

# Re-export the original helper names for scripts importing comet_optimizer.comet.
from .core import (
    comet_update,
    factored_variance_reduction as factored_variance_reduction,
    muon_update,
    new_second_momentum_buffer,
)
from .projections import (
    POLAR_EXPRESS_COEFFS as POLAR_EXPRESS_COEFFS,
    polar_express as polar_express,
    simple_quintic_polar as simple_quintic_polar,
)
from .transforms import (
    adago_step_ratio,
    equilibrate_update,
    row_tangent_projection,
    scheduled_equilibration_strength,
    scheduled_pp_blend,
    trust_clip_update,
)
from .variants import (
    aurora_update,
    aurora_vr_update,
    comet2_update,
    mano_update,
    mud_update,
    muon2_update,
    muon2f_update,
    namo_update,
    new_muon2_preconditioner,
    new_muon2f_preconditioners,
    new_namo_buffer,
    new_trasmuon_buffers,
    new_vamuon_variance_buffer,
    trasmuon_update,
    triangular_decorrelation as triangular_decorrelation,
    vamuon_update,
)

UPDATE_MODES = {
    "comet",
    "comet_rect",
    "muon",
    "aurora",
    "aurora_vr",
    "mano",
    "namo",
    "namo_d",
    "trasmuon",
    "muon2f",
    "muon2",
    "mud",
    "comet2",
    "vamuon_vs",
    "vamuon_nsr",
}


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
        equilibrate_update(
            torch.zeros(1, 1), mode=equilibration_mode, strength=equilibration_strength
        )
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
        if update_mode not in UPDATE_MODES:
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
                grad = row_tangent_projection(p.grad, p) if group["row_tangent"] else p.grad
                step_lr = _step_lr(group, grad, state)
                update = _matrix_update(
                    group, p, grad, state, step_index, pp_blend, equilibration_strength
                )
                if group["trust_clip"] is not None:
                    if "trust_rms_buffer" not in state:
                        state["trust_rms_buffer"] = torch.zeros(
                            (), dtype=torch.float32, device=p.device
                        )
                    update = trust_clip_update(
                        update,
                        state["trust_rms_buffer"],
                        group["trust_clip"],
                        trust_beta=group["trust_beta"],
                    )
                _apply_update(group, p, update, step_lr)
            group["_comet_step"] = step_index
        return loss


def _step_lr(group, grad: Tensor, state) -> Tensor:
    lr = group["lr"]
    step_lr = torch.as_tensor(lr, dtype=torch.float32, device=grad.device)
    if group["adago"]:
        if "adago_accumulator" not in state:
            v0 = group["adago_v0"]
            state["adago_accumulator"] = torch.full(
                (), v0 * v0, dtype=torch.float32, device=grad.device
            )
        ratio = adago_step_ratio(grad, state["adago_accumulator"], gamma=group["adago_gamma"])
        step_lr = step_lr * ratio
        if group["adago_eps"] > 0:
            step_lr = step_lr.clamp_min(group["adago_eps"])
    return step_lr


def _apply_update(group, p: Tensor, update: Tensor, step_lr: Tensor) -> None:
    """Apply the mode's aspect-ratio scaling and weight decay convention."""
    lr = group["lr"]
    wd = group["weight_decay"]
    if group["update_mode"] == "aurora":
        step_lr_param = step_lr.to(dtype=p.dtype)
        if wd:
            p.mul_(1 - step_lr_param * wd)
        p.add_(update * step_lr_param, alpha=-1.0)
        return
    if group["update_mode"] == "mano":
        step_lr_param = step_lr.to(dtype=p.dtype)
        if wd:
            p.sub_(step_lr_param * update + step_lr_param * wd * p)
        else:
            p.add_(update * step_lr_param, alpha=-1.0)
        return
    update = update * max(1.0, p.size(-2) / p.size(-1)) ** 0.5
    step_lr = step_lr.to(dtype=update.dtype)
    if wd and group["cautious_weight_decay"]:
        mask = (update * p) >= 0
        p.sub_(step_lr * update + lr * wd * p * mask)
        return
    if wd:
        p.mul_(1 - lr * wd)
    p.add_(update * step_lr, alpha=-1.0)


def _matrix_update(group, p, grad, state, step_index, pp_blend, equilibration_strength):
    """Allocate per-mode buffers lazily and compute a single matrix direction."""
    mode = group["update_mode"]
    if "momentum_buffer" not in state:
        state["momentum_buffer"] = torch.zeros_like(p)
    if mode not in {"aurora", "mano", "namo", "namo_d"} and "second_momentum_buffer" not in state:
        state["second_momentum_buffer"] = new_second_momentum_buffer(p)
    if mode == "aurora":
        return aurora_update(
            grad,
            state["momentum_buffer"],
            momentum=group["momentum"],
            pp_iterations=group["pp_iterations"],
            pp_beta=group["pp_beta"],
        )
    if mode == "aurora_vr":
        return aurora_vr_update(
            grad,
            state["momentum_buffer"],
            state["second_momentum_buffer"],
            momentum=group["momentum"],
            beta2=group["beta2"],
            pp_iterations=group["pp_iterations"],
            pp_beta=group["pp_beta"],
        )
    if mode == "mano":
        return mano_update(
            grad,
            p,
            state["momentum_buffer"],
            step_index,
            momentum=group["momentum"],
            eps=group["mano_eps"],
            scale=group["mano_scale"],
        )
    if mode == "muon":
        return muon_update(
            grad,
            state["momentum_buffer"],
            state["second_momentum_buffer"],
            momentum=group["momentum"],
            beta2=group["beta2"],
            ns_steps=group["ns_steps"],
        )
    if mode in {"namo", "namo_d"}:
        diagonal = mode == "namo_d"
        if "namo_buffer" not in state:
            state["namo_buffer"] = new_namo_buffer(p, diagonal=diagonal)
        state["namo_step"] = state.get("namo_step", 0) + 1
        return namo_update(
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
    if mode == "trasmuon":
        if "trasmuon_energy_ref" not in state:
            energy_ref, rms = new_trasmuon_buffers(p)
            state["trasmuon_energy_ref"] = energy_ref
            state["trasmuon_rms_buffer"] = rms
        return trasmuon_update(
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
    if mode in {"vamuon_vs", "vamuon_nsr"}:
        if "vamuon_variance_buffer" not in state:
            state["vamuon_variance_buffer"] = new_vamuon_variance_buffer(p)
        state["vamuon_step"] = state.get("vamuon_step", 0) + 1
        return vamuon_update(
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
            mode="nsr" if mode == "vamuon_nsr" else "vs",
        )
    if mode == "muon2f":
        if "muon2f_row_preconditioner" not in state:
            row, col = new_muon2f_preconditioners(p)
            state["muon2f_row_preconditioner"] = row
            state["muon2f_col_preconditioner"] = col
        return muon2f_update(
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
    if mode == "muon2":
        if "muon2_preconditioner" not in state:
            state["muon2_preconditioner"] = new_muon2_preconditioner(p)
        return muon2_update(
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
    if mode == "mud":
        return mud_update(
            grad,
            state["momentum_buffer"],
            state["second_momentum_buffer"],
            momentum=group["momentum"],
            beta2=group["beta2"],
            passes=group["mud_passes"],
            eps=group["mud_eps"],
        )
    if mode == "comet2":
        if "comet2_preconditioner" not in state:
            state["comet2_preconditioner"] = new_muon2_preconditioner(p)
        return comet2_update(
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
    if mode not in {"comet", "comet_rect"}:
        raise ValueError(f"unknown update_mode: {mode}")
    return comet_update(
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
        rectangular_balance=mode == "comet_rect",
    )
