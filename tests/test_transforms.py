import torch

from comet_optimizer import (
    adago_step_ratio,
    equilibrate_update,
    row_tangent_projection,
    scheduled_equilibration_strength,
    scheduled_pp_blend,
)


def test_equilibration_reduces_row_rms_spread():
    torch.manual_seed(4)
    update = torch.randn(16, 4)
    update[:4] *= 0.01

    balanced = equilibrate_update(update, mode="row", strength=1.0)
    before = update.square().mean(dim=-1).sqrt().std()
    after = balanced.square().mean(dim=-1).sqrt().std()

    assert after < before
    assert torch.isfinite(balanced).all()


def test_row_tangent_projection_removes_radial_component():
    torch.manual_seed(5)
    param = torch.randn(16, 4)
    update = torch.randn_like(param)

    projected = row_tangent_projection(update, param)
    row_dot = (projected.float() * param.float()).sum(dim=-1)

    assert torch.allclose(row_dot, torch.zeros_like(row_dot), atol=1e-5)


def test_adago_step_ratio_matches_scalar_accumulator_rule():
    grad1 = torch.tensor([[3.0, 4.0]])
    grad2 = torch.tensor([[0.0, 12.0]])
    accumulator = torch.zeros(())

    ratio1 = adago_step_ratio(grad1, accumulator, gamma=10.0)
    ratio2 = adago_step_ratio(grad2, accumulator, gamma=10.0)

    assert torch.allclose(ratio1, torch.tensor(1.0))
    assert torch.allclose(accumulator, torch.tensor(125.0))
    assert torch.allclose(ratio2, torch.tensor(10.0 / (125.0**0.5)))


def test_scheduled_pp_blend_interpolates_and_clamps():
    assert scheduled_pp_blend(0.55, 0.10, 10, 0) == 0.55
    assert abs(scheduled_pp_blend(0.55, 0.10, 10, 5) - 0.325) < 1e-12
    assert scheduled_pp_blend(0.55, 0.10, 10, 20) == 0.10


def test_scheduled_equilibration_strength_interpolates_and_clamps():
    assert scheduled_equilibration_strength(0.5, None, None, 5) == 0.5
    assert scheduled_equilibration_strength(0.5, 0.0, 10, 0) == 0.5
    assert scheduled_equilibration_strength(0.5, 0.0, 10, 5) == 0.25
    assert scheduled_equilibration_strength(0.5, 0.0, 10, 20) == 0.0
