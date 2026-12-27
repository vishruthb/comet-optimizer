import pytest
import torch

from comet_optimizer import (
    Comet,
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
    new_second_momentum_buffer,
    new_trasmuon_buffers,
    new_vamuon_variance_buffer,
    simple_quintic_polar,
    trasmuon_update,
    vamuon_update,
)


@pytest.mark.parametrize("shape", [(16, 4), (4, 16), (8, 8)])
def test_aurora_update_is_finite_for_rectangular_shapes(shape):
    torch.manual_seed(12)
    grad = torch.randn(*shape)
    momentum = torch.zeros_like(grad)

    update = aurora_update(grad, momentum, momentum=0.95, pp_beta=0.5)

    assert update.shape == grad.shape
    assert torch.isfinite(update).all()
    assert update.norm() > 0


@pytest.mark.parametrize("shape", [(16, 4), (4, 16), (8, 8)])
def test_aurora_vr_update_is_finite_and_tracks_second_moment(shape):
    torch.manual_seed(14)
    grad = torch.randn(*shape)
    momentum = torch.zeros_like(grad)
    second = new_second_momentum_buffer(grad)

    update = aurora_vr_update(grad, momentum, second, momentum=0.95, pp_beta=0.5)

    assert update.shape == grad.shape
    assert torch.isfinite(update).all()
    assert update.norm() > 0
    assert second.norm() > 0


@pytest.mark.parametrize("shape", [(16, 4), (4, 16), (8, 8)])
def test_simple_quintic_polar_is_finite_for_rectangular_shapes(shape):
    torch.manual_seed(13)
    update = simple_quintic_polar(torch.randn(*shape))

    assert update.shape == shape
    assert torch.isfinite(update).all()
    assert update.norm() > 0


@pytest.mark.parametrize("shape", [(16, 4), (4, 16), (8, 8)])
def test_experimental_updates_are_finite_for_rectangular_shapes(shape):
    torch.manual_seed(9)
    grad = torch.randn(*shape)
    param = torch.randn(*shape)

    momentum = torch.zeros_like(grad)
    update = mano_update(grad, param, momentum, step=1, momentum=0.0)
    assert update.shape == grad.shape
    assert torch.isfinite(update).all()
    assert update.norm() > 0
    param_hat = param.float() / param.float().norm(dim=-2, keepdim=True).clamp_min(1e-8)
    col_dot = (update.float() * param_hat).sum(dim=-2)
    assert torch.allclose(col_dot, torch.zeros_like(col_dot), atol=1e-5)

    momentum = torch.zeros_like(grad)
    second = new_second_momentum_buffer(grad)
    row, col = new_muon2f_preconditioners(grad)
    update = muon2f_update(grad, momentum, second, row, col, momentum=0.0)
    assert update.shape == grad.shape
    assert torch.isfinite(update).all()
    assert update.norm() > 0
    assert row.sum().item() > 0
    assert col.sum().item() > 0

    momentum = torch.zeros_like(grad)
    second = new_second_momentum_buffer(grad)
    pre = new_muon2_preconditioner(grad)
    update = muon2_update(grad, momentum, second, pre, momentum=0.0)
    assert update.shape == grad.shape
    assert torch.isfinite(update).all()
    assert update.norm() > 0
    assert pre.sum().item() > 0

    momentum = torch.zeros_like(grad)
    second = new_second_momentum_buffer(grad)
    update = mud_update(grad, momentum, second, momentum=0.0)
    assert update.shape == grad.shape
    assert torch.isfinite(update).all()
    assert update.norm() > 0

    momentum = torch.zeros_like(grad)
    second = new_second_momentum_buffer(grad)
    pre = new_muon2_preconditioner(grad)
    update = comet2_update(grad, momentum, second, pre, momentum=0.0)
    assert update.shape == grad.shape
    assert torch.isfinite(update).all()
    assert update.norm() > 0
    assert pre.sum().item() > 0

    for mode in ["vs", "nsr"]:
        momentum = torch.zeros_like(grad)
        variance = new_vamuon_variance_buffer(grad)
        second = new_second_momentum_buffer(grad)
        update = vamuon_update(grad, momentum, variance, second, step=1, mode=mode)
        assert update.shape == grad.shape
        assert torch.isfinite(update).all()
        assert update.norm() > 0
        assert variance.sum().item() > 0

    for diagonal in [False, True]:
        momentum = torch.zeros_like(grad)
        norm_buffer = new_namo_buffer(grad, diagonal=diagonal)
        update = namo_update(grad, momentum, norm_buffer, step=1, momentum=0.0, diagonal=diagonal)
        assert update.shape == grad.shape
        assert torch.isfinite(update).all()
        assert update.norm() > 0
        assert norm_buffer.sum().item() > 0

    momentum = torch.zeros_like(grad)
    second = new_second_momentum_buffer(grad)
    energy_ref, rms = new_trasmuon_buffers(grad)
    update = trasmuon_update(grad, momentum, second, energy_ref, rms, momentum=0.0)
    assert update.shape == grad.shape
    assert torch.isfinite(update).all()
    assert update.norm() > 0
    assert energy_ref.sum().item() > 0
    assert rms.sum().item() > 0


@pytest.mark.parametrize(
    "mode,expected_extra",
    [
        ("muon", set()),
        ("comet_rect", set()),
        ("aurora", set()),
        ("aurora_vr", set()),
        ("mano", set()),
        ("namo", {"namo_buffer", "namo_step"}),
        ("namo_d", {"namo_buffer", "namo_step"}),
        ("trasmuon", {"trasmuon_energy_ref", "trasmuon_rms_buffer"}),
        ("muon2f", {"muon2f_row_preconditioner", "muon2f_col_preconditioner"}),
        ("muon2", {"muon2_preconditioner"}),
        ("mud", set()),
        ("comet2", {"comet2_preconditioner"}),
        ("vamuon_vs", {"vamuon_variance_buffer", "vamuon_step"}),
        ("vamuon_nsr", {"vamuon_variance_buffer", "vamuon_step"}),
    ],
)
def test_experimental_state(mode, expected_extra):
    torch.manual_seed(10)
    layer = torch.nn.Linear(4, 16, bias=False)
    opt = Comet(layer.parameters(), lr=0.01, update_mode=mode)
    x = torch.randn(8, 4)
    y = torch.randn(8, 16)

    loss = torch.nn.functional.mse_loss(layer(x), y)
    loss.backward()
    before = layer.weight.detach().clone()
    opt.step()

    state = opt.state[layer.weight]
    assert torch.isfinite(layer.weight).all()
    assert (layer.weight.detach() - before).norm() > 0
    expected_base = (
        {"momentum_buffer"}
        if mode in {"aurora", "mano", "namo", "namo_d"}
        else {"momentum_buffer", "second_momentum_buffer"}
    )
    assert set(state.keys()) == {*expected_base, *expected_extra}
