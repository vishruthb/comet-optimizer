import torch

from comet_optimizer import (
    Comet,
    adago_step_ratio,
    aurora_update,
    aurora_vr_update,
    comet2_update,
    comet_update,
    equilibrate_update,
    factored_variance_reduction,
    mano_update,
    mud_update,
    muon_update,
    muon2_update,
    muon2f_update,
    namo_update,
    new_namo_buffer,
    new_muon2_preconditioner,
    new_muon2f_preconditioners,
    new_second_momentum_buffer,
    new_trasmuon_buffers,
    new_vamuon_variance_buffer,
    row_tangent_projection,
    scheduled_equilibration_strength,
    scheduled_pp_blend,
    simple_quintic_polar,
    trasmuon_update,
    vamuon_update,
)


def test_half_precision_variance_reduction_handles_zero_rows():
    # The inverse square root must remain finite even for an untouched row.
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        update = torch.zeros(8, 4, dtype=dtype)
        state = new_second_momentum_buffer(update)
        result = factored_variance_reduction(update, state)
        assert torch.equal(result, update)

        update[0] = 1
        result = factored_variance_reduction(update, state)
        assert result.dtype == dtype
        assert torch.isfinite(result).all()
        assert torch.equal(result[1:], update[1:])
        assert result[0].norm() > 0


def test_comet_update_is_finite_for_rectangular_shapes():
    for shape in [(16, 4), (4, 16), (8, 8)]:
        torch.manual_seed(0)
        grad = torch.randn(*shape)
        momentum = torch.zeros_like(grad)
        second = new_second_momentum_buffer(grad)

        update = comet_update(grad, momentum, second, momentum=0.0, pp_beta=0.55)

        assert update.shape == grad.shape
        assert torch.isfinite(update).all()
        assert update.norm() > 0


def test_aurora_update_is_finite_for_rectangular_shapes():
    for shape in [(16, 4), (4, 16), (8, 8)]:
        torch.manual_seed(12)
        grad = torch.randn(*shape)
        momentum = torch.zeros_like(grad)

        update = aurora_update(grad, momentum, momentum=0.95, pp_beta=0.5)

        assert update.shape == grad.shape
        assert torch.isfinite(update).all()
        assert update.norm() > 0


def test_aurora_vr_update_is_finite_and_tracks_second_moment():
    for shape in [(16, 4), (4, 16), (8, 8)]:
        torch.manual_seed(14)
        grad = torch.randn(*shape)
        momentum = torch.zeros_like(grad)
        second = new_second_momentum_buffer(grad)

        update = aurora_vr_update(grad, momentum, second, momentum=0.95, pp_beta=0.5)

        assert update.shape == grad.shape
        assert torch.isfinite(update).all()
        assert update.norm() > 0
        assert second.norm() > 0


def test_simple_quintic_polar_is_finite_for_rectangular_shapes():
    for shape in [(16, 4), (4, 16), (8, 8)]:
        torch.manual_seed(13)
        update = simple_quintic_polar(torch.randn(*shape))

        assert update.shape == shape
        assert torch.isfinite(update).all()
        assert update.norm() > 0


def test_experimental_updates_are_finite_for_rectangular_shapes():
    for shape in [(16, 4), (4, 16), (8, 8)]:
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


def test_comet_zero_blend_matches_muon_for_tall_matrix():
    torch.manual_seed(2)
    grad = torch.randn(16, 4)
    muon_momentum = torch.zeros_like(grad)
    comet_momentum = torch.zeros_like(grad)
    muon_second = new_second_momentum_buffer(grad)
    comet_second = new_second_momentum_buffer(grad)

    muon = muon_update(grad, muon_momentum, muon_second, momentum=0.0)
    comet = comet_update(
        grad,
        comet_momentum,
        comet_second,
        momentum=0.0,
        pp_beta=0.55,
        pp_blend=0.0,
    )

    assert torch.allclose(comet, muon)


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


def test_comet_optimizer_steps_matrix_params():
    torch.manual_seed(1)
    layer = torch.nn.Linear(4, 16, bias=False)
    opt = Comet(layer.parameters(), lr=0.1, pp_beta=0.55)
    x = torch.randn(8, 4)
    y = torch.randn(8, 16)

    loss = torch.nn.functional.mse_loss(layer(x), y)
    loss.backward()
    before = layer.weight.detach().clone()
    opt.step()

    state = opt.state[layer.weight]
    assert torch.isfinite(layer.weight).all()
    assert (layer.weight.detach() - before).norm() > 0
    assert set(state.keys()) == {"momentum_buffer", "second_momentum_buffer"}


def test_comet_optimizer_optional_candidate_state():
    torch.manual_seed(6)
    layer = torch.nn.Linear(4, 16, bias=False)
    opt = Comet(
        layer.parameters(),
        lr=0.1,
        pp_beta=0.55,
        equilibration_mode="row_column",
        equilibration_strength=0.5,
        row_tangent=True,
        trust_clip=2.0,
        trust_beta=0.9,
    )
    x = torch.randn(8, 4)
    y = torch.randn(8, 16)

    for _ in range(2):
        loss = torch.nn.functional.mse_loss(layer(x), y)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    state = opt.state[layer.weight]
    assert torch.isfinite(layer.weight).all()
    assert set(state.keys()) == {"momentum_buffer", "second_momentum_buffer", "trust_rms_buffer"}


def test_comet_optimizer_adago_tracks_scalar_state():
    torch.manual_seed(8)
    layer = torch.nn.Linear(4, 16, bias=False)
    opt = Comet(layer.parameters(), lr=0.1, pp_beta=0.55, adago=True, adago_gamma=1.0)
    x = torch.randn(8, 4)
    y = torch.randn(8, 16)

    for _ in range(2):
        loss = torch.nn.functional.mse_loss(layer(x), y)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    state = opt.state[layer.weight]
    assert torch.isfinite(layer.weight).all()
    assert state["adago_accumulator"].item() > 0
    assert set(state.keys()) == {"momentum_buffer", "second_momentum_buffer", "adago_accumulator"}


def test_comet_optimizer_experimental_update_modes_track_state():
    for mode, expected_extra in [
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
    ]:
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
        expected_base = {"momentum_buffer"} if mode in {"aurora", "mano", "namo", "namo_d"} else {"momentum_buffer", "second_momentum_buffer"}
        assert set(state.keys()) == {*expected_base, *expected_extra}


def test_scheduled_pp_blend_interpolates_and_clamps():
    assert scheduled_pp_blend(0.55, 0.10, 10, 0) == 0.55
    assert abs(scheduled_pp_blend(0.55, 0.10, 10, 5) - 0.325) < 1e-12
    assert scheduled_pp_blend(0.55, 0.10, 10, 20) == 0.10


def test_scheduled_equilibration_strength_interpolates_and_clamps():
    assert scheduled_equilibration_strength(0.5, None, None, 5) == 0.5
    assert scheduled_equilibration_strength(0.5, 0.0, 10, 0) == 0.5
    assert scheduled_equilibration_strength(0.5, 0.0, 10, 5) == 0.25
    assert scheduled_equilibration_strength(0.5, 0.0, 10, 20) == 0.0


def test_comet_optimizer_tracks_scheduled_blend():
    torch.manual_seed(3)
    layer = torch.nn.Linear(4, 16, bias=False)
    opt = Comet(layer.parameters(), lr=0.01, pp_blend=0.55, pp_blend_final=0.10, pp_blend_steps=2)
    x = torch.randn(8, 4)
    y = torch.randn(8, 16)

    for _ in range(3):
        loss = torch.nn.functional.mse_loss(layer(x), y)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    group = opt.param_groups[0]
    assert group["_comet_step"] == 3
    assert group["_comet_last_pp_blend"] == 0.10


def test_comet_optimizer_tracks_scheduled_equilibration():
    torch.manual_seed(7)
    layer = torch.nn.Linear(4, 16, bias=False)
    opt = Comet(
        layer.parameters(),
        lr=0.01,
        equilibration_mode="column",
        equilibration_strength=0.5,
        equilibration_strength_final=0.0,
        equilibration_strength_steps=2,
    )
    x = torch.randn(8, 4)
    y = torch.randn(8, 16)

    for _ in range(3):
        loss = torch.nn.functional.mse_loss(layer(x), y)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    group = opt.param_groups[0]
    assert group["_comet_step"] == 3
    assert group["_comet_last_equilibration_strength"] == 0.0
