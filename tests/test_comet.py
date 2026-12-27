import copy

import pytest
import torch

from comet_optimizer import (
    Comet,
    comet_update,
    factored_variance_reduction,
    muon_update,
    new_second_momentum_buffer,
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


@pytest.mark.parametrize("shape", [(16, 4), (4, 16), (8, 8)])
def test_comet_update_is_finite_for_rectangular_shapes(shape):
    torch.manual_seed(0)
    grad = torch.randn(*shape)
    momentum = torch.zeros_like(grad)
    second = new_second_momentum_buffer(grad)

    update = comet_update(grad, momentum, second, momentum=0.0, pp_beta=0.55)

    assert update.shape == grad.shape
    assert torch.isfinite(update).all()
    assert update.norm() > 0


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


@pytest.mark.parametrize("mode", ["comet", "comet_rect", "muon", "aurora", "comet2", "namo_d"])
def test_checkpoint_resumes_with_the_same_next_step(mode):
    torch.manual_seed(27)
    weight = torch.nn.Parameter(torch.randn(8, 4))
    opt = Comet([weight], update_mode=mode, pp_blend=0.55, pp_blend_final=0.1, pp_blend_steps=4)
    weight.grad = torch.randn_like(weight)
    opt.step()

    restored = torch.nn.Parameter(weight.detach().clone())
    resumed = Comet([restored])
    resumed.load_state_dict(copy.deepcopy(opt.state_dict()))
    weight.grad = torch.randn_like(weight)
    restored.grad = weight.grad.clone()
    opt.step()
    resumed.step()

    torch.testing.assert_close(restored, weight, rtol=0, atol=0)
    assert resumed.state_dict()["param_groups"] == opt.state_dict()["param_groups"]
    torch.testing.assert_close(resumed.state[restored], opt.state[weight], rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(8, 8), (4, 16)])
def test_default_comet_matches_muon_for_non_tall_matrices(shape):
    torch.manual_seed(17)
    weight = torch.nn.Parameter(torch.randn(*shape))
    baseline = torch.nn.Parameter(weight.detach().clone())
    comet = Comet([weight])
    muon = Comet([baseline], update_mode="muon")
    for _ in range(3):
        weight.grad = torch.randn_like(weight)
        baseline.grad = weight.grad.clone()
        comet.step()
        muon.step()
        torch.testing.assert_close(weight, baseline, rtol=0, atol=0)


def test_vector_with_gradient_is_rejected():
    vector = torch.nn.Parameter(torch.ones(8))
    vector.grad = torch.ones_like(vector)
    with pytest.raises(ValueError, match="2D"):
        Comet([vector]).step()


def test_invalid_group_mode_does_not_fall_back_to_comet():
    weight = torch.nn.Parameter(torch.ones(8, 4))
    weight.grad = torch.randn_like(weight)
    with pytest.raises(ValueError, match="unknown update_mode"):
        Comet([{"params": [weight], "update_mode": "typo"}]).step()


def test_parameter_without_gradient_is_untouched():
    weight = torch.nn.Parameter(torch.ones(8, 4))
    opt = Comet([weight], weight_decay=0.1)
    opt.step()
    assert weight not in opt.state
    assert torch.equal(weight, torch.ones_like(weight))
