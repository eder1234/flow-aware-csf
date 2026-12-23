import numpy as np
import pytest
import torch
from flowaware_csf.models import SegmentationModel, load_model, sha256
from flowaware_csf.preprocessing import model_input, crop_origin, native_prediction
from flowaware_csf.losses import make_loss


def test_full_input_exact_joint_sample_standardization_and_channel_order():
    rng = np.random.default_rng(3); phase = rng.random((32, 96, 96), dtype=np.float32); magnitude = rng.random(phase.shape, dtype=np.float32)*.3
    x = model_input(phase, magnitude, (5, 6))
    expected = torch.from_numpy(np.concatenate((phase, magnitude))[:, 5:85, 6:86]).float()
    expected = (expected-expected.mean())/(expected.std(correction=1)+1e-8)
    assert torch.equal(x, expected)
    zero = model_input(np.full_like(phase, .5), np.full_like(phase, .5))
    assert torch.isfinite(zero).all() and zero.count_nonzero() == 0


def test_full_native240_offcenter_preserves_strided_reduction_bitwise():
    rng = np.random.default_rng(1)
    phase = rng.random((32, 240, 240), dtype=np.float32)
    magnitude = rng.random(phase.shape, dtype=np.float32)*.37
    source = np.concatenate((phase, magnitude), axis=0)
    strided = torch.from_numpy(source[:, 98:178, 61:141]).float()
    assert strided.stride() == (240*240, 240, 1)
    assert not strided.is_contiguous()
    expected = (strided-strided.mean())/(strided.std(correction=1)+1e-8)
    actual = model_input(phase, magnitude, (98, 61))
    assert torch.equal(actual, expected)
    # A same-value contiguous crop is not an interchangeable FP32 operator.
    contiguous = strided.contiguous()
    alternate = (contiguous-contiguous.mean())/(contiguous.std(correction=1)+1e-8)
    assert not torch.equal(expected, alternate)


def test_full_float64_modalities_cast_before_native_strided_crop():
    rng = np.random.default_rng(2)
    phase = rng.random((32, 240, 240))
    magnitude = rng.random(phase.shape)*.37
    phase32, magnitude32 = phase.astype(np.float32), magnitude.astype(np.float32)
    stack32 = np.concatenate((phase32, magnitude32), axis=0)
    cropped = torch.from_numpy(stack32[:, 98:178, 61:141]).float()
    assert not cropped.is_contiguous()
    expected = (cropped-cropped.mean())/(cropped.std(correction=1)+1e-8)
    assert torch.equal(model_input(phase, magnitude, (98, 61)), expected)
    assert torch.equal(model_input(phase, magnitude, (98, 61)), model_input(phase32, magnitude32, (98, 61)))


def test_crop_and_native_coordinate_coverage():
    class Constant(torch.nn.Module):
        def forward(self, x):return torch.zeros_like(x[:, :1])
    p = np.zeros((32, 96, 96), dtype=np.float32)
    r = native_prediction(Constant(), {"phase01": p, "magnitude": p}, (3, 5))
    assert r["mask_native"].sum() == 6400
    assert r["mask_native"][3:83, 5:85].all()
    assert not r["mask_native"][:3].any()
    assert r["roi_coverage"].sum() == 6400
    assert crop_origin((96, 96)) == (8, 8)
    with pytest.raises(ValueError):crop_origin((96, 96), (30, 30))


@pytest.mark.parametrize("architecture,count", [("conventional", 7780609), ("cyclic", 7782913)])
def test_public_forward_and_tensor_state_roundtrip(tmp_path, architecture, count):
    torch.manual_seed(2); model = SegmentationModel(architecture).eval()
    assert sum(p.numel() for p in model.parameters()) == count
    x = torch.randn(1, 64, 80, 80)
    with torch.inference_mode():expected = model(x)
    path = tmp_path/"weights.pt"; torch.save({k:v.clone() for k,v in model.state_dict().items()}, path)
    loaded = load_model(path, architecture, expected_sha256=sha256(path))
    with torch.inference_mode():actual = loaded(x)
    assert expected.shape == (1, 1, 80, 80) and torch.equal(expected, actual)
    with pytest.raises(ValueError, match="checksum"):load_model(path, architecture, expected_sha256="0"*64)


def test_cyclic_stem_all_integer_shifts_and_order_dependence():
    torch.manual_seed(1); model = SegmentationModel("cyclic").eval(); x = torch.randn(1, 64, 8, 8)
    with torch.inference_mode():
        expected = model.stem(x)
        for shift in range(32):
            shifted = torch.cat((x[:, :32].roll(shift, 1), x[:, 32:].roll(shift, 1)), 1)
            assert torch.allclose(model.stem(shifted), expected, atol=2e-6, rtol=2e-6)
        permutation = torch.tensor([*range(0, 32, 2), *range(1, 32, 2)])
        shuffled = torch.cat((x[:, :32][:, permutation], x[:, 32:][:, permutation]), 1)
        assert not torch.allclose(model.stem(shuffled), expected, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("objective", ["dice", "normalized", "amplitude", "local_global", "threshold"])
def test_all_objective_gradients_finite_and_no_field_parameters(objective):
    torch.manual_seed(7)
    logits = torch.randn(2, 1, 8, 8, requires_grad=True)
    mask = (torch.rand(2, 1, 8, 8) > .6).float()
    field = torch.randn(2, 32, 8, 8)
    loss = make_loss(objective, 2., {1:2., 2:1., 4:.5})
    value, parts = loss(logits, mask, field, epoch=40)
    value.backward()
    assert value.ndim == 0 and torch.isfinite(value)
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0
    assert list(loss.parameters()) == []


def test_regional_loss_detects_global_cancellation_not_isolated_huber_claim():
    logits = torch.zeros(1, 1, 8, 8, requires_grad=True)
    mask = torch.zeros_like(logits); mask[:, :, :, :4] = 1
    field = torch.ones(1, 32, 8, 8)
    _, amplitude = make_loss("amplitude")(logits, mask, field, epoch=40)
    _, regional = make_loss("local_global")(logits, mask, field, epoch=40)
    assert amplitude["flow"] == 0
    assert regional["flow"] > 0


def test_threshold_surrogate_changes_probabilities_not_hard_boundary():
    z = torch.tensor([-2., -.2, 0., .2, 2.])
    assert torch.equal(torch.sigmoid(z) >= .5, torch.sigmoid(z/.25) >= .5)
    assert not torch.equal(torch.sigmoid(z), torch.sigmoid(z/.25))


def test_tensor_only_loader_rejects_checkpoint_metadata(tmp_path):
    path = tmp_path/"bad.pt"; torch.save({"architecture":"conventional", "state_dict":{}}, path)
    with pytest.raises(ValueError, match="unexpected metadata"):load_model(path)
