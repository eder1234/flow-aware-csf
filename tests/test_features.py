import numpy as np
import pytest
import torch
from flowaware_csf.features import feature_image, canonical_pc1, standardize
from flowaware_csf.preprocessing import model_input
from flowaware_csf.models import SegmentationModel


def test_sinusoidal_std_power_and_separate_harmonic_magnitudes():
    t = np.arange(32)*2*np.pi/32
    phase = np.broadcast_to((.5+.2*np.sin(t)).astype(np.float32)[:, None, None], (32, 80, 80)).copy()
    magnitude = np.zeros_like(phase)
    assert feature_image(phase, magnitude, "std")[0, 0, 0] == pytest.approx(.2/np.sqrt(2), abs=1e-7)
    assert feature_image(phase, magnitude, "dft_power")[0, 0, 0] == pytest.approx((32*.2/2)**2, abs=1e-5)
    harmonics = feature_image(phase, magnitude, "dft_k123")
    assert harmonics.shape == (3, 80, 80)
    assert harmonics[0, 0, 0] == pytest.approx(3.2, abs=1e-6)
    assert abs(harmonics[1:, 0, 0]).max() < 1e-6


def test_tvt_includes_last_to_first_and_has_no_temporal_average():
    phase = np.zeros((32, 80, 80), dtype=np.float32); phase[0] = 1
    tvt = feature_image(phase, np.zeros_like(phase), "tvt")
    assert np.array_equal(tvt, np.full((1, 80, 80), 2., dtype=np.float32))


def test_pca_matches_independent_full_spatial_svd_and_fixed_sign():
    rng = np.random.default_rng(11); volume = rng.normal(size=(64, 12, 13)).astype(np.float32)
    z = volume.reshape(64, -1).copy(); z -= z.mean(axis=1, keepdims=True)
    _, s, vt = np.linalg.svd(z.astype(np.float64), full_matrices=False)
    expected = s[0]*vt[0]
    if expected[np.argmax(abs(expected))] < 0: expected = -expected
    expected = ((expected-expected.mean())/(expected.std(ddof=0)+1e-8)).reshape(12, 13).astype(np.float32)
    assert np.allclose(canonical_pc1(volume), expected, atol=1e-6, rtol=1e-6)


def test_full_native_pca_precedes_crop_and_cycle_origin_does_not_change_features():
    rng = np.random.default_rng(8)
    phase = rng.random((32, 96, 96), dtype=np.float32); mag = rng.random(phase.shape, dtype=np.float32)
    full = feature_image(phase, mag, "pca")
    x = model_input(phase, mag, (8, 8), input_mode="pca")
    assert torch.equal(x, standardize(full[:, 8:88, 8:88]))
    wrong = standardize(feature_image(phase[:, 8:88, 8:88], mag[:, 8:88, 8:88], "pca"))
    assert not torch.allclose(x, wrong, atol=1e-4, rtol=1e-4)
    rolled = feature_image(np.roll(phase, 5, axis=0), np.roll(mag, 5, axis=0), "pca")
    assert np.allclose(rolled, full, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("mode,channels", [("pca", 1), ("std", 1), ("tvt", 1), ("dft_power", 1), ("dft_k123", 3)])
def test_feature_input_channels_and_generic_conventional_forward(mode, channels):
    rng = np.random.default_rng(7); p = rng.random((32, 80, 80), dtype=np.float32); m = rng.random(p.shape, dtype=np.float32)
    x = model_input(p, m, input_mode=mode)
    assert x.shape == (channels, 80, 80) and torch.isfinite(x).all()
    model = SegmentationModel("conventional", mode, in_channels=channels).eval()
    with torch.inference_mode():assert model(x[None]).shape == (1, 1, 80, 80)


def test_feature_invalid_modes_nonfinite_and_unsupported_cyclic_channels():
    p = np.zeros((32, 80, 80), dtype=np.float32)
    with pytest.raises(ValueError):model_input(p, p, input_mode="unplanned")
    p[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):feature_image(p, p, "std")
    with pytest.raises(ValueError, match="cyclic weights require Full"):SegmentationModel("cyclic", "std")
    with pytest.raises(ValueError, match="in_channels"):SegmentationModel("conventional", "std", in_channels=3)

