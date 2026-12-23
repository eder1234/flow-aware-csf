from copy import deepcopy
import numpy as np
import pytest
import pydicom
from pydicom.uid import generate_uid
from conftest import dicom_object
from flowaware_csf.dicom import inspect_series, read_series, pair_frames, affine_values, prepare_dicom
from flowaware_csf.preprocessing import periodic_resample


CALIBRATION = {"phase": {"value_source": "stored", "scale": .00025, "offset": 0},
               "magnitude": {"value_source": "stored", "scale": .0005, "offset": 0}}


def test_classic_pairing_common_resampling_and_no_patient_inventory(synthetic_dicoms):
    folder, m, p = synthetic_dicoms
    inventory = inspect_series(folder)
    assert len(inventory) == 2 and all(r["frames"] == 4 for r in inventory)
    assert "Synthetic" not in str(inventory) and "Patient" not in str(inventory)
    data = prepare_dicom(folder, m, p, CALIBRATION, 1.)
    assert data["phase01"].shape == data["magnitude"].shape == (32, 96, 96)
    assert data["phase01"][0, 0, 0] == pytest.approx(.25)
    assert data["phase01"][8, 0, 0] == pytest.approx(.275)
    assert np.array_equal(data["magnitude"], 2*data["phase01"])


def test_temporal_position_is_explicit_and_complete(synthetic_dicoms):
    folder, m, p = synthetic_dicoms
    data = prepare_dicom(folder, m, p, CALIBRATION, 1., timing="temporal_position")
    assert data["phase01"].shape[0] == 32
    a = read_series(folder, m, "temporal_position"); b = read_series(folder, p, "temporal_position")
    original = a[1].time
    a[1].time = next(frame for frame in b if frame.time == original).time = 9
    with pytest.raises(ValueError, match="contiguous"): pair_frames(a, b, "temporal_position", 1.)


@pytest.mark.parametrize("field,value,match", [
    ("position", np.array([0, 0, 1.]), "displaced"),
    ("spacing", np.array([.6, .5]), "spaced"),
    ("orientation", np.array([0, 1, 0, 1, 0, 0.]), "reoriented"),
    ("reference_uid", "different", "frame of reference"),
    ("study_uid", "different", "same study"),
])
def test_geometry_and_identity_mismatch_fail_closed(synthetic_dicoms, field, value, match):
    folder, m, p = synthetic_dicoms; a = read_series(folder, m); b = read_series(folder, p)
    setattr(b[0], field, value)
    with pytest.raises(ValueError, match=match): pair_frames(a, b)


def test_duplicate_and_missing_time_correspondence_rejected(synthetic_dicoms):
    folder, m, p = synthetic_dicoms; a = read_series(folder, m); b = read_series(folder, p)
    b[0].time += 12
    with pytest.raises(ValueError, match="correspondence"): pair_frames(a, b)
    a[0].time = a[1].time
    with pytest.raises(ValueError, match="duplicate"): pair_frames(a, b)


def test_explicit_rescale_applied_once_and_unsupported_vendor_not_guessed(synthetic_dicoms):
    folder, _, p = synthetic_dicoms; frames = read_series(folder, p)
    frame = min(frames, key=lambda f: f.time); frame.slope = 2.; frame.intercept = -100.
    raw = affine_values([frame], {"value_source": "stored", "scale": .00025, "offset": 0}, phase=True)
    scaled = affine_values([frame], {"value_source": "dicom_rescaled", "scale": .00025, "offset": 0}, phase=True)
    assert raw[0, 0, 0] == pytest.approx(.25)
    assert scaled[0, 0, 0] == pytest.approx(.475)
    with pytest.raises(ValueError, match="unsupported value source"):
        affine_values(frames, {"value_source": "guess_vendor", "scale": 1., "offset": 0})
    with pytest.raises(ValueError, match="phase01"):
        affine_values(frames, {"value_source": "stored", "scale": 1., "offset": 0}, phase=True)


def test_component_and_missing_geometry_rejected(synthetic_dicoms):
    folder, m, p = synthetic_dicoms
    with pytest.raises(ValueError, match="wrong magnitude/phase"):
        read_series(folder, m, expected_component="phase")
    path = next(folder.glob("p_*.dcm")); d = pydicom.dcmread(path); del d.PixelSpacing; d.save_as(path)
    with pytest.raises(ValueError, match="pixel spacing"):
        prepare_dicom(folder, m, p, CALIBRATION, 1.)


def test_enhanced_standard_functional_groups(tmp_path):
    study, reference, m, p = [generate_uid() for _ in range(4)]
    values = np.stack([np.full((80, 80), 1000+i*100) for i in range(4)])
    dicom_object(tmp_path/"mag.dcm", m, study, reference, "M", 0, values, enhanced=True)
    dicom_object(tmp_path/"phase.dcm", p, study, reference, "P", 0, values, enhanced=True)
    result = prepare_dicom(tmp_path, m, p, CALIBRATION, 1.)
    assert result["phase01"].shape == (32, 80, 80)
    assert result["phase01"][8, 0, 0] == pytest.approx(.275)


def test_resampling_preserves_existing32_and_period_endpoint_policy():
    p = np.random.default_rng(4).random((32, 80, 80), dtype=np.float32); m = 2*p
    a, b = periodic_resample(p, m, np.arange(32)/32, 1.)
    assert np.array_equal(a, p) and np.array_equal(b, m)
    with pytest.raises(ValueError, match="endpoint"):
        periodic_resample(p, m, np.linspace(0, 1, 32), 1.)
    with pytest.raises(ValueError, match="unique"):
        periodic_resample(p, m, np.zeros(32), 1.)

