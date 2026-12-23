import json
from pathlib import Path
import numpy as np
import pytest
import torch
from flowaware_csf.cli import main
from flowaware_csf.models import SegmentationModel
from flowaware_csf.measurements import corrected_flow_field, waveform, integrate_cycle
from flowaware_csf.training import manifest_records, prepared_training_case, training_scales


def test_signed_shared_field_and_total_not_half_volume():
    t = np.arange(32)*2*np.pi/32
    phase = np.full((32, 80, 80), .5, dtype=np.float32)
    phase[:, 40, 40] += (.1*np.sin(t)).astype(np.float32)
    background = np.zeros((80, 80), dtype=np.uint8); background[0, 0] = 1
    mask = np.zeros_like(background); mask[40, 40] = 1
    field = corrected_flow_field(phase, background, 100., .25)
    q = waveform(field, mask)
    assert np.allclose(q, .005*np.sin(t), atol=2e-9)
    values = integrate_cycle(q, 1.)
    assert values["stroke_volume_mL"] == pytest.approx(.005*2/np.pi, rel=5e-5)
    assert values["half_oscillatory_volume_mL"] == values["stroke_volume_mL"]/2
    assert abs(values["net_volume_mL"]) < 1e-9
    negative = waveform(corrected_flow_field(phase, background, -100., .25), mask)
    assert np.array_equal(negative, -q)


def test_synthetic_dicom_to_prepared_prediction_and_measurement_cli(synthetic_dicoms, tmp_path, capsys):
    directory, m, p = synthetic_dicoms
    calibration = tmp_path/"calibration.json"
    calibration.write_text(json.dumps({"phase":{"value_source":"stored","scale":.00025,"offset":0},
                                       "magnitude":{"value_source":"stored","scale":.0005,"offset":0}}))
    prepared = tmp_path/"prepared.npz"
    main(["prepare-dicom", str(directory), "--magnitude-series", m, "--phase-series", p,
          "--calibration", str(calibration), "--period-s", "1", "--output", str(prepared)])
    model = SegmentationModel().eval()
    with torch.no_grad():model.backbone.outc.weight.zero_(); model.backbone.outc.bias.fill_(-2.)
    weights = tmp_path/"synthetic_weights.pt"; torch.save(dict(model.state_dict()), weights)
    output = tmp_path/"prediction"
    main(["predict", "--prepared", str(prepared), "--weights", str(weights), "--output", str(output)])
    assert not np.load(output/"mask_native.npy").any()
    assert np.load(output/"roi_coverage.npy").sum() == 6400
    metadata = json.loads((output/"prediction.json").read_text())
    assert metadata["crop_origin_top_left"] == [8, 8]
    assert "Synthetic" not in str(metadata) and "UID" not in str(metadata)
    bg = np.zeros((96, 96), dtype=np.uint8); bg[0, 0] = 1
    bgfile = tmp_path/"background.npy"; np.save(bgfile, bg)
    measured = tmp_path/"measurements"
    main(["measure", "--prepared", str(prepared), "--mask", str(output/"mask_native.npy"), "--background", str(bgfile),
          "--velocity-scale-mm-s", "40", "--output", str(measured)])
    assert json.loads((measured/"biomarkers.json").read_text())["stroke_volume_mL"] == 0
    assert "PatientName" not in capsys.readouterr().out


def test_manifest_rejects_duplicate_file_across_partitions(tmp_path):
    path = tmp_path/"manifest.json"
    path.write_text(json.dumps([{"path":"same.npz","partition":"train"},{"path":"same.npz","partition":"validation"}]))
    with pytest.raises(ValueError, match="multiple partitions"):manifest_records(path, ("train", "validation"))


def test_training_masks_must_be_contained_and_scales_only_use_supplied_training_cases(tmp_path):
    phase = np.full((32, 96, 96), .5, dtype=np.float32); mag = phase.copy()
    mask = np.zeros((96, 96), dtype=np.uint8); mask[40:48, 40:48] = 1
    field = np.ones_like(phase, dtype=np.float64)*.01
    path = tmp_path/"sample.npz"; np.savez(path, phase01=phase, magnitude=mag, mask=mask, flow_field=field)
    case = prepared_training_case({"path":path}, True)
    scales = training_scales([case])
    assert scales[1] == pytest.approx(.64, rel=1e-6)
    assert all(value > 0 for value in scales.values())
    mask[0, 0] = 1; np.savez(path, phase01=phase, magnitude=mag, mask=mask, flow_field=field)
    with pytest.raises(ValueError, match="complete reference"):prepared_training_case({"path":path}, True)


def test_manifest_variant_infers_input_mode_and_rejects_conflicting_override(tmp_path):
    phase = np.random.default_rng(1).random((32, 80, 80), dtype=np.float32)
    prepared = tmp_path/"input.npz"; np.savez(prepared, phase01=phase, magnitude=phase)
    weights = tmp_path/"weights.pt"; torch.save(dict(SegmentationModel("conventional", "std").state_dict()), weights)
    from flowaware_csf.models import sha256
    manifest = tmp_path/"model_manifest.json"
    manifest.write_text(json.dumps({"models":[{"variant":"conventional_std_dice","repetition":"A","architecture":"conventional",
                                               "input_mode":"std","weights":weights.name,"sha256":sha256(weights)}]}))
    args = ["predict","--prepared",str(prepared),"--manifest",str(manifest),"--variant","conventional_std_dice","--output",str(tmp_path/"out")]
    main(args)
    assert json.loads((tmp_path/"out/prediction.json").read_text())["input_mode"] == "std"
    with pytest.raises(SystemExit):main(args[:-1]+[str(tmp_path/"other"),"--input-mode","full"])


def user_training_data(tmp_path):
    rng = np.random.default_rng(4); phase = rng.random((32, 80, 80), dtype=np.float32)
    mask = np.zeros((80, 80), dtype=np.uint8); mask[30:50, 30:50] = 1
    field = np.ones_like(phase)*.01
    for name in ("train", "validation"):
        np.savez(tmp_path/f"{name}.npz", phase01=phase, magnitude=phase, mask=mask, flow_field=field)
    manifest = tmp_path/"dataset.json"
    manifest.write_text(json.dumps([{"path":"train.npz","partition":"train"},{"path":"validation.npz","partition":"validation"}]))
    return manifest


def test_synthetic_one_epoch_training_writes_loadable_tensor_only_checkpoint(tmp_path):
    from flowaware_csf.training import train
    from flowaware_csf.models import load_model
    manifest = user_training_data(tmp_path); output = tmp_path/"fit"
    train(manifest, output, epochs=1, batch_size=1, objective="dice", input_mode="std")
    model = load_model(output/"best_model.pt", input_mode="std")
    assert model.in_channels == 1
    assert (output/"history.csv").is_file()
    assert "dataset.json" not in (output/"config.json").read_text()


def test_complex_physical_field_rejected_before_float_conversion(tmp_path):
    phase = np.full((32, 80, 80), .5, dtype=np.float32)
    mask = np.ones((80, 80), dtype=np.uint8)
    path = tmp_path/"complex.npz"
    np.savez(path, phase01=phase, magnitude=phase, mask=mask, flow_field=np.ones_like(phase, dtype=np.complex64)*(1+1j))
    with pytest.raises(ValueError, match="must be real"):
        prepared_training_case({"path":path}, True)


def test_nonfinite_gradients_fail_before_checkpoint_export(tmp_path, monkeypatch):
    import flowaware_csf.training as training
    class BadGradient(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):return x.clone()
        @staticmethod
        def backward(ctx, grad):return torch.full_like(grad, float("inf"))
    class BadLoss:
        def __call__(self, logits, mask, field, epoch):return BadGradient.apply(logits).mean(), {}
    monkeypatch.setattr(training, "make_loss", lambda *args: BadLoss())
    manifest = user_training_data(tmp_path); output = tmp_path/"badfit"
    with pytest.raises(ValueError, match="gradient is nonfinite"):
        training.train(manifest, output, epochs=1, batch_size=1, objective="dice", input_mode="std")
    assert not (output/"best_model.pt").exists()
