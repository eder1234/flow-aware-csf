"""Terminal entry points; outputs remain local unless the caller shares them."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import torch

from .dicom import inspect_series, prepare_dicom
from .preprocessing import load_prepared, native_prediction
from .models import load_model, configure_inference
from .features import INPUT_MODES
from .measurements import corrected_flow_field, waveform, integrate_cycle


def _json(path):
    return json.loads(Path(path).read_text())


def _new(path, directory=False):
    path = Path(path)
    if path.exists():
        raise FileExistsError("output already exists; choose a new destination")
    if directory:
        path.mkdir(parents=True)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _weight_selection(args):
    if args.variant:
        if args.weights:
            raise ValueError("choose a manifest variant OR an explicit weight file")
        manifest_path = Path(args.manifest).resolve()
        manifest = _json(manifest_path)
        matches = [r for r in manifest["models"] if r["variant"] == args.variant and r["repetition"] == args.repetition]
        if len(matches) != 1:
            raise ValueError("variant/repetition is not uniquely present in the model manifest")
        row = matches[0]
        if args.input_mode is not None and args.input_mode != row["input_mode"]:
            raise ValueError("input-mode override disagrees with the model manifest")
        return manifest_path.parent/row["weights"], row["architecture"], row["sha256"], row["input_mode"]
    if not args.weights:
        raise ValueError("provide --weights or --variant with its manifest")
    return Path(args.weights), args.architecture, args.sha256, args.input_mode or "full"


def predict_command(args):
    prepared = load_prepared(args.prepared)
    weights, architecture, expected, input_mode = _weight_selection(args)
    configure_inference()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("requested CUDA device is unavailable")
    model = load_model(weights, architecture, args.device, expected, input_mode)
    result = native_prediction(model, prepared, args.crop, args.device)
    output = _new(args.output, directory=True)
    for key in ("probability_native", "mask_native", "probability_roi", "roi_coverage"):
        np.save(output/f"{key}.npy", result[key], allow_pickle=False)
    metadata = {"architecture": architecture, "input_mode": input_mode, "native_shape": list(prepared["phase01"].shape[1:]),
                "crop_origin_top_left": result["crop_origin"], "crop_size": [80, 80], "threshold": .5,
                "localization": "caller_selected_native_crop" if args.crop else "documented_geometric_center_NOT_automatic_anatomical_localization",
                "outside_ROI": "not evaluated; zero values are padding, see roi_coverage",
                "measurement_calibration_performed": False, "inference_precision": "FP32_without_AMP_or_TF32"}
    # No DICOM identifiers, patient details, or local source paths are echoed.
    (output/"prediction.json").write_text(json.dumps(metadata, indent=2)+"\n")
    return metadata


def measure_command(args):
    prepared = load_prepared(args.prepared)
    mask = np.load(args.mask, allow_pickle=False)
    background = np.load(args.background, allow_pickle=False)
    if mask.shape != prepared["phase01"].shape[1:] or not np.isin(mask, [0, 1]).all():
        raise ValueError("measurement mask must be binary and in native coordinates")
    if background.shape != mask.shape or not np.isin(background, [0, 1]).all() or not background.any():
        raise ValueError("provide a nonempty binary native-coordinate static-tissue background mask")
    if np.logical_and(mask, background).any():
        raise ValueError("background mask overlaps the measured CSF mask")
    spacing = np.asarray(args.pixel_spacing_mm if args.pixel_spacing_mm is not None else prepared.get("pixel_spacing_mm", []), dtype=float)
    if spacing.shape != (2,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError("provide two positive pixel spacings in mm")
    period = args.period_s if args.period_s is not None else prepared.get("period_s")
    if period is None:
        raise ValueError("provide an explicit positive cycle duration in seconds")
    field = corrected_flow_field(prepared["phase01"], background, args.velocity_scale_mm_s, float(np.prod(spacing)))
    q = waveform(field, mask)
    metrics = {"area_mm2": float(mask.sum()*np.prod(spacing)), **integrate_cycle(q, float(period)),
               "velocity_scale_mm_s": args.velocity_scale_mm_s, "cycle_duration_s": float(period),
               "measurement_scope": "caller_calibrated_shared_field_and_explicit_background; not independent calibration validation"}
    output = _new(args.output, directory=True)
    np.save(output/"waveform_mL_s.npy", q, allow_pickle=False)
    (output/"biomarkers.json").write_text(json.dumps(metrics, indent=2, allow_nan=False)+"\n")
    return metrics


def parser():
    p = argparse.ArgumentParser(prog="flow-aware-csf", description="Research cervical PC-MRI segmentation with explicit preparation.")
    sub = p.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser("inspect-dicom", help="inventory local MR series without patient names or dates")
    inspect.add_argument("directory", type=Path)
    prepare = sub.add_parser("prepare-dicom", help="validate paired single-slice series and prepare32 common cardiac samples")
    prepare.add_argument("directory", type=Path)
    prepare.add_argument("--magnitude-series", required=True)
    prepare.add_argument("--phase-series", required=True)
    prepare.add_argument("--calibration", type=Path, required=True)
    prepare.add_argument("--period-s", type=float, required=True)
    prepare.add_argument("--timing", choices=("trigger_time", "temporal_position"), default="trigger_time")
    prepare.add_argument("--allow-unlabeled-components", action="store_true", help="explicitly confirm a verified series role when standard component tags are absent")
    prepare.add_argument("--output", type=Path, required=True)
    predict = sub.add_parser("predict", help="FP32 segmentation of prepared NPZ; explicit native ROI or geometric center")
    predict.add_argument("--prepared", type=Path, required=True)
    predict.add_argument("--weights", type=Path)
    predict.add_argument("--architecture", choices=("conventional", "cyclic"), default="conventional")
    predict.add_argument("--input-mode", choices=INPUT_MODES, help="inferred from a selected model manifest; defaults to full for custom weights")
    predict.add_argument("--sha256")
    predict.add_argument("--variant")
    predict.add_argument("--repetition", choices=("A", "B", "C"), default="A")
    predict.add_argument("--manifest", type=Path, default=Path("model_manifest.json"))
    predict.add_argument("--crop", type=int, nargs=2, metavar=("TOP", "LEFT"))
    predict.add_argument("--device", default="cpu")
    predict.add_argument("--output", type=Path, required=True)
    measure = sub.add_parser("measure", help="optional biomarkers from explicit phase calibration, background and mask")
    measure.add_argument("--prepared", type=Path, required=True)
    measure.add_argument("--mask", type=Path, required=True)
    measure.add_argument("--background", type=Path, required=True)
    measure.add_argument("--velocity-scale-mm-s", type=float, required=True, help="signed scale multiplying (2*phase01-1); do not apply another implicit sign change")
    measure.add_argument("--pixel-spacing-mm", type=float, nargs=2)
    measure.add_argument("--period-s", type=float)
    measure.add_argument("--output", type=Path, required=True)
    train = sub.add_parser("train", help="train on a caller-owned explicit train/validation NPZ manifest")
    train.add_argument("--manifest", type=Path, required=True)
    train.add_argument("--architecture", choices=("conventional", "cyclic"), default="conventional")
    train.add_argument("--objective", choices=("dice", "normalized", "amplitude", "local_global", "threshold"), default="local_global")
    train.add_argument("--input-mode", choices=INPUT_MODES, default="full")
    train.add_argument("--epochs", type=int, default=60)
    train.add_argument("--batch-size", type=int, default=4)
    train.add_argument("--learning-rate", type=float, default=.001)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--augmentation", action="store_true")
    train.add_argument("--device", default="cpu")
    train.add_argument("--output", type=Path, required=True)
    evaluate = sub.add_parser("evaluate", help="evaluate on an explicit caller-owned partition")
    evaluate.add_argument("--manifest", type=Path, required=True)
    evaluate.add_argument("--weights", type=Path, required=True)
    evaluate.add_argument("--architecture", choices=("conventional", "cyclic"), default="conventional")
    evaluate.add_argument("--input-mode", choices=INPUT_MODES, default="full")
    evaluate.add_argument("--partition", choices=("train", "validation", "test"), default="test")
    evaluate.add_argument("--device", default="cpu")
    evaluate.add_argument("--output", type=Path, required=True)
    return p


def main(argv=None):
    p = parser(); args = p.parse_args(argv)
    try:
        if args.command == "inspect-dicom":
            result = inspect_series(args.directory)
        elif args.command == "prepare-dicom":
            data = prepare_dicom(args.directory, args.magnitude_series, args.phase_series, _json(args.calibration), args.period_s, args.timing, args.allow_unlabeled_components)
            output = _new(args.output)
            with output.open("xb") as stream: np.savez_compressed(stream, **data)
            result = {"paired_frames": 32, "native_shape": list(data["phase01"].shape[1:]),
                      "resampling": "common periodic-linear operator; first matched frame origin; endpoint excluded",
                      "phase_calibration": "explicit caller-reviewed affine; no vendor guessing"}
        elif args.command == "predict": result = predict_command(args)
        elif args.command == "measure": result = measure_command(args)
        elif args.command == "train":
            from .training import train
            result = train(args.manifest, args.output, args.architecture, args.objective, args.epochs, args.batch_size, args.learning_rate, args.seed, args.device, args.augmentation, args.input_mode)
        else:
            from .training import evaluate
            result = evaluate(args.manifest, args.weights, args.output, args.architecture, args.partition, args.device, args.input_mode)
    except (ValueError, RuntimeError, FileNotFoundError, FileExistsError, KeyError) as exc:
        p.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
