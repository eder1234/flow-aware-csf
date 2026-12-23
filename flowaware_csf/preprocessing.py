"""Explicit paired-frame preparation and the fixed Full-input contract."""
from __future__ import annotations

import numpy as np
import torch
from .features import INPUT_MODES, feature_image, standardize


def validate_pair_arrays(phase01, magnitude, frames=32):
    phase, mag = np.asarray(phase01), np.asarray(magnitude)
    if np.iscomplexobj(phase) or np.iscomplexobj(mag) or phase.ndim != 3 or phase.shape != mag.shape:
        raise ValueError("phase01 and magnitude must be matching real T×H×W arrays")
    if frames is not None and phase.shape[0] != frames:
        raise ValueError(f"expected exactly {frames} paired frames")
    if phase.shape[0] < 3 or min(phase.shape[1:]) < 80:
        raise ValueError("at least three temporal frames and an 80×80 native ROI are required")
    if not np.isfinite(phase).all() or not np.isfinite(mag).all():
        raise ValueError("input images must be finite")
    if np.any(phase < -1e-6) or np.any(phase > 1+1e-6):
        raise ValueError("phase01 must follow the explicitly calibrated [0,1] export convention")
    return phase, mag


def crop_origin(shape, origin=None):
    if len(shape) != 2 or min(shape) < 80:
        raise ValueError("native image must contain an 80×80 ROI")
    top, left = ((int(shape[0])-80)//2, (int(shape[1])-80)//2) if origin is None else tuple(origin)
    if any(isinstance(v, bool) or int(v) != v for v in (top, left)):
        raise ValueError("crop coordinates must be integer top/left native pixels")
    top, left = int(top), int(left)
    if top < 0 or left < 0 or top+80 > shape[0] or left+80 > shape[1]:
        raise ValueError("80×80 crop is outside native image bounds")
    return top, left


def model_input(phase01, magnitude, origin=None, input_mode="full"):
    """Phase0..31 then magnitude0..31; one joint sample-SD normalization.

    No signed-phase conversion, per-frame normalization or magnitude min/max
    scaling is added. This operation matches the released training contract.
    """
    phase, mag = validate_pair_arrays(phase01, magnitude)
    top, left = crop_origin(phase.shape[1:], origin)
    if input_mode not in INPUT_MODES:
        raise ValueError("unsupported explicit input mode")
    if input_mode != "full":
        native = feature_image(phase, mag, input_mode)
        return standardize(native[:, top:top+80, left:left+80])
    # Full source modalities are cast before stacking/cropping, not by a
    # dtype conversion of the strided crop (which could make it contiguous).
    phase = np.asarray(phase, dtype=np.float32)
    mag = np.asarray(mag, dtype=np.float32)
    stack = np.concatenate((phase, mag), axis=0)
    # Preserve native crop strides for FP32 mean/SD reduction. Making this
    # crop contiguous can change reduction order and therefore model inputs.
    image = torch.from_numpy(stack[:, top:top+80, left:left+80]).float()
    mean, sd = image.mean(), image.std(correction=1)
    if not torch.isfinite(image).all() or not torch.isfinite(mean) or not torch.isfinite(sd):
        raise ValueError("input normalization overflowed FP32; review explicit intensity scaling")
    return (image-mean)/(sd+1e-8)


def periodic_resample(phase01, magnitude, times_s, period_s, frames=32):
    """One common periodic-linear time operator, first observed frame at t=0.

    The cycle endpoint is excluded. No temporal phase unwrapping is performed;
    aliased velocities must be resolved separately before this workflow.
    """
    phase, mag = validate_pair_arrays(phase01, magnitude, frames=None)
    times = np.asarray(times_s, dtype=np.float64)
    period = float(period_s)
    if times.shape != (phase.shape[0],) or not np.isfinite(times).all() or not np.isfinite(period) or period <= 0:
        raise ValueError("finite paired times and a positive explicit cycle duration are required")
    if np.any(np.diff(times) <= 0):
        raise ValueError("paired times must be strictly increasing and unique")
    relative = times-times[0]
    if relative[-1] >= period:
        raise ValueError("source samples must exclude the cycle endpoint and fit within one supplied cycle")
    target = np.arange(frames, dtype=np.float64)*(period/frames)
    if len(relative) == frames and np.allclose(relative, target, rtol=0, atol=1e-9):
        return phase.astype(np.float32), mag.astype(np.float32)
    extended = np.r_[relative, period]
    index = np.searchsorted(extended, target, side="right")-1
    index = np.clip(index, 0, len(relative)-1)
    weight = ((target-extended[index])/(extended[index+1]-extended[index]))[:, None, None]
    def interpolate(values):
        closed = np.concatenate((values, values[:1]), axis=0)
        return ((1-weight)*closed[index]+weight*closed[index+1]).astype(np.float32)
    return interpolate(phase), interpolate(mag)


def load_prepared(path):
    with np.load(path, allow_pickle=False) as archive:
        if not {"phase01", "magnitude"} <= set(archive.files):
            raise ValueError("prepared NPZ needs phase01 and magnitude arrays")
        values = {key: archive[key].copy() for key in archive.files}
    validate_pair_arrays(values["phase01"], values["magnitude"])
    if any(value.dtype.hasobject for value in values.values()):
        raise ValueError("object arrays are not supported")
    return values


def native_prediction(model, prepared, origin=None, device="cpu", input_mode=None):
    phase, mag = validate_pair_arrays(prepared["phase01"], prepared["magnitude"])
    top, left = crop_origin(phase.shape[1:], origin)
    mode = input_mode or getattr(model, "input_mode", "full")
    if hasattr(model, "input_mode") and model.input_mode != mode:
        raise ValueError("selected input mode differs from the loaded model")
    x = model_input(phase, mag, (top, left), mode).unsqueeze(0).to(device)
    with torch.inference_mode(), torch.autocast(device_type=torch.device(device).type, enabled=False):
        logits = model(x.float())
        if not torch.isfinite(logits).all():
            raise ValueError("nonfinite model output")
        probability = torch.sigmoid(logits)[0, 0].cpu().numpy()
    if probability.shape != (80, 80):
        raise ValueError("unexpected model output shape")
    native = np.zeros(phase.shape[1:], dtype=np.float32)
    coverage = np.zeros(phase.shape[1:], dtype=np.uint8)
    native[top:top+80, left:left+80] = probability
    coverage[top:top+80, left:left+80] = 1
    return {"probability_native": native, "mask_native": (native >= .5).astype(np.uint8),
            "probability_roi": probability, "roi_coverage": coverage, "crop_origin": [top, left]}
