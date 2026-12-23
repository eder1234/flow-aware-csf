"""One shared physical measurement operator; total SV is integral |Q|.

There is no learned calibration, waveform alignment or automatic reference
selection. Units depend on caller-provided calibration and cycle duration.
"""
from __future__ import annotations
from numbers import Integral
import numpy as np
from scipy.integrate import trapezoid
from scipy.interpolate import CubicSpline

def _real_array(value, name: str, ndim: int) -> np.ndarray:
    raw = np.asarray(value)
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must be real-valued")
    try:
        result = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain real numbers") from exc
    if result.ndim != ndim or any(size == 0 for size in result.shape):
        raise ValueError(f"{name} must be a nonempty {ndim}-D array")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain only finite values")
    return result

def _scalar(value, name: str, *, positive: bool = False) -> float:
    if np.ndim(value) != 0 or isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite scalar")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite scalar") from exc
    if not np.isfinite(result) or (positive and result <= 0):
        qualifier = "positive and finite" if positive else "finite"
        raise ValueError(f"{name} must be {qualifier}")
    return result

def _binary_mask(value, name: str) -> np.ndarray:
    result = _real_array(value, name, 2)
    if not np.isin(result, (0.0, 1.0)).all():
        raise ValueError(f"{name} must contain only binary 0/1 values")
    return result.astype(bool)

def corrected_flow_field(
    phase01,
    background_mask,
    velocity_scale_mm_s: float,
    pixel_area_mm2: float,
) -> np.ndarray:
    """Convert explicit phase01 and signed velocity scale to mL/s per pixel.

    The fixed phase01-to-signed conversion occurs in FP32, followed by
    full-field background subtraction and physical arithmetic in FP64.
    Background selection and signed calibration are caller responsibilities.
    No vendor scaling, sign, clock or ROI is inferred from the images.
    """
    phase = _real_array(phase01, "phase01", 3)
    if np.any(phase < -1e-6) or np.any(phase > 1 + 1e-6):
        raise ValueError("phase01 must be stored in the [0, 1] range")
    reference = _binary_mask(background_mask, "background_mask")
    if reference.shape != phase.shape[1:]:
        raise ValueError("background_mask must match the phase spatial shape")
    if not reference.any():
        raise ValueError("background_mask must contain at least one pixel")
    velocity_scale = _scalar(velocity_scale_mm_s, "velocity_scale_mm_s")
    if velocity_scale == 0:
        raise ValueError("velocity_scale_mm_s must be nonzero")
    pixel_area = _scalar(pixel_area_mm2, "pixel_area_mm2", positive=True)
    signed32 = phase.astype(np.float32) * np.float32(2) - np.float32(1)
    signed64 = signed32.astype(np.float64)
    background = signed64[:, reference].mean(axis=1)
    field = (signed64 - background[:, None, None]) * velocity_scale * pixel_area / 1000.0
    if not np.isfinite(field).all():
        raise ValueError("flow conversion produced nonfinite values")
    return field

def waveform(field, mask) -> np.ndarray:
    """Sum per-pixel flow under a hard or soft [0, 1] mask.

    Empty predictions produce a genuine finite zero waveform and are retained.
    """
    values = _real_array(field, "field", 3)
    weights = _real_array(mask, "mask", 2)
    if weights.shape != values.shape[1:]:
        raise ValueError("mask must match the flow field spatial shape")
    if np.any(weights < 0) or np.any(weights > 1):
        raise ValueError("mask weights must lie in [0, 1]")
    result = np.sum(values * weights[None, :, :], axis=(1, 2), dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError("waveform summation produced nonfinite values")
    return result

def integrate_cycle(q_mL_s, period_s: float, oversample: int = 10) -> dict[str, float]:
    """Integrate a complete cycle; native samples occur at k*T/N, not at T.

    Append the first flow value at T and use a periodic cubic spline.  At the
    default 10x resolution, 32 native frames give 320 intervals/321 points.
    Trapezoidal integration over those equal closed endpoints equals the Eq. (5)
    rectangular sum over the 320 unique interpolated samples, with dt=T/320.
    Peak-to-peak amplitude is deliberately measured on the native waveform.
    """
    q = _real_array(q_mL_s, "q_mL_s", 1)
    if q.size < 3:
        raise ValueError("q_mL_s must contain at least three cardiac samples")
    period = _scalar(period_s, "period_s", positive=True)
    if isinstance(oversample, (bool, np.bool_)) or not isinstance(oversample, Integral) or oversample < 1:
        raise ValueError("oversample must be a positive integer")
    native_t = np.arange(q.size, dtype=np.float64) * (period / q.size)
    closed_t = np.r_[native_t, period]
    closed_q = np.r_[q, q[0]]
    dense_t = np.linspace(0.0, period, q.size * int(oversample) + 1)
    dense_q = CubicSpline(closed_t, closed_q, bc_type="periodic")(dense_t)
    positive = float(trapezoid(np.maximum(dense_q, 0), dense_t))
    negative = float(trapezoid(np.maximum(-dense_q, 0), dense_t))
    total = positive + negative
    result = {
        "stroke_volume_mL": total,
        "positive_volume_mL": positive,
        "negative_volume_mL": negative,
        "half_oscillatory_volume_mL": total / 2.0,
        "net_volume_mL": positive - negative,
        "peak_to_peak_mL_s": float(np.ptp(q)),
    }
    if not all(np.isfinite(value) for value in result.values()):
        raise ValueError("cycle integration produced nonfinite values")
    return result

def _signed_zero_lag_r(predicted: np.ndarray, reference: np.ndarray) -> float | None:
    # Scale before centering to avoid under/overflow without changing Pearson r.
    scale_p = float(np.max(np.abs(predicted)))
    scale_r = float(np.max(np.abs(reference)))
    if scale_p == 0 or scale_r == 0:
        return None
    p = predicted / scale_p
    r = reference / scale_r
    p = p - p.mean()
    r = r - r.mean()
    norm_p, norm_r = float(np.linalg.norm(p)), float(np.linalg.norm(r))
    if norm_p == 0 or norm_r == 0:
        return None
    value = np.dot(p / norm_p, r / norm_r)
    return float(np.clip(value, -1.0, 1.0))

def measurement_errors(q_pred, q_ref, period_s: float) -> dict[str, float | None]:
    """Paired errors without waveform rescaling, sign reversal, or lag search.

    Relative volume error is signed (prediction-reference)/reference.  It and
    Pearson correlation use None when undefined, so JSON consumers can retain
    explicit missingness rather than silently deleting a failed prediction.
    """
    predicted = _real_array(q_pred, "q_pred", 1)
    reference = _real_array(q_ref, "q_ref", 1)
    if predicted.shape != reference.shape:
        raise ValueError("q_pred and q_ref must have the same native sample shape")
    predicted_values = integrate_cycle(predicted, period_s)
    reference_values = integrate_cycle(reference, period_s)
    difference = predicted - reference
    scale = float(np.max(np.abs(difference)))
    rmse = float(scale * np.sqrt(np.mean((difference / scale) ** 2))) if scale else 0.0
    predicted_volume = predicted_values["stroke_volume_mL"]
    reference_volume = reference_values["stroke_volume_mL"]
    volume_error = predicted_volume - reference_volume
    return {
        "signed_zero_lag_r": _signed_zero_lag_r(predicted, reference),
        "raw_waveform_rmse_mL_s": rmse,
        "reference_stroke_volume_mL": reference_volume,
        "predicted_stroke_volume_mL": predicted_volume,
        "stroke_volume_signed_error_mL": volume_error,
        "stroke_volume_absolute_error_mL": abs(volume_error),
        "stroke_volume_relative_error": volume_error / reference_volume if reference_volume > 0 else None,
    }

def segmentation_metrics(pred, ref, pixel_area_mm2: float) -> dict[str, float | int | None]:
    """Hard-mask geometry against a nonempty manual/expert reference, not truth."""
    prediction = _binary_mask(pred, "pred")
    reference = _binary_mask(ref, "ref")
    if prediction.shape != reference.shape:
        raise ValueError("pred and ref must have the same spatial shape")
    n_ref = int(reference.sum())
    if n_ref == 0:
        raise ValueError("ref must contain at least one pixel")
    pixel_area = _scalar(pixel_area_mm2, "pixel_area_mm2", positive=True)
    n_pred = int(prediction.sum())
    intersection = int(np.logical_and(prediction, reference).sum())
    union = int(np.logical_or(prediction, reference).sum())
    signed_area_error = (n_pred - n_ref) * pixel_area
    return {
        "dice": 2.0 * intersection / (n_pred + n_ref),
        "iou": intersection / union,
        "sensitivity": intersection / n_ref,
        "precision": intersection / n_pred if n_pred else None,
        "predicted_pixels": n_pred,
        "reference_pixels": n_ref,
        "predicted_area_mm2": n_pred * pixel_area,
        "reference_area_mm2": n_ref * pixel_area,
        "area_signed_error_mm2": signed_area_error,
        "area_absolute_error_mm2": abs(signed_area_error),
    }
