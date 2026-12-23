"""Reported losses on user-provided masks and a common physical flow field.

Input normalization is separate; field units are mL/s per pixel.
"""
from __future__ import annotations
import math
from numbers import Integral, Real
from collections.abc import Mapping
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn import functional
GRIDS=(1,2,4)
FRAMES=32
SCALE_ANCHOR_RTOL=1e-6

class WaveformLoss(nn.Module):
    """Four matched objectives; returns (scalar loss, detached diagnostic parts)."""

    MODES = frozenset({"spatial", "shape", "amplitude", "combined"})
    VARIANCE_FLOOR = 1e-12

    def __init__(
        self,
        mode: str,
        q_scale: float,
        shape_weight: float = 0.03,
        amplitude_weight: float = 0.1,
        normalized_mse_weight: float = 0.0,
        bce_weight: float = 0.0,
        warmup_epochs: int = 10,
    ):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {sorted(self.MODES)}")
        self.mode = mode
        self.q_scale = self._coefficient("q_scale", q_scale, positive=True)
        for name, value in (
            ("shape_weight", shape_weight),
            ("amplitude_weight", amplitude_weight),
            ("normalized_mse_weight", normalized_mse_weight),
            ("bce_weight", bce_weight),
        ):
            setattr(self, name, self._coefficient(name, value))
        if isinstance(warmup_epochs, bool) or not isinstance(warmup_epochs, Integral) or warmup_epochs < 0:
            raise ValueError("warmup_epochs must be a nonnegative integer")
        self.warmup_epochs = int(warmup_epochs)

    @staticmethod
    def _coefficient(name, value, positive=False):
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
            raise ValueError(f"{name} must be a finite real number")
        value = float(value)
        if value < 0 or (positive and value <= 0):
            raise ValueError(f"{name} must be {'positive' if positive else 'nonnegative'}")
        limits = torch.finfo(torch.float32)
        if value > limits.max or (positive and value < limits.tiny):
            raise ValueError(f"{name} must be representable as a normal FP32 value")
        return value

    @staticmethod
    def _finite(name, value):
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"{name} contains nonfinite values or overflows FP32")

    def _validate(self, logits, reference_mask, flow_field, epoch):
        if isinstance(epoch, bool) or not isinstance(epoch, Integral) or epoch < 1:
            raise ValueError("epoch must be a positive integer")
        for name, value in (("logits", logits), ("reference_mask", reference_mask), ("flow_field", flow_field)):
            if not isinstance(value, torch.Tensor):
                raise ValueError(f"{name} must be a torch.Tensor")
            if value.device != logits.device:
                raise ValueError("all inputs must be on the same device")
        if not logits.is_floating_point() or not flow_field.is_floating_point():
            raise ValueError("logits and flow_field must be floating-point tensors")
        if logits.ndim != 4 or logits.shape[1] != 1 or any(n == 0 for n in logits.shape):
            raise ValueError("logits must have nonempty shape (B, 1, H, W)")
        if reference_mask.shape != logits.shape:
            raise ValueError("reference_mask must have the same (B, 1, H, W) shape as logits")
        if flow_field.ndim != 4 or flow_field.shape[1] < 2 or (flow_field.shape[0], *flow_field.shape[2:]) != (logits.shape[0], *logits.shape[2:]):
            raise ValueError("flow_field must have shape (B, T>=2, H, W) matching logits")
        if reference_mask.is_complex():
            raise ValueError("reference_mask must be binary, not complex")
        if not bool(((reference_mask == 0) | (reference_mask == 1)).all()):
            raise ValueError("reference_mask must contain only binary 0/1 values")

    def _standardize(self, q):
        # A shared scale makes the near-flat policy relative to the training RMS.
        scaled = q / self.q_scale
        self._finite("scaled waveform", scaled)
        centered = scaled - scaled.mean(dim=1, keepdim=True)
        variance = centered.square().mean(dim=1, keepdim=True)
        self._finite("waveform variance", variance)
        z = centered / variance.clamp_min(self.VARIANCE_FLOOR).sqrt()
        return z, variance[:, 0] > self.VARIANCE_FLOOR

    def forward(self, logits, reference_mask, flow_field, epoch=1):
        self._validate(logits, reference_mask, flow_field, epoch)
        # Explicit FP32 conversion and disabled autocast protect waveform sums.
        with torch.autocast(device_type=logits.device.type, enabled=False):
            logits, mask, field = logits.float(), reference_mask.float(), flow_field.float()
            for name, value in (("logits", logits), ("reference_mask", mask), ("flow_field", field)):
                self._finite(name, value)
            probs = torch.sigmoid(logits)
            dims = (1, 2, 3)
            dice = 1 - ((2 * (probs * mask).sum(dim=dims) + 1e-5) /
                        ((probs + mask).sum(dim=dims) + 1e-5)).mean()
            zero = logits.new_zeros(())
            bce = F.binary_cross_entropy_with_logits(logits, mask) if self.bce_weight else zero
            spatial = dice + self.bce_weight * bce

            q_pred = (field * probs).sum(dim=(2, 3))
            q_reference = (field * mask).sum(dim=(2, 3))
            self._finite("predicted waveform", q_pred)
            self._finite("reference waveform", q_reference)
            factor = min(1.0, (int(epoch) - 1) / self.warmup_epochs) if self.warmup_epochs else 1.0
            shape_weight = factor * self.shape_weight if self.mode in {"shape", "combined"} else 0.0
            amplitude_weight = factor * self.amplitude_weight if self.mode in {"amplitude", "combined"} else 0.0
            shape = normalized_mse = amplitude = absolute_correlation = defined_fraction = zero
            if shape_weight:
                zp, pred_defined = self._standardize(q_pred)
                zr, reference_defined = self._standardize(q_reference)
                defined = pred_defined & reference_defined
                correlation = (zp * zr).mean(dim=1).clamp(-1.0, 1.0)
                correlation = torch.where(defined, correlation, torch.zeros_like(correlation))
                absolute_correlation = correlation.abs().mean()
                defined_fraction = defined.float().mean()
                shape = 1 - absolute_correlation
                if self.normalized_mse_weight:
                    normalized_mse = F.mse_loss(zp, zr)
            if amplitude_weight:
                residual = (q_pred - q_reference) / self.q_scale
                self._finite("scaled amplitude residual", residual)
                amplitude = residual.square().mean()
            total = spatial + shape_weight * (shape + self.normalized_mse_weight * normalized_mse) + amplitude_weight * amplitude
            self._finite("total loss", total)
            parts = {
                "total": total, "spatial": spatial, "dice": dice, "bce": bce,
                "shape": shape, "normalized_mse": normalized_mse, "amplitude": amplitude,
                "absolute_correlation": absolute_correlation, "shape_defined_fraction": defined_fraction,
                "shape_evaluated": logits.new_tensor(bool(shape_weight)),
                "amplitude_evaluated": logits.new_tensor(bool(amplitude_weight)),
                "normalized_mse_evaluated": logits.new_tensor(bool(shape_weight and self.normalized_mse_weight)),
                "warmup_factor": logits.new_tensor(factor), "shape_weight": logits.new_tensor(shape_weight),
                "amplitude_weight": logits.new_tensor(amplitude_weight),
                "q_pred": q_pred, "q_reference": q_reference,
            }
            return total, {key: value.detach() for key, value in parts.items()}

def _positive_scale(name, value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a positive finite real number")
    value = float(value)
    limits = torch.finfo(torch.float32)
    if not math.isfinite(value) or not limits.tiny <= value <= limits.max:
        raise ValueError(f"{name} must be a positive normal FP32-representable number")
    return value

def _finite(name, value):
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} contains nonfinite values or overflows FP32")

def _patch_waveforms(field, weights, grid):
    """Return B,T,g*g disjoint-patch sums; no resampling or spatial padding."""
    batch, frames, height, width = field.shape
    weighted = field * weights
    if grid == 1:
        # Preserve the reduction order of the frozen amplitude implementation.
        return weighted.sum(dim=(2, 3)).unsqueeze(-1)
    return weighted.reshape(batch, frames, grid, height // grid,
                            grid, width // grid).sum(dim=(3, 5)).flatten(2)

class CandidateLoss(nn.Module):
    """Return (FP32 scalar loss, detached tensor diagnostics), on input device.

    Inputs are logits/mask (B,1,H,W), field (B,32,H,W), with positive H and W
    divisible by four. The study uses H=W=80; smaller divisible test geometries
    are permitted for analytical verification. ``regional_scales`` has exactly
    keys 1,2,4 (or their JSON string forms), with positive fixed RMS values.

    Diagnostic ``flow`` is unweighted; ``global`` is the global MSE or Huber
    component; ``local`` is (H_2+H_4)/2. Thus local_global flow is
    0.5*global+0.5*local. Flow penalties are not evaluated during zero warm-up
    or in dice mode. Waveform diagnostics are always evaluated and validated.
    """

    MODES = frozenset({"dice", "amplitude", "local_global", "threshold"})

    def __init__(self, mode, q_scale, regional_scales):
        super().__init__()
        if not isinstance(mode, str) or mode not in self.MODES:
            raise ValueError(f"mode must be one of {sorted(self.MODES)}")
        self.mode = mode
        self.q_scale = _positive_scale("q_scale", q_scale)
        if not isinstance(regional_scales, Mapping):
            raise ValueError("regional_scales must map grids 1,2,4 to fixed training RMS values")
        scales = {}
        for key, value in regional_scales.items():
            if isinstance(key, bool) or key not in (*GRIDS, "1", "2", "4"):
                raise ValueError("regional_scales must have exactly grids 1,2,4")
            grid = int(key)
            if grid in scales:
                raise ValueError("regional_scales contains duplicate grid keys")
            scales[grid] = _positive_scale(f"regional_scales[{grid}]", value)
        if set(scales) != set(GRIDS):
            raise ValueError("regional_scales must have exactly grids 1,2,4")
        if not math.isclose(scales[1], self.q_scale, rel_tol=SCALE_ANCHOR_RTOL, abs_tol=0):
            raise ValueError("regional_scales[1] must agree with the shared q_scale")
        # Prepared training fields are FP32 while the sealed global scale was
        # computed from FP64 fields. Anchor the global loss to the sealed value.
        scales[1] = self.q_scale
        self.regional_scales = scales

    @staticmethod
    def _validate(logits, mask, field, epoch):
        if isinstance(epoch, bool) or not isinstance(epoch, Integral) or epoch < 1:
            raise ValueError("epoch must be a positive integer")
        for name, value in (("logits", logits), ("mask", mask), ("field", field)):
            if not isinstance(value, torch.Tensor):
                raise ValueError(f"{name} must be a torch.Tensor")
        if any(value.device != logits.device for value in (mask, field)):
            raise ValueError("logits, mask and field must be on the same device")
        if not logits.is_floating_point() or not field.is_floating_point():
            raise ValueError("logits and field must be real floating-point tensors")
        if logits.ndim != 4 or logits.shape[1] != 1 or any(n == 0 for n in logits.shape):
            raise ValueError("logits must have nonempty shape (B,1,H,W)")
        if mask.shape != logits.shape or mask.is_complex():
            raise ValueError("mask must have matching real binary shape (B,1,H,W)")
        if field.ndim != 4 or field.shape != (logits.shape[0], FRAMES, *logits.shape[2:]):
            raise ValueError("field must have matching shape (B,32,H,W)")
        if any(n % 4 for n in logits.shape[2:]):
            raise ValueError("spatial dimensions must be divisible by four")
        if not bool(((mask == 0) | (mask == 1)).all()):
            raise ValueError("mask must contain only binary 0/1 values")

    def forward(self, logits, mask, field, epoch=1):
        self._validate(logits, mask, field, epoch)
        with torch.autocast(device_type=logits.device.type, enabled=False):
            logits = logits.float()
            mask, field = mask.detach().float(), field.detach().float()
            for name, value in (("logits", logits), ("mask", mask), ("field", field)):
                _finite(name, value)
            probs = torch.sigmoid(logits)
            dims = (1, 2, 3)
            dice = 1 - ((2 * (probs * mask).sum(dim=dims) + 1e-5) /
                        ((probs + mask).sum(dim=dims) + 1e-5)).mean()
            warmup = min(1.0, (int(epoch) - 1) / 10)
            temperature = (1.0 - 0.75 * min(1.0, max(0.0, (int(epoch) - 10) / 20))
                           if self.mode == "threshold" else 1.0)
            flow_probs = torch.sigmoid(logits / temperature) if temperature != 1.0 else probs
            qpred = _patch_waveforms(field, flow_probs, 1).squeeze(-1)
            qref = _patch_waveforms(field, mask, 1).squeeze(-1)
            _finite("predicted waveform", qpred)
            _finite("reference waveform", qref)
            zero = logits.new_zeros(())
            flow = global_loss = local_loss = zero
            grid_losses = {grid: zero for grid in GRIDS}
            evaluated = self.mode != "dice" and warmup > 0
            if evaluated:
                residual = (qpred - qref) / self.q_scale
                _finite("normalized global residual", residual)
                if self.mode == "local_global":
                    global_loss = functional.huber_loss(residual, torch.zeros_like(residual),
                                                        reduction="mean", delta=1.0)
                    grid_losses[1] = global_loss
                    for grid in (2, 4):
                        pred = _patch_waveforms(field, flow_probs, grid)
                        ref = _patch_waveforms(field, mask, grid)
                        residual = (pred - ref) / self.regional_scales[grid]
                        _finite(f"normalized grid-{grid} residual", residual)
                        grid_losses[grid] = functional.huber_loss(
                            residual, torch.zeros_like(residual), reduction="mean", delta=1.0)
                    local_loss = (grid_losses[2] + grid_losses[4]) / 2
                    flow = 0.5 * global_loss + 0.5 * local_loss
                else:
                    global_loss = residual.square().mean()
                    grid_losses[1] = global_loss
                    flow = global_loss
            weight = 0.1 * warmup if self.mode != "dice" else 0.0
            total = dice + weight * flow
            _finite("total loss", total)
            parts = {
                "total": total, "spatial": dice, "dice": dice,
                "flow": flow, "global": global_loss, "local": local_loss,
                "temperature": logits.new_tensor(temperature),
                "warmup": logits.new_tensor(warmup),
                "warmup_factor": logits.new_tensor(warmup),
                "flow_weight": logits.new_tensor(weight),
                "flow_evaluated": logits.new_tensor(evaluated),
                "qpred": qpred, "qref": qref,
                "q_pred": qpred, "q_reference": qref,
                **{f"flow_g{grid}": value for grid, value in grid_losses.items()},
            }
            return total, {key: value.detach() for key, value in parts.items()}

def make_loss(objective, q_scale=1.0, regional_scales=None):
    """Construct an objective without loading any participant information."""
    if objective == "normalized":
        return WaveformLoss("shape", q_scale=q_scale)
    if objective not in CandidateLoss.MODES:
        raise ValueError("objective must be dice, normalized, amplitude, local_global or threshold")
    return CandidateLoss(objective, q_scale, regional_scales or {1:q_scale,2:q_scale,4:q_scale})
