"""Explicit single-slice MR magnitude/phase pairing; no vendor guessing.

Supports classic MR images and enhanced MR frames with standard functional
groups. Proprietary phase scaling and unsupported time/geometry encodings
are rejected, not inferred from filenames, instance numbers or image values.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pydicom
from pydicom.errors import InvalidDicomError

from .preprocessing import periodic_resample


@dataclass
class Frame:
    stored: np.ndarray
    time: float
    orientation: np.ndarray
    position: np.ndarray
    spacing: np.ndarray
    study_uid: str
    reference_uid: str
    slope: float
    intercept: float
    component: str


def _datasets(directory, pixels=False):
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError("DICOM input must be an existing directory")
    found = False
    for path in sorted(p for p in directory.rglob("*") if p.is_file()):
        try:
            data = pydicom.dcmread(path, stop_before_pixels=not pixels)
        except (InvalidDicomError, OSError):
            continue
        if str(getattr(data, "Modality", "")) != "MR":
            continue
        if not getattr(data, "SeriesInstanceUID", None):
            raise ValueError("MR object has no SeriesInstanceUID")
        found = True
        yield data
    if not found:
        raise ValueError("no standard MR DICOM objects were found")


def inspect_series(directory):
    """Local-only inventory: deliberately omit patient names/IDs/dates."""
    grouped = {}
    for data in _datasets(directory):
        uid = str(data.SeriesInstanceUID)
        entry = grouped.setdefault(uid, {"series_uid": uid, "objects": 0, "frames": 0, "image_types": set(), "matrix_shapes": set()})
        entry["objects"] += 1
        entry["frames"] += int(getattr(data, "NumberOfFrames", 1))
        entry["image_types"].add("\\".join(str(x) for x in getattr(data, "ImageType", [])))
        entry["matrix_shapes"].add((int(getattr(data, "Rows", 0)), int(getattr(data, "Columns", 0))))
    return [{**r, "image_types": sorted(r["image_types"]), "matrix_shapes": sorted(r["matrix_shapes"])} for _, r in sorted(grouped.items())]


def _group(per_frame, shared, sequence, keyword, default=None):
    for group in (per_frame, shared):
        if group is not None and hasattr(group, sequence):
            seq = getattr(group, sequence)
            if len(seq) != 1:
                raise ValueError("ambiguous DICOM functional group")
            if hasattr(seq[0], keyword):
                return getattr(seq[0], keyword)
    return default


def _component(data, per_frame, shared):
    enhanced = _group(per_frame, shared, "MRImageFrameTypeSequence", "ComplexImageComponent", getattr(data, "ComplexImageComponent", ""))
    text = str(enhanced).upper()
    if text in ("MAGNITUDE", "PHASE"):
        return text.lower()
    tokens = {str(x).upper() for x in getattr(data, "ImageType", [])}
    if tokens & {"P", "PHASE"}:
        return "phase"
    if tokens & {"M", "MAGNITUDE"}:
        return "magnitude"
    return "unknown"


def read_series(directory, series_uid, timing="trigger_time", allow_unlabeled=False, expected_component=None):
    if timing not in ("trigger_time", "temporal_position"):
        raise ValueError("unsupported explicit timing convention")
    frames = []
    for data in _datasets(directory, pixels=True):
        if str(data.SeriesInstanceUID) != str(series_uid):
            continue
        if int(getattr(data, "SamplesPerPixel", 1)) != 1 or str(getattr(data, "PhotometricInterpretation", "")) != "MONOCHROME2":
            raise ValueError("only scalar MONOCHROME2 MR images are supported")
        try:
            pixels = np.asarray(data.pixel_array)
        except Exception as exc:
            raise ValueError("DICOM pixel decoder unavailable/unsupported; use a supported lossless decoder or prepared NPZ") from exc
        n = int(getattr(data, "NumberOfFrames", 1))
        if n == 1 and pixels.ndim == 2:
            pixels = pixels[None]
        if pixels.ndim != 3 or pixels.shape[0] != n:
            raise ValueError("unsupported MR pixel dimensions")
        per = list(getattr(data, "PerFrameFunctionalGroupsSequence", []))
        shared_seq = list(getattr(data, "SharedFunctionalGroupsSequence", []))
        if n > 1 and len(per) != n:
            raise ValueError("enhanced MR requires one functional group per frame")
        shared = shared_seq[0] if len(shared_seq) == 1 else None
        if len(shared_seq) > 1:
            raise ValueError("ambiguous shared functional groups")
        for i in range(n):
            pf = per[i] if per else None
            orientation = _group(pf, shared, "PlaneOrientationSequence", "ImageOrientationPatient", getattr(data, "ImageOrientationPatient", None))
            position = _group(pf, shared, "PlanePositionSequence", "ImagePositionPatient", getattr(data, "ImagePositionPatient", None))
            spacing = _group(pf, shared, "PixelMeasuresSequence", "PixelSpacing", getattr(data, "PixelSpacing", None))
            if orientation is None or position is None or spacing is None:
                raise ValueError("explicit orientation, position and pixel spacing are required")
            if timing == "trigger_time":
                time = _group(pf, shared, "CardiacSynchronizationSequence", "NominalCardiacTriggerDelayTime", getattr(data, "TriggerTime", None))
            else:
                time = _group(pf, shared, "FrameContentSequence", "TemporalPositionIndex", getattr(data, "TemporalPositionIdentifier", None))
            if time is None:
                raise ValueError("selected timing convention is absent; instance-number sorting is not a substitute")
            component = _component(data, pf, shared)
            if expected_component and component not in (expected_component, "unknown"):
                raise ValueError("selected series has the wrong magnitude/phase component")
            if expected_component and component == "unknown" and not allow_unlabeled:
                raise ValueError("component label absent; select verified series and explicitly permit unlabeled components")
            slope = float(_group(pf, shared, "PixelValueTransformationSequence", "RescaleSlope", getattr(data, "RescaleSlope", 1)))
            intercept = float(_group(pf, shared, "PixelValueTransformationSequence", "RescaleIntercept", getattr(data, "RescaleIntercept", 0)))
            frames.append(Frame(pixels[i], float(time), np.asarray(orientation, dtype=float), np.asarray(position, dtype=float),
                np.asarray(spacing, dtype=float), str(getattr(data, "StudyInstanceUID", "")), str(getattr(data, "FrameOfReferenceUID", "")),
                slope, intercept, component))
    if len(frames) < 3:
        raise ValueError("selected series needs at least three cardiac frames")
    return frames


def _geometry(frame):
    if frame.stored.ndim != 2 or min(frame.stored.shape) < 80:
        raise ValueError("each frame needs a native image containing an 80×80 ROI")
    if frame.orientation.shape != (6,) or frame.position.shape != (3,) or frame.spacing.shape != (2,):
        raise ValueError("invalid orientation/position/spacing dimensions")
    if not all(np.isfinite(v).all() for v in (frame.stored, frame.orientation, frame.position, frame.spacing)) or np.any(frame.spacing <= 0):
        raise ValueError("nonfinite or invalid image geometry")
    u, v = frame.orientation[:3], frame.orientation[3:]
    if not np.allclose([np.dot(u, u), np.dot(v, v), np.dot(u, v)], [1, 1, 0], rtol=0, atol=1e-4):
        raise ValueError("orientation vectors must be orthonormal")
    if not frame.study_uid or not frame.reference_uid or not np.isfinite([frame.time, frame.slope, frame.intercept]).all() or frame.slope == 0:
        raise ValueError("study/frame-of-reference identity and finite rescale/time values are required")


def pair_frames(magnitude, phase, timing="trigger_time", period_s=None):
    """Sort one common time key and match phase to magnitude, never two sorts."""
    if len(magnitude) != len(phase) or len(magnitude) < 3:
        raise ValueError("magnitude and phase need equal complete cardiac-frame counts")
    anchor = magnitude[0]
    for frame in [*magnitude, *phase]:
        _geometry(frame)
        if frame.stored.shape != anchor.stored.shape or frame.study_uid != anchor.study_uid or frame.reference_uid != anchor.reference_uid:
            raise ValueError("paired images must have the same study, frame of reference and matrix")
        if not np.allclose(frame.orientation, anchor.orientation, rtol=0, atol=1e-5) or not np.allclose(frame.position, anchor.position, rtol=0, atol=1e-3) or not np.allclose(frame.spacing, anchor.spacing, rtol=0, atol=1e-6):
            raise ValueError("multi-slice, displaced, reoriented or differently spaced series are unsupported")
    ordered = sorted(magnitude, key=lambda x: x.time)
    times = np.array([f.time for f in ordered])
    if np.any(np.diff(times) <= 1e-3):
        raise ValueError("duplicate or ambiguous temporal keys")
    paired, used = [], set()
    for time in times:
        matches = [i for i, f in enumerate(phase) if abs(f.time-time) <= 1e-3]
        if len(matches) != 1 or matches[0] in used:
            raise ValueError("phase/magnitude temporal correspondence is missing or ambiguous")
        used.add(matches[0]); paired.append(phase[matches[0]])
    if timing == "temporal_position":
        if not np.all(times == np.rint(times)) or not np.array_equal(times-times[0], np.arange(len(times))):
            raise ValueError("temporal positions must be a complete contiguous sequence")
        if period_s is None or not np.isfinite(period_s) or period_s <= 0:
            raise ValueError("uniform temporal-position timing requires an explicit positive cycle duration")
        seconds = np.arange(len(times), dtype=float)*float(period_s)/len(times)
    elif timing == "trigger_time":
        seconds = (times-times[0])/1000
    else:
        raise ValueError("unsupported timing convention")
    return ordered, paired, seconds


def affine_values(frames, specification, phase=False):
    """Explicit caller-reviewed affine; rescale is applied only when requested."""
    required = {"value_source", "scale", "offset"}
    if not isinstance(specification, dict) or set(specification) != required:
        raise ValueError("each calibration needs exactly value_source, scale and offset")
    source = specification["value_source"]
    if source not in ("stored", "dicom_rescaled"):
        raise ValueError("unsupported value source; proprietary/vendor calibration is not guessed")
    scale, offset = float(specification["scale"]), float(specification["offset"])
    if not np.isfinite([scale, offset]).all() or scale == 0:
        raise ValueError("calibration affine must be finite with nonzero scale")
    values = np.stack([f.stored.astype(np.float64) if source == "stored" else f.stored.astype(np.float64)*f.slope+f.intercept for f in frames])
    values = values*scale+offset
    if not np.isfinite(values).all():
        raise ValueError("calibration produced nonfinite values")
    if phase and (np.any(values < -1e-6) or np.any(values > 1+1e-6)):
        raise ValueError("explicit phase calibration did not produce phase01 in [0,1]")
    return values.astype(np.float32)


def prepare_dicom(directory, magnitude_uid, phase_uid, calibration, period_s, timing="trigger_time", allow_unlabeled=False):
    if magnitude_uid == phase_uid:
        raise ValueError("magnitude and phase must be separately selected series")
    if not isinstance(calibration, dict) or not {"phase", "magnitude"} <= set(calibration):
        raise ValueError("explicit phase and magnitude calibration specifications are required")
    mag = read_series(directory, magnitude_uid, timing, allow_unlabeled, "magnitude")
    phase = read_series(directory, phase_uid, timing, allow_unlabeled, "phase")
    mag, phase, seconds = pair_frames(mag, phase, timing, period_s)
    p = affine_values(phase, calibration["phase"], phase=True)
    m = affine_values(mag, calibration["magnitude"])
    p, m = periodic_resample(p, m, seconds, period_s)
    return {"phase01": p, "magnitude": m, "pixel_spacing_mm": mag[0].spacing.copy(), "period_s": np.array(float(period_s)),
            "image_orientation_patient": mag[0].orientation.copy(), "image_position_patient": mag[0].position.copy()}
