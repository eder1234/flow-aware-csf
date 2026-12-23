"""Exact compressed-input transforms, computed on native images before cropping."""
import numpy as np
import torch
MODES=("pca","std","tvt","dft_power","dft_k123")
INPUT_MODES=("full",*MODES)

def channels(mode):
    if mode not in MODES:
        raise ValueError("An explicitly declared supplemental representation is required")
    return 3 if mode == "dft_k123" else 1

def canonical_pc1(volume):
    """Original spatial PC1 score via64x64 Gram eigenproblem, fixed sign.

    Original FP32 channel-wise spatial centering is retained. The Gram solve
    and score arithmetic use float64. The largest-absolute spatial score is
    made positive, removing the arbitrary SVD sign. This is equivalent to
    S[0]*Vt[0] up to sign when the first eigenvalue is isolated. Constant data
    yield zeros; a numerically degenerate nonzero leading eigenspace raises
    rather than silently selecting a temporally permutation-dependent PC.
    """
    array = np.asarray(volume)
    if array.ndim != 3 or not np.isfinite(array).all() or np.iscomplexobj(array):
        raise ValueError("PCA requires a finite real channel x height x width array")
    matrix = array.reshape(array.shape[0], -1).astype(np.float32)
    matrix -= matrix.mean(axis=1, keepdims=True)
    work = matrix.astype(np.float64)
    eigenvalues, eigenvectors = np.linalg.eigh(work @ work.T)
    top = float(eigenvalues[-1])
    if top <= 0:
        return np.zeros(array.shape[1:], dtype=np.float32)
    if len(eigenvalues) > 1 and (top - eigenvalues[-2]) <= 1e-10 * top:
        raise ValueError("PCA leading eigenvalue is not isolated; canonical PC1 is undefined")
    score = eigenvectors[:, -1] @ work
    if score[np.argmax(np.abs(score))] < 0:
        score = -score
    score = (score - score.mean()) / (score.std(ddof=0) + 1e-8)
    return score.reshape(array.shape[1:]).astype(np.float32)

def feature_image(phase, magnitude, mode):
    """Compute original features on the FULL native image, before ROI cropping."""
    channels(mode)
    phase, magnitude = np.asarray(phase), np.asarray(magnitude)
    if phase.ndim != 3 or phase.shape[0] != 32 or magnitude.shape != phase.shape:
        raise ValueError("Phase and magnitude must share shape (32,H,W)")
    if np.iscomplexobj(phase) or np.iscomplexobj(magnitude) or not np.isfinite(phase).all() or not np.isfinite(magnitude).all():
        raise ValueError("Feature sources must be finite real arrays")
    if mode == "pca":
        result = canonical_pc1(np.concatenate((phase, magnitude), axis=0))[None]
    elif mode == "std":
        result = np.std(phase, axis=0, ddof=0)[None]
    elif mode == "tvt":
        result = np.sum(np.abs(np.roll(phase, -1, axis=0) - phase), axis=0)[None]
    else:
        spectrum = np.abs(np.fft.rfft(phase, axis=0))
        result = np.sum(spectrum[1:] ** 2, axis=0)[None] if mode == "dft_power" else spectrum[1:4]
    result = np.ascontiguousarray(result, dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Feature computation overflowed")
    return result

def standardize(image):
    tensor = torch.as_tensor(np.ascontiguousarray(image), dtype=torch.float32)
    mean, sd = tensor.mean(), tensor.std(correction=1)
    if not torch.isfinite(tensor).all() or not torch.isfinite(mean) or not torch.isfinite(sd):
        raise ValueError("feature standardization overflowed FP32")
    return (tensor - mean) / (sd + 1e-8)
