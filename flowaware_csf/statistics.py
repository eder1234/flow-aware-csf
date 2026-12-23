"""Array-only paired analyses with an explicitly independent participant unit.

No cohort files, participant identifiers, private paths, model selection or
study-specific hypothesis families are supplied by this module. Repeated fits
are fixed technical repetitions, not independent participants. All bootstrap
intervals are pointwise percentile intervals, not simultaneous confidence or
equivalence intervals. Callers must declare the complete Holm family.
"""
from __future__ import annotations

from numbers import Integral

import numpy as np
from scipy.stats import wilcoxon


def _finite_array(values, name, dimensions):
    raw = np.asarray(values)
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must be real-valued")
    try:
        result = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain real numbers") from exc
    if result.ndim not in dimensions or any(n == 0 for n in result.shape):
        raise ValueError(f"{name} has an unsupported or empty shape")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain only finite values")
    return result


def _integer(value, name, minimum):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _mean(values, axis=None):
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.mean(values, axis=axis)
    if not np.isfinite(result).all():
        raise ValueError("measurement averaging produced a nonfinite value")
    return result


def _labels(values, n, name):
    raw = np.asarray(values)
    if raw.shape != (n,) or raw.dtype.kind not in "biufUS":
        raise ValueError(f"{name} must contain one scalar string or numeric label per participant")
    if raw.dtype.kind in "f" and not np.isfinite(raw).all():
        raise ValueError(f"{name} labels must be finite")
    # Numeric labels retain numeric equality (e.g. group 1 and group 1.0).
    # Integer identifiers never pass through floating conversion.
    if raw.dtype.kind in "biu":
        labels = np.asarray([str(int(value)) for value in raw])
    elif raw.dtype.kind == "f":
        labels = np.asarray([str(int(value)) if value.is_integer() else repr(float(value)) for value in raw])
    else:
        labels = raw.astype(str)
    if np.any(np.char.str_len(labels) == 0):
        raise ValueError(f"{name} labels must not be empty")
    return labels


def _participant_order(subject_ids, n):
    if subject_ids is None:
        return np.arange(n)
    ids = _labels(subject_ids, n, "subject_ids")
    if np.unique(ids).size != n:
        raise ValueError("one record per participant is required; do not pool repeated fits")
    return np.argsort(ids, kind="stable")


def _strata(groups, n, order):
    if groups is None:
        return [np.arange(n)]
    labels = _labels(groups, n, "groups")[order]
    return [np.flatnonzero(labels == label) for label in np.unique(labels)]


def _indices(strata, draws, rng):
    return np.concatenate(
        [rng.choice(index, (draws, index.size), replace=True) for index in strata], axis=1
    )


def _interval(values):
    finite = np.asarray(values)[np.isfinite(values)]
    if not finite.size:
        return [None, None]
    return np.quantile(finite, [0.025, 0.975], method="linear").tolist()


def holm_adjust(p_values) -> list[float]:
    """Adjust one complete declared family, retaining the original order.

    Uses the monotone step-down maximum capped at one. Empty input is valid;
    missing, complex, nonfinite or out-of-range p-values are rejected rather
    than silently dropped. Adjusted p-values do not measure error magnitude.
    """
    raw = np.asarray(p_values)
    if raw.ndim == 1 and raw.size == 0:
        return []
    p = _finite_array(p_values, "p_values", (1,))
    if np.any((p < 0) | (p > 1)):
        raise ValueError("p_values must lie in [0, 1]")
    order = np.argsort(p, kind="stable")
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(
        1.0, np.maximum.accumulate(p[order] * np.arange(p.size, 0, -1))
    )
    return adjusted.tolist()


def paired_error_summary(reference_errors, candidate_errors, bootstrap_samples=10000,
                         seed=42, *, groups=None, subject_ids=None) -> dict:
    """Paired error reduction; positive values favor the candidate objective.

    Inputs are matching ``(participants,)`` or ``(fits, participants)`` arrays.
    In the latter case each participant's errors are averaged across the fixed
    fits BEFORE inference: n remains the number of participants. These are not
    errors computed from an ensemble prediction. Optional groups preserve
    stratum sizes in the paired participant bootstrap; optional unique IDs
    additionally reject pooled repeat records and stabilize participant order.

    The pointwise percentile CI estimates the MEAN reduction. The separate
    two-sided Wilcoxon signed-rank p-value uses Pratt zeros and SciPy's auto
    method; it is not generally a test of the mean. All-zero differences return
    p=1. The caller, not this function, defines any multiplicity family.
    """
    reference = _finite_array(reference_errors, "reference_errors", (1, 2))
    candidate = _finite_array(candidate_errors, "candidate_errors", (1, 2))
    if reference.shape != candidate.shape or reference.shape[-1] < 2:
        raise ValueError("error arrays must match with at least two participant pairs")
    samples = _integer(bootstrap_samples, "bootstrap_samples", 1)
    random_seed = _integer(seed, "seed", 0)
    fits = 1 if reference.ndim == 1 else reference.shape[0]
    if reference.ndim == 2:
        reference, candidate = _mean(reference, 0), _mean(candidate, 0)
    order = _participant_order(subject_ids, reference.size)
    strata = _strata(groups, reference.size, order)
    reference, candidate = reference[order], candidate[order]
    with np.errstate(over="ignore", invalid="ignore"):
        reduction = reference - candidate
    if not np.isfinite(reduction).all():
        raise ValueError("paired subtraction produced nonfinite differences")
    rng = np.random.default_rng(random_seed)
    bootstrap_means = np.empty(samples)
    batch_size = max(1, min(samples, 1_000_000 // reference.size))
    for start in range(0, samples, batch_size):
        stop = min(samples, start + batch_size)
        # This preserves the original one-vector, unstratified API's RNG path.
        index = (rng.integers(0, reference.size, (stop-start, reference.size))
                 if groups is None else _indices(strata, stop-start, rng))
        bootstrap_means[start:stop] = _mean(reduction[index], 1)
    p = 1.0 if np.all(reduction == 0) else float(wilcoxon(
        reduction, zero_method="pratt", correction=False,
        alternative="two-sided", method="auto").pvalue)
    return {
        "n": int(reference.size), "n_fits": int(fits),
        "mean_error_reference": float(_mean(reference)),
        "mean_error_candidate": float(_mean(candidate)),
        "mean_paired_reduction": float(_mean(reduction)),
        "median_paired_reduction": float(np.median(reduction)),
        "bootstrap95_mean_paired_reduction_ci": _interval(bootstrap_means),
        "two_sided_wilcoxon_p": p,
        "n_zero_pairs": int(np.count_nonzero(reduction == 0)),
        "bootstrap_samples": samples, "bootstrap_seed": random_seed,
        "bootstrap_unit": "paired_participant",
        "bootstrap_stratified": groups is not None,
        "bootstrap_ci_method": "pointwise_percentile_95_mean_reduction",
        "wilcoxon_zero_method": "pratt", "wilcoxon_method": "auto",
        "fit_aggregation": "mean_fixed_fit_errors_before_paired_inference",
    }


def _comparison_matrix(a, b):
    # Comparisons avoid overflow from subtracting otherwise finite measurements.
    return (a[..., :, None] > b[..., None, :]).astype(float) - (
        a[..., :, None] < b[..., None, :]).astype(float)


def cliffs_delta(group_a_values, group_b_values) -> float:
    """P(A > B) minus P(A < B); ties contribute zero, range [-1, 1]."""
    a = _finite_array(group_a_values, "group_a_values", (1,))
    b = _finite_array(group_b_values, "group_b_values", (1,))
    return float(_comparison_matrix(a, b).mean())


def paired_delta_bootstrap(reference, predictions, groups, draws=10000, seed=42,
                           *, group_a=1, group_b=0, subject_ids=None) -> dict:
    """Paired change in group Cliff effects with fixed-fit uncertainty.

    Reference is ``(participants,)`` and predictions are ``(fits, participants)``.
    The effect is computed separately for every fit, THEN averaged; computing
    Cliff's delta from mean predicted measurements has a different estimand.
    The SAME participants are resampled within A and B for reference and all
    fixed fits. Exactly these two caller-named groups must be present. The
    percentile CI is pointwise and does not establish equivalence when it
    contains zero. Direction is prediction effect minus reference effect.
    """
    ref = _finite_array(reference, "reference", (1,))
    pred = _finite_array(predictions, "predictions", (2,))
    if pred.shape[1] != ref.size:
        raise ValueError("predictions must have one column per reference participant")
    samples = _integer(draws, "draws", 2)
    random_seed = _integer(seed, "seed", 0)
    order = _participant_order(subject_ids, ref.size)
    labels = _labels(groups, ref.size, "groups")[order]
    a_label = _labels([group_a], 1, "group_a")[0]
    b_label = _labels([group_b], 1, "group_b")[0]
    if a_label == b_label or set(labels) != {a_label, b_label}:
        raise ValueError("exactly the distinct requested group_a and group_b must be present")
    ref, pred = ref[order], pred[:, order]
    a, b = np.flatnonzero(labels == a_label), np.flatnonzero(labels == b_label)
    ref_matrix = _comparison_matrix(ref[a], ref[b])
    fit_matrices = _comparison_matrix(pred[:, a], pred[:, b])
    mean_matrix = fit_matrices.mean(axis=0)
    per_fit = fit_matrices.mean(axis=(1, 2))
    rng = np.random.default_rng(random_seed)
    a_counts = rng.multinomial(a.size, np.full(a.size, 1/a.size), size=samples)
    b_counts = rng.multinomial(b.size, np.full(b.size, 1/b.size), size=samples)
    def bootstrap(matrix):
        return np.sum((a_counts @ matrix)*b_counts, axis=1)/(a.size*b.size)
    ref_boot = bootstrap(ref_matrix)
    pred_boot = bootstrap(mean_matrix)
    difference_boot = bootstrap(mean_matrix-ref_matrix)
    ref_delta, pred_delta = float(ref_matrix.mean()), float(per_fit.mean())
    return {
        "n_subjects": int(ref.size), "n_fits": int(pred.shape[0]),
        "n_group_a": int(a.size), "n_group_b": int(b.size),
        "reference_cliffs_delta": ref_delta,
        "reference_delta_ci95": _interval(ref_boot),
        "prediction_cliffs_delta_mean_fits": pred_delta,
        "prediction_delta_ci95": _interval(pred_boot),
        "prediction_cliffs_delta_by_fit": per_fit.tolist(),
        "delta_difference_prediction_minus_reference": pred_delta-ref_delta,
        "difference_ci95": _interval(difference_boot),
        "bootstrap_samples": samples, "bootstrap_seed": random_seed,
        "bootstrap_unit": "paired_participant_within_group",
        "CI_scope": "pointwise_percentile95_conditional_on_fixed_fits_not_equivalence",
    }


def agreement_statistics(reference, predicted, subject_ids=None, groups=None,
                         resamples=10000, seed=42) -> dict:
    """Bias, descriptive normal-theory LoA and proportional-bias slope.

    Reference is one value per participant. Predicted is either one value per
    participant or ``(fits, participants)``; the latter is averaged as signed
    MEASUREMENTS before agreement analysis, not as errors or ensemble masks.
    Limits for such means are not single-fit deployment limits. Optional
    unique IDs reject pooled repeats; optional groups stratify paired draws.

    Differences are prediction minus reference. LoA = bias +/- 1.96 sample SD.
    The descriptive slope regresses differences on paired means. Constant
    paired means give None, and undefined bootstrap slopes are counted. The
    result does not establish clinical acceptance, equivalence or calibration.
    """
    ref = _finite_array(reference, "reference", (1,))
    pred = _finite_array(predicted, "predicted", (1, 2))
    if pred.shape[-1] != ref.size or ref.size < 2:
        raise ValueError("at least two matched participant measurements are required")
    fits = 1 if pred.ndim == 1 else pred.shape[0]
    if pred.ndim == 2:
        pred = _mean(pred, 0)
    samples = _integer(resamples, "resamples", 2)
    random_seed = _integer(seed, "seed", 0)
    order = _participant_order(subject_ids, ref.size)
    strata = _strata(groups, ref.size, order)
    ref, pred = ref[order], pred[order]
    with np.errstate(over="ignore", invalid="ignore"):
        difference, paired_mean = pred-ref, pred/2+ref/2
    if not np.isfinite(difference).all() or not np.isfinite(paired_mean).all():
        raise ValueError("paired measurement arithmetic produced nonfinite values")
    bias, sd = float(_mean(difference)), float(difference.std(ddof=1))
    x = paired_mean-_mean(paired_mean)
    denominator = float(np.dot(x, x))
    slope = float(np.dot(x, difference-bias)/denominator) if denominator > 0 else None
    if not np.isfinite(sd) or not np.isfinite(denominator) or (slope is not None and not np.isfinite(slope)):
        raise ValueError("agreement calculations exceeded finite numeric range")
    rng = np.random.default_rng(random_seed)
    boot_bias, boot_sd = np.empty(samples), np.empty(samples)
    boot_slope = np.full(samples, np.nan)
    batch_size = max(1, min(samples, 1_000_000 // ref.size))
    for start in range(0, samples, batch_size):
        stop = min(samples, start+batch_size)
        index = _indices(strata, stop-start, rng)
        bd, bm = difference[index], paired_mean[index]
        bb = _mean(bd, 1)
        boot_bias[start:stop], boot_sd[start:stop] = bb, bd.std(axis=1, ddof=1)
        bx = bm-_mean(bm, 1)[:, None]
        bsx = (bx*bx).sum(axis=1)
        if slope is not None:
            np.divide((bx*(bd-bb[:, None])).sum(axis=1), bsx,
                      out=boot_slope[start:stop], where=bsx > 0)
    result = {
        "n_subjects": int(ref.size), "n_unique_subjects": int(ref.size), "n_fits": int(fits),
        "bias": bias, "difference_SD": sd,
        "lower_limit_agreement": bias-1.96*sd,
        "upper_limit_agreement": bias+1.96*sd,
        "proportional_bias_slope": slope,
        "proportional_bias_slope_status": "defined" if slope is not None else "undefined_constant_paired_mean",
        "slope_bootstrap_defined_n": int(np.isfinite(boot_slope).sum()),
        "slope_bootstrap_undefined_n": int(np.count_nonzero(~np.isfinite(boot_slope))),
        "bootstrap_resamples": samples, "bootstrap_seed": random_seed,
        "bootstrap_unit": "paired_participant_within_group" if groups is not None else "paired_participant",
        "CI_scope": "pointwise_percentile95_conditional_on_fixed_fits",
        "measurement_aggregation": "mean_signed_measurements_over_fixed_fits" if fits > 1 else "single_fixed_fit",
    }
    for name, values in (("bias", boot_bias), ("lower_limit_agreement", boot_bias-1.96*boot_sd),
                         ("upper_limit_agreement", boot_bias+1.96*boot_sd),
                         ("proportional_bias_slope", boot_slope)):
        result[name+"_CI95_low"], result[name+"_CI95_high"] = _interval(values)
    return result
