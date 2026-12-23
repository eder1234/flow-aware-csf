"""Synthetic numeric examples only; no study records or measurements."""
import numpy as np
import pytest

from flowaware_csf.statistics import (
    agreement_statistics, cliffs_delta, holm_adjust,
    paired_delta_bootstrap, paired_error_summary,
)


def test_holm_original_order_and_monotonic_stepdown():
    assert holm_adjust([.04, .01, .03]) == pytest.approx([.06, .03, .06])
    assert holm_adjust([.042, .1, .2, .3, .4])[0] == pytest.approx(.21)
    assert holm_adjust([1., 0., 1.]) == [1., 0., 1.]
    assert holm_adjust([]) == []


@pytest.mark.parametrize("values", [[-0.1], [1.01], [np.nan], [np.inf], [1j], [[.2]]])
def test_holm_rejects_bad_families(values):
    with pytest.raises(ValueError):
        holm_adjust(values)


def test_paired_constant_reduction_and_all_zero():
    a = paired_error_summary([3., 5., 7.], [1., 3., 5.], 128, 9)
    assert a["mean_paired_reduction"] == 2
    assert a["bootstrap95_mean_paired_reduction_ci"] == [2., 2.]
    b = paired_error_summary([1., 2., 3.], [1., 2., 3.], 128, 9)
    assert b["two_sided_wilcoxon_p"] == 1
    assert b["n_zero_pairs"] == 3
    assert b["bootstrap95_mean_paired_reduction_ci"] == [0., 0.]


def test_fit_error_means_precede_paired_inference():
    ref = np.array([[1., 9., 7., 2.], [5., 5., 5., 6.]])
    pred = np.array([[2., 3., 4., 1.], [2., 3., 6., 1.]])
    result = paired_error_summary(ref, pred, 200, 3)
    explicit = paired_error_summary(ref.mean(axis=0), pred.mean(axis=0), 200, 3)
    assert result["n"] == 4
    assert result["n_fits"] == 2
    for key in ("mean_paired_reduction", "bootstrap95_mean_paired_reduction_ci", "two_sided_wilcoxon_p"):
        assert result[key] == explicit[key]


def test_stratified_paired_bootstrap_preserves_participant_mixture():
    ref, pred = [2., 2., 4., 4.], [1., 1., 1., 1.]
    result = paired_error_summary(ref, pred, 400, 3, groups=[0, 0, 1, 1])
    assert result["bootstrap95_mean_paired_reduction_ci"] == [2., 2.]
    unstratified = paired_error_summary(ref, pred, 400, 3)
    assert unstratified["bootstrap95_mean_paired_reduction_ci"][0] < 2
    assert unstratified["bootstrap95_mean_paired_reduction_ci"][1] > 2


def test_subject_ids_reject_pooled_repeats_and_stabilize_order():
    with pytest.raises(ValueError, match="one record per participant"):
        paired_error_summary([2, 4], [1, 2], subject_ids=["a", "a"])
    ref, pred, ids = np.array([3., 7., 5.]), np.array([2., 3., 6.]), np.array(["b", "a", "c"])
    a = paired_error_summary(ref, pred, 200, 2, subject_ids=ids)
    permutation = [2, 0, 1]
    b = paired_error_summary(ref[permutation], pred[permutation], 200, 2, subject_ids=ids[permutation])
    assert a == b


@pytest.mark.parametrize("a,b", [([1], [0]), ([1, 2], [1]), ([1, np.nan], [0, 0]),
                                    ([1j, 2j], [0, 0]), ([[1, 2]], [1, 2])])
def test_bad_paired_inputs(a, b):
    with pytest.raises(ValueError):
        paired_error_summary(a, b)


def test_cliffs_delta_ties_direction_and_extreme_finite_values():
    assert cliffs_delta([1, 2], [2, 3]) == -.75
    assert cliffs_delta([2, 3], [1, 2]) == .75
    assert cliffs_delta([2, 2], [2]) == 0
    assert cliffs_delta([1e308], [-1e308]) == 1


def test_paired_cliff_effects_average_after_ranking_each_fit():
    ref = np.zeros(4)
    pred = np.array([[10., 10., 0., 0.], [0., 0., 2., 2.]])
    result = paired_delta_bootstrap(ref, pred, [1, 1, 0, 0], 200, 7)
    assert result["prediction_cliffs_delta_by_fit"] == [1., -1.]
    assert result["prediction_cliffs_delta_mean_fits"] == 0
    assert result["difference_ci95"] == [0., 0.]
    assert cliffs_delta(pred.mean(0)[:2], pred.mean(0)[2:]) == 1
    assert result["n_subjects"] == 4
    assert result["n_fits"] == 2


def test_identical_cliff_methods_cancel_in_each_paired_draw():
    ref = np.array([2., 4., 1., 3., 5.])
    result = paired_delta_bootstrap(ref, np.stack((ref, ref)), ["a", "a", "b", "b", "b"],
                                    300, 8, group_a="a", group_b="b")
    assert result["delta_difference_prediction_minus_reference"] == 0
    assert result["difference_ci95"] == [0., 0.]
    assert result["n_group_a"] == 2
    assert result["n_group_b"] == 3


def test_numeric_group_labels_preserve_numeric_equality():
    result = paired_delta_bootstrap([1, 2, 3, 4], [[1, 2, 3, 4]],
                                    [1., 1., 0., 0.], 20, 2)
    assert result["difference_ci95"] == [0., 0.]


@pytest.mark.parametrize("groups,kwargs", [([1, 1, 1, 1], {}), ([1, 0, 2, 0], {}),
                                          ([1, 1, 0, 0], {"group_a": 0, "group_b": 0})])
def test_group_effect_requires_exactly_two_declared_groups(groups, kwargs):
    with pytest.raises(ValueError):
        paired_delta_bootstrap([1, 2, 3, 4], [[1, 2, 3, 4]], groups, **kwargs)


def test_agreement_known_bias_zero_sd_and_mean_measurements():
    ref = np.arange(1., 5.)
    pred = np.stack((ref+1, ref+3))
    result = agreement_statistics(ref, pred, resamples=200, seed=4)
    assert result["n_subjects"] == 4
    assert result["n_fits"] == 2
    assert result["bias"] == 2
    assert result["difference_SD"] == 0
    assert result["lower_limit_agreement"] == result["upper_limit_agreement"] == 2
    assert result["proportional_bias_slope"] == 0
    assert result["bias_CI95_low"] == result["bias_CI95_high"] == 2


def test_agreement_known_sample_sd_and_limits():
    result = agreement_statistics([1, 2, 3, 4], [0, 2, 4, 6], resamples=100, seed=4)
    differences = np.array([-1., 0., 1., 2.])
    assert result["bias"] == .5
    assert result["difference_SD"] == pytest.approx(differences.std(ddof=1))
    assert result["lower_limit_agreement"] == pytest.approx(.5-1.96*differences.std(ddof=1))
    assert result["upper_limit_agreement"] == pytest.approx(.5+1.96*differences.std(ddof=1))
    assert result["proportional_bias_slope"] == pytest.approx(2/3)


def test_constant_pair_mean_slope_is_explicitly_undefined():
    result = agreement_statistics([1, 2, 3, 4], [9, 8, 7, 6], resamples=200, seed=4)
    assert result["proportional_bias_slope"] is None
    assert result["proportional_bias_slope_CI95_low"] is None
    assert result["proportional_bias_slope_CI95_high"] is None
    assert result["slope_bootstrap_undefined_n"] == 200
    assert result["slope_bootstrap_defined_n"] == 0


def test_agreement_strata_and_repeated_participant_rejection():
    result = agreement_statistics([1, 2, 3, 4], [2, 3, 6, 7], groups=[0, 0, 1, 1],
                                  resamples=200, seed=4)
    assert result["bias_CI95_low"] == result["bias_CI95_high"] == 2
    with pytest.raises(ValueError, match="one record per participant"):
        agreement_statistics([1, 2], [2, 3], subject_ids=["same", "same"])


@pytest.mark.parametrize("function,kwargs", [
    (paired_error_summary, {"reference_errors": [1, 2], "candidate_errors": [0, 1], "bootstrap_samples": True}),
    (paired_error_summary, {"reference_errors": [1, 2], "candidate_errors": [0, 1], "seed": -1}),
    (agreement_statistics, {"reference": [1, 2], "predicted": [0, np.inf]}),
    (agreement_statistics, {"reference": [1, 2], "predicted": [0, 1], "resamples": 1}),
    (paired_delta_bootstrap, {"reference": [1, 2], "predictions": [[1, np.nan]], "groups": [0, 1]}),
])
def test_invalid_resampling_and_nonfinite_measurements(function, kwargs):
    with pytest.raises(ValueError):
        function(**kwargs)
