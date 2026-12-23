# Flow-aware cervical CSF segmentation

Research implementation of **Flow-Consistency Regularization for Cervical PC-MRI Cerebrospinal Fluid Segmentation**. The principal model is a conventional 2-D U-Net with spatial and local–global flow supervision. Spatial-only, normalized-correlation, global-amplitude and threshold-aware objectives are included. A cyclic temporal stem is a separate architectural comparison.

This repository contains code, model tensor states, generic configurations and synthetic tests. **No participant images, masks, clinical records, individual predictions, study membership or participant-derived example figures are distributed.** Users must supply data they are authorized to process.

## Install and check

```bash
python -m pip install .
flow-aware-csf --help
python -m pytest
```

From a source checkout, `python -m flowaware_csf` exposes the same commands without installation, provided the dependencies are already available. Dependency and licensing notes are in [LICENSING.md](LICENSING.md). The authors must confirm the licensing terms before adding a license grant.

## Predict from prepared arrays

A prepared NPZ contains:

| Key | Contract |
|---|---|
| `phase01` | Finite `(32,H,W)` phase images in the explicitly calibrated `[0,1]` export convention |
| `magnitude` | Finite, matching magnitude images with the caller-reviewed training-compatible intensity scaling |
| `pixel_spacing_mm` | Optional two-element row/column spacing for physical measurements |
| `period_s` | Optional explicit cycle duration in seconds |

No object arrays or pickle loading are used. For Full input, cast both modalities to FP32 before concatenation, with phase frames first and magnitude frames second; crop one native 80×80 region while preserving its native array strides; standardize the complete 64-channel crop by one mean and sample SD (`correction=1`, epsilon `1e-8`). Magnitude is not automatically min–max normalized. The code performs this operation; do not normalize the inputs a second time.

Download a selected tensor-only weight file from `weights/` in this repository. [model_manifest.json](model_manifest.json) identifies **37 fits**: nine Full-input variants with three fixed training repetitions, plus five compressed representations with Dice or normalized-correlation supervision and one fixed repetition each. Repetition A is a fixed label, not a best-model recommendation. Every entry states its architecture, objective, input mode and checksum.

```bash
flow-aware-csf predict --prepared local_data/input.npz \
  --weights weights/conventional_local_global_repA.pt \
  --architecture conventional --crop 80 80 --output local_outputs/prediction
```

The crop numbers above are **only an example**. Choose the top/left coordinates for the actual native image. Omit `--crop` to use the documented geometric center. Neither choice is automatic anatomical localization, and no reference mask is secretly used. Review ROI coverage and the segmentation.

Alternatively, resolve a published manifest entry and verify its checksum:

```bash
flow-aware-csf predict --prepared local_data/input.npz \
  --manifest model_manifest.json --variant conventional_local_global \
  --repetition A --output local_outputs/prediction
```

Prediction writes native-coordinate probability, binary mask, ROI probability and an explicit coverage mask. Values outside the ROI are padding, **not evaluated background**. Threshold is fixed at `>=0.5`; inference uses ordinary sigmoid, FP32 and no AMP/TF32. Prediction summaries omit DICOM identifiers and local source paths.

### Compressed-input comparators

The generic conventional U-Net also accepts `pca`, `std`, `tvt`, `dft_power` and `dft_k123`. Select a manifest entry such as `conventional_std_normalized`, or pass `--input-mode std` with a custom compatible weight file. The manifest determines the mode unless an explicit custom-weight flag is used. Cyclic-stem weights support Full input only.

Features are calculated on the **full native 32-frame images before cropping**. PCA uses the first spatial score of the phase–magnitude stack after FP32 channel-wise spatial centering, a float64 Gram eigensolve, a largest-absolute-score-positive sign and population-SD score normalization; an ambiguous leading eigenspace is rejected. STD is phase population temporal SD. TVT sums absolute phase differences including last-to-first. DFT-Power sums squared unnormalized real-FFT magnitudes in bins 1–16; DFT(1–3) retains unnormalized magnitudes in bins 1–3 separately. There is no frequency doubling. A joint sample-SD normalization follows the 80×80 crop. These are one-channel models except three-channel DFT(1–3).

## Prepare paired DICOM series

```bash
flow-aware-csf inspect-dicom local_data/dicom
flow-aware-csf prepare-dicom local_data/dicom \
  --magnitude-series MAGNITUDE_SERIES_UID --phase-series PHASE_SERIES_UID \
  --calibration local_data/reviewed_calibration.json --period-s 0.8 \
  --timing trigger_time --output local_outputs/prepared.npz
```

The period above is illustrative, not a default physiological value. The local inventory omits patient names, IDs and dates, but series UIDs remain local identifiers and should not be shared publicly. Select the actual magnitude and phase series; the tool does not guess from filenames.

Supported objects are scalar MONOCHROME2 classic MR images and enhanced MR frames with standard geometry/timing functional groups. Both series must have the same study/frame of reference, matrix, slice position, orientation and pixel spacing. Multi-slice or displaced series are rejected. Standard component labels must agree with the requested roles; absent labels require explicit `--allow-unlabeled-components` confirmation.

**Calibration is mandatory.** Each phase/magnitude entry declares `value_source` (`stored` or `dicom_rescaled`), `scale` and `offset`. DICOM rescale slope/intercept are used exactly once only for `dicom_rescaled`; the reviewed affine is then applied. The phase result must be `phase01` in `[0,1]`. Proprietary private-tag scaling, velocity units, phase sign and vendor conventions are not inferred. The [synthetic example](configs/calibration.synthetic.example.json) is for tests only and must not be used as scanner calibration.

`trigger_time` uses classic `TriggerTime` or enhanced `NominalCardiacTriggerDelayTime`. `temporal_position` instead requires complete contiguous paired position indices and assumes uniform bins over the explicit period. One magnitude time ordering defines the pair; phase frames are matched to those keys, not independently sorted by instance number. Missing/duplicate correspondence is rejected.

Both modalities use one common **periodic-linear resampling** operator at `k*T/32`, excluding the endpoint, with the first matched source frame as cycle origin. Already matching 32-frame grids are preserved. This adapter does not unwrap phase/velocity aliasing or certify cardiac timing. Inspect phase wraps, the selected cycle and intensity calibration before use; incompatible data can instead be prepared externally to the documented NPZ contract.

## Optional physical measurements

```bash
flow-aware-csf measure --prepared local_outputs/prepared.npz \
  --mask local_outputs/prediction/mask_native.npy \
  --background local_data/static_tissue_background.npy \
  --velocity-scale-mm-s SIGNED_CALIBRATED_SCALE \
  --output local_outputs/measurements
```

Supply a nonempty native-coordinate binary static-tissue mask, disjoint from the measured CSF mask. No expert-derived background selection is built in. The **signed** velocity scale multiplies `(2*phase01-1)`; do not add another implicit sign change. Pixel spacing and period come from the prepared input or explicit flags. The same full-field background correction and calibration must be used for every compared mask.

The output includes area, signed raw flow, native peak-to-peak amplitude and total oscillatory SV `integral(abs(Q),0,T)`. The first sample closes the periodic cubic spline at `T`, using ten integration intervals per native sample. Half-oscillatory and signed-net volumes have separate names. No waveform amplitude normalization, sign reversal or lag optimization is applied. These computations do not independently validate scanner gain, direction or timing.

## Train or evaluate your own data

Training/evaluation NPZ files additionally need a native binary `mask`. Flow objectives also need a common calibrated, background-corrected `flow_field` of shape `(32,H,W)` in mL/s per pixel. The mask is supervision/reference, never a network input. Use an explicit caller-owned JSON list:

```json
[
  {"path": "your_training_file.npz", "partition": "train", "crop": [80,80]},
  {"path": "your_validation_file.npz", "partition": "validation", "crop": [80,80]},
  {"path": "your_test_file.npz", "partition": "test", "crop": [80,80]}
]
```

These are schema placeholders, not released study membership or a recommended split. A file cannot occur in more than one partition. Crop coordinates must contain the complete reference mask for agreement evaluation.

```bash
flow-aware-csf train --manifest local_data/dataset.json \
  --architecture conventional --objective local_global --augmentation \
  --output local_outputs/training
flow-aware-csf evaluate --manifest local_data/dataset.json \
  --weights local_outputs/training/best_model.pt --partition test \
  --output local_outputs/evaluation
```

The reusable training recipe supports all objectives, the documented architecture/input contracts, Adam, configurable epochs/batches/rate and optional paired cyclic/spatial augmentation. Compressed features are constructed before spatial augmentation; cyclic rolling affects the common physical field while leaving the invariant feature image unchanged. Clean-training reference RMS scales are fitted only from the caller's training partition. Checkpoints use minimum clean validation Dice loss; the test partition is not used for selection. The supplementary compressed weights use Dice or normalized-correlation supervision; other compressed-objective combinations are not published study results.

Inference feature transforms and architecture/state contracts are exact. The configurable training utility is a generic recipe, **not a promise to bit-reproduce the study's augmentation draws, mixed-precision optimization or unavailable cohort membership**. It does not claim bitwise equivalence across devices, environments or new training runs.

## Statistical methods on your own measurements

The array-only [statistics module](flowaware_csf/statistics.py) provides `holm_adjust`, `paired_error_summary`, `cliffs_delta`, `paired_delta_bootstrap` and `agreement_statistics`:

```python
from flowaware_csf.statistics import holm_adjust, paired_error_summary

# Each error array is participants, or fits × participants.
result = paired_error_summary(reference_errors, candidate_errors,
                              groups=diagnostic_groups,
                              subject_ids=unique_subject_labels)
adjusted_p = holm_adjust(all_predeclared_raw_p_values)
```

Repeated-fit errors are averaged within participant before paired inference; they do not increase the participant sample size. Bootstrap groups, when supplied, preserve the observed diagnostic mixture. Supply the complete planned p-value family for Holm correction. Mean-reduction intervals are pointwise and conditional on the fitted models; signed-rank p-values do not specifically test an arithmetic mean difference.

`paired_delta_bootstrap(reference_values, predicted_fit_matrix, groups)` compares mean fit-specific Cliff effects with the reference effect, rather than computing an effect after averaging measurements. `agreement_statistics(reference_values, predicted_values_or_fit_matrix)` instead averages **signed measurements** over fits before bias/limits of agreement. Mean-fit limits are not limits for a single deployed model. These functions load no participant records or study configurations.

## Scope

The weights come from an internal, expert-reference-assisted comparative study, not blind localization or external clinical validation. Numerical agreement does not establish diagnostic/prognostic utility, physiological correctness, expert replacement or end-to-end workflow savings. Cyclic-origin invariance is an architectural property up to floating arithmetic, not arbitrary-shuffle invariance or evidence of better physiology. Human review, appropriate acquisition/calibration and independent validation remain necessary for any new application.

No upload, telemetry or network access occurs during preparation, prediction, measurement, training or evaluation. Keep user DICOMs, NPZs, masks and outputs outside the public code tree.

