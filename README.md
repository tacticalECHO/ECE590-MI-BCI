# ECE590 Motor-Imagery BCI Generalization

Baselines for cross-session and cross-subject generalization of left/right-hand motor imagery on the Lee2019 (OpenBMI) dataset, loaded through MOABB.

## Setup

```bash
conda create -n mibci python=3.11
conda activate mibci
pip install -r requirements.txt
```

Raw data (about 61 GB for all 54 subjects) is downloaded by MOABB on first use. Preprocessed epochs are cached per subject under `<MNE_DATA>/ECE590-cache`.

## Usage

```bash
python run_baselines.py --subjects all --direction both --split random --tag all54_random
python run_baselines.py --subjects all --direction both --split blocks --tag all54_blocks
python run_baselines.py --direction both --tag all54_blocks --plot-only
```

Validation on BNCI2014_001 (BCI Competition IV 2a, 9 subjects, 22 channels, left/right hand only) uses the same preprocessing and protocol; results are written to `results/bnci2014_001/<model>/<direction>/<tag>/`:

```bash
python run_baselines.py --dataset bnci2014_001 --subjects all --direction both --split blocks --tag all9_blocks
python run_eegnet.py --dataset bnci2014_001 --model eegnet --tag all9_blocks
python run_eegnet.py --dataset bnci2014_001 --model eegnet --training-seed 1 --tag all9_blocks_seed1
```

CSP+LDA hyperparameter sensitivity (20 configurations on the same time-block splits; `--resume` continues an interrupted run, `--n-jobs` sets how many configurations run in parallel, each needing up to about 14 GB of memory with all 54 subjects):

```bash
python run_sensitivity.py --subjects all --split blocks --tag all54_blocks --n-jobs 1
python run_sensitivity.py --subjects all --split blocks --tag all54_blocks --n-jobs 1 --resume
```

Paired cross-subject ICA ablation (1--40 Hz ICA fit, then identical 8--32 Hz
CSP+LDA evaluation for the baseline and cleaned conditions):

```bash
python run_ica_ablation.py --subjects all --direction both --split blocks --ica-seed 0 --tag all54_ica
python run_ica_ablation.py --subjects all --direction both --split blocks --ica-seed 1 --tag all54_ica_seed1
python run_ica_ablation.py --subjects all --direction both --split blocks --ica-seed 2 --tag all54_ica_seed2
```

Lee2019_MI has no dedicated EOG channel, so the ICA experiment uses Fp1/Fp2 as
pre-declared ocular proxies and removes at most two automatically flagged
components per subject/session recording (absolute correlation threshold 0.3).
This is label-free recording-level
preprocessing; the held-out recording contributes unlabeled data to its own ICA
decomposition. The run config records this scope explicitly.

Within- and cross-session ICA ablation with ICA fit on training data only
(same 1--40 Hz fit band, Fp1/Fp2 proxies, threshold and 8--32 Hz CSP+LDA
evaluation as above):

```bash
python run_ica_session.py --subjects all --direction both --ica-seed 0 --n-jobs 8 --threads 3 --tag all54_ica_seed0
```

In each time-block fold, ICA is fit without labels to the three training
blocks of the source session and applied unchanged to the training blocks, the
held-out block (`within_session`) and the whole target session
(`cross_session`). No test trial is used to fit ICA or to select components.
Results are written to `results/ica_session/csp_lda/<direction>/<tag>/`.

### ICA stability result

The full 54-subject experiment was repeated with three FastICA initialization
seeds. Delta is ICA minus baseline balanced accuracy.

| ICA seed | Cross-subject delta | Wilcoxon p | All-trials delta | Wilcoxon p |
|---:|---:|---:|---:|---:|
| 0 | -0.00141 | 0.0939 | -0.00120 | 0.1510 |
| 1 | +0.00058 | 0.2192 | +0.00083 | 0.2123 |
| 2 | -0.00279 | 0.0158 | -0.00241 | 0.0178 |

Across the three ICA seeds, the mean delta was -0.00121 for `cross_subject`
and -0.00093 for `cross_subject_all_trials`. All 108 subject/session ICA fits
converged for every seed. The direction varies slightly with initialization,
but ICA does not provide a stable improvement over the paired baseline. Seed 2
shows a small negative signed-rank result, while its bootstrap confidence
interval for the mean still includes zero.

### Within- and cross-session ICA result

`run_ica_session.py` repeats the ablation for the within-session and
cross-session conditions with ICA fit only on the training blocks of each fold
(432 ICA fits per seed: 54 subjects × 2 source sessions × 4 folds). Each fit
removed one or two components (mean 1.42), and 429–430 of 432 fits converged
for each seed. Values are per-subject means over the three FastICA seeds; delta
is ICA minus baseline balanced accuracy with a bootstrap 95% CI and a two-sided
Wilcoxon test over 54 subjects.

| Condition | Baseline | ICA | Delta | Improved / worsened | Wilcoxon p |
|---|---:|---:|---:|---:|---:|
| `within_session` | 0.7050 | 0.7042 | −0.0008 [−0.0062, +0.0044] | 26 / 25 | 0.94 |
| `cross_session` | 0.6128 | 0.6118 | −0.0010 [−0.0038, +0.0016] | 28 / 25 | 0.66 |
| `G_session` | 0.0921 | 0.0924 | +0.0002 [−0.0056, +0.0060] | 28 / 25 | 0.59 |

The per-seed mean deltas are −0.0014, −0.0009 and −0.0000 (`within_session`)
and −0.0014, −0.0007 and −0.0009 (`cross_session`); no seed reaches p < 0.4.
With no test data used to fit ICA, ocular-proxy ICA produces no consistent change
in within-session or cross-session accuracy or in the session gap, consistent with
the cross-subject result above. Applying an ICA fit on one session to the other
session also produces no detectable change in cross-session accuracy. The baseline here is filtered from 1–40 Hz data
to 8–32 Hz, so it differs slightly from the main CSP+LDA results
(`within_session` 0.705 vs 0.711, `cross_session` 0.613 vs 0.617).

Results are in `results/ica_session/csp_lda/both/all54_ica_seed0`,
`all54_ica_seed1` and `all54_ica_seed2`.

| Option | Values |
|---|---|
| `--dataset` | `lee2019` (default) or `bnci2014_001` |
| `--subjects` | `all` or comma-separated IDs (1-54 for Lee2019, 1-9 for BNCI2014_001) |
| `--direction` | `1to2`, `2to1`, `both` |
| `--split` | `random` (stratified 75/25 per seed), `chrono` (last 25% held out), `blocks` (4 contiguous time blocks) |
| `--seeds` | comma-separated split seeds, default `0..9` |
| `--ica-seed` | FastICA initialization seed (ICA runner only) |
| `--tag` | run folder name; existing runs are never overwritten |

Results are written to `results/<model>/<direction>/<tag>/`.
ICA-ablation results are written to
`results/ica_ablation/csp_lda/<direction>/<tag>/`.

### EEGNet

EEGNet-8,2 requires PyTorch in the project environment.

```bash
python run_eegnet.py
```

By default, it evaluates all 54 Lee2019 subjects in both session directions using four contiguous time blocks.
It reports balanced accuracy for the conditions below, including the supplementary matched-training-size control.
Set `RUNNING_MODEL` at the top of `run_eegnet.py` to choose an EEGNet variant.
Set `TRAINING_SEED` there to vary training randomness with the original training and validation splits.

| `RUNNING_MODEL` | Model class | Configuration | Output directory |
|---|---|---|---|
| `eegnet` | `EEGNet` | BatchNorm and two average pooling layers | `results/eegnet/<direction>/<tag>/` |
| `eegnet_group_norm` | `EEGNetGroupNorm` | GroupNorm with four groups in all three normalization layers | `results/eegnet_group_norm/<direction>/<tag>/` |
| `eegnet_logvar_pool` | `EEGNetLogVarPool` | Segmented log-variance pooling at the second pooling layer, with window and stride 8 | `results/eegnet_logvar_pool/<direction>/<tag>/` |
| `eegnet_time_shift` | `EEGNet` | Each training trial has a 50% chance of a shift of up to 16 samples (125 ms), shared across electrodes and padded by reflection | `results/eegnet_time_shift/<direction>/<tag>/` |

All variants use the same data splits and evaluation protocol. Each run records
the selected variant in `config.json`.

Run the layerwise convolution magnitude-pruning experiment from the repository root:

```bash
python -m experiment_eeg.run_pruning
```

Set pruning fractions and the saved baseline CSV path at the top of
`experiment_eeg/run_pruning.py`. The default fractions are 10%, 20% and 40%.
Results are saved under `results/eegnet_pruning/both/<tag>/`.
The referenced baseline CSV is included under
`results/eegnet/both/20261124-160122_blocks/`.
Saved EEGNet runs include CSV tables, per-trial predictions, JSON configurations
and available figures.

### Few-shot EEGNet calibration

Evaluate subject adaptation after leave-one-subject-out (LOSO) training, using
EEGNet-8,2, all 54 subjects, both sessions and four contiguous time blocks.
The source model is trained only on the other subjects. For each target session
and fold, one block is held out for testing, while class-balanced calibration
trials are drawn from the other three blocks. Calibration sizes are 1, 2, 5,
10 and 20 labeled trials per class, with five sampling seeds (0--4) and nested
subsets. Zero-shot, classifier-only and full fine-tuning are evaluated on the
same test trials. Each adaptation starts from the same source model.

```bash
python run_calibration.py --subjects all --direction both --model eegnet --device cuda --tag all54_few_shot
```

| Calibration method | Learning rate | Epochs |
|---|---:|---:|
| Classifier-only | 5e-4 | 20 |
| Full fine-tuning | 1e-4 | 10 |

Both methods use AdamW (weight decay 1e-4, batch size 64), fixed source
channel normalization and BatchNorm running statistics, no dropout or
augmentation during adaptation, and no target validation or early stopping.
Classifier-only updates only the classification layer, while full fine-tuning
updates all trainable parameters.

The method-specific learning rates and epoch counts listed above are fixed
across subjects and calibration sizes; no hyperparameter search is performed
during the reported run. These settings were informed by preliminary experiments
on the same subject cohort, so independent validation remains necessary.

| Calibration option | Values |
|---|---|
| `--targets` | Optional subset of held-out subjects; the source cohort is unchanged |
| `--sizes` | Trials per class, default `1,2,5,10,20` (zero-shot is automatic) |
| `--seeds` | Calibration sampling seeds, default `0,1,2,3,4` |
| `--methods` | `classifier_only full` (default both) |
| `--lr`, `--epochs` | Optional shared overrides for both methods |
| `--classifier-lr`, `--classifier-epochs` | Optional classifier-only overrides, taking precedence over shared overrides |
| `--local-only` | Keep outputs under the ignored `.few_shot_local/` directory |
| `--resume` | Continue an incomplete run with identical settings, code and tag |

Use the same command with `--resume` to continue an interrupted run.
Completed results are never overwritten. Checkpoints and intermediate files
are stored under the gitignored `.few_shot_local/` directory.
Results are written to `results/few_shot/<model>/<direction>/<tag>/`.

## Conditions

| Name | Training data | Test data |
|---|---|---|
| `within_session` | 75% of the source session | remaining 25% of the source session |
| `cross_session` | same 75% of the source session | all trials of the target session |
| `cross_subject` | all trials of the other subjects (LOSO) | same 25% as `within_session` |
| `cross_subject_all_trials` | all trials of the other subjects (LOSO) | all trials of the held-out subject |

Gaps: `G_session = within_session - cross_session`, `G_subject = within_session - cross_subject`. The primary metric is balanced accuracy. Group statistics use a Wilcoxon signed-rank test and a bootstrap 95% CI over subjects; with `--split blocks`, per-subject binomial tests against chance are added.

`cross_subject_matched` (a random sample of the other subjects' trials matched to the within-session training size) is a supplementary control kept in the CSV files only. The sample is stratified by subject and class when it can hold every subject-class pair and by class only otherwise; on Lee2019 the 75-trial pools are stratified by class only and cover 39–45 of the 53 other subjects.

## Results

CSP (6 components) + LDA, all 54 subjects, both session directions. Values are the mean over subjects of balanced accuracy (conditions) or balanced-accuracy difference (gaps), with bootstrap 95% CIs over subjects. Wilcoxon p-values are one-sided against 0.5 for conditions and two-sided against 0 for gaps.

| Metric | Random split, 10 seeds | p | Time blocks, 4 folds | p |
|---|---|---|---|---|
| `within_session` | 0.707 [0.669, 0.747] | < 1e-9 | 0.711 [0.673, 0.750] | < 1e-9 |
| `cross_session` | 0.618 [0.583, 0.656] | < 1e-9 | 0.617 [0.582, 0.656] | < 1e-8 |
| `cross_subject` | 0.646 [0.614, 0.680] | < 1e-9 | 0.647 [0.616, 0.682] | < 1e-9 |
| `G_session` | 0.088 [0.069, 0.109] | < 1e-9 | 0.093 [0.073, 0.115] | < 1e-8 |
| `G_subject` | 0.061 [0.030, 0.093] | 0.001 | 0.063 [0.033, 0.095] | < 0.001 |

| Direction | `within_session` | `cross_session` | `G_session` | `G_subject` |
|---|---|---|---|---|
| Session 1 → 2 | 0.694 | 0.624 | 0.070 | 0.052 |
| Session 2 → 1 | 0.727 | 0.611 | 0.116 | 0.075 |

Direction values are from the time-block split.

- Both gaps are positive and significant. Generalizing to a new session costs more than generalizing to a new subject when the cross-subject model is trained on all 53 other subjects.
- The cross-subject model uses about 140 times more training trials than the within-session model, so `G_subject` is a conservative estimate of the subject shift.
- Random and time-block splits agree (per-subject within-session correlation 0.97), which suggests that temporal correlations do not substantially inflate within-session accuracy under the random split.
- Within-session accuracy is significantly above chance (binomial test, p < 0.05) for 43 of 54 subjects.

Full tables and figures are in `results/csp_lda/both/all54_random` and `results/csp_lda/both/all54_blocks`.

### CSP+LDA sensitivity

The baseline configuration (6 CSP components, no CSP regularization, LDA without shrinkage) was compared with a grid of 20 configurations: 2, 4, 6, 8 or 10 CSP components × CSP covariance regularization (none or Ledoit-Wolf) × LDA shrinkage (none or automatic). Every configuration was evaluated on the same 54 subjects, both directions and the same four time-block folds. No configuration was selected on the test data; the default configuration reproduces the main time-block results exactly.

| Metric | Default | Range over 20 configurations | Best configuration | Best minus default | Default rank |
|---|---|---|---|---|---|
| `within_session` | 0.711 | 0.650 – 0.719 | 10 components, no regularization | +0.008 | 9 |
| `cross_session` | 0.617 | 0.596 – 0.624 | 6 components, Ledoit-Wolf + shrinkage | +0.007 | 9 |
| `cross_subject` | 0.647 | 0.514 – 0.654 | 8 components, shrinkage | +0.007 | 11 |
| `G_session` | 0.093 | 0.052 – 0.109 | | | |
| `G_subject` | 0.063 | 0.057 – 0.139 | | | |

- `G_session` and `G_subject` are significantly positive in all 20 configurations (largest Wilcoxon p = 1e-6 and 0.002; smallest lower CI bound 0.035 and 0.027). All three conditions are above chance in every configuration.
- With 6 or more components, every accuracy is within 0.01 of the best configuration, much less than the width of the subject-level CIs (about ±0.04). Per-subject within-session accuracy correlates with the default at r ≥ 0.91 for every configuration.
- The number of components is the only setting with a large effect. Two components leave cross-subject accuracy near chance (0.514), which inflates `G_subject` to 0.139; from 6 components on, `G_subject` stays between 0.057 and 0.070.
- `G_session` grows with the number of components (0.052 at 2, 0.109 at 10): extra components raise within-session accuracy but not cross-session accuracy, so they capture session-specific patterns.
- Regularization and shrinkage change any accuracy by at most 0.011 for a fixed number of components. At 6 components they raise cross-session accuracy by 0.007 and lower `G_session` from 0.093 to 0.081.

Tables and the figure are in `results/csp_lda_sensitivity/both/all54_blocks` (`robustness.csv`, `sensitivity_summary.csv`, `sensitivity.png`); per-configuration results are under `configs/`.

### EEGNet results

EEGNet-8,2 (`eegnet`), all 54 subjects, both directions, the same four time-block folds as CSP+LDA. EEGNet values are the per-subject mean over training seeds 0, 1 and 2 with fixed data and validation splits. Conditions are tested one-sided against 0.5 and gaps two-sided against 0; differences are EEGNet minus CSP+LDA per subject with two-sided Wilcoxon tests. All CIs are bootstrap 95% CIs over subjects.

| Metric | EEGNet (3 seeds) | p | CSP+LDA | Difference | Subjects where EEGNet is higher | p |
|---|---|---|---|---|---|---|
| `within_session` | 0.630 [0.594, 0.668] | < 1e-9 | 0.711 | −0.081 [−0.106, −0.057] | 9/54 | < 1e-6 |
| `cross_session` | 0.599 [0.566, 0.636] | < 1e-9 | 0.617 | −0.019 [−0.037, −0.002] | 22/54 | 0.053 |
| `cross_subject` | 0.722 [0.689, 0.756] | < 1e-9 | 0.647 | +0.074 [+0.057, +0.093] | 48/54 | < 1e-7 |
| `cross_subject_matched` | 0.507 [0.504, 0.511] | < 0.001 | 0.511 | −0.004 [−0.011, +0.002] | 26/54 | 0.46 |
| `G_session` | 0.031 [0.019, 0.045] | < 1e-5 | 0.093 | −0.062 [−0.083, −0.043] | 13/54 | < 1e-6 |
| `G_subject` | −0.092 [−0.123, −0.060] | < 1e-5 | 0.063 | −0.155 [−0.187, −0.125] | 6/54 | < 1e-8 |

Seed means for EEGNet: `within_session` 0.631, 0.628, 0.629; `cross_session` 0.603, 0.594, 0.598; `cross_subject` 0.712, 0.723, 0.730.

- EEGNet is weaker than CSP+LDA when trained on about 60 trials from one session of one subject, and stronger when trained on all trials of the other 53 subjects. As a result, `G_subject` is negative for EEGNet: a model trained on other subjects outperforms one trained on the test subject's own session.
- With a training pool matched to the within-session size, both models are near chance in the cross-subject condition (EEGNet 0.507, CSP+LDA 0.511). The cross-subject advantage of EEGNet therefore depends strongly on the size of the pooled training set. The control does not separate pool size from the number of subjects in the pool, so it does not show that subject-invariant features are absent.
- EEGNet's `G_session` is significantly positive but smaller than for CSP+LDA, mainly because its within-session accuracy is lower; its cross-session accuracy is also lower than CSP+LDA's.
- Training randomness alone changes `cross_subject` by up to 0.018 between seeds (seed 2 minus seed 0, Wilcoxon p = 0.005), so single-seed differences of this size are not evidence of a real effect.

#### Hyperparameter selection

The within-session and cross-session models are trained on small pools (about 60 trials after the validation split), so their batch size, learning rate and dropout were tuned. Selection used validation balanced accuracy from the validation split inside each training pool, never the test blocks. Batch size (64, 32, 16, 8) was chosen on 6 development subjects and checked on 6 other subjects; learning rate (0.0003, 0.001, 0.003) and dropout (0.25, 0.5) were then chosen by a 3 × 2 grid on the same 24 validation folds. The 12 development subjects are part of the 54-subject cohort. The LOSO models kept the initial settings (batch size 64, learning rate 0.001, dropout 0.5).

The three 54-subject runs with training seed 0 show the effect of the selected settings:

| Run | Batch size | Learning rate | Dropout | `within_session` | `cross_session` | `cross_subject` |
|---|---|---|---|---|---|---|
| `20261124-022700_blocks` (initial) | 64 | 0.001 | 0.5 | 0.525 | 0.521 | 0.710 |
| `20261124-135219_blocks` | 8 | 0.001 | 0.5 | 0.604 | 0.581 | 0.713 |
| `20261124-160122_blocks` (final) | 8 | 0.003 | 0.25 | 0.631 | 0.603 | 0.712 |

Only the final configuration is used in the results above and in the comparisons below.

#### EEGNet variants

Each variant changes one component of EEGNet and is compared with the baseline on the same splits (paired differences over 54 subjects, bootstrap 95% CI).

| Variant | Seeds | `within_session` | `cross_session` | `cross_subject` |
|---|---|---|---|---|
| GroupNorm | 0 | −0.048 [−0.071, −0.027] | −0.036 [−0.057, −0.019] | +0.013 [+0.000, +0.025] |
| Log-variance pooling | 0 | −0.057 [−0.076, −0.038] | −0.041 [−0.057, −0.024] | +0.004 [−0.010, +0.019] |
| Time-shift augmentation | 0, 1, 2 | +0.005 [−0.002, +0.011] | +0.001 [−0.003, +0.004] | −0.002 [−0.007, +0.004] |
| Pruning 10% (no retraining) | 0 | +0.001 [−0.002, +0.003] | −0.000 [−0.002, +0.002] | +0.000 [−0.003, +0.004] |
| Pruning 20% (no retraining) | 0 | −0.001 [−0.005, +0.004] | −0.001 [−0.004, +0.001] | −0.002 [−0.008, +0.005] |
| Pruning 40% (no retraining) | 0 | −0.003 [−0.009, +0.003] | −0.003 [−0.006, +0.000] | −0.024 [−0.039, −0.010] |

- GroupNorm and log-variance pooling clearly hurt the small-pool conditions. Their small cross-subject gains are single-seed results within the seed-to-seed variation of 0.018 and are not considered reliable.
- Time-shift augmentation has no effect over three seeds.
- Pruning up to 20% of the convolution weights produces no detectable loss; at 40% the cross-subject model loses 0.024.
- None of the variants improves on the original EEGNet, so the original model is the one reported.

Single-seed variants are compared with baseline seed 0 (`results/eegnet/both/20261124-160122_blocks`), time shift with the three baseline seeds (`20261124-160122_blocks`, `20261125-233125_blocks`, `20261126-032934_blocks`). Variant results are under `results/eegnet_group_norm`, `results/eegnet_logvar_pool`, `results/eegnet_time_shift` and `results/eegnet_pruning`.

### BNCI2014_001 validation

The CSP+LDA baseline was repeated on BNCI2014_001 with the same pipeline: left/right-hand trials, 8–32 Hz, 128 Hz, 4 s epochs from cue onset, 4 contiguous time blocks per session, both directions. Each subject has 144 trials per session (72 per class), so each test block holds 36 trials, and leave-one-subject-out training uses only 8 other subjects.

| Metric | BNCI2014_001, 9 subjects | p | Lee2019, 54 subjects |
|---|---|---|---|
| `within_session` | 0.784 [0.695, 0.868] | 0.002 | 0.711 |
| `cross_session` | 0.735 [0.649, 0.818] | 0.002 | 0.617 |
| `cross_subject` | 0.658 [0.593, 0.731] | 0.002 | 0.647 |
| `G_session` | 0.049 [0.021, 0.083] | 0.012 | 0.093 |
| `G_subject` | 0.125 [0.077, 0.175] | 0.004 | 0.063 |

- Both gaps are again positive and significant, so the main finding replicates: within-session accuracy does not transfer fully to a new session or a new subject.
- The order of the gaps is reversed. With 8 training subjects instead of 53, cross-subject accuracy stays near the Lee2019 level while within-session accuracy is higher, so `G_subject` exceeds `G_session`. The relative size of the two gaps therefore depends on the dataset and on the size of the cross-subject training pool, and should not be generalized from Lee2019 alone.
- With 9 subjects the smallest possible two-sided Wilcoxon p is 0.004, and the CIs are wide; this is a consistency check, not an independent estimate. Within-session accuracy is above chance for 9 of 9 subjects.

EEGNet-8,2 (`eegnet`) was run on the same splits with training seeds 0, 1 and 2 and the hyperparameters fixed from the Lee2019 runs, so none of them was tuned on BNCI2014_001. EEGNet values are the mean over the three seeds for each subject. Differences are EEGNet minus CSP+LDA per subject, with two-sided Wilcoxon tests (n = 9).

| Metric | CSP+LDA | EEGNet (3 seeds) | Difference | Subjects where EEGNet is higher | p |
|---|---|---|---|---|---|
| `within_session` | 0.784 | 0.700 | −0.084 | 2/9 | 0.027 |
| `cross_session` | 0.735 | 0.689 | −0.046 | 3/9 | 0.14 |
| `cross_subject` | 0.658 | 0.697 | +0.038 | 6/9 | 0.13 |
| `G_session` | 0.049 | 0.011 | −0.039 | 3/9 | 0.098 |
| `G_subject` | 0.125 | 0.003 | −0.122 | 0/9 | 0.004 |

Seed means for EEGNet: `within_session` 0.684, 0.709, 0.706; `cross_session` 0.681, 0.694, 0.692; `cross_subject` 0.693, 0.687, 0.710.

- The direction of every difference matches Lee2019: EEGNet is weaker than CSP+LDA when trained on one session of one subject and stronger when trained on other subjects. Only the within-session difference and the `G_subject` difference are significant with 9 subjects.
- EEGNet's gaps are not significant (`G_session` 0.011, p = 0.43; `G_subject` 0.003, p = 1.0). This reflects weak within-session training rather than better generalization: with 86 training trials, EEGNet's within-session accuracy is above chance for 5 or 6 of 9 subjects depending on the seed (CSP+LDA: 9 of 9), and subjects 2, 5 and 7 stay near 0.5 on average.

Full tables are in `results/bnci2014_001/csp_lda/both/all9_blocks` and `results/bnci2014_001/eegnet/both/all9_blocks` (seed 0), `all9_blocks_seed1` and `all9_blocks_seed2`.

### Few-shot EEGNet calibration results

The experiment covers 54 subjects, two sessions and four test blocks,
with five calibration sampling seeds for each nonzero size. Balanced accuracy
(BA) and gains are averaged over seeds, folds and sessions within each subject,
then over subjects. Gains are relative to the matched zero-shot baseline;
95% confidence intervals use subject-level bootstrap resampling and p-values
use two-sided paired Wilcoxon tests with Holm correction across the ten
method/size comparisons. The zero-shot mean BA is 71.24%.

| Trials per class | Classifier-only BA | Gain (pp) | Holm p | Full fine-tuning BA | Gain (pp) | Holm p |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 71.85% | +0.61 | 0.12 | 73.31% | +2.07 | 1.82e-5 |
| 2 | 72.39% | +1.15 | 0.00693 | 73.78% | +2.54 | 3.97e-6 |
| 5 | 73.13% | +1.88 | 3.06e-5 | 74.29% | +3.05 | 1.23e-6 |
| 10 | 73.72% | +2.48 | 5.86e-6 | 74.77% | +3.53 | 9.50e-8 |
| 20 | 74.29% | +3.04 | 1.23e-6 | 75.00% | +3.76 | 3.40e-8 |

At 20 trials per class, classifier-only improves 44/54 subjects (gain 95% CI
[2.08, 4.08] pp); full fine-tuning improves 49/54 subjects (gain 95% CI
[2.90, 4.65] pp). Both methods show increasing mean BA with calibration size.
Full fine-tuning has a larger mean gain at every evaluated size and is
significantly better than zero-shot at all five sizes; classifier-only shows
significant gains from two trials per class (Holm-adjusted p < 0.05).
Full fine-tuning at five trials per class achieves a similar mean gain to
classifier-only at 20 trials per class (+3.05 vs. +3.04 pp).
These p-values test each method against zero-shot, not against the other method.
The findings are exploratory given the post-hoc selection of hyperparameters
on the same cohort.

Tables, calibration trial IDs, configuration and four figures are in
`results/few_shot/eegnet/both/all54_few_shot/`.

## Layout

```
data/loader.py              Lee2019 and BNCI2014_001 loading, caching, session directions
models/csp_lda.py           CSP + LDA pipeline
models/eegnet.py            PyTorch EEGNet-8,2 model and training
experiments/                within-session, cross-session, cross-subject runs
experiments/ica_ablation.py paired recording-level ICA ablation
experiments/ica_session.py  within/cross-session ICA ablation, ICA fit on training blocks
experiments/sensitivity.py  CSP+LDA hyperparameter grid
utils/metrics.py            scores, gap tables, statistics
utils/plotting.py           figures
run_baselines.py            command-line entry point
run_eegnet.py               EEGNet time-block evaluation entry point
experiment_eeg/run_pruning.py EEGNet magnitude-pruning experiment
run_ica_ablation.py         ICA ablation command-line entry point
run_ica_session.py          within/cross-session ICA ablation entry point
run_sensitivity.py          CSP+LDA sensitivity command-line entry point
results/                    saved runs
experiments/calibration.py  paired few-shot EEGNet adaptation and statistics
utils/calibration_plotting.py calibration learning curves and paired figures
run_calibration.py          fixed few-shot calibration command-line entry point
```
