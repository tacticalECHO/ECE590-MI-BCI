"""Compare magnitude pruning levels on the EEGNet time-block protocol."""

from copy import deepcopy
from pathlib import Path

import pandas as pd
import torch
from torch import nn

import run_eegnet as baseline
from data.loader import load_lee2019, parse_subjects
from experiments.cross_subject import sample_matched
from experiments.within_session import split_seeds, split_session
from run_baselines import new_run_dir, save_tables
from utils.metrics import _bootstrap_ci, score_model


SUBJECTS = "all"
DIRECTION = "both"
OUT = Path("results/eegnet_pruning")
RUN_TAG = None
PRUNING_FRACTIONS = (0.1, 0.2, 0.4)
BASELINE_RESULTS = Path("results/eegnet/both/20261124-160122_blocks/results.csv")


@torch.no_grad()
def prune_convolutions(model, fraction):
    n_weights, n_nonzero = 0, 0
    for layer in model.modules():
        if isinstance(layer, nn.Conv2d):
            weight = layer.weight
            lowest = weight.flatten().abs().argsort()[:round(fraction * weight.numel())]
            weight.view(-1)[lowest] = 0
            n_weights += weight.numel()
            n_nonzero += weight.count_nonzero().item()
    return (n_weights - n_nonzero) / n_weights


def fit_pruned_pool(data, pool_ids, *, group_by_subject=False):
    base_model, counts = baseline.fit_training_pool(data, pool_ids, group_by_subject=group_by_subject)
    models = {}
    for fraction in PRUNING_FRACTIONS:
        model = deepcopy(base_model)
        sparsity = prune_convolutions(model, fraction)
        models[fraction] = (model, sparsity)
    return models, counts


def run_evaluations(data, subjects, folds):
    results, predictions = [], []

    def score_variants(models, pool_ids, test_ids, counts, **info):
        for fraction, (model, sparsity) in models.items():
            record, preds = score_model(
                model, data, pool_ids, test_ids, pruning_fraction=fraction, **info,
            )
            record.update(counts, conv_sparsity=sparsity)
            results.append(record)
            predictions.append(preds)

    for index, subject in enumerate(subjects, 1):
        print(f"Evaluating subject {subject} ({index}/{len(subjects)})", flush=True)

        full_ids = data.ids(exclude_subject=subject)
        full_models, full_counts = fit_pruned_pool(data, full_ids, group_by_subject=True)
        score_variants(
            full_models, full_ids, data.ids(subject=subject), full_counts,
            experiment="cross_subject_all_trials", seed=None, test_subject=subject,
            train_session="others", test_session="both",
        )

        for fold in folds:
            for source, target in data.session_pairs(subject, DIRECTION):
                own_ids, test_ids = split_session(data, subject, source, fold, "blocks")
                own_models, own_counts = fit_pruned_pool(data, own_ids)
                matched_ids = sample_matched(data, subject, len(own_ids), fold)
                matched_models, matched_counts = fit_pruned_pool(data, matched_ids)

                target_ids = data.ids(subject=subject, session=target)
                for experiment, models, pool, test, counts, train_session, test_session in (
                    ("within_session", own_models, own_ids, test_ids, own_counts, source, source),
                    ("cross_session", own_models, own_ids, target_ids, own_counts, source, target),
                    ("cross_subject", full_models, full_ids, test_ids, full_counts, "others", source),
                    ("cross_subject_matched", matched_models, matched_ids, test_ids,
                     matched_counts, "others", source),
                ):
                    score_variants(
                        models, pool, test, counts, experiment=experiment, seed=fold,
                        test_subject=subject, train_session=train_session, test_session=test_session,
                    )

    results = pd.DataFrame(results)
    predictions = pd.concat(predictions, ignore_index=True)
    for frame in (results, predictions):
        frame["seed"] = frame["seed"].astype("Int64")
    return results, predictions


def summarize_pruning(results, baseline_results):
    keys = [
        "experiment", "test_subject", "seed", "train_session", "test_session",
        "n_train", "n_test", "n_fit", "n_val",
    ]
    baseline_scores = baseline_results[keys + ["balanced_accuracy"]].rename(
        columns={"balanced_accuracy": "baseline_balanced_accuracy"},
    )
    paired = results.merge(baseline_scores, on=keys, how="left", validate="many_to_one")
    if paired["baseline_balanced_accuracy"].isna().any():
        raise ValueError("Some pruning scores have no matching score in the saved EEGNet baseline.")

    rows = []
    for (experiment, fraction), group in paired.groupby(["experiment", "pruning_fraction"]):
        subject_scores = group.groupby("test_subject")[
            ["balanced_accuracy", "baseline_balanced_accuracy"]
        ].mean()
        delta = subject_scores["balanced_accuracy"] - subject_scores["baseline_balanced_accuracy"]
        low, high = _bootstrap_ci(delta.to_numpy())
        rows.append({
            "experiment": experiment,
            "pruning_fraction": fraction,
            "mean_conv_sparsity": group["conv_sparsity"].mean(),
            "n_subjects": len(subject_scores),
            "mean_balanced_accuracy": subject_scores["balanced_accuracy"].mean(),
            "mean_baseline_balanced_accuracy": subject_scores["baseline_balanced_accuracy"].mean(),
            "delta_vs_baseline": delta.mean(),
            "delta_ci95_low": low,
            "delta_ci95_high": high,
        })
    return pd.DataFrame(rows)


def main():
    subjects = parse_subjects(SUBJECTS)
    folds = split_seeds("blocks", ())
    baseline_results = pd.read_csv(BASELINE_RESULTS, dtype={"seed": "Int64"})
    out_dir = new_run_dir(OUT / DIRECTION, RUN_TAG, "blocks")
    print(f"Loading subjects {subjects} on {baseline.DEVICE}", flush=True)
    data = load_lee2019(subjects, fmin=baseline.FMIN, fmax=baseline.FMAX, resample=128)
    results, predictions = run_evaluations(data, subjects, folds)

    config = {
        "model": "eegnet", "direction": DIRECTION, "split": "blocks",
        "subjects": subjects, "seeds": folds,
        "pruning_method": "layerwise_convolution_weight_magnitude",
        "post_pruning_finetuning": False,
        "baseline_results": BASELINE_RESULTS.as_posix(),
        "fmin": baseline.FMIN, "fmax": baseline.FMAX, "resample_hz": data.sfreq,
        "training_seed": baseline.TRAINING_SEED, "device": baseline.DEVICE,
        "validation_fraction": baseline.VALIDATION_FRACTION,
        "small_pool_batch_size": baseline.SMALL_POOL_BATCH_SIZE,
        "small_pool_dropout": baseline.SMALL_POOL_DROPOUT,
        "small_pool_learning_rate": baseline.SMALL_POOL_LEARNING_RATE,
        "loso_batch_size": baseline.LOSO_BATCH_SIZE,
        "loso_dropout": baseline.LOSO_DROPOUT,
        "loso_learning_rate": baseline.LOSO_LEARNING_RATE,
        "weight_decay": baseline.WEIGHT_DECAY,
        "max_epochs": baseline.MAX_EPOCHS, "patience": baseline.PATIENCE,
    }
    summary = summarize_pruning(results, baseline_results)
    for fraction in PRUNING_FRACTIONS:
        arm_dir = out_dir / f"prune_{100 * fraction:g}"
        arm_dir.mkdir()
        save_tables(
            arm_dir,
            results[results["pruning_fraction"] == fraction],
            predictions[predictions["pruning_fraction"] == fraction],
            {},
            {**config, "pruning_fraction": fraction},
        )

    summary.to_csv(out_dir / "summary.csv", index=False)
    print(summary.round(4).to_string(index=False))
    print("Results written to", out_dir.resolve())


if __name__ == "__main__":
    main()
