"""Evaluate EEGNet on the Lee2019 MI time-block protocol."""

import argparse
from functools import partial
from pathlib import Path

import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from data.loader import DATASETS, load_dataset, parse_subjects, results_root
from experiments.cross_subject import sample_matched
from experiments.within_session import split_seeds, split_session
from models.eegnet import (
    FINAL_POOL_SIZE, GROUP_NORM_GROUPS, LOG_VARIANCE_EPS, NORM_EPS,
    build_eegnet, build_eegnet_group_norm, build_eegnet_logvar_pool, fit_eegnet, random_time_shift,
)
from run_baselines import new_run_dir, save_tables
from utils.metrics import main_view, score_model, summarize, within_chance_tests
from utils.plotting import save_figures


RUNNING_MODEL = "eegnet_time_shift"
DATASET = "lee2019"
SUBJECTS = "all"
DIRECTION = "both"
OUT = Path("results")
RUN_TAG = None
FMIN = 8.0
FMAX = 32.0

TRAINING_SEED = 0
VALIDATION_SPLIT_SEED = 0
VALIDATION_FRACTION = 0.2
SMALL_POOL_BATCH_SIZE = 8
SMALL_POOL_DROPOUT = 0.25
SMALL_POOL_LEARNING_RATE = 3e-3
LOSO_BATCH_SIZE = 64
LOSO_DROPOUT = 0.5
LOSO_LEARNING_RATE = 1e-3
MAX_EPOCHS = 60
PATIENCE = 10
WEIGHT_DECAY = 1e-4
TIME_SHIFT_PROBABILITY = 0.5
TIME_SHIFT_MAX_SAMPLES = 16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_VARIANTS = {
    "eegnet": (build_eegnet, None, {}),
    "eegnet_group_norm": (build_eegnet_group_norm, None, {
        "normalization": {
            "method": "group_norm", "groups_per_layer": GROUP_NORM_GROUPS, "epsilon": NORM_EPS,
        },
    }),
    "eegnet_logvar_pool": (build_eegnet_logvar_pool, None, {
        "final_pooling": {
            "method": "segmented_log_variance", "window": FINAL_POOL_SIZE,
            "stride": FINAL_POOL_SIZE, "variance_correction": 0, "epsilon": LOG_VARIANCE_EPS,
        },
    }),
    "eegnet_time_shift": (
        build_eegnet,
        partial(random_time_shift, max_samples=TIME_SHIFT_MAX_SAMPLES, probability=TIME_SHIFT_PROBABILITY),
        {"training_augmentation": {
            "method": "time_shift", "max_samples": TIME_SHIFT_MAX_SAMPLES,
            "probability": TIME_SHIFT_PROBABILITY, "padding": "reflect",
        }},
    ),
}


def fit_training_pool(
    data, pool_ids, *, group_by_subject=False, build_model=build_eegnet, augment_batch=None,
):
    if group_by_subject:
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=VALIDATION_FRACTION, random_state=VALIDATION_SPLIT_SEED,
        )
        fit_positions, val_positions = next(splitter.split(pool_ids, groups=data.subject[pool_ids]))
        fit_ids, val_ids = pool_ids[fit_positions], pool_ids[val_positions]
        batch_size = LOSO_BATCH_SIZE
        dropout = LOSO_DROPOUT
        learning_rate = LOSO_LEARNING_RATE
    else:
        fit_ids, val_ids = train_test_split(
            pool_ids, test_size=VALIDATION_FRACTION, random_state=VALIDATION_SPLIT_SEED,
            stratify=data.y[pool_ids],
        )
        batch_size = SMALL_POOL_BATCH_SIZE
        dropout = SMALL_POOL_DROPOUT
        learning_rate = SMALL_POOL_LEARNING_RATE
    model = fit_eegnet(
        data.X[fit_ids], data.y[fit_ids], data.X[val_ids], data.y[val_ids],
        device=DEVICE, seed=TRAINING_SEED, dropout=dropout, batch_size=batch_size,
        max_epochs=MAX_EPOCHS, patience=PATIENCE, learning_rate=learning_rate,
        weight_decay=WEIGHT_DECAY, build_model=build_model, augment_batch=augment_batch,
    )
    return model, {"n_fit": len(fit_ids), "n_val": len(val_ids)}


def run_evaluations(
    data, subjects, seeds, direction, split, *, build_model=build_eegnet, augment_batch=None,
):
    fit_pool = fit_training_pool
    if build_model is not build_eegnet or augment_batch is not None:
        fit_pool = partial(fit_pool, build_model=build_model, augment_batch=augment_batch)
    records, predictions = [], []
    for index, subject in enumerate(subjects, 1):
        print(f"Evaluating subject {subject} ({index}/{len(subjects)})", flush=True)

        full_ids = data.ids(exclude_subject=subject)
        full_model, full_counts = fit_pool(data, full_ids, group_by_subject=True)
        record, preds = score_model(
            full_model, data, full_ids, data.ids(subject=subject),
            experiment="cross_subject_all_trials", seed=None, test_subject=subject,
            train_session="others", test_session="both",
        )
        record.update(full_counts)
        records.append(record)
        predictions.append(preds)

        for seed in seeds:
            for source, target in data.session_pairs(subject, direction):
                own_ids, test_ids = split_session(data, subject, source, seed, split)
                own_model, own_counts = fit_pool(data, own_ids)
                matched_ids = sample_matched(data, subject, len(own_ids), seed)
                matched_model, matched_counts = fit_pool(data, matched_ids)

                target_ids = data.ids(subject=subject, session=target)
                for experiment, model, pool, test, counts, train_session, test_session in (
                    ("within_session", own_model, own_ids, test_ids, own_counts, source, source),
                    ("cross_session", own_model, own_ids, target_ids, own_counts, source, target),
                    ("cross_subject", full_model, full_ids, test_ids, full_counts, "others", source),
                    ("cross_subject_matched", matched_model, matched_ids, test_ids,
                     matched_counts, "others", source),
                ):
                    record, preds = score_model(
                        model, data, pool, test, experiment=experiment, seed=seed,
                        test_subject=subject, train_session=train_session, test_session=test_session,
                    )
                    record.update(counts)
                    records.append(record)
                    predictions.append(preds)

    results = pd.DataFrame(records)
    predictions = pd.concat(predictions, ignore_index=True)
    for frame in (results, predictions):
        frame["seed"] = frame["seed"].astype("Int64")
    return results, predictions


def parse_args():
    parser = argparse.ArgumentParser(description="EEGNet time-block evaluation")
    parser.add_argument("--dataset", choices=sorted(DATASETS), default=DATASET,
                        help="non-default datasets are saved under results/<dataset>/")
    parser.add_argument("--model", choices=sorted(MODEL_VARIANTS), default=RUNNING_MODEL)
    parser.add_argument("--subjects", default=SUBJECTS)
    parser.add_argument("--tag", default=RUN_TAG)
    parser.add_argument("--training-seed", type=int, default=TRAINING_SEED)
    return parser.parse_args()


def main():
    global TRAINING_SEED
    args = parse_args()
    TRAINING_SEED = args.training_seed
    running_model, dataset = args.model, args.dataset
    build_model, augment_batch, variant_config = MODEL_VARIANTS[running_model]
    subjects = parse_subjects(args.subjects, dataset)
    split = "blocks"
    seeds = split_seeds(split, ())
    out_dir = new_run_dir(results_root(OUT, dataset) / running_model / DIRECTION, args.tag, split)
    print(f"Dataset: {DATASETS[dataset]['name']}")
    print(f"Model: {running_model}")
    print(f"Training seed: {TRAINING_SEED}, validation split seed: {VALIDATION_SPLIT_SEED}")
    print(f"Split: {split}, folds: {seeds}")

    print(f"Loading subjects...{subjects}")
    data = load_dataset(dataset, subjects, fmin=FMIN, fmax=FMAX, resample=128)
    print("Class counts:", pd.Series(data.y).value_counts().to_dict())

    results, predictions = run_evaluations(
        data, subjects, seeds, DIRECTION, split, build_model=build_model, augment_batch=augment_batch,
    )
    tables = summarize(results)
    chance = within_chance_tests(predictions)
    if chance is not None:
        tables["within_chance_tests"] = chance

    config = {
        "run": out_dir.name, "model": running_model, "dataset": DATASETS[dataset]["description"],
        "direction": DIRECTION, "split": split,
        "subjects": subjects, "seeds": seeds, "fmin": FMIN, "fmax": FMAX,
        "resample_hz": data.sfreq,
        "validation_fraction": VALIDATION_FRACTION,
        "validation_split_seed": VALIDATION_SPLIT_SEED,
        "training_seed": TRAINING_SEED, "device": DEVICE,
        "small_pool_batch_size": SMALL_POOL_BATCH_SIZE, "small_pool_dropout": SMALL_POOL_DROPOUT,
        "small_pool_learning_rate": SMALL_POOL_LEARNING_RATE,
        "loso_batch_size": LOSO_BATCH_SIZE, "loso_dropout": LOSO_DROPOUT,
        "loso_learning_rate": LOSO_LEARNING_RATE,
        "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
        "weight_decay": WEIGHT_DECAY,
        **variant_config,
    }
    save_tables(out_dir, results, predictions, tables, config)
    save_figures(out_dir)

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        for title, name, digits in [("SUMMARY", "summary", 3), ("BY SESSION DIRECTION", "direction_summary", 3),
                                    ("PER SUBJECT", "subject_summary", 3), ("STATISTICS", "statistics", 4)]:
            print(f"\n{title}\n", main_view(tables[name]).round(digits).to_string(index=False))
    print("\nResults written to", out_dir.resolve())


if __name__ == "__main__":
    main()
