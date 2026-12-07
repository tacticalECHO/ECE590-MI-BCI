"""Run paired EEGNet few-shot adaptation without changing the baseline runner."""
import argparse
import hashlib
import json
import re
from pathlib import Path
from datetime import datetime
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch

import run_eegnet as baseline
from data.loader import load_lee2019, parse_subjects
from experiments.within_session import split_seeds
from experiments.calibration import METHODS, check_splits, run_subject, summarize
from utils.calibration_plotting import save_calibration_figures

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / ".few_shot_local"

# Validation-informed final fixed configuration (no tuning at runtime).
FIXED_PARAMS = {
    "classifier_only": {"lr": 5e-4, "epochs": 20},
    "full": {"lr": 1e-4, "epochs": 10},
}


def fixed_parameters(a):
    """Preserve shared overrides; method-specific overrides take precedence."""
    params = {method: dict(values) for method, values in FIXED_PARAMS.items()}
    for values in params.values():
        if a.lr is not None:
            values["lr"] = a.lr
        if a.epochs is not None:
            values["epochs"] = a.epochs
    if a.classifier_lr is not None:
        params["classifier_only"]["lr"] = a.classifier_lr
    if a.classifier_epochs is not None:
        params["classifier_only"]["epochs"] = a.classifier_epochs
    return params


def ints(text):
    try:
        values = [int(s) for s in text.split(",")]
    except ValueError as e:
        raise argparse.ArgumentTypeError("Expected comma-separated integers") from e
    if not values or len(set(values)) != len(values) or min(values) < 0:
        raise argparse.ArgumentTypeError("Use unique non-negative integers")
    return sorted(values)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--subjects", default="all", help="Source cohort including held-out targets")
    p.add_argument("--targets", default=None, help="Optional subset to evaluate; source cohort stays unchanged")
    p.add_argument("--direction", choices=("both", "1to2", "2to1"), default="both")
    p.add_argument("--model", choices=tuple(baseline.MODEL_VARIANTS), default="eegnet")
    p.add_argument("--sizes", type=ints, default=[1,2,5,10,20], help="Positive trials per class; zero-shot always included")
    p.add_argument("--seeds", type=ints, default=[0,1,2,3,4], help="Calibration sampling seeds")
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    p.add_argument("--epochs", type=int, default=None, help="Override epochs for both methods")
    p.add_argument("--lr", type=float, default=None, help="Override LR for both methods")
    p.add_argument("--classifier-epochs", type=int, default=None, help="Override classifier-only epochs (default 20)")
    p.add_argument("--classifier-lr", type=float, default=None, help="Override classifier-only LR (default 5e-4)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--training-seed", type=int, default=baseline.TRAINING_SEED)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--tag", default=None)
    p.add_argument("--resume", action="store_true", help="Resume a run with exactly the same settings and tag")
    p.add_argument("--local-only", action="store_true", help="Keep all outputs under the gitignored local folder")
    a = p.parse_args()
    a.fixed_params = fixed_parameters(a)
    if (not a.sizes or min(a.sizes) < 1 or a.batch_size < 1
            or any(v["epochs"] < 1 or not np.isfinite(v["lr"]) or v["lr"] <= 0
                   for v in a.fixed_params.values())
            or not np.isfinite(a.weight_decay) or a.weight_decay < 0 or a.training_seed < 0):
        p.error("Invalid training settings; sizes must be positive (zero-shot is automatic)")
    if len(set(a.methods)) != len(a.methods):
        p.error("Methods must be unique")
    if a.resume and not a.tag:
        p.error("--resume requires --tag")
    a.tag = a.tag or f"{datetime.now():%Y%m%d-%H%M%S}_blocks"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", a.tag):
        p.error("Invalid tag")
    return a


def fingerprint(data):
    """Bind resume/checkpoints to the exact ordered input arrays."""
    h = hashlib.sha256()
    for arr in (data.X, data.y, data.subject, data.session):
        arr = np.ascontiguousarray(arr)
        h.update(str((arr.shape, arr.dtype)).encode())
        h.update(memoryview(arr).cast("B"))
    h.update(repr((data.sfreq, data.ch_names)).encode())
    return h.hexdigest()


def code_hashes():
    files = ("run_calibration.py", "run_eegnet.py", "data/loader.py", "models/eegnet.py",
             "experiments/within_session.py", "experiments/calibration.py", "utils/metrics.py", "utils/calibration_plotting.py")
    return {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in files}


def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def write_csv(path, frame):
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def checkpoint_model(data, subject, path, build_model, augment_batch):
    if path.exists():
        # Only read checkpoints created by this runner in the matching local run.
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model = build_model(*data.X.shape[1:], dropout=baseline.LOSO_DROPOUT)
        model.load_state_dict(saved["state_dict"])
        model.classes_ = np.asarray(saved["classes"])
        return model.to(baseline.DEVICE), saved["counts"]
    ids = data.ids(exclude_subject=subject)
    if np.any(data.subject[ids] == subject):
        raise RuntimeError("Held-out subject entered source pool")
    model, counts = baseline.fit_training_pool(data, ids, group_by_subject=True,
                                                 build_model=build_model, augment_batch=augment_batch)
    tmp = path.with_suffix(".tmp")
    torch.save({"state_dict": {k:v.detach().cpu() for k,v in model.state_dict().items()},
                "classes": model.classes_.tolist(), "counts": counts}, tmp)
    tmp.replace(path)
    return model, counts


def method_title(method):
    return {"classifier_only": "Classifier-only", "full": "Full fine-tuning",
            "zero_shot": "Zero-shot"}.get(method, method)


def print_subject_summary(results, subject, i, total, resumed=False):
    """Display the largest requested K using the same weighting as summarize()."""
    metrics = ["balanced_accuracy", "delta_ba"]
    fold = results.groupby(["test_session", "fold", "method", "k_per_class"], as_index=False)[metrics].mean()
    session = fold.groupby(["test_session", "method", "k_per_class"], as_index=False)[metrics].mean()
    subject_mean = session.groupby(["method", "k_per_class"], as_index=False)[metrics].mean()
    zero = subject_mean.loc[subject_mean.k_per_class == 0, "balanced_accuracy"].iloc[0]
    status = "restored from saved results" if resumed else "completed"
    print(f"\nSubject {subject:02d} ({i}/{total}) {status}")
    print(f"  Zero-shot BA: {zero:.2%}")
    largest = int(subject_mean.k_per_class.max())
    for row in subject_mean[subject_mean.k_per_class == largest].itertuples(index=False):
        print(f"  {method_title(row.method)} K={largest}/class: "
              f"{row.balanced_accuracy:.2%} ({100*row.delta_ba:+.2f} pp)")
    print(flush=True)


def print_final_summary(summary):
    """Human-readable report of the paired calibration results (no model selection)."""
    zero = summary.loc[summary.k_per_class == 0].iloc[0]
    adapted = summary[summary.k_per_class > 0]
    print("\n" + "=" * 76)
    print("FEW-SHOT CALIBRATION RESULTS")
    print("=" * 76)
    print(f"Subjects evaluated: {int(zero.n_subjects)}")
    print(f"Zero-shot balanced accuracy: {zero.mean_ba:.2%} "
          f"(95% CI: {zero.ba_ci95_low:.2%}, {zero.ba_ci95_high:.2%})")
    for method, group in adapted.groupby("method", sort=False):
        print(f"\n{method_title(method)}")
        print(f"{'K/class':>7} {'Total':>5} {'BA':>9} {'Gain (pp)':>10} {'Gain 95% CI (pp)':>24} {'Holm p':>10}")
        for r in group.sort_values("k_per_class").itertuples(index=False):
            ci = f"[{100*r.delta_ci95_low:+.2f}, {100*r.delta_ci95_high:+.2f}]"
            p = f"{r.holm_p:.4g}" if np.isfinite(r.holm_p) else "N/A"
            print(f"{int(r.k_per_class):>7} {int(r.n_calibration):>5} {r.mean_ba:>9.2%} "
                  f"{100*r.mean_delta_ba:>+10.2f} {ci:>24} {p:>10}")
    print("\n" + "=" * 76)
    print("FINAL SUMMARY AT LARGEST PREDEFINED CALIBRATION SIZE")
    print("=" * 76)
    largest = int(adapted.k_per_class.max())
    print(f"Calibration size: {largest} trials/class ({2*largest} total)")
    for r in adapted[adapted.k_per_class == largest].itertuples(index=False):
        delta = r.mean_delta_ba
        direction = "improved" if delta > 1e-12 else "worsened" if delta < -1e-12 else "unchanged"
        significance = ("YES" if r.holm_p < 0.05 else "NO") if np.isfinite(r.holm_p) else "N/A (insufficient subjects)"
        print(f"\n{method_title(r.method)}:")
        print(f"  Mean BA: {r.baseline_mean:.2%} -> {r.mean_ba:.2%}")
        print(f"  Mean change: {100*delta:+.2f} pp ({direction})")
        print(f"  Gain 95% CI: [{100*r.delta_ci95_low:+.2f}, {100*r.delta_ci95_high:+.2f}] pp")
        print(f"  Improved subjects:  {int(r.n_improved)}/{int(r.n_subjects)}")
        print(f"  Worsened subjects:  {int(r.n_worsened)}/{int(r.n_subjects)}")
        print(f"  Unchanged subjects: {int(r.n_unchanged)}/{int(r.n_subjects)}")
        p = f"{r.holm_p:.4g}" if np.isfinite(r.holm_p) else "N/A"
        print(f"  Holm-adjusted p-value: {p}")
        print(f"  Significant paired difference (two-sided, alpha=0.05): {significance}")
    print("\nNote: pp = percentage points. The paired test assesses a difference, not the mean itself.")
    print("Each method is compared with zero-shot, not directly tested against the other method.")
    print("All calibration experiments completed.", flush=True)


def execute(data, a, subjects, targets, work, out, config):
    """Resume at subject boundaries; completed output is published only at the end."""
    folds = split_seeds("blocks", ())
    check_splits(data, targets, a.direction, folds, max(a.sizes))
    if work.exists() and not a.resume:
        raise FileExistsError(f"{work} exists; choose another tag or --resume")
    if a.resume:
        if not (work / "config.json").exists():
            raise FileNotFoundError("No resumable run with that tag")
        if json.loads((work / "config.json").read_text()) != config:
            raise ValueError("Resume settings, source code, versions or ordered dataset differ; use a new tag")
    else:
        work.mkdir(parents=True)
        write_json(work / "config.json", config)
    if out.exists():
        raise FileExistsError(f"{out} already exists; completed results are never overwritten")
    builder, augmentation, _ = baseline.MODEL_VARIANTS[a.model]
    parts = []
    for i, subject in enumerate(targets, 1):
        folder = work / f"subject_{subject:02d}"
        folder.mkdir(exist_ok=True)
        resumed = (folder / "done.json").exists()
        if not resumed:
            print(f"Subject {subject} ({i}/{len(targets)}): load/train LOSO and calibrate", flush=True)
            model, counts = checkpoint_model(data, subject, folder / "base.pt", builder, augmentation)
            results, preds, samples = run_subject(data, subject, model, counts, direction=a.direction,
                folds=folds, sizes=a.sizes, seeds=a.seeds, methods=a.methods,
                epochs=a.fixed_params["full"]["epochs"], lr=a.fixed_params["full"]["lr"],
                weight_decay=a.weight_decay, batch_size=a.batch_size, selected_params=a.fixed_params)
            for name, frame in (("results", results), ("predictions", preds), ("calibration_trials", samples)):
                write_csv(folder / f"{name}.csv", frame)
            write_json(folder / "done.json", {"subject": subject})
            del model
        else:
            results = pd.read_csv(folder / "results.csv")
        print_subject_summary(results, subject, i, len(targets), resumed=resumed)
        parts.append(folder)
    # Stage final outputs in ignored space before publishing the complete run.
    stage = work / "final_staging"
    stage.mkdir(exist_ok=True)
    for name in ("results", "predictions", "calibration_trials"):
        frame = pd.concat([pd.read_csv(folder / f"{name}.csv") for folder in parts], ignore_index=True)
        write_csv(stage / f"{name}.csv", frame)
        if name == "results":
            results = frame
    fold, session, subject, summary = summarize(results)
    for name, frame in (("fold_summary",fold),("session_summary",session),("subject_summary",subject),("summary",summary)):
        write_csv(stage / f"{name}.csv", frame)
    save_calibration_figures(summary, subject, stage)
    write_json(stage / "config.json", config)
    out.parent.mkdir(parents=True, exist_ok=True)
    stage.rename(out)
    print_final_summary(summary)
    print(f"\nResults: {out}\nLocal checkpoints: {work}")
    return summary


def main():
    a = parse_args()
    subjects = parse_subjects(a.subjects)
    targets = parse_subjects(a.targets) if a.targets else subjects
    if len(subjects) < 3 or not set(targets) <= set(subjects):
        raise ValueError("Need at least three cohort subjects; targets must belong to cohort")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    # These are process-local settings of the imported runner, not source-file edits.
    baseline.DEVICE = device
    baseline.TRAINING_SEED = a.training_seed
    work = LOCAL / "runs" / a.model / a.direction / a.tag
    out = (LOCAL / "results" if a.local_only else ROOT / "results" / "few_shot") / a.model / a.direction / a.tag
    if out.exists() or (work.exists() and not a.resume):
        raise FileExistsError("Run already exists; choose another tag or resume an incomplete run")
    print(f"Model={a.model}, device={device}, targets={targets}, K={a.sizes}", flush=True)
    data = load_lee2019(subjects, fmin=baseline.FMIN, fmax=baseline.FMAX, resample=128)
    # Original EEGNet already casts inputs to float32. Casting once reduces repeated large allocations.
    from dataclasses import replace
    data = replace(data, X=data.X.astype(np.float32, copy=False))
    _, _, variant_config = baseline.MODEL_VARIANTS[a.model]
    config = dict(model=a.model, subjects=subjects, targets=targets, direction=a.direction,
        split="blocks", folds=split_seeds("blocks", ()), k_per_class=a.sizes, calibration_seeds=a.seeds,
        methods=a.methods, calibration_epochs=None, calibration_lr=None,
        fixed_parameters_by_method=a.fixed_params, calibration_batch_size=a.batch_size,
        calibration_weight_decay=a.weight_decay, calibration_optimizer="AdamW", calibration_dropout="disabled",
        calibration_normalization="source channel mean/scale and running BN statistics fixed",
        calibration_augmentation="none",
        calibration_validation=("post-hoc validation-informed fixed settings" if a.fixed_params == FIXED_PARAMS
                                else "user-specified fixed settings"),
        tuning={"enabled": False},
        calibration_pool="other three time blocks in same target session; nested balanced sampling",
        evaluation="same held-out time block for every condition; subject-level paired Wilcoxon and bootstrap CI; Holm across K/method tests",
        training_seed=a.training_seed, validation_split_seed=baseline.VALIDATION_SPLIT_SEED,
        validation_fraction=baseline.VALIDATION_FRACTION, loso_batch_size=baseline.LOSO_BATCH_SIZE,
        loso_dropout=baseline.LOSO_DROPOUT, loso_learning_rate=baseline.LOSO_LEARNING_RATE,
        max_epochs=baseline.MAX_EPOCHS, patience=baseline.PATIENCE, weight_decay=baseline.WEIGHT_DECAY,
        fmin=baseline.FMIN, fmax=baseline.FMAX, resample_hz=data.sfreq, device=device,
        input_sha256=fingerprint(data), code_sha256=code_hashes(), local_only=a.local_only,
        versions={p:version(p) for p in ("torch","numpy","pandas","scipy","scikit-learn","moabb","mne","matplotlib")},
        **variant_config)
    execute(data, a, subjects, targets, work, out, config)


if __name__ == "__main__":
    main()
