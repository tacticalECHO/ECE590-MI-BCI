"""Paired few-shot EEGNet adaptation on the existing LOSO time-block protocol."""
from copy import deepcopy

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from scipy.stats import wilcoxon

from experiments.within_session import split_session
from utils.metrics import _bootstrap_ci, score_model

METHODS = ("classifier_only", "full")


def class_orders(data, pool_ids, classes, seed):
    """A single permutation per class makes K-shot subsets nested."""
    rng = np.random.default_rng(seed)
    return [rng.permutation(pool_ids[data.y[pool_ids] == label]) for label in classes]


def check_splits(data, subjects, direction, folds, max_k):
    """Fail before expensive training if a fold cannot support the design."""
    for subject in subjects:
        for session, _ in data.session_pairs(subject, direction):
            for fold in folds:
                pool, test = split_session(data, subject, session, fold, "blocks")
                if np.intersect1d(pool, test).size or len(pool) + len(test) != len(data.ids(subject=subject, session=session)):
                    raise ValueError("Calibration/test split is not a partition")
                for label in np.unique(data.y):
                    if np.count_nonzero(data.y[pool] == label) < max_k or not np.any(data.y[test] == label):
                        raise ValueError(f"Subject {subject}, session {session}, fold {fold}: insufficient {label} trials for K={max_k} or two-class testing")


def fine_tune(base_model, X, y, *, method, seed, epochs=10, lr=1e-4,
              weight_decay=1e-4, batch_size=64):
    """Copy pretrained weights; keep source standardization and BN buffers fixed.

    Evaluation mode disables dropout and BN updates but does NOT disable autograd.
    Both methods use the same fixed-epoch AdamW protocol, without target validation.
    """
    if method not in METHODS or len(X) == 0 or epochs < 1 or batch_size < 1:
        raise ValueError("Invalid fine-tuning settings")
    model = deepcopy(base_model)
    model.eval()
    for name, p in model.named_parameters():
        p.requires_grad_(method == "full" or name.startswith("classifier."))
    device = model.channel_mean.device
    classes = np.asarray(model.classes_)
    mapping = {label: index for index, label in enumerate(classes)}
    encoded = torch.tensor([mapping[label] for label in y], dtype=torch.long)
    train_x = torch.as_tensor(X, dtype=torch.float32)
    # In head-only mode the frozen feature extractor need not be recomputed.
    if method == "classifier_only":
        with torch.no_grad():
            z = ((train_x.to(device) - model.channel_mean) / model.channel_scale).unsqueeze(1)
            z = model.temporal(z)
            z = model.spatial_pool(model.spatial(z))
            train_x = model.separable(z).flatten(1).cpu()
    loader = DataLoader(TensorDataset(train_x, encoded), batch_size=batch_size,
                        shuffle=True, generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=lr, weight_decay=weight_decay)
    for _ in range(epochs):
        for x, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            x = x.to(device)
            logits = model.classifier(x) if method == "classifier_only" else model(x)
            loss = F.cross_entropy(logits, labels.to(device))
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite calibration loss")
            loss.backward()
            optimizer.step()
            # Preserve the original EEGNet training constraints on trainable layers.
            with torch.no_grad():
                if method == "full":
                    model.spatial.weight.renorm_(p=2, dim=0, maxnorm=1.0)
                model.classifier.weight.renorm_(p=2, dim=0, maxnorm=0.25)
    return model


def run_subject(data, subject, base_model, counts, *, direction, folds, sizes,
                seeds, methods, epochs, lr, weight_decay, batch_size, selected_params=None):
    """One base model, identical test IDs for every K/method/seed in a fold."""
    source_ids = data.ids(exclude_subject=subject)
    classes = np.asarray(base_model.classes_)
    if len(classes) != 2 or set(classes) != set(np.unique(data.y)):
        raise ValueError("Expected identical binary labels in source and target data")
    results, predictions, samples = [], [], []
    for session, _ in data.session_pairs(subject, direction):
        session_ids = data.ids(subject=subject, session=session)
        for fold in folds:
            pool, test = split_session(data, subject, session, fold, "blocks")
            info = dict(test_subject=subject, test_session=session, fold=fold)
            zero, pred = score_model(base_model, data, source_ids, test, **info,
                                     method="zero_shot", k_per_class=0, calibration_seed=-1)
            baseline = zero["balanced_accuracy"]
            zero.update(counts, n_calibration=0, baseline_ba=baseline, delta_ba=0.0,
                        calibration_lr=0.0, calibration_epochs=0)
            results.append(zero)
            predictions.append(pred)
            for seed in seeds:
                orders = class_orders(data, pool, classes, seed)
                for k in sizes:
                    ids = np.concatenate([order[:k] for order in orders])
                    if len(ids) != 2*k or len(np.unique(ids)) != 2*k or np.intersect1d(ids, test).size:
                        raise RuntimeError("Invalid or leaking calibration subset")
                    for label in classes:
                        if np.count_nonzero(data.y[ids] == label) != k:
                            raise RuntimeError("Calibration subset is not class-balanced")
                    sample_info = dict(**info, k_per_class=k, calibration_seed=seed)
                    samples.extend(dict(**sample_info, trial_index=int(i),
                                        session_trial_index=int(np.searchsorted(session_ids, i)),
                                        label=str(data.y[i])) for i in ids)
                    for method in methods:
                        params = (selected_params or {}).get(method, {"lr": lr, "epochs": epochs})
                        adapted = fine_tune(base_model, data.X[ids], data.y[ids],
                                            method=method, seed=seed, epochs=params["epochs"], lr=params["lr"],
                                            weight_decay=weight_decay, batch_size=batch_size)
                        row, pred = score_model(adapted, data, source_ids, test, **sample_info, method=method)
                        row.update(counts, n_calibration=len(ids), baseline_ba=baseline,
                                   calibration_lr=params["lr"], calibration_epochs=params["epochs"],
                                   delta_ba=row["balanced_accuracy"] - baseline)
                        results.append(row)
                        predictions.append(pred)
                        del adapted
    return pd.DataFrame(results), pd.concat(predictions, ignore_index=True), pd.DataFrame(samples)


def holm_adjust(pvalues):
    p = np.asarray(pvalues, dtype=float)
    adjusted = np.full_like(p, np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    order = valid[np.argsort(p[valid])]
    if len(order):
        adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(order), 0, -1)))
    return adjusted


def summarize(results):
    """Average seeds, then equally weight folds and sessions within each subject."""
    metrics = ["balanced_accuracy", "accuracy", "macro_f1", "baseline_ba", "delta_ba"]
    fold = (results.groupby(["test_subject", "test_session", "fold", "method", "k_per_class"],
                            as_index=False)[metrics].mean())
    session = (fold.groupby(["test_subject", "test_session", "method", "k_per_class"],
                            as_index=False)[metrics].mean())
    subject = (session.groupby(["test_subject", "method", "k_per_class"],
                               as_index=False)[metrics].mean())
    summary = []
    for (method, k), group in subject.groupby(["method", "k_per_class"]):
        ba, delta = group.balanced_accuracy.to_numpy(), group.delta_ba.to_numpy()
        lo, hi = _bootstrap_ci(ba)
        dlo, dhi = _bootstrap_ci(delta)
        p = (wilcoxon(delta, alternative="two-sided").pvalue if np.any(delta != 0) else 1.0) if k and len(delta) > 1 else np.nan
        summary.append(dict(method=method, k_per_class=k, n_calibration=2*k,
                            n_subjects=len(group), mean_ba=ba.mean(), baseline_mean=group.baseline_ba.mean(),
                            ba_ci95_low=lo, ba_ci95_high=hi, mean_delta_ba=delta.mean(),
                            delta_ci95_low=dlo, delta_ci95_high=dhi,
                            median_delta_ba=np.median(delta), mean_accuracy=group.accuracy.mean(),
                            mean_macro_f1=group.macro_f1.mean(),
                            n_improved=int((delta > 1e-12).sum()), n_worsened=int((delta < -1e-12).sum()),
                            n_unchanged=int((np.abs(delta) <= 1e-12).sum()), wilcoxon_p=p))
    summary = pd.DataFrame(summary)
    summary["holm_p"] = holm_adjust(summary.wilcoxon_p)
    return fold, session, subject, summary
