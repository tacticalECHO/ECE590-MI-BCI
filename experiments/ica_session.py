import warnings
from dataclasses import replace

import mne
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from mne.preprocessing import ICA
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from experiments.ica_ablation import _artifact_components, _epochs
from experiments.within_session import split_seeds, split_session
from utils.metrics import scores

SPLIT = "blocks"
CONDITIONS = ("within_session", "cross_session")


def _band(X, sfreq, fmin, fmax):
    return mne.filter.filter_data(X, sfreq, fmin, fmax, copy=True, verbose=False)


def _fit_ica(X, data, random_state, n_components, threshold, max_exclude):
    epochs = _epochs(X, data)
    ica = ICA(n_components=n_components, method="fastica",
              random_state=random_state, max_iter="auto")
    with warnings.catch_warnings(record=True) as fit_warnings:
        warnings.simplefilter("always", ConvergenceWarning)
        warnings.filterwarnings("ignore", message="The data has not been high-pass filtered")
        ica.fit(epochs, picks="eeg", verbose=False)
    excluded, suggested, component_scores = _artifact_components(ica, epochs, threshold, max_exclude)
    ica.exclude = excluded
    report = {
        "n_fit_trials": len(X),
        "n_ica_components": int(ica.n_components_),
        "n_iterations": int(ica.n_iter_),
        "converged": not any(issubclass(w.category, ConvergenceWarning) for w in fit_warnings),
        "n_suggested": len(suggested),
        "n_excluded": len(excluded),
        "suggested_components": ";".join(map(str, suggested)),
        "excluded_components": ";".join(map(str, excluded)),
        "excluded_scores": ";".join(f"{component_scores[i]:.6g}" for i in excluded),
    }
    return ica, report


def _clean(ica, X, data):
    return ica.apply(_epochs(X, data), verbose=False).get_data(copy=False)


def _subject_view(data, subject):
    ids = data.ids(subject=subject)
    view = replace(data, X=data.X[ids], y=data.y[ids],
                   subject=data.subject[ids], session=data.session[ids])
    return view, ids


def _evaluate(build_model, train, tests, y, info):
    model = build_model()
    model.fit(train[0], y[train[1]])
    records, predictions = [], []
    for experiment, (X_test, test_ids, test_session) in tests.items():
        y_true = y[test_ids]
        y_pred = model.predict(X_test)
        row = {**info, "experiment": experiment, "test_session": test_session}
        records.append({**row, "n_train": len(train[1]), "n_test": len(test_ids),
                        **scores(y_true, y_pred)})
        predictions.append(pd.DataFrame({**row, "trial_index": test_ids,
                                         "true_label": y_true.astype(str),
                                         "predicted_label": y_pred.astype(str)}))
    return records, predictions


def run_subject(view, global_ids, subject, folds, build_model, direction, analysis_fmin,
                analysis_fmax, random_state, n_components, threshold, max_exclude, threads=1):
    with threadpool_limits(limits=threads):
        band = lambda X: _band(X, view.sfreq, analysis_fmin, analysis_fmax)
        records, predictions, components = [], [], []
        for fold in folds:
            for source, target in view.session_pairs(subject, direction):
                train_ids, test_ids = split_session(view, subject, source, fold, SPLIT)
                target_ids = view.ids(subject=subject, session=target)
                parts = {"train": train_ids, "within_session": test_ids, "cross_session": target_ids}
                ica, report = _fit_ica(view.X[train_ids], view, random_state,
                                       n_components, threshold, max_exclude)
                components.append({"subject": int(subject), "source_session": source,
                                   "fold": fold, **report})
                prepared = {
                    "baseline": {name: band(view.X[ids]) for name, ids in parts.items()},
                    "ica": {name: band(_clean(ica, view.X[ids], view)) for name, ids in parts.items()},
                }
                for preprocessing, arrays in prepared.items():
                    info = {"preprocessing": preprocessing, "seed": fold, "test_subject": subject,
                            "train_session": source}
                    tests = {
                        "within_session": (arrays["within_session"], test_ids, source),
                        "cross_session": (arrays["cross_session"], target_ids, target),
                    }
                    recs, preds = _evaluate(build_model, (arrays["train"], train_ids), tests,
                                            view.y, info)
                    for frame in preds:
                        frame["trial_index"] = global_ids[frame["trial_index"].to_numpy()]
                    records += recs
                    predictions += preds
        print(f"subject {subject}: {len(components)} ICA fits, "
              f"excluded {[c['excluded_components'] or '-' for c in components]}", flush=True)
        return records, predictions, components


def run(data, subjects, build_model, direction="both", n_jobs=1, threads=1, **kwargs):
    folds = split_seeds(SPLIT, ())
    views = {s: _subject_view(data, s) for s in subjects}
    outputs = Parallel(n_jobs=n_jobs)(
        delayed(run_subject)(*views[s], s, folds, build_model, direction,
                             threads=threads, **kwargs)
        for s in subjects
    )
    records = [r for out in outputs for r in out[0]]
    predictions = [p for out in outputs for p in out[1]]
    components = [c for out in outputs for c in out[2]]
    return records, predictions, components


def gap_rows(results):
    keys = ["preprocessing", "seed", "test_subject", "train_session"]
    pick = lambda name: (results.loc[results["experiment"] == name, keys + ["balanced_accuracy"]]
                         .rename(columns={"balanced_accuracy": name}))
    gaps = pick("within_session").merge(pick("cross_session"), on=keys, validate="one_to_one")
    gaps["balanced_accuracy"] = gaps["within_session"] - gaps["cross_session"]
    gaps["experiment"] = "G_session"
    return gaps[keys + ["experiment", "balanced_accuracy"]]
