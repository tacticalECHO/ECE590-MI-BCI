import warnings
from dataclasses import dataclass
from pathlib import Path

import mne
import numpy as np
from moabb.datasets import BNCI2014_001, Lee2019_MI
from moabb.paradigms import LeftRightImagery

DATASETS = {
    "lee2019": {
        "name": "Lee2019_MI", "subjects": tuple(range(1, 55)), "cache": "lee2019_mi_v2",
        "description": "Lee2019_MI offline labeled trials",
        "make": lambda: Lee2019_MI(train_run=True, test_run=False),
    },
    "bnci2014_001": {
        "name": "BNCI2014_001", "subjects": tuple(range(1, 10)), "cache": "bnci2014_001_v1",
        "description": "BNCI2014_001 (BCI Competition IV 2a) left/right-hand trials, both sessions",
        "make": BNCI2014_001,
    },
}
ALL_SUBJECTS = DATASETS["lee2019"]["subjects"]
DEFAULT_CACHE = Path(mne.get_config("MNE_DATA") or Path.home() / "mne_data") / "ECE590-cache"
DIRECTIONS = {"1to2": [(0, 1)], "2to1": [(1, 0)], "both": [(0, 1), (1, 0)]}

mne.set_log_level("WARNING")
warnings.filterwarnings("ignore", message="Montage name 'standard_1005' is deprecated",
                        category=FutureWarning)


@dataclass(frozen=True)
class EEGData:
    X: np.ndarray
    y: np.ndarray
    subject: np.ndarray
    session: np.ndarray
    sfreq: float
    ch_names: tuple[str, ...]

    def ids(self, subject=None, session=None, exclude_subject=None):
        mask = np.ones(len(self.y), dtype=bool)
        if subject is not None:
            mask &= self.subject == subject
        if session is not None:
            mask &= self.session == session
        if exclude_subject is not None:
            mask &= self.subject != exclude_subject
        return np.flatnonzero(mask)

    def sessions(self, subject):
        return sorted(np.unique(self.session[self.subject == subject]).tolist())

    def session_pairs(self, subject, direction):
        sessions = self.sessions(subject)
        return [(sessions[source], sessions[target]) for source, target in DIRECTIONS[direction]]


def results_root(out, dataset):
    return Path(out) if dataset == "lee2019" else Path(out) / dataset


def parse_subjects(spec, dataset="lee2019"):
    info = DATASETS[dataset]
    if spec.strip().lower() == "all":
        return list(info["subjects"])
    subjects = [int(s) for s in spec.split(",") if s.strip()]
    if not subjects or len(set(subjects)) != len(subjects):
        raise ValueError("Use unique subject IDs, e.g. 1,2,3,4,5")
    if not set(subjects) <= set(info["subjects"]):
        raise ValueError(f"{info['name']} subjects must be from {min(info['subjects'])} to {max(info['subjects'])}")
    return subjects


def download_lee2019(subjects, retries=3):
    dataset = Lee2019_MI(train_run=True, test_run=False)
    failed = []
    for subject in subjects:
        for attempt in range(1, retries + 1):
            try:
                dataset.data_path(subject)
                print(f"subject {subject}: ok", flush=True)
                break
            except Exception as error:
                print(f"subject {subject}: attempt {attempt} failed: {error}", flush=True)
        else:
            failed.append(subject)
    print("failed subjects:", failed, flush=True)
    return failed


def _load_subject(subject, fmin, fmax, resample, dataset_name="lee2019"):
    dataset = DATASETS[dataset_name]["make"]()
    paradigm = LeftRightImagery(fmin=fmin, fmax=fmax, resample=resample)
    epochs, y, meta = paradigm.get_data(
        dataset=dataset, subjects=[subject], return_epochs=True
    )
    X = epochs.get_data(copy=False)
    meta = meta.reset_index(drop=True)
    if not len(X) == len(y) == len(meta):
        raise RuntimeError(f"Subject {subject}: epoch, label and metadata counts do not match")
    if "run" in meta:
        for _, group in meta.groupby("session", sort=False):
            runs = group["run"].astype(str).tolist()
            if runs != sorted(runs) or list(group.index) != list(range(group.index[0], group.index[-1] + 1)):
                raise RuntimeError(f"Subject {subject}: trials are not in chronological run order")
    return {
        "X": np.asarray(X),
        "y": np.asarray(y, dtype=str),
        "subject": meta["subject"].to_numpy(dtype=int),
        "session": np.asarray(meta["session"], dtype=str),
        "sfreq": np.asarray(epochs.info["sfreq"], dtype=float),
        "ch_names": np.asarray(epochs.ch_names, dtype=str),
    }


def _cached_subject(subject, fmin, fmax, resample, cache_dir, dataset="lee2019"):
    if cache_dir is None:
        return _load_subject(subject, fmin, fmax, resample, dataset)
    path = (Path(cache_dir) / f"{DATASETS[dataset]['cache']}_{fmin:g}-{fmax:g}Hz_{resample}Hz"
            / f"subject_{subject:02d}.npz")
    if path.exists():
        with np.load(path) as cached:
            return {key: cached[key] for key in cached.files}
    arrays = _load_subject(subject, fmin, fmax, resample, dataset)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez(temporary, **arrays)
    temporary.replace(path)
    return arrays


def load_lee2019(subjects, fmin=8.0, fmax=32.0, resample=128, cache_dir=DEFAULT_CACHE):
    return load_dataset("lee2019", subjects, fmin=fmin, fmax=fmax, resample=resample, cache_dir=cache_dir)


def load_dataset(dataset, subjects, fmin=8.0, fmax=32.0, resample=128, cache_dir=DEFAULT_CACHE):
    parts = []
    for i, subject in enumerate(subjects, 1):
        parts.append(_cached_subject(subject, fmin, fmax, resample, cache_dir, dataset))
        print(f"\rLoaded {i}/{len(subjects)} subjects", end="", flush=True)
    print()

    sfreqs = {float(p["sfreq"]) for p in parts}
    channel_sets = {tuple(p["ch_names"].astype(str)) for p in parts}
    if len(sfreqs) != 1 or len(channel_sets) != 1:
        raise RuntimeError("Subjects do not have matching sampling rates and EEG channels")

    data = EEGData(
        X=np.concatenate([p["X"] for p in parts]),
        y=np.concatenate([p["y"] for p in parts]),
        subject=np.concatenate([p["subject"] for p in parts]),
        session=np.concatenate([p["session"] for p in parts]),
        sfreq=sfreqs.pop(),
        ch_names=channel_sets.pop(),
    )
    for subject in subjects:
        sessions = data.sessions(subject)
        if len(sessions) != 2:
            raise RuntimeError(f"Subject {subject}: expected 2 sessions, got {sessions}")
    return data
