import argparse
from functools import partial
from pathlib import Path

import pandas as pd

from data.loader import DEFAULT_CACHE, DIRECTIONS, load_lee2019, parse_subjects
from experiments import ica_session
from models.csp_lda import build_csp_lda
from run_baselines import new_run_dir, save_tables
from run_ica_ablation import _ica_components
from utils.metrics import paired_summary
from utils.plotting import plot_paired_effects


def parse_args():
    parser = argparse.ArgumentParser(
        description="Lee2019 within- and cross-session ICA ablation with ICA fit on training blocks only")
    parser.add_argument("--subjects", default="1,2,3,4,5", help="comma-separated IDs or 'all'")
    parser.add_argument("--direction", choices=list(DIRECTIONS), default="both")
    parser.add_argument("--out", default="results/ica_session/csp_lda")
    parser.add_argument("--tag", help="run folder; defaults to a timestamp")
    parser.add_argument("--fit-fmin", type=float, default=1.0, help="broad-band lower edge used to fit ICA")
    parser.add_argument("--fit-fmax", type=float, default=40.0, help="broad-band upper edge used to fit ICA")
    parser.add_argument("--fmin", type=float, default=8.0, help="classification-band lower edge")
    parser.add_argument("--fmax", type=float, default=32.0, help="classification-band upper edge")
    parser.add_argument("--resample", type=int, default=128)
    parser.add_argument("--n-components", type=int, default=6, help="number of CSP components")
    parser.add_argument("--ica-components", type=_ica_components, default=.99,
                        help="ICA component count or explained-variance fraction")
    parser.add_argument("--max-exclude", type=int, default=2,
                        help="maximum ocular components removed per ICA fit")
    parser.add_argument("--eog-correlation-threshold", type=float, default=.3,
                        help="absolute component/Fp1-Fp2 correlation threshold")
    parser.add_argument("--ica-seed", type=int, default=0)
    parser.add_argument("--n-jobs", type=int, default=1, help="subjects processed in parallel")
    parser.add_argument("--threads", type=int, default=1, help="BLAS threads per job")
    parser.add_argument("--no-cache", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if not 0 < args.fit_fmin < args.fmin < args.fmax <= args.fit_fmax:
        raise ValueError("Require fit_fmin < fmin < fmax <= fit_fmax")
    subjects = parse_subjects(args.subjects)
    out_dir = new_run_dir(Path(args.out) / args.direction, args.tag, ica_session.SPLIT)

    print(f"Loading broad-band Lee2019_MI data for subjects {subjects}")
    data = load_lee2019(subjects, fmin=args.fit_fmin, fmax=args.fit_fmax, resample=args.resample,
                        cache_dir=None if args.no_cache else DEFAULT_CACHE)
    print("X shape (trials, channels, samples):", data.X.shape)

    records, prediction_frames, component_rows = ica_session.run(
        data, subjects, partial(build_csp_lda, n_components=args.n_components),
        direction=args.direction, n_jobs=args.n_jobs, threads=args.threads,
        analysis_fmin=args.fmin, analysis_fmax=args.fmax, random_state=args.ica_seed,
        n_components=args.ica_components, threshold=args.eog_correlation_threshold,
        max_exclude=args.max_exclude,
    )
    results = pd.DataFrame(records)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    for frame in (results, predictions):
        frame["seed"] = frame["seed"].astype("Int64")
    subject_summary, statistics = paired_summary(
        pd.concat([results, ica_session.gap_rows(results)], ignore_index=True))
    components = pd.DataFrame(component_rows)
    tables = {"subject_summary": subject_summary, "statistics": statistics,
              "ica_components": components}

    config = {
        **vars(args),
        "run": out_dir.name,
        "experiment": "paired within- and cross-session ICA ablation",
        "subjects": subjects,
        "split": ica_session.SPLIT,
        "folds": ica_session.split_seeds(ica_session.SPLIT, ()),
        "ica_scope": ("fitted without labels to the three training blocks of the source session in each fold, "
                      "then applied unchanged to the training blocks, the held-out block and the target session"),
        "artifact_detection": "MNE correlation with Fp1/Fp2 EEG proxies on the training blocks",
        "within_session": "train on 3 time blocks of the source session, test on the held-out block",
        "cross_session": "same model, tested on all trials of the target session",
        "G_session": "within_session minus cross_session, per subject, fold and direction",
    }
    save_tables(out_dir, results, predictions, tables, config)
    plot_paired_effects(subject_summary[subject_summary["experiment"].isin(ica_session.CONDITIONS)],
                        out_dir / "ica_effects.png")

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print("\nICA ABLATION STATISTICS\n")
        print(statistics.round(4).to_string(index=False))
        print(f"\nICA fits: {len(components)}, converged: {int(components['converged'].sum())}, "
              f"mean components removed: {components['n_excluded'].mean():.2f}")
    print("\nResults written to", out_dir.resolve())


if __name__ == "__main__":
    main()
