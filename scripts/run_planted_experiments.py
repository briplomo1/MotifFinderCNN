#!/usr/bin/env python3
"""Compare median string, EM, Gibbs and the CNN on planted-motif data with a known answer.

Each sweep changes one setting from a base case (20 sequences x 200 bp, k=8,
d=1, every sequence carries a copy, forward strand only). The sequence-count
sweep uses d=2 instead: at d=1 every method already succeeds with 20
sequences, at d=2 every method fails with 20, so that is where more data
can make a difference. The sequence_count_easy sweep repeats it at d=1, up
to 2500 sequences, to find how much data the CNN needs. Every condition is repeated for several seeds, and
all four methods run on the identical sequences.

Run from the project root:
    python scripts/run_planted_experiments.py                 # every sweep, 3 seeds
    python scripts/run_planted_experiments.py --sweeps substitutions --seeds 0 1
    python scripts/run_planted_experiments.py --workers 1     # serial

Writes results/experiments/planted_runs.csv: one row per (condition, seed, method).
Timings are wall-clock seconds on ONE CPU thread per run (set below), so methods
are compared on equal hardware even when several runs execute in parallel.
"""

from __future__ import annotations

import os

# One thread per run: fair timings, and parallel workers don't fight over cores.
for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_variable] = "1"

import argparse  # noqa: E402
import copy  # noqa: E402
import csv  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import numpy as np  # noqa: E402

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

BASE_CONDITION = {"sequence_count": 20, "sequence_length": 200, "motif_length": 8,
                  "substitution_count": 1, "fraction_with_motif": 1.0, "allow_reverse_strand": False}
# sweep name -> (setting varied, values, other changes to the base case)
SWEEPS = {
    "substitutions": ("substitution_count", [0, 1, 2, 3], {}),
    "sequence_count": ("sequence_count", [10, 20, 50, 100, 250, 1000], {"substitution_count": 2}),
    # How much data does the CNN need? d=1, where the classical methods already succeed at n=20.
    "sequence_count_easy": ("sequence_count", [20, 100, 250, 1000, 2500], {}),
    "fraction_with_motif": ("fraction_with_motif", [1.0, 0.75, 0.5, 0.25], {}),
    "sequence_length": ("sequence_length", [100, 200, 400, 800], {}),
    "reverse_strand": ("allow_reverse_strand", [False, True], {}),
}
TEST_SEQUENCE_COUNT = 1000  # independent sequences for the classification (AUROC) measurement
CNN_SETTINGS = {"filter_count": 16, "filter_width": 12, "max_epochs": 100, "patience_epochs": 10,
                "batch_size": 32, "learning_rate": 1e-3}


def trim_to_most_informative_window(result, motif_length: int):
    """Cut a wider CNN motif down to its k most informative columns (shifting the starts to match),
    so it is scored at the same width as the classical methods, which are told k."""
    from motif_matrices import MotifResult, consensus_sequence, information_content_per_position
    width = result.pwm.shape[1]
    if width <= motif_length:
        return result
    column_bits = information_content_per_position(result.pwm)
    offset = int(np.argmax(np.convolve(column_bits, np.ones(motif_length), mode="valid")))
    pwm = result.pwm[:, offset:offset + motif_length]
    starts = [None if start is None else start + offset for start in result.starts]
    return MotifResult(starts=starts, pwm=pwm, score=result.score, method=result.method,
                       consensus=consensus_sequence(pwm))


def run_one(sweep: str, condition: dict, seed: int) -> list[dict]:
    """Every method on one planted dataset. Returns one row per method."""
    import torch
    torch.set_num_threads(1)
    from classical_motif_finders import em_motif, gibbs_motif, median_string
    from cnn_motif_finder import (add_reverse_strand_copies, best_filter_as_motif_result,
                                  build_motif_cnn, combine_positives_and_negatives,
                                  filters_to_pwms, predict_probabilities, train_cnn)
    from cnn_negative_examples import make_negative_examples_by_shuffling
    from evaluate_motifs import (area_under_roc, most_similar_pwm, score_against_planted_motif,
                                 score_sequences_with_pwm)
    from motif_matrices import pwm_from_sites, total_information_content
    from planted_motif_generator import generate_sequences_with_planted_motif, reverse_complement
    from sequence_data import encode_sequences, one_hot_encode

    k = condition["motif_length"]
    dataset = generate_sequences_with_planted_motif(**condition, seed=seed)
    # Independent test set with the same motif and settings, for AUROC: never seen by any method.
    test_settings = {**condition, "sequence_count": TEST_SEQUENCE_COUNT}
    test_set = generate_sequences_with_planted_motif(**test_settings, motif=dataset.motif, seed=seed + 10_000)
    test_positives = encode_sequences(test_set.sequences)
    test_negatives = encode_sequences(make_negative_examples_by_shuffling(test_set.sequences, seed=seed + 20_000))
    test_labels = np.r_[np.ones(len(test_positives)), np.zeros(len(test_negatives))]
    planted_sites = [c if s == "+" else reverse_complement(c)
                     for c, s in zip(dataset.planted_copies, dataset.strands) if c is not None]
    planted_pwm = pwm_from_sites(planted_sites, 0.25) if planted_sites else None

    shared = {"sweep": sweep, **condition, "seed": seed, "motif": dataset.motif}
    rows = []

    def record(result, fit_seconds, scan_seconds, auroc, extra=None):
        row = {**shared, **score_against_planted_motif(result, dataset),
               "consensus": result.consensus,
               "consensus_exact": None,
               "information_bits": total_information_content(result.pwm),
               "fit_seconds": fit_seconds,
               "scan_seconds_per_1000": scan_seconds / (len(test_labels) / 1000),
               "test_auroc": auroc}
        row["consensus_exact"] = int(row["consensus_mismatches"] == 0)
        row.update(extra or {})
        rows.append(row)

    # --- classical methods: discover on the dataset, classify the test set by PWM scan ---
    for name, finder in (("median_string", median_string), ("em", em_motif), ("gibbs", gibbs_motif)):
        started = time.perf_counter()
        result = finder(dataset.sequences, k) if name == "median_string" else finder(dataset.sequences, k, seed=seed)
        fit_seconds = time.perf_counter() - started
        started = time.perf_counter()
        scores = score_sequences_with_pwm(result.pwm, test_positives, test_negatives)
        scan_seconds = time.perf_counter() - started
        record(result, fit_seconds, scan_seconds, area_under_roc(test_labels, scores))

    # --- CNN: train on the dataset (80/20 train/valid) vs its own shuffles ---
    started = time.perf_counter()
    positives = one_hot_encode(encode_sequences(dataset.sequences))
    negatives = one_hot_encode(encode_sequences(make_negative_examples_by_shuffling(dataset.sequences, seed=seed)))
    order = np.random.default_rng(seed).permutation(len(positives))
    cut = max(1, int(0.8 * len(order)))
    train_rows, valid_rows = order[:cut], order[cut:] if cut < len(order) else order[:1]
    train_x, train_y = add_reverse_strand_copies(*combine_positives_and_negatives(
        positives[train_rows], negatives[train_rows], seed=seed))
    valid_x, valid_y = combine_positives_and_negatives(positives[valid_rows], negatives[valid_rows], seed=seed)
    torch.manual_seed(seed)
    model = build_motif_cnn(CNN_SETTINGS["filter_count"], CNN_SETTINGS["filter_width"], None,
                            condition["sequence_length"])
    untrained = copy.deepcopy(model)
    history = train_cnn(model, train_x, train_y, valid_x, valid_y,
                        max_epochs=CNN_SETTINGS["max_epochs"], batch_size=CNN_SETTINGS["batch_size"],
                        learning_rate=CNN_SETTINGS["learning_rate"],
                        patience_epochs=CNN_SETTINGS["patience_epochs"], seed=seed, print_progress=False)
    # Filter chosen WITHOUT the answer (highest information content), as a real user would.
    cnn_result = trim_to_most_informative_window(best_filter_as_motif_result(model, positives), k)
    fit_seconds = time.perf_counter() - started

    test_x = one_hot_encode(np.concatenate([test_positives, test_negatives]))
    started = time.perf_counter()
    probabilities = predict_probabilities(model, test_x)
    scan_seconds = time.perf_counter() - started
    extra = {"cnn_epochs": len(history.train_losses),
             "cnn_untrained_test_auroc": area_under_roc(test_labels, predict_probabilities(untrained, test_x)),
             "cnn_pwm_test_auroc": area_under_roc(
                 test_labels, score_sequences_with_pwm(cnn_result.pwm, test_positives, test_negatives))}
    if planted_pwm is not None:  # "best filter given the answer", and the untrained floor (trap 4)
        extra["cnn_oracle_filter_similarity"] = most_similar_pwm(filters_to_pwms(model, positives), planted_pwm)[1]
        extra["cnn_untrained_oracle_filter_similarity"] = most_similar_pwm(
            filters_to_pwms(untrained, positives), planted_pwm)[1]
    record(cnn_result, fit_seconds, scan_seconds, area_under_roc(test_labels, probabilities), extra)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweeps", nargs="+", choices=list(SWEEPS), default=list(SWEEPS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--out", type=pathlib.Path, default=PROJECT_ROOT / "results" / "experiments" / "planted_runs.csv")
    args = parser.parse_args()

    jobs = []
    for sweep in args.sweeps:
        setting, values, base_changes = SWEEPS[sweep]
        for value in values:
            for seed in args.seeds:
                jobs.append((sweep, {**BASE_CONDITION, **base_changes, setting: value}, seed))
    # Largest first, so the slowest runs don't start last.
    jobs.sort(key=lambda job: -job[1]["sequence_count"] * job[1]["sequence_length"])
    print(f"{len(jobs)} runs x 4 methods on {args.workers} workers")

    rows, started = [], time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_one, *job): job for job in jobs}
        for done, future in enumerate(as_completed(futures), 1):
            sweep, condition, seed = futures[future]
            rows.extend(future.result())
            print(f"[{done}/{len(jobs)}] {sweep} {condition} seed {seed}  ({time.time() - started:.0f}s)", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
