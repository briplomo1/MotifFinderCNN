#!/usr/bin/env python3
"""Compare median string, EM, Gibbs, the CNN and JASPAR's own motif on real ChIP-seq peaks.

Discovery and evaluation use different chromosomes:
    discover  classical methods: the strongest training-chromosome peaks, central
              100 bp (they assume about one site per sequence); CNN: all training peaks
              (scripts/train_cnn.py, which must be run first for its rows to appear)
    evaluate  every method on the same test-chromosome peaks (chr8, chr9, full 200 bp)
              against the same shuffled negatives the CNN was tested on

Run from the project root (after scripts/train_cnn.py for both datasets):
    python scripts/run_real_data_experiments.py
    python scripts/run_real_data_experiments.py --datasets GATA1_K562 --discovery-peaks 200

Writes results/experiments/real_data_runs.csv: one row per (dataset, method).
Classical timings are on one CPU thread; CNN timings come from train_cnn.py's run.
"""

from __future__ import annotations

import os

for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_variable] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from classical_motif_finders import em_motif, gibbs_motif, median_string  # noqa: E402
from evaluate_motifs import area_under_roc, pwm_similarity, score_sequences_with_pwm  # noqa: E402
from motif_matrices import (best_window_per_sequence, consensus_sequence,  # noqa: E402
                            information_content_per_position, load_jaspar_pwm, log_odds_matrix,
                            total_information_content)
from sequence_data import load_peak_split  # noqa: E402

JASPAR_DIR = PROJECT_ROOT / "data" / "jaspar"
CNN_RUN_NAME = "filters32_width20_poolall_seed0"  # train_cnn.py's default run
DATASETS = {
    # motif_length for EM/Gibbs; median string is limited to k=8 (4**k words)
    "CTCF_K562": {"references": ["MA0139.2"], "motif_length": 15},
    "GATA1_K562": {"references": ["MA0035.5", "MA0036.4"], "motif_length": 8},
}
MEDIAN_STRING_LENGTH = 8
CENTRAL_HALF_WIDTH = 25  # "central" = motif centre within 25 bp of the peak summit


def most_informative_columns(pwm: np.ndarray, width: int) -> np.ndarray:
    """The `width` adjacent columns of a wider PWM carrying the most information."""
    if pwm.shape[1] <= width:
        return pwm
    bits = information_content_per_position(pwm)
    offset = int(np.argmax(np.convolve(bits, np.ones(width), mode="valid")))
    return pwm[:, offset:offset + width]


def evaluate_pwm(pwm, test_positives, test_negatives, references) -> dict:
    """Metrics every method gets, computed from its PWM alone."""
    labels = np.r_[np.ones(len(test_positives)), np.zeros(len(test_negatives))]
    started = time.perf_counter()
    scores = score_sequences_with_pwm(pwm, test_positives, test_negatives)
    scan_seconds = time.perf_counter() - started
    # Where in each test peak does the best match sit? Real sites cluster at the summit (centre).
    _, starts, _ = best_window_per_sequence(test_positives, log_odds_matrix(pwm))
    centres = starts + pwm.shape[1] / 2
    summit = test_positives.shape[1] / 2
    central_fraction = float(np.mean(np.abs(centres - summit) <= CENTRAL_HALF_WIDTH))
    expected_fraction = (2 * CENTRAL_HALF_WIDTH + 1) / (test_positives.shape[1] - pwm.shape[1] + 1)
    row = {"consensus": consensus_sequence(pwm), "width": pwm.shape[1],
           "information_bits": total_information_content(pwm),
           "test_auroc": area_under_roc(labels, scores),
           "scan_seconds_per_1000": scan_seconds / (len(labels) / 1000),
           "central_fraction": central_fraction,
           "central_enrichment": central_fraction / expected_fraction}
    for matrix_id, reference in references.items():
        similarity = pwm_similarity(pwm, reference)
        row[f"similarity_{matrix_id}"] = similarity["similarity"]
        row[f"strand_{matrix_id}"] = similarity["strand"]
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--discovery-peaks", type=int, default=500)
    parser.add_argument("--discovery-width", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=pathlib.Path,
                        default=PROJECT_ROOT / "results" / "experiments" / "real_data_runs.csv")
    args = parser.parse_args()
    from train_cnn import load_or_make_negatives  # the same cached negatives the CNN used

    rows = []
    for dataset in args.datasets:
        settings = DATASETS[dataset]
        references = {m: load_jaspar_pwm(m, JASPAR_DIR) for m in settings["references"]}
        discovery = load_peak_split(dataset, "train", strongest=args.discovery_peaks,
                                    central_width=args.discovery_width)["sequences"]
        test = load_peak_split(dataset, "test")
        test_positives = test["encoded"]
        test_negatives = load_or_make_negatives(dataset, "test", test["sequences"], args.seed)
        shared = {"dataset": dataset, "test_peaks": len(test_positives),
                  "discovery_sequences": len(discovery)}
        print(f"{dataset}: discover on {len(discovery)} x {args.discovery_width} bp, "
              f"test on {len(test_positives)} peaks + {len(test_negatives)} negatives", flush=True)

        # JASPAR's curated motif: the reference point, not a discovery method
        for matrix_id, reference in references.items():
            rows.append({**shared, "method": f"jaspar_{matrix_id}", "motif_length": reference.shape[1],
                         "fit_seconds": "", **evaluate_pwm(reference, test_positives, test_negatives, references)})

        for name, finder, k in (("median_string", median_string, MEDIAN_STRING_LENGTH),
                                ("em", em_motif, settings["motif_length"]),
                                ("gibbs", gibbs_motif, settings["motif_length"])):
            started = time.perf_counter()
            result = finder(discovery, k) if name == "median_string" else finder(discovery, k, seed=args.seed)
            fit_seconds = time.perf_counter() - started
            rows.append({**shared, "method": name, "motif_length": k, "fit_seconds": fit_seconds,
                         **evaluate_pwm(result.pwm, test_positives, test_negatives, references)})
            print(f"  {name:13s} k={k:2d} {fit_seconds:7.1f}s  {rows[-1]['consensus']}", flush=True)

        # CNN: rows from train_cnn.py's saved run
        run_dir = PROJECT_ROOT / "results" / "cnn" / dataset / CNN_RUN_NAME
        if not (run_dir / "results.json").exists():
            print(f"  (no CNN run at {run_dir}; run scripts/train_cnn.py --dataset {dataset})")
            continue
        cnn = json.loads((run_dir / "results.json").read_text())
        k = settings["motif_length"]
        test_count = cnn["examples"]["test"]
        for label, pwm_file, auroc in (("cnn", "filter_pwms.npy", cnn["test_auroc"]["trained"]),
                                       ("cnn_untrained", "untrained_filter_pwms.npy", cnn["test_auroc"]["untrained"])):
            pwms = np.load(run_dir / pwm_file)
            # Filter chosen without the answer: the most informative one
            by_information = int(np.argmax([total_information_content(most_informative_columns(p, k)) for p in pwms]))
            # Filter chosen with the answer (optimistic; compare with the untrained row)
            first_reference = next(iter(references.values()))
            by_reference = int(np.argmax([pwm_similarity(p, first_reference)["similarity"] for p in pwms]))
            for selection, index in (("most_informative_filter", by_information),
                                     ("filter_closest_to_jaspar", by_reference)):
                row = {**shared, "method": f"{label}:{selection}", "motif_length": k,
                       "fit_seconds": cnn["training_seconds"] if label == "cnn" else "",
                       "filter_index": index,
                       **evaluate_pwm(most_informative_columns(pwms[index], k),
                                      test_positives, test_negatives, references),
                       "network_test_auroc": auroc,
                       "network_scan_seconds_per_1000": cnn["test_prediction_seconds"] / (test_count / 1000),
                       "cnn_epochs": cnn["epochs_run"]}
                rows.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
