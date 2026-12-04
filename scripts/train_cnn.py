#!/usr/bin/env python3
"""Train the motif CNN on one peak dataset and save everything the report needs.

Run from the project root:
    python scripts/train_cnn.py --dataset CTCF_K562
    python scripts/train_cnn.py --dataset GATA1_K562 --pool-width 10
    python scripts/train_cnn.py --dataset CTCF_K562 --train-peaks 5000 --max-epochs 3   # quick check

Writes results/cnn/<dataset>/<run name>/:
    model.pt, untrained_model.pt     weights after and before training
    history.json                     loss and validation AUROC per epoch
    filter_pwms.npy                  (filter_count, 4, filter_width) motif per trained filter
    untrained_filter_pwms.npy        the same for the untrained network (baseline)
    results.json                     settings, test AUROCs, best filter vs each JASPAR motif
"""

from __future__ import annotations

import argparse
import copy
import json
import pathlib
import sys
import time
from dataclasses import asdict

import numpy as np
import torch

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cnn_motif_finder import (add_reverse_strand_copies, build_motif_cnn,  # noqa: E402
                              combine_positives_and_negatives, filters_to_pwms,
                              predict_probabilities, train_cnn)
from cnn_negative_examples import make_negative_examples_by_shuffling  # noqa: E402
from evaluate_motifs import (area_under_roc, most_similar_pwm, pwm_similarity,  # noqa: E402
                             score_sequences_with_pwm)
from motif_matrices import consensus_sequence, load_jaspar_pwm  # noqa: E402
from sequence_data import encode_sequences, load_peak_split, one_hot_encode  # noqa: E402

JASPAR_DIR = PROJECT_ROOT / "data" / "jaspar"
# GATA1: its own JASPAR matrix, plus GATA2's, which matches this data's CTTATCT better (README).
DEFAULT_REFERENCE_MOTIFS = {"CTCF_K562": ["MA0139.2"], "GATA1_K562": ["MA0035.5", "MA0036.4"]}
SPLIT_SEED_OFFSETS = {"train": 0, "valid": 1, "test": 2}  # different negatives per split


def load_or_make_negatives(dataset: str, split: str, positive_sequences: list[str], seed: int) -> np.ndarray:
    """Shuffled negatives for one split, cached on disk so every method is tested on the same 0s."""
    cache_path = (PROJECT_ROOT / "data" / "processed" / dataset
                  / f"negatives_{split}_n{len(positive_sequences)}_seed{seed}.npz")
    if cache_path.exists():
        with np.load(cache_path) as saved:
            return saved["encoded"]
    started = time.time()
    negatives = encode_sequences(make_negative_examples_by_shuffling(
        positive_sequences, seed=seed + SPLIT_SEED_OFFSETS[split]))
    np.savez_compressed(cache_path, encoded=negatives)
    print(f"  made {len(negatives)} {split} negatives in {time.time() - started:.0f}s -> {cache_path.name}")
    return negatives


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="folder in data/processed, e.g. CTCF_K562")
    parser.add_argument("--reference-motifs", nargs="+", help="JASPAR ids to compare filters with")
    parser.add_argument("--filter-count", type=int, default=32)
    parser.add_argument("--filter-width", type=int, default=20)
    parser.add_argument("--pool-width", type=int, default=None, help="default: one max over the whole sequence")
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--patience-epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-peaks", type=int, default=None, help="use only the strongest N training peaks")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=pathlib.Path, default=PROJECT_ROOT / "results" / "cnn")
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    run_name = (f"filters{args.filter_count}_width{args.filter_width}"
                f"_pool{args.pool_width or 'all'}_seed{args.seed}"
                + (f"_train{args.train_peaks}" if args.train_peaks else ""))
    run_dir = args.out / args.dataset / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"run {run_dir} on {args.device}")
    references = {matrix_id: load_jaspar_pwm(matrix_id, JASPAR_DIR)
                  for matrix_id in args.reference_motifs or DEFAULT_REFERENCE_MOTIFS[args.dataset]}

    # 1. Peaks (1s) and shuffled negatives (0s) for each chromosome split
    encoded = {}
    for split in ("train", "valid", "test"):
        peaks = load_peak_split(args.dataset, split, strongest=args.train_peaks if split == "train" else None)
        negatives = load_or_make_negatives(args.dataset, split, peaks["sequences"], args.seed)
        encoded[split] = (peaks["encoded"], negatives)
        print(f"  {split}: {len(negatives)} peaks + {len(negatives)} negatives")

    def labelled(split):
        positives, negatives = encoded[split]
        return combine_positives_and_negatives(one_hot_encode(positives), one_hot_encode(negatives), seed=args.seed)

    train_x, train_y = add_reverse_strand_copies(*labelled("train"))  # both strands: training only
    valid_x, valid_y = labelled("valid")
    test_x, test_y = labelled("test")
    test_peaks_one_hot = one_hot_encode(encoded["test"][0])

    # 2. The network, plus an untouched copy of its starting weights for the baseline
    torch.manual_seed(args.seed)
    model = build_motif_cnn(args.filter_count, args.filter_width, args.pool_width, train_x.shape[2])
    untrained = copy.deepcopy(model)

    # 3. Train (early stopping on the validation chromosome)
    started = time.time()
    history = train_cnn(model, train_x, train_y, valid_x, valid_y,
                        max_epochs=args.max_epochs, batch_size=args.batch_size,
                        learning_rate=args.learning_rate, patience_epochs=args.patience_epochs,
                        seed=args.seed, device=args.device)
    training_seconds = time.time() - started

    # 4. Classification on the untouched test chromosomes
    started = time.time()
    trained_probabilities = predict_probabilities(model, test_x, device=args.device)
    prediction_seconds = time.time() - started
    test_auroc = {
        "trained": area_under_roc(test_y, trained_probabilities),
        "untrained": area_under_roc(test_y, predict_probabilities(untrained, test_x, device=args.device)),
    }

    # 5. Filters as motifs, read off the test peaks, compared with JASPAR
    trained_pwms = filters_to_pwms(model, test_peaks_one_hot, device=args.device)
    untrained_pwms = filters_to_pwms(untrained, test_peaks_one_hot, device=args.device)
    jaspar_labels = np.r_[np.ones(len(encoded["test"][0])), np.zeros(len(encoded["test"][1]))]
    motif_comparison = {}
    for matrix_id, reference in references.items():
        trained_index, trained_similarity = most_similar_pwm(trained_pwms, reference)
        untrained_index, untrained_similarity = most_similar_pwm(untrained_pwms, reference)
        alignment = pwm_similarity(trained_pwms[trained_index], reference)
        motif_comparison[matrix_id] = {
            "reference_consensus": consensus_sequence(reference),
            "trained_best_filter": trained_index,
            "trained_similarity": trained_similarity,
            "trained_consensus": consensus_sequence(trained_pwms[trained_index]),
            "alignment": {key: alignment[key] for key in ("offset", "strand", "overlap")},
            "untrained_best_filter": untrained_index,
            "untrained_similarity": untrained_similarity,
            # how well JASPAR's own motif separates the same test peaks from the same negatives
            "jaspar_pwm_test_auroc": area_under_roc(
                jaspar_labels, score_sequences_with_pwm(reference, *encoded["test"])),
        }

    # 6. Save
    torch.save(model.state_dict(), run_dir / "model.pt")
    torch.save(untrained.state_dict(), run_dir / "untrained_model.pt")
    np.save(run_dir / "filter_pwms.npy", np.stack(trained_pwms))
    np.save(run_dir / "untrained_filter_pwms.npy", np.stack(untrained_pwms))
    (run_dir / "history.json").write_text(json.dumps(asdict(history), indent=2))
    results = {
        "dataset": args.dataset,
        "settings": vars(args),
        "examples": {"train_with_reverse_strand": len(train_y), "valid": len(valid_y), "test": len(test_y)},
        "training_seconds": round(training_seconds, 1),
        "test_prediction_seconds": round(prediction_seconds, 2),
        "epochs_run": len(history.train_losses),
        "best_epoch": history.best_epoch + 1,
        "stopped_early": history.stopped_early,
        "test_auroc": test_auroc,
        "motif_comparison": motif_comparison,
    }
    (run_dir / "results.json").write_text(json.dumps(results, indent=2, default=str))

    print(f"\ntest AUROC  trained {test_auroc['trained']:.4f}   untrained {test_auroc['untrained']:.4f}")
    for matrix_id, comparison in motif_comparison.items():
        print(f"{matrix_id}: filter {comparison['trained_best_filter']} similarity "
              f"{comparison['trained_similarity']:.3f} (untrained best {comparison['untrained_similarity']:.3f})  "
              f"{comparison['trained_consensus']} vs {comparison['reference_consensus']}  "
              f"| JASPAR motif alone AUROC {comparison['jaspar_pwm_test_auroc']:.4f}")


if __name__ == "__main__":
    main()
