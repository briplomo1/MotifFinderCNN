#!/usr/bin/env python3
"""Checks for the CNN path: negatives, PWM helpers, evaluation, and a small training run.

The training checks need PyTorch and are skipped without it.
Run: python tests/test_cnn_pipeline.py
"""

from __future__ import annotations

import copy
import pathlib
import sys

import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cnn_negative_examples import (count_adjacent_base_pairs,  # noqa: E402
                                   make_negative_examples_by_shuffling,
                                   shuffle_keeping_adjacent_pair_counts)
from evaluate_motifs import area_under_roc, most_similar_pwm, pwm_similarity  # noqa: E402
from motif_matrices import (consensus_sequence, information_content_per_position,  # noqa: E402
                            log_odds_matrix, pwm_from_sites, reverse_complement_pwm,
                            score_every_window)
from sequence_data import decode_sequences, encode_sequences, one_hot_encode  # noqa: E402

failure_count = 0


def check(name: str, passed: bool, detail: str = "") -> None:
    global failure_count
    if not passed:
        failure_count += 1
    print(f"{'PASS' if passed else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))


def reverse_complement(sequence: str) -> str:
    return sequence.translate(str.maketrans("ACGT", "TGCA"))[::-1]


rng = np.random.default_rng(0)
random_sequences = ["".join(rng.choice(list("ACGT"), 200)) for _ in range(300)]

# --- negatives ---------------------------------------------------------------
expected_pairs = {a + b: 0 for a in "ACGT" for b in "ACGT"} | {"AC": 1, "CG": 1, "GT": 1}
check("pair counts of ACGT", count_adjacent_base_pairs("ACGT") == expected_pairs)
shuffled = [shuffle_keeping_adjacent_pair_counts(s, rng) for s in random_sequences]
check("shuffle keeps every adjacent pair count",
      all(count_adjacent_base_pairs(a) == count_adjacent_base_pairs(b) for a, b in zip(random_sequences, shuffled)))
check("shuffle keeps base counts", all(sorted(a) == sorted(b) for a, b in zip(random_sequences, shuffled)))
check("shuffle keeps first and last base",
      all(a[0] == b[0] and a[-1] == b[-1] for a, b in zip(random_sequences, shuffled)))
changed = sum(a != b for a, b in zip(random_sequences, shuffled))
check("shuffle changes the sequence", changed >= 0.99 * len(shuffled), f"{changed}/{len(shuffled)}")
check("short and single-letter sequences unchanged",
      shuffle_keeping_adjacent_pair_counts("AC", rng) == "AC"
      and shuffle_keeping_adjacent_pair_counts("AAAA", rng) == "AAAA")
check("same seed, same negatives",
      make_negative_examples_by_shuffling(random_sequences[:20], seed=5)
      == make_negative_examples_by_shuffling(random_sequences[:20], seed=5))
check("different seed, different negatives",
      make_negative_examples_by_shuffling(random_sequences[:20], seed=5)
      != make_negative_examples_by_shuffling(random_sequences[:20], seed=6))

# --- PWM helpers ---------------------------------------------------------------
check("PWM columns sum to 1", np.allclose(pwm_from_sites(["ACGT", "ACGA"], 0.5).sum(axis=0), 1))
check("certain position = 2 bits", np.allclose(information_content_per_position(np.eye(4)), 2))
check("uniform position = 0 bits", np.allclose(information_content_per_position(np.full((4, 3), 0.25)), 0))
check("reverse-complement PWM", consensus_sequence(reverse_complement_pwm(pwm_from_sites(["AACG"]))) == "CGTT")
log_odds = log_odds_matrix(rng.dirichlet(np.ones(4), size=6).T)
encoded = encode_sequences(random_sequences[:10])
nested_loop = np.array([[sum(log_odds[encoded[i, j + k], k] for k in range(6)) for j in range(195)]
                        for i in range(10)])
check("score_every_window matches a nested loop", np.allclose(score_every_window(encoded, log_odds), nested_loop))

# --- evaluation ----------------------------------------------------------------
labels = np.array([1, 1, 0, 0])
check("AUROC perfect = 1", area_under_roc(labels, np.array([4, 3, 2, 1])) == 1.0)
check("AUROC reversed = 0", area_under_roc(labels, np.array([1, 2, 3, 4])) == 0.0)
check("AUROC all tied = 0.5", area_under_roc(labels, np.ones(4)) == 0.5)
random_labels, random_scores = rng.integers(0, 2, 500), rng.integers(0, 20, 500)
positive_scores, negative_scores = random_scores[random_labels == 1], random_scores[random_labels == 0]
pairwise = ((positive_scores[:, None] > negative_scores).mean()
            + 0.5 * (positive_scores[:, None] == negative_scores).mean())
check("AUROC with ties matches pairwise counting", np.isclose(area_under_roc(random_labels, random_scores), pairwise))
motif = rng.dirichlet(np.full(4, 0.3), size=10).T
same = pwm_similarity(motif, motif)
check("motif vs itself", np.isclose(same["similarity"], 1) and same["offset"] == 0 and same["strand"] == "+")
flipped = pwm_similarity(reverse_complement_pwm(motif), motif)
check("motif found on the other strand", np.isclose(flipped["similarity"], 1) and flipped["strand"] == "-")
shifted = pwm_similarity(np.hstack([np.full((4, 3), 0.25), motif]), motif)
check("motif with 3 extra leading columns", np.isclose(shifted["similarity"], 1) and shifted["offset"] == -3)

# --- CNN -----------------------------------------------------------------------
try:
    import torch
except ImportError:
    torch = None
if torch is None:
    print("SKIP  CNN checks (PyTorch not installed)")
else:
    from cnn_motif_finder import (add_reverse_strand_copies, best_filter_as_motif_result, build_motif_cnn,
                                  combine_positives_and_negatives, filters_to_pwms,
                                  predict_probabilities, train_cnn)

    flipped_inputs, _ = add_reverse_strand_copies(one_hot_encode(encode_sequences(["ACGTT"])),
                                                  np.ones(1, dtype=np.float32))
    check("reverse-strand copy of one-hot input",
          decode_sequences(flipped_inputs.argmax(axis=1).astype(np.uint8))[1] == reverse_complement("ACGTT"))

    # Small run: plant CTCF's consensus (either strand) in random 100 bp sequences.
    planted = "GCCACCAGGGGGCGC"
    positives = []
    for _ in range(2000):
        background = "".join(rng.choice(list("ACGT"), 100))
        site = planted if rng.random() < 0.5 else reverse_complement(planted)
        start = rng.integers(0, 100 - len(site) + 1)
        positives.append(background[:start] + site + background[start + len(site):])
    negatives = make_negative_examples_by_shuffling(positives, seed=1)
    positive_x, negative_x = (one_hot_encode(encode_sequences(s)) for s in (positives, negatives))
    split_sets = [combine_positives_and_negatives(positive_x[a:b], negative_x[a:b], seed=0)
                  for a, b in ((0, 1600), (1600, 1800), (1800, 2000))]
    (train_x, train_y), (valid_x, valid_y), (test_x, test_y) = split_sets
    train_x, train_y = add_reverse_strand_copies(train_x, train_y)

    torch.manual_seed(0)
    model = build_motif_cnn(filter_count=8, filter_width=19, sequence_length=100)
    untrained = copy.deepcopy(model)
    history = train_cnn(model, train_x, train_y, valid_x, valid_y, max_epochs=15, print_progress=False)
    test_auroc = area_under_roc(test_y, predict_probabilities(model, test_x))
    untrained_auroc = area_under_roc(test_y, predict_probabilities(untrained, test_x))
    check("trained CNN separates planted from shuffled", test_auroc > 0.9,
          f"AUROC {test_auroc:.3f}, untrained {untrained_auroc:.3f}")
    check("validation loss fell", min(history.valid_losses) < history.valid_losses[0])
    planted_pwm = pwm_from_sites([planted], pseudocount=0.1)
    _, trained_similarity = most_similar_pwm(filters_to_pwms(model, positive_x[1800:]), planted_pwm)
    _, untrained_similarity = most_similar_pwm(filters_to_pwms(untrained, positive_x[1800:]), planted_pwm)
    check("a filter learned the planted motif", trained_similarity > 0.7 and trained_similarity > untrained_similarity,
          f"trained {trained_similarity:.3f}, untrained {untrained_similarity:.3f}")
    result = best_filter_as_motif_result(model, positive_x[1800:], reference_pwm=planted_pwm)
    check("MotifResult: one start per sequence, method cnn",
          len(result.starts) == 200 and result.method == "cnn")

print(f"\n{'all checks passed' if failure_count == 0 else f'{failure_count} check(s) failed'}")
sys.exit(1 if failure_count else 0)
