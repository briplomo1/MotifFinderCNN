#!/usr/bin/env python3
"""Acceptance checks for the planted-motif generator, the classical finders and planted-motif scoring.

Run: python tests/test_classical_motif_finders.py
"""

from __future__ import annotations

import pathlib
import sys
import time

import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from classical_motif_finders import (all_possible_words, closest_match_in_sequence,  # noqa: E402
                                     em_motif, gibbs_motif, median_string, total_mismatches)
from evaluate_motifs import (nucleotide_overlap_scores, score_against_planted_motif,  # noqa: E402
                             site_recovery_rate)
from motif_matrices import total_information_content  # noqa: E402
from planted_motif_generator import (generate_sequences_with_planted_motif,  # noqa: E402
                                     hamming_distance)

failure_count = 0


def check(name: str, passed: bool, detail: str = "") -> None:
    global failure_count
    if not passed:
        failure_count += 1
    print(f"{'PASS' if passed else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))


# --- planted-motif generator (work plan acceptance checks) ---------------------
exact = generate_sequences_with_planted_motif(20, 200, 8, 0, seed=1)
check("d=0: motif appears exactly at every recorded start",
      all(s[start:start + 8] == exact.motif for s, start in zip(exact.sequences, exact.motif_starts)))
mutated = generate_sequences_with_planted_motif(20, 200, 10, 3, seed=2)
check("d=3: every copy is exactly 3 substitutions away",
      all(hamming_distance(copy, mutated.motif) == 3 for copy in mutated.planted_copies))
check("same seed, same dataset",
      generate_sequences_with_planted_motif(5, 50, 6, 1, seed=3).sequences
      == generate_sequences_with_planted_motif(5, 50, 6, 1, seed=3).sequences)
half = generate_sequences_with_planted_motif(20, 200, 8, 1, fraction_with_motif=0.5, seed=4)
check("fraction_with_motif=0.5 plants 10 copies", sum(s is not None for s in half.motif_starts) == 10)

# --- median string helpers ------------------------------------------------------
check("all_possible_words(2) gives 16 words in order",
      list(all_possible_words(2))[:3] == ["AA", "AC", "AG"] and len(list(all_possible_words(2))) == 16)
check("closest_match_in_sequence", closest_match_in_sequence("ACG", "TTACTTACGT") == (0, 6))
check("total_mismatches", total_mismatches("ACG", ["ACGTT", "TTAGG"]) == 1)

# --- scoring ----------------------------------------------------------------------
check("site recovery allows a constant offset", site_recovery_rate([3, 13, None], [2, 12, 5]) == 2 / 3)
check("site recovery exact mode", site_recovery_rate([3, 13], [2, 12], allow_offset=False) == 0)
overlap = nucleotide_overlap_scores([0, 10], [2, 10], predicted_width=8, true_width=8)
check("nucleotide overlap", overlap["sensitivity"] == (6 + 8) / 16 and overlap["precision"] == (6 + 8) / 16)

# --- each finder recovers an easy planted (8,1) motif from 20 x 200 bp ----------
easy = generate_sequences_with_planted_motif(20, 200, 8, 1, seed=7)
background_only = generate_sequences_with_planted_motif(20, 200, 8, 1, fraction_with_motif=0.0, seed=8)
for finder in (median_string, em_motif, gibbs_motif):
    started = time.time()
    kwargs = {} if finder is median_string else {"seed": 0}
    result = finder(easy.sequences, 8, **kwargs)
    seconds = time.time() - started
    row = score_against_planted_motif(result, easy)
    check(f"{result.method} recovers the planted (8,1) motif",
          row["site_recovery_rate"] >= 0.8 and row["consensus_mismatches"] <= 1,
          f"recovery {row['site_recovery_rate']:.2f}, consensus {result.consensus} vs {easy.motif}, {seconds:.1f}s")
    noise = finder(background_only.sequences, 8, **kwargs)
    check(f"{result.method} negative control: less information with nothing planted",
          total_information_content(noise.pwm) < total_information_content(result.pwm),
          f"{total_information_content(noise.pwm):.1f} vs {total_information_content(result.pwm):.1f} bits")

print(f"\n{'all checks passed' if failure_count == 0 else f'{failure_count} check(s) failed'}")
sys.exit(1 if failure_count else 0)
