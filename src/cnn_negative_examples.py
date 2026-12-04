"""Make the "not a binding site" examples the CNN needs to learn from.

Where this fits
---------------
The CNN is a classifier: it learns by comparing sequences labelled 1
("binding site", our ENCODE peaks) with sequences labelled 0 ("not a
binding site"). We only download the 1s. This module makes the 0s.

Why shuffle instead of random DNA
---------------------------------
The network learns whatever difference is easiest. CTCF peaks are GC-rich
(51% GC in our data vs ~41% genome-wide), so against random DNA it could
score well just by counting G and C, without learning the motif.

Instead, each peak is scrambled while keeping how often every adjacent
pair of bases (AC, CG, GG, ...) occurs. The scrambled copy has the same
composition as the real peak, but the motif is destroyed because its
letters are no longer in order. The only remaining difference between
the 1s and the 0s is the motif, so that is what the network has to learn.
(Method: Altschul & Erikson 1985.)

Order of use
------------
    peaks -> make_negative_examples_by_shuffling -> cnn_motif_finder.combine_positives_and_negatives
          -> cnn_motif_finder.train_cnn

Status: implemented. Acceptance checks (docs/work-plan.md): pair counts preserved, base counts
preserved, sequence actually changed.
"""

from __future__ import annotations

import numpy as np

BASES = "ACGT"


def count_adjacent_base_pairs(sequence: str) -> dict[str, int]:
    """Count every overlapping pair of neighbouring bases in a sequence.

    Why: these are the counts the shuffle must keep unchanged; this
    function is how you check that it did.
    Used by: the acceptance test for shuffle_keeping_adjacent_pair_counts.

    Parameters
    ----------
    sequence : str
        ACGT string.

    Returns
    -------
    dict[str, int]
        All 16 pairs "AA" ... "TT" mapped to their count (0 if absent).
        Example: "ACGT" -> {"AC": 1, "CG": 1, "GT": 1, every other pair: 0}.
    """
    pair_counts = {first + second: 0 for first in BASES for second in BASES}
    for position in range(len(sequence) - 1):
        pair_counts[sequence[position:position + 2]] += 1
    return pair_counts


def shuffle_keeping_adjacent_pair_counts(sequence: str, rng: np.random.Generator) -> str:
    """Scramble a sequence so its motif is destroyed but its composition is not.

    Why: makes a realistic "not a binding site" example from a real one
    (see the module docstring).
    How (Altschul-Erikson): treat each base as a node and each adjacent
    pair as an edge from the first base to the second. The original
    sequence is one walk that uses every edge exactly once; pick a
    different such walk at random. It keeps the first base, the last base
    and every pair count.
    Used by: make_negative_examples_by_shuffling.

    Parameters
    ----------
    sequence : str
        One ACGT sequence, e.g. a 200 bp peak.
    rng : np.random.Generator
        Source of randomness, e.g. np.random.default_rng(seed).

    Returns
    -------
    str
        Same length, same base counts, same count_adjacent_base_pairs,
        usually a different order.
    """
    if len(sequence) <= 2:
        return sequence  # nothing can move without changing a pair
    first_base, last_base = sequence[0], sequence[-1]

    # Every adjacent pair is an edge "this base -> the base after it".
    following_bases: dict[str, list[str]] = {}
    for here, after in zip(sequence, sequence[1:]):
        following_bases.setdefault(here, []).append(after)

    # Step 1: for every base except the last one, choose which of its edges is
    # used last. Those choices must lead to last_base from every base, or the
    # walk would get stuck before using every edge. Retry until they do.
    while True:
        final_exit = {base: options[rng.integers(len(options))]
                      for base, options in following_bases.items() if base != last_base}
        if _final_exits_reach(final_exit, last_base):
            break

    # Step 2: put each base's remaining edges in random order, with its final exit last.
    exit_order: dict[str, list[str]] = {}
    for base, options in following_bases.items():
        others = list(options)
        if base in final_exit:
            others.remove(final_exit[base])
        rng.shuffle(others)
        exit_order[base] = others + ([final_exit[base]] if base in final_exit else [])

    # Step 3: walk from the first base, always taking that base's next unused edge.
    next_exit = {base: 0 for base in exit_order}
    shuffled = [first_base]
    for _ in range(len(sequence) - 1):
        here = shuffled[-1]
        shuffled.append(exit_order[here][next_exit[here]])
        next_exit[here] += 1
    return "".join(shuffled)


def _final_exits_reach(final_exit: dict[str, str], last_base: str) -> bool:
    """True if following final exits from every base ends at last_base without looping."""
    for start in final_exit:
        base = start
        for _ in range(len(final_exit) + 1):
            if base == last_base:
                break
            base = final_exit[base]
        if base != last_base:
            return False
    return True


def make_negative_examples_by_shuffling(positive_sequences: list[str], seed: int,
                                        shuffles_per_sequence: int = 1) -> list[str]:
    """Make the CNN's 0-labelled examples: one or more shuffled copies of every peak.

    Why: the CNN needs as many "not a binding site" examples as "binding
    site" ones, and they must be generated once and reused (fixed seed), so
    the CNN and the classical motifs are tested against the same 0s.
    Used by: cnn_motif_finder.combine_positives_and_negatives, and
    evaluate_motifs.score_sequences_with_pwm for the classical methods.

    Parameters
    ----------
    positive_sequences : list[str]
        The peaks (label 1) to make negatives from.
    seed : int
        Random seed; the same seed always gives the same negatives.
    shuffles_per_sequence : int
        Shuffled copies per peak. 1 gives equal numbers of 1s and 0s.

    Returns
    -------
    list[str]
        len(positive_sequences) * shuffles_per_sequence sequences; the
        copies of peak i sit next to each other.
    """
    if shuffles_per_sequence < 1:
        raise ValueError("shuffles_per_sequence must be at least 1")
    rng = np.random.default_rng(seed)
    return [shuffle_keeping_adjacent_pair_counts(sequence, rng)
            for sequence in positive_sequences
            for _ in range(shuffles_per_sequence)]
