"""Negative examples for the CNN: sequences that look like DNA but carry no motif.

A classifier learns whatever separates positives from negatives. If the
negatives differ in base composition (e.g. less GC), the network can win
on composition alone without learning the motif. Shuffling each real
sequence while keeping its dinucleotide (adjacent pair) counts preserves
composition but destroys the motif (Altschul & Erikson 1985).

Status: stubs only. Every function raises NotImplementedError until written.
"""

from __future__ import annotations

import numpy as np


def count_dinucleotides(sequence: str) -> dict[str, int]:
    """Count each overlapping adjacent pair of bases.

    Parameters
    ----------
    sequence : str
        ACGT string.

    Returns
    -------
    dict[str, int]
        All 16 pairs "AA" ... "TT" mapped to their count (0 if absent).
        "ACGT" gives {"AC": 1, "CG": 1, "GT": 1, others 0}.
    """
    raise NotImplementedError


def dinucleotide_shuffle(sequence: str, rng: np.random.Generator) -> str:
    """Randomly reorder `sequence` keeping its first base, last base and dinucleotide counts.

    Altschul-Erikson: treat the sequence as a walk through a graph whose
    nodes are bases and whose edges are the adjacent pairs, then pick a
    random walk (Eulerian path) using every edge exactly once.

    Parameters
    ----------
    sequence : str
        ACGT string.
    rng : np.random.Generator
        Source of randomness.

    Returns
    -------
    str
        Same length, same base counts, same count_dinucleotides, usually a
        different order.
    """
    raise NotImplementedError


def shuffled_negatives(sequences: list[str], seed: int, copies_per_sequence: int = 1) -> list[str]:
    """Make dinucleotide-shuffled negatives for a whole set of positives.

    Generate these once with a fixed seed and save them, so the CNN and
    the PWM scans are scored against the same negatives.

    Parameters
    ----------
    sequences : list[str]
        Positive sequences.
    seed : int
        Random seed; the same seed always gives the same negatives.
    copies_per_sequence : int
        Shuffled copies per positive (1 gives a balanced set).

    Returns
    -------
    list[str]
        len(sequences) * copies_per_sequence sequences, the copies of
        sequence i next to each other.
    """
    raise NotImplementedError
