"""The three classical motif finders from the course: median string, EM, Gibbs sampling.

All three take a list of equal-length ACGT sequences and a motif width,
and return a MotifResult (see motif_matrices.py), so evaluation treats
them and the CNN identically. Definitions are in docs/method-notes.md.

All three assume roughly one motif occurrence per sequence. On real
peaks, use the strongest peaks and short windows, e.g.
sequence_data.load_peak_split(..., strongest=200, central_width=100).

Status: stubs only. Every function raises NotImplementedError until written.
"""

from __future__ import annotations

import numpy as np

from motif_matrices import MotifResult

# ---------------------------------------------------------------------------
# Median string: exhaustive search over every possible word
# ---------------------------------------------------------------------------


def all_words(word_length: int):
    """Every ACGT string of the given length, one at a time.

    Parameters
    ----------
    word_length : int
        k. There are 4**k words, so keep k <= ~10.

    Yields
    ------
    str
        "AAA...A", "AAA...C", ..., "TTT...T".
    """
    raise NotImplementedError


def closest_distance_in_sequence(word: str, sequence: str) -> tuple[int, int]:
    """Smallest Hamming distance between `word` and any same-length window of `sequence`.

    Parameters
    ----------
    word : str
        The candidate motif.
    sequence : str
        One sequence, at least len(word) long.

    Returns
    -------
    (distance, start)
        distance  fewest mismatches over all windows
        start     0-based start of the window achieving it (first if tied)
    """
    raise NotImplementedError


def total_distance(word: str, sequences: list[str]) -> int:
    """Sum over sequences of closest_distance_in_sequence: how well `word` fits all of them.

    Parameters
    ----------
    word : str
        The candidate motif.
    sequences : list[str]
        All input sequences.

    Returns
    -------
    int
        Total mismatches; lower is better, 0 means an exact copy in every sequence.
    """
    raise NotImplementedError


def median_string(sequences: list[str], motif_length: int) -> MotifResult:
    """Find the word with the smallest total_distance by trying all 4**k of them.

    Exhaustive, so it never misses the best word: a guaranteed answer to
    compare the heuristics against. Cost ~ 4**k * n_seqs * length * k.

    Parameters
    ----------
    sequences : list[str]
        Equal-length ACGT sequences.
    motif_length : int
        k.

    Returns
    -------
    MotifResult
        starts     the closest window to the best word in each sequence
        pwm        built from those windows (pwm_from_sites)
        score      the best total_distance (lower is better)
        method     "median_string"
        consensus  the best word itself
    """
    raise NotImplementedError


# ---------------------------------------------------------------------------
# Expectation-maximisation
# ---------------------------------------------------------------------------


def starting_pwm_from_word(word: str, match_probability: float = 0.7) -> np.ndarray:
    """A starting matrix centred on one real word from the data.

    Starting from a random set of sites gives a nearly uniform matrix,
    which EM never escapes (trap 1 in docs/work-plan.md). Starting from a
    real word, as Bailey & Elkan do, avoids that.

    Parameters
    ----------
    word : str
        A k-mer taken from one of the input sequences.
    match_probability : float
        Probability given to the observed base at each position; the other
        three share the rest equally.

    Returns
    -------
    np.ndarray
        (4, len(word)) PWM.
    """
    raise NotImplementedError


def expectation_step(encoded: np.ndarray, pwm: np.ndarray,
                     background: np.ndarray) -> np.ndarray:
    """For each sequence, the probability that the motif starts at each position.

    Score every window with the log-odds matrix, then softmax across the
    positions of each sequence.

    Parameters
    ----------
    encoded : np.ndarray
        (n_seqs, length) uint8 DNA.
    pwm : np.ndarray
        (4, motif_width) current motif estimate.
    background : np.ndarray
        (4,) background base probabilities.

    Returns
    -------
    np.ndarray
        (n_seqs, length - motif_width + 1); each row sums to 1.
    """
    raise NotImplementedError


def maximisation_step(encoded: np.ndarray, start_probabilities: np.ndarray,
                      motif_length: int, pseudocount: float = 0.25) -> np.ndarray:
    """Re-estimate the PWM from base counts weighted by start_probabilities.

    Parameters
    ----------
    encoded : np.ndarray
        (n_seqs, length) uint8 DNA.
    start_probabilities : np.ndarray
        (n_seqs, length - motif_length + 1) from expectation_step.
    motif_length : int
        k.
    pseudocount : float
        Added to the weighted counts (see motif_matrices.counts_to_pwm).

    Returns
    -------
    np.ndarray
        (4, motif_length) new PWM.
    """
    raise NotImplementedError


def em_motif(sequences: list[str], motif_length: int, restarts: int = 20,
             max_iterations: int = 200, tolerance: float = 1e-6,
             seed: int | None = None) -> MotifResult:
    """Fit the motif by alternating expectation_step and maximisation_step.

    Each restart starts from starting_pwm_from_word on a random word from
    the data and runs until the PWM changes less than `tolerance` or
    `max_iterations` is hit. Keeps the restart with the highest log
    likelihood.

    Parameters
    ----------
    sequences : list[str]
        Equal-length ACGT sequences.
    motif_length : int
        k.
    restarts : int
        Independent starts; EM finds local optima, so more is safer.
    max_iterations : int
        Cap on E/M rounds per restart.
    tolerance : float
        Stop a restart when the largest PWM entry change is below this.
    seed : int | None
        Random seed for picking starting words.

    Returns
    -------
    MotifResult
        starts     most probable start in each sequence under the final PWM
        pwm        final PWM of the best restart
        score      its log likelihood (higher is better)
        method     "em"
        consensus  consensus_sequence(pwm)
    """
    raise NotImplementedError


# ---------------------------------------------------------------------------
# Gibbs sampling
# ---------------------------------------------------------------------------


def sample_start(window_weights: np.ndarray, rng: np.random.Generator) -> int:
    """Pick a start position at random, in proportion to its weight.

    The randomness is the point: it lets Gibbs leave a configuration EM
    would be stuck in.

    Parameters
    ----------
    window_weights : np.ndarray
        (n_windows,) non-negative weights, e.g. motif / background
        probability of each window. Need not sum to 1.
    rng : np.random.Generator
        Source of randomness.

    Returns
    -------
    int
        0-based start position.
    """
    raise NotImplementedError


def gibbs_motif(sequences: list[str], motif_length: int, passes: int = 100,
                restarts: int = 20, seed: int | None = None) -> MotifResult:
    """Find the motif by repeatedly re-sampling one sequence's site given all the others.

    Start from random sites. In each step, leave one sequence out, build a
    PWM from the other sites, score every window of the left-out sequence
    and sample its new site with sample_start. Track the best-scoring
    configuration seen, not the last one.

    Parameters
    ----------
    sequences : list[str]
        Equal-length ACGT sequences.
    motif_length : int
        k.
    passes : int
        Full sweeps over all sequences per restart. ~100 is needed, not ~20
        (trap 2 in docs/work-plan.md).
    restarts : int
        Independent runs; the best is kept.
    seed : int | None
        Random seed.

    Returns
    -------
    MotifResult
        starts     sites of the best configuration seen
        pwm        PWM built from those sites
        score      its log likelihood (higher is better)
        method     "gibbs"
        consensus  consensus_sequence(pwm)
    """
    raise NotImplementedError
