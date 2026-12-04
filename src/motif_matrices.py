"""Motifs as probability tables (PWMs): build them, describe them, search DNA with them.

Where this fits
---------------
A motif is never one exact string: real binding sites vary. So every
method describes its answer as a position weight matrix (PWM): for each
position of the motif, the probability of A, C, G and T. This module is
the shared toolbox every other module uses:

    build a PWM      count_bases_at_each_position, counts_to_pwm, pwm_from_sites
    describe it      consensus_sequence, information_content_per_position,
                     total_information_content
    search with it   log_odds_matrix, score_every_window, best_window_per_sequence
    other strand     reverse_complement_pwm
    answer key       load_jaspar_pwm

It also defines MotifResult, the one answer format every method returns.

Conventions (docs/work-plan.md):
    PWM            np.ndarray (4, motif_width), rows A C G T, each column sums to 1
    counts         np.ndarray (4, motif_width), rows A C G T, raw base counts
    encoded DNA    np.ndarray (n_seqs, length) uint8, A=0 C=1 G=2 T=3
                   (sequence_data.encode_sequences)

Status: implemented.
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass

import numpy as np

from sequence_data import encode_sequences

BASES = "ACGT"
UNIFORM_BACKGROUND = np.array([0.25, 0.25, 0.25, 0.25])


@dataclass
class MotifResult:
    """The answer format every motif-finding method returns.

    Why: with one shared format, evaluate_motifs.py scores median string,
    EM, Gibbs and the CNN with the same code and never needs to know which
    method ran.

    Attributes
    ----------
    starts : list[int | None]
        One entry per input sequence: 0-based start of the site the method
        chose, or None if it chose none in that sequence.
    pwm : np.ndarray
        (4, motif_width) the motif found.
    score : float
        The method's own measure of its best answer (total mismatches for
        median string, log likelihood for EM and Gibbs, validation AUROC for
        the CNN). Only comparable between runs of the same method.
    method : str
        "median_string", "em", "gibbs" or "cnn".
    consensus : str
        Most likely base at each position of `pwm`.
    """

    starts: list[int | None]
    pwm: np.ndarray
    score: float
    method: str
    consensus: str


def count_bases_at_each_position(sites: list[str]) -> np.ndarray:
    """Line up motif occurrences and count how often each base appears at each position.

    Why: the first step in turning a set of chosen sites into a PWM.
    Used by: pwm_from_sites; the classical finders after picking sites.

    Parameters
    ----------
    sites : list[str]
        Motif occurrences, all the same length (ACGT).

    Returns
    -------
    np.ndarray
        (4, site_length) float counts, rows A C G T.
    """
    encoded = encode_sequences(sites)
    return (encoded == np.arange(4)[:, None, None]).sum(axis=1).astype(float)


def counts_to_pwm(counts: np.ndarray, pseudocount: float = 1.0) -> np.ndarray:
    """Turn base counts into probabilities, adding a small pseudocount to every cell first.

    Why the pseudocount: a base never seen at a position would otherwise
    get probability 0, its log-odds score would be minus infinity, and EM
    and Gibbs could never move away from that. Use 1 when building from
    few sites, ~0.25 when the matrix should be allowed to sharpen
    (docs/method-notes.md).
    Used by: pwm_from_sites, load_jaspar_pwm, EM, cnn_motif_finder.filters_to_pwms.

    Parameters
    ----------
    counts : np.ndarray
        (4, motif_width) base counts.
    pseudocount : float
        Added to every cell before dividing by the column total.

    Returns
    -------
    np.ndarray
        (4, motif_width) PWM; each column sums to 1.
    """
    smoothed = counts + pseudocount
    return smoothed / smoothed.sum(axis=0)


def pwm_from_sites(sites: list[str], pseudocount: float = 1.0) -> np.ndarray:
    """Build a PWM straight from a list of sites (count, then convert to probabilities).

    Why: the common case, so callers don't repeat the two steps.
    Used by: median string and Gibbs after choosing sites.

    Parameters
    ----------
    sites : list[str]
        Equal-length motif occurrences.
    pseudocount : float
        See counts_to_pwm.

    Returns
    -------
    np.ndarray
        (4, site_length) PWM.
    """
    return counts_to_pwm(count_bases_at_each_position(sites), pseudocount)


def consensus_sequence(pwm: np.ndarray) -> str:
    """The single most likely base at each position, as a string.

    Why: a readable summary of a motif and the "consensus" in MotifResult.
    It hides variation: GATA1's JASPAR consensus is misleading (README).
    Used by: every method when building its MotifResult.

    Parameters
    ----------
    pwm : np.ndarray
        (4, motif_width).

    Returns
    -------
    str
        ACGT string of length motif_width.
    """
    return "".join(BASES[base] for base in pwm.argmax(axis=0))


def information_content_per_position(pwm: np.ndarray) -> np.ndarray:
    """How strongly each position prefers particular bases, in bits (2 minus entropy).

    Why: tells real motif positions (high) from filler (near 0). Also the
    letter heights in a sequence logo.
    0 bits = no preference (25% each), 1 bit = two bases at 50/50,
    2 bits = always the same base.
    Used by: total_information_content, sequence logos.

    Parameters
    ----------
    pwm : np.ndarray
        (4, motif_width).

    Returns
    -------
    np.ndarray
        (motif_width,) bits per position, each between 0 and 2.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        log2_probabilities = np.where(pwm > 0, np.log2(pwm), 0.0)  # 0 * log(0) counts as 0
    return 2.0 + (pwm * log2_probabilities).sum(axis=0)


def total_information_content(pwm: np.ndarray) -> float:
    """How distinctive the whole motif is, in bits (sum over positions).

    Why: a motif with I bits occurs by chance about once every 2**I bases,
    so this says whether a found "motif" is real or noise. It is the
    negative-control check in docs/work-plan.md.
    Used by: evaluation; picking the CNN filter when no reference is given.

    Parameters
    ----------
    pwm : np.ndarray
        (4, motif_width).

    Returns
    -------
    float
        Total bits, between 0 and 2 * motif_width.
    """
    return float(information_content_per_position(pwm).sum())


def log_odds_matrix(pwm: np.ndarray, background: np.ndarray = UNIFORM_BACKGROUND) -> np.ndarray:
    """Convert a PWM into scores: how much more likely each base is in the motif than by chance.

    Why: adding these up across a window gives one score for "how
    motif-like is this window": positive = more like the motif than like
    background. Adding is what makes scanning fast.
    Entry = log2(P(base | motif) / P(base | background)).
    Used by: score_every_window, best_window_per_sequence, EM, Gibbs.

    Parameters
    ----------
    pwm : np.ndarray
        (4, motif_width), no zero entries (use a pseudocount).
    background : np.ndarray
        (4,) base probabilities outside motifs, A C G T.

    Returns
    -------
    np.ndarray
        (4, motif_width) scores in bits.
    """
    return np.log2(pwm / np.asarray(background)[:, None])


def reverse_complement_pwm(pwm: np.ndarray) -> np.ndarray:
    """The same motif as it reads on the opposite DNA strand.

    Why: a binding site can face either way, so searches and comparisons
    must try both orientations.
    How: reverse the columns and swap rows A<->T, C<->G.
    Used by: best_window_per_sequence, evaluate_motifs.pwm_similarity.

    Parameters
    ----------
    pwm : np.ndarray
        (4, motif_width), rows A C G T.

    Returns
    -------
    np.ndarray
        (4, motif_width) reverse-complement PWM.
    """
    return pwm[::-1, ::-1].copy()


def score_every_window(encoded: np.ndarray, log_odds: np.ndarray) -> np.ndarray:
    """Score every possible motif position in every sequence (forward strand only).

    Why: the core search operation; EM, Gibbs and evaluation all need it.
    Should be vectorised (no Python loop over positions); the acceptance
    check compares it against a plain nested loop.
    Used by: best_window_per_sequence, EM, Gibbs.

    Parameters
    ----------
    encoded : np.ndarray
        (n_seqs, length) uint8 DNA.
    log_odds : np.ndarray
        (4, motif_width) from log_odds_matrix.

    Returns
    -------
    np.ndarray
        (n_seqs, length - motif_width + 1); entry [i, j] scores the window
        of sequence i starting at position j.
    """
    motif_width = log_odds.shape[1]
    n_windows = encoded.shape[1] - motif_width + 1
    if n_windows < 1:
        raise ValueError("sequences are shorter than the motif")
    # Position j of the motif lines up with base (start + j) of the window: add up those log-odds.
    return sum(log_odds[encoded[:, j : j + n_windows], j] for j in range(motif_width))


def best_window_per_sequence(encoded: np.ndarray, log_odds: np.ndarray,
                             both_strands: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find the most motif-like window in each sequence.

    Why: locates the likely binding site in each sequence, and its score
    rates the whole sequence (used for classification).
    Used by: evaluate_motifs.score_sequences_with_pwm; the final site
    choice in EM.

    Parameters
    ----------
    encoded : np.ndarray
        (n_seqs, length) uint8 DNA.
    log_odds : np.ndarray
        (4, motif_width).
    both_strands : bool
        Also score the reverse-complement motif and keep whichever strand
        scores higher.

    Returns
    -------
    (best_scores, best_starts, best_strands)
        best_scores  (n_seqs,) float, top window score per sequence
        best_starts  (n_seqs,) int, its 0-based start
        best_strands (n_seqs,) str, "+" or "-"
    """
    n_windows = encoded.shape[1] - log_odds.shape[1] + 1
    scores = score_every_window(encoded, log_odds)
    if both_strands:
        # A site on the other strand reads as the reverse complement of the motif (this
        # assumes A and T, C and G are equally common in the background, as in a genome).
        scores = np.concatenate([scores, score_every_window(encoded, log_odds[::-1, ::-1])], axis=1)
    best = scores.argmax(axis=1)  # on a tie the first window wins, so "+" beats "-"
    best_scores = scores[np.arange(len(scores)), best]
    return best_scores, best % n_windows, np.where(best < n_windows, "+", "-")


def load_jaspar_pwm(matrix_id: str, jaspar_dir: str | pathlib.Path = "data/jaspar",
                    pseudocount: float = 0.25) -> np.ndarray:
    """Load a reference motif (the answer key for real data) as a PWM.

    Why: real-data results are scored by how closely they match JASPAR's
    curated motif for the factor.
    Used by: evaluation on CTCF and GATA1 data.

    Parameters
    ----------
    matrix_id : str
        e.g. "MA0139.2" (CTCF) or "MA0036.4" (GATA); see data/jaspar/index.json.
    jaspar_dir : str | Path
        Folder holding <matrix_id>.npy from scripts/download_jaspar_motifs.py.
    pseudocount : float
        See counts_to_pwm.

    Returns
    -------
    np.ndarray
        (4, motif_width) PWM.
    """
    counts = np.load(pathlib.Path(jaspar_dir) / f"{matrix_id}.npy")
    return counts_to_pwm(counts, pseudocount)
