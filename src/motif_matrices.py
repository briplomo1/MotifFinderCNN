"""Position weight matrices: building them, summarising them, scanning DNA with them.

Shared by every method. The classical finders build a matrix from the
sites they pick; the CNN's filters are converted into one; evaluation
compares them to JASPAR's.

Conventions (see docs/work-plan.md):
    PWM            np.ndarray (4, motif_width), rows A C G T, each column sums to 1
    counts         np.ndarray (4, motif_width), rows A C G T, raw base counts
    encoded DNA    np.ndarray (n_seqs, length) uint8, A=0 C=1 G=2 T=3
                   (see sequence_data.encode_sequences)

Status: stubs only. Every function raises NotImplementedError until written.
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass

import numpy as np

BASES = "ACGT"
UNIFORM_BACKGROUND = np.array([0.25, 0.25, 0.25, 0.25])


@dataclass
class MotifResult:
    """What every motif-finding method returns, so evaluation never needs to know which ran.

    Attributes
    ----------
    starts : list[int | None]
        One entry per input sequence: 0-based start of the site the method
        chose, or None if it chose none in that sequence (the CNN, or a
        method allowing zero sites per sequence).
    pwm : np.ndarray
        (4, motif_width) position weight matrix of the motif found.
    score : float
        The method's own objective for its best answer (total Hamming
        distance for median string, log likelihood for EM and Gibbs,
        validation AUROC for the CNN). Only comparable within a method.
    method : str
        Name of the method, e.g. "median_string", "em", "gibbs", "cnn".
    consensus : str
        Most likely base at each position of `pwm`.
    """

    starts: list[int | None]
    pwm: np.ndarray
    score: float
    method: str
    consensus: str


def count_bases_at_each_position(sites: list[str]) -> np.ndarray:
    """Stack equal-length sites and count A, C, G, T in each column.

    Parameters
    ----------
    sites : list[str]
        Motif occurrences, all the same length (ACGT).

    Returns
    -------
    np.ndarray
        (4, site_length) float counts, rows A C G T.
    """
    raise NotImplementedError


def counts_to_pwm(counts: np.ndarray, pseudocount: float = 1.0) -> np.ndarray:
    """Turn base counts into probabilities, adding a pseudocount to every cell first.

    Without the pseudocount a base never seen in a column gets probability
    0 and a log-odds score of minus infinity, and EM / Gibbs can never
    recover from that. Use 1 when building from few sites, ~0.25 when the
    matrix should be allowed to sharpen (see docs/method-notes.md).

    Parameters
    ----------
    counts : np.ndarray
        (4, motif_width) base counts.
    pseudocount : float
        Added to every cell before normalising.

    Returns
    -------
    np.ndarray
        (4, motif_width) PWM, each column sums to 1.
    """
    raise NotImplementedError


def pwm_from_sites(sites: list[str], pseudocount: float = 1.0) -> np.ndarray:
    """Shortcut: count_bases_at_each_position then counts_to_pwm.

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
    raise NotImplementedError


def consensus_sequence(pwm: np.ndarray) -> str:
    """Most likely base at each position.

    Parameters
    ----------
    pwm : np.ndarray
        (4, motif_width).

    Returns
    -------
    str
        ACGT string of length motif_width.
    """
    raise NotImplementedError


def information_content_per_position(pwm: np.ndarray) -> np.ndarray:
    """How sharply each column picks a base: 2 - entropy, in bits.

    0 bits = uniform column (no preference), 1 bit = two bases at 50/50,
    2 bits = one base always.

    Parameters
    ----------
    pwm : np.ndarray
        (4, motif_width).

    Returns
    -------
    np.ndarray
        (motif_width,) bits per column, each between 0 and 2.
    """
    raise NotImplementedError


def total_information_content(pwm: np.ndarray) -> float:
    """Sum of information_content_per_position, in bits.

    A motif with I bits occurs by chance roughly once every 2**I bases,
    so this says how distinctive the motif is.

    Parameters
    ----------
    pwm : np.ndarray
        (4, motif_width).

    Returns
    -------
    float
        Total bits, between 0 and 2 * motif_width.
    """
    raise NotImplementedError


def log_odds_matrix(pwm: np.ndarray, background: np.ndarray = UNIFORM_BACKGROUND) -> np.ndarray:
    """log2(P(base | motif) / P(base | background)) for every base and position.

    A window's score is the sum of these over its positions: positive means
    it looks more like the motif than like background.

    Parameters
    ----------
    pwm : np.ndarray
        (4, motif_width), no zero entries (use a pseudocount).
    background : np.ndarray
        (4,) background base probabilities, A C G T.

    Returns
    -------
    np.ndarray
        (4, motif_width) log-odds scores in bits.
    """
    raise NotImplementedError


def reverse_complement_pwm(pwm: np.ndarray) -> np.ndarray:
    """The same motif as it reads on the other DNA strand.

    Reverse the columns and swap rows A<->T, C<->G.

    Parameters
    ----------
    pwm : np.ndarray
        (4, motif_width), rows A C G T.

    Returns
    -------
    np.ndarray
        (4, motif_width) reverse-complement PWM.
    """
    raise NotImplementedError


def score_every_window(encoded: np.ndarray, log_odds: np.ndarray) -> np.ndarray:
    """Log-odds score of every motif-width window in every sequence (forward strand).

    Should be vectorised; the acceptance check compares it against a plain
    nested loop.

    Parameters
    ----------
    encoded : np.ndarray
        (n_seqs, length) uint8 DNA.
    log_odds : np.ndarray
        (4, motif_width) from log_odds_matrix.

    Returns
    -------
    np.ndarray
        (n_seqs, length - motif_width + 1) float; entry [i, j] scores the
        window of sequence i starting at j.
    """
    raise NotImplementedError


def best_window_per_sequence(encoded: np.ndarray, log_odds: np.ndarray,
                             both_strands: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Highest-scoring window in each sequence.

    Parameters
    ----------
    encoded : np.ndarray
        (n_seqs, length) uint8 DNA.
    log_odds : np.ndarray
        (4, motif_width).
    both_strands : bool
        Also score the reverse complement of the motif and take whichever
        strand scores higher. Real binding sites face either way.

    Returns
    -------
    (best_scores, best_starts, best_strands)
        best_scores  (n_seqs,) float, the top window score per sequence
        best_starts  (n_seqs,) int, its 0-based start
        best_strands (n_seqs,) str, "+" or "-"
    """
    raise NotImplementedError


def load_jaspar_pwm(matrix_id: str, jaspar_dir: str | pathlib.Path = "data/jaspar",
                    pseudocount: float = 0.25) -> np.ndarray:
    """Load a matrix saved by scripts/download_jaspar_motifs.py as a PWM.

    Parameters
    ----------
    matrix_id : str
        e.g. "MA0139.2" (CTCF) or "MA0036.4" (GATA2); see data/jaspar/index.json.
    jaspar_dir : str | Path
        Folder holding <matrix_id>.npy.
    pseudocount : float
        See counts_to_pwm.

    Returns
    -------
    np.ndarray
        (4, motif_width) PWM.
    """
    raise NotImplementedError
