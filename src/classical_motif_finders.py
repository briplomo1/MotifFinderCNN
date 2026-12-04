"""The three classical motif finders from the course: median string, EM and Gibbs sampling.

Where this fits
---------------
Given sequences that share a hidden motif, each method guesses where it
sits in each sequence and what it looks like. They differ in how they
search:

    median_string  tries every possible word: slow but never wrong for its scoring
    em_motif       refines a guess step by step: fast, can get stuck on a wrong answer
    gibbs_motif    like EM but with random choices that let it escape wrong answers

All three take equal-length ACGT sequences and a motif length and return
a MotifResult (motif_matrices.py), so evaluate_motifs.py scores them and
the CNN identically. Definitions: docs/method-notes.md.

Each assumes about one motif per sequence. On real peaks use the
strongest peaks and short windows, e.g.
sequence_data.load_peak_split(..., strongest=200, central_width=100).

Status: implemented.
"""

from __future__ import annotations

import itertools

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from motif_matrices import (MotifResult, consensus_sequence, counts_to_pwm, log_odds_matrix,
                            pwm_from_sites, score_every_window)
from sequence_data import encode_sequences

BASES = "ACGT"
LN2 = np.log(2.0)  # score_every_window gives log2 scores; probabilities need natural logs

# ---------------------------------------------------------------------------
# Median string: score every possible word, keep the best
# ---------------------------------------------------------------------------


def all_possible_words(word_length: int):
    """Every ACGT string of a given length, one at a time.

    Why: median string's search space. Yielded one at a time rather than
    built as a list, because there are 4**word_length of them.
    Used by: median_string.

    Parameters
    ----------
    word_length : int
        k. 4**k words: about 1 million at k=10, so keep k <= ~10.

    Yields
    ------
    str
        "AA...A", "AA...C", ..., "TT...T".
    """
    for letters in itertools.product(BASES, repeat=word_length):
        yield "".join(letters)


def closest_match_in_sequence(word: str, sequence: str) -> tuple[int, int]:
    """Find the window of `sequence` that differs from `word` in the fewest letters.

    Why: the motif can sit anywhere, so a word's fit to a sequence is its
    best fit at any position.
    Used by: total_mismatches, median_string (to report sites).

    Parameters
    ----------
    word : str
        Candidate motif.
    sequence : str
        One sequence, at least len(word) long.

    Returns
    -------
    (mismatches, start)
        mismatches  fewest differing letters over all windows
        start       0-based start of that window (the first, if tied)
    """
    best_mismatches, best_start = len(word) + 1, 0
    for start in range(len(sequence) - len(word) + 1):
        mismatches = sum(a != b for a, b in zip(word, sequence[start:start + len(word)]))
        if mismatches < best_mismatches:
            best_mismatches, best_start = mismatches, start
    return best_mismatches, best_start


def total_mismatches(word: str, sequences: list[str]) -> int:
    """How well a word fits all sequences: sum of its best-window mismatches in each.

    Why: median string's score. The true motif should have the lowest total.
    Used by: median_string.

    Parameters
    ----------
    word : str
        Candidate motif.
    sequences : list[str]
        All input sequences.

    Returns
    -------
    int
        Total mismatches; lower is better, 0 = an exact copy in every sequence.
    """
    return sum(closest_match_in_sequence(word, sequence)[0] for sequence in sequences)


def median_string(sequences: list[str], motif_length: int) -> MotifResult:
    """Find the motif by scoring all 4**k possible words and keeping the best fit.

    Why: exhaustive, so it never misses the lowest-scoring word, which
    makes it the reference the faster heuristics are checked against.
    Cost ~ 4**k x n_seqs x length x k, which limits it to small k.

    Parameters
    ----------
    sequences : list[str]
        Equal-length ACGT sequences.
    motif_length : int
        k, the motif length to search for.

    Returns
    -------
    MotifResult
        starts     best-matching window for the winning word in each sequence
        pwm        built from those windows (motif_matrices.pwm_from_sites)
        score      the winning word's total_mismatches (lower is better)
        method     "median_string"
        consensus  the winning word
    """
    # Same search as total_mismatches over all_possible_words, vectorised: every
    # window of every sequence is compared with a block of candidate words at once.
    encoded = encode_sequences(sequences)
    windows = sliding_window_view(encoded, motif_length, axis=1)   # (n_seqs, n_windows, k)
    n_seqs, n_windows, _ = windows.shape
    flat_windows = windows.reshape(-1, motif_length)                # (n_seqs * n_windows, k)
    best_total, best_word_code = None, None
    block_size = max(1, 2_000_000 // flat_windows.shape[0])         # words per block (memory)
    for block_start in range(0, 4 ** motif_length, block_size):
        word_numbers = np.arange(block_start, min(block_start + block_size, 4 ** motif_length))
        # word number -> base codes, most significant base first (AAA..A, AAA..C, ...)
        word_codes = (word_numbers[:, None] // 4 ** np.arange(motif_length - 1, -1, -1)) % 4
        mismatches = np.zeros((len(word_numbers), flat_windows.shape[0]), dtype=np.uint8)
        for position in range(motif_length):
            mismatches += word_codes[:, position, None] != flat_windows[None, :, position]
        totals = mismatches.reshape(len(word_numbers), n_seqs, n_windows).min(axis=2).sum(axis=1)
        block_best = int(totals.argmin())                           # first word wins ties
        if best_total is None or totals[block_best] < best_total:
            best_total, best_word_code = int(totals[block_best]), word_codes[block_best]
    word = "".join(BASES[code] for code in best_word_code)
    starts = [closest_match_in_sequence(word, sequence)[1] for sequence in sequences]
    sites = [sequence[start:start + motif_length] for sequence, start in zip(sequences, starts)]
    return MotifResult(starts=starts, pwm=pwm_from_sites(sites), score=float(best_total),
                       method="median_string", consensus=word)


# ---------------------------------------------------------------------------
# Expectation-maximisation: alternate "where is it?" and "what is it?"
# ---------------------------------------------------------------------------


def starting_pwm_from_word(word: str, match_probability: float = 0.7) -> np.ndarray:
    """Make EM's starting guess: a PWM that leans toward one real word from the data.

    Why: starting from random sites gives a nearly uniform matrix, which
    EM never escapes (trap 1 in docs/work-plan.md). Leaning on a real word
    gives it something to sharpen (Bailey & Elkan's approach).
    Used by: em_motif, once per restart.

    Parameters
    ----------
    word : str
        A k-letter word taken from one of the input sequences.
    match_probability : float
        Probability of the word's own base at each position; the other
        three bases share the rest equally.

    Returns
    -------
    np.ndarray
        (4, len(word)) PWM.
    """
    pwm = np.full((4, len(word)), (1 - match_probability) / 3)
    for position, base in enumerate(word):
        pwm[BASES.index(base), position] = match_probability
    return pwm


def expectation_step(encoded: np.ndarray, pwm: np.ndarray,
                     background: np.ndarray) -> np.ndarray:
    """E-step, "where is it?": for each sequence, the probability the motif starts at each position.

    Why: with the current motif guess, rates every possible position
    instead of committing to one; the M-step then learns from all of them,
    weighted by these probabilities.
    How: score every window (motif_matrices.score_every_window), then
    softmax across each sequence's positions.
    Used by: em_motif.

    Parameters
    ----------
    encoded : np.ndarray
        (n_seqs, length) uint8 DNA.
    pwm : np.ndarray
        (4, motif_width) current motif guess.
    background : np.ndarray
        (4,) base probabilities outside the motif.

    Returns
    -------
    np.ndarray
        (n_seqs, length - motif_width + 1); each row sums to 1.
    """
    window_scores = score_every_window(encoded, log_odds_matrix(pwm, background)) * LN2
    window_scores -= window_scores.max(axis=1, keepdims=True)  # avoid overflow in exp
    weights = np.exp(window_scores)
    return weights / weights.sum(axis=1, keepdims=True)


def maximisation_step(encoded: np.ndarray, start_probabilities: np.ndarray,
                      motif_length: int, pseudocount: float = 0.25) -> np.ndarray:
    """M-step, "what is it?": rebuild the motif from all windows, weighted by how likely each is the site.

    Why: windows the E-step thinks are probably the site count a lot, the
    rest barely count, so the new motif moves toward the real sites.
    Used by: em_motif.

    Parameters
    ----------
    encoded : np.ndarray
        (n_seqs, length) uint8 DNA.
    start_probabilities : np.ndarray
        (n_seqs, length - motif_length + 1) from expectation_step.
    motif_length : int
        k.
    pseudocount : float
        Added to the weighted counts (motif_matrices.counts_to_pwm).

    Returns
    -------
    np.ndarray
        (4, motif_length) updated motif.
    """
    counts = np.zeros((4, motif_length))
    window_count = start_probabilities.shape[1]
    for position in range(motif_length):
        bases_here = encoded[:, position:position + window_count]  # base at this motif position, per window
        for base in range(4):
            counts[base, position] = start_probabilities[bases_here == base].sum()
    return counts_to_pwm(counts, pseudocount)


def em_motif(sequences: list[str], motif_length: int, restarts: int = 20,
             max_iterations: int = 200, tolerance: float = 1e-6,
             seed: int | None = None, screened_sequences: int = 5) -> MotifResult:
    """Find the motif by alternating expectation_step and maximisation_step until it stops changing.

    Why: much faster than median string and works with long motifs, but
    can settle on a wrong answer, so it is run from several starting
    words and the best run is kept.
    How (Bailey & Elkan's seeding, as in MEME): every word in
    `screened_sequences` randomly chosen sequences becomes a candidate
    starting PWM (starting_pwm_from_word); each candidate is scored by the
    likelihood it gives the data, and full EM runs from the best `restarts`
    of them. A run stops when no PWM entry changes by more than
    `tolerance`, or after `max_iterations`. The run with the highest
    likelihood is kept. Background = base frequencies of the input.

    Parameters
    ----------
    sequences : list[str]
        Equal-length ACGT sequences.
    motif_length : int
        k.
    restarts : int
        Independent starting words; more = less chance every run gets stuck.
    max_iterations : int
        Cap on E/M rounds per restart.
    tolerance : float
        "Stopped changing" threshold on the largest PWM entry change.
    seed : int | None
        Random seed for choosing which sequences supply starting words.
    screened_sequences : int
        How many sequences supply candidate starting words. If the motif is
        in most sequences, a handful guarantees a candidate that is a real site.

    Returns
    -------
    MotifResult
        starts     most likely start in each sequence under the final motif
        pwm        final motif of the best restart
        score      its log likelihood (higher is better)
        method     "em"
        consensus  consensus_sequence(pwm)
    """
    encoded = encode_sequences(sequences)
    background = np.bincount(encoded.ravel(), minlength=4) / encoded.size
    rng = np.random.default_rng(seed)

    # Screen candidate starting words: every word of a few random sequences.
    chosen = rng.choice(len(sequences), size=min(screened_sequences, len(sequences)), replace=False)
    candidates = sorted({sequences[i][start:start + motif_length]
                         for i in chosen for start in range(len(sequences[i]) - motif_length + 1)})
    candidate_likelihoods = [_log_likelihood_ratio(encoded, starting_pwm_from_word(word), background)
                             for word in candidates]
    best_candidates = np.argsort(candidate_likelihoods)[::-1][:restarts]

    best_pwm, best_likelihood = None, -np.inf
    for candidate in best_candidates:
        pwm = starting_pwm_from_word(candidates[candidate])
        for _ in range(max_iterations):
            new_pwm = maximisation_step(encoded, expectation_step(encoded, pwm, background), motif_length)
            converged = np.abs(new_pwm - pwm).max() < tolerance
            pwm = new_pwm
            if converged:
                break
        likelihood = _log_likelihood_ratio(encoded, pwm, background)
        if likelihood > best_likelihood:
            best_pwm, best_likelihood = pwm, likelihood

    starts = expectation_step(encoded, best_pwm, background).argmax(axis=1)
    return MotifResult(starts=[int(s) for s in starts], pwm=best_pwm, score=float(best_likelihood),
                       method="em", consensus=consensus_sequence(best_pwm))


def _log_likelihood_ratio(encoded: np.ndarray, pwm: np.ndarray, background: np.ndarray) -> float:
    """log P(data | one motif copy per sequence, uniform position) - log P(data | background only), in nats.

    The score EM maximises; used to pick starting words and the best restart."""
    window_scores = score_every_window(encoded, log_odds_matrix(pwm, background)) * LN2
    peak = window_scores.max(axis=1, keepdims=True)
    per_sequence = peak[:, 0] + np.log(np.exp(window_scores - peak).mean(axis=1))
    return float(per_sequence.sum())


# ---------------------------------------------------------------------------
# Gibbs sampling: EM's idea, with random choices to avoid getting stuck
# ---------------------------------------------------------------------------


def sample_start_position(window_weights: np.ndarray, rng: np.random.Generator) -> int:
    """Choose a start position at random, favouring positions with higher weight.

    Why: the randomness is the point. Always taking the best position (as
    EM effectively does) can trap the search on a wrong answer; sometimes
    taking a lesser one lets it escape.
    Used by: gibbs_motif.

    Parameters
    ----------
    window_weights : np.ndarray
        (n_windows,) non-negative weights, e.g. how much more likely each
        window is under the motif than under background. Need not sum to 1.
    rng : np.random.Generator
        Source of randomness.

    Returns
    -------
    int
        0-based start position; position i is chosen with probability
        window_weights[i] / window_weights.sum().
    """
    probabilities = window_weights / window_weights.sum()
    return int(rng.choice(len(probabilities), p=probabilities))


def gibbs_motif(sequences: list[str], motif_length: int, passes: int = 100,
                restarts: int = 20, seed: int | None = None) -> MotifResult:
    """Find the motif by repeatedly re-choosing one sequence's site given all the others.

    Why: tends to find better answers than EM on hard problems, because
    random choices let it leave wrong answers.
    How: start with random sites. Repeatedly: leave one sequence out,
    build a motif from the other sites, weight every window of the
    left-out sequence by that motif, and pick its new site with
    sample_start_position. Keep the best-scoring set of sites seen, not
    the last one.
    Known limitation (docs/results-report.md): no phase-shift moves
    (Lawrence et al. 1993), so it can lock onto the motif a base or two
    off, and 100 passes are too few for long (800 bp) sequences.

    Parameters
    ----------
    sequences : list[str]
        Equal-length ACGT sequences.
    motif_length : int
        k.
    passes : int
        Full sweeps over all sequences per restart. ~100 needed, not ~20:
        too few looks like a bug but is just unfinished (trap 2 in
        docs/work-plan.md).
    restarts : int
        Independent runs; the best is kept.
    seed : int | None
        Random seed.

    Returns
    -------
    MotifResult
        starts     sites of the best configuration seen
        pwm        motif built from those sites
        score      its log likelihood ratio vs background (higher is better)
        method     "gibbs"
        consensus  consensus_sequence(pwm)
    """
    encoded = encode_sequences(sequences)
    n_seqs = len(sequences)
    background = np.bincount(encoded.ravel(), minlength=4) / encoded.size
    window_count = encoded.shape[1] - motif_length + 1
    windows = sliding_window_view(encoded, motif_length, axis=1)
    one_hot_windows = np.eye(4)[windows].transpose(0, 1, 3, 2)
    rng = np.random.default_rng(seed)
    sequence_rows = np.arange(n_seqs)

    best_starts, best_score = None, -np.inf
    for _ in range(restarts):
        starts = rng.integers(window_count, size=n_seqs)
        site_counts = one_hot_windows[sequence_rows, starts].sum(axis=0)
        for _ in range(passes):
            for i in rng.permutation(n_seqs):
                others = site_counts - one_hot_windows[i, starts[i]]
                log_odds = np.log(counts_to_pwm(others, pseudocount=1.0) / background[:, None])
                window_scores = (one_hot_windows[i] * log_odds).sum(axis=(1, 2))
                weights = np.exp(window_scores - window_scores.max())
                starts[i] = sample_start_position(weights, rng)
                site_counts = others + one_hot_windows[i, starts[i]]
                score = _sites_log_likelihood_ratio(site_counts, background)
                if score > best_score:
                    best_starts, best_score = starts.copy(), score

    sites = [sequences[i][s:s + motif_length] for i, s in enumerate(best_starts)]
    pwm = pwm_from_sites(sites)
    return MotifResult(starts=[int(s) for s in best_starts], pwm=pwm, score=float(best_score),
                       method="gibbs", consensus=consensus_sequence(pwm))


def _sites_log_likelihood_ratio(site_counts: np.ndarray, background: np.ndarray) -> float:
    """How much better the chosen sites fit their own motif than background, in nats."""
    pwm = counts_to_pwm(site_counts, pseudocount=1.0)
    return float((site_counts * np.log(pwm / background[:, None])).sum())
