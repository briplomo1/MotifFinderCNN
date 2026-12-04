"""Score every method's answer the same way, so the methods can be compared fairly.

Where this fits
---------------
Every number in the final comparison comes from here. Three kinds of
question, three groups of functions:

    Did it find the planted sites?     most_common_offset, site_recovery_rate,
    (planted-motif data only)          nucleotide_overlap_scores, score_against_planted_motif
    Does its motif look right?         pwm_similarity, most_similar_pwm
    (vs planted motif or JASPAR)
    Can it tell peaks from non-peaks?  score_sequences_with_pwm, area_under_roc
    (CNN and classical, same scale)

Both halves of the project depend on this file; agree on it together
(docs/work-plan.md, "Shared - evaluation"). Measures are defined in
docs/method-notes.md, "Evaluation".

Status: implemented.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from motif_matrices import (MotifResult, best_window_per_sequence, log_odds_matrix, pwm_from_sites,
                            reverse_complement_pwm)
from planted_motif_generator import PlantedMotifDataset, reverse_complement


def most_common_offset(predicted_starts: list[int | None], true_starts: list[int | None]) -> int:
    """The shift between predicted and true site positions that occurs most often.

    Why: a method that found the right motif but reports it one base early
    is off by the same amount in every sequence. That's a success, and
    scoring only exact positions would call it 0% (trap 3 in
    docs/work-plan.md). This finds that shift so it can be allowed for.
    Used by: site_recovery_rate.

    Parameters
    ----------
    predicted_starts : list[int | None]
        MotifResult.starts.
    true_starts : list[int | None]
        PlantedMotifDataset.motif_starts. Sequences where either is None are skipped.

    Returns
    -------
    int
        The most frequent value of (predicted - true); 0 if there are no pairs.
    """
    offsets = Counter(predicted - true for predicted, true in zip(predicted_starts, true_starts)
                      if predicted is not None and true is not None)
    return offsets.most_common(1)[0][0] if offsets else 0


def site_recovery_rate(predicted_starts: list[int | None], true_starts: list[int | None],
                       allow_offset: bool = True) -> float:
    """Fraction of planted sites the method found.

    Why: the most direct measure of success on planted-motif data.
    Used by: score_against_planted_motif.

    Parameters
    ----------
    predicted_starts : list[int | None]
        MotifResult.starts.
    true_starts : list[int | None]
        PlantedMotifDataset.motif_starts; sequences with None (nothing
        planted) are not counted.
    allow_offset : bool
        True: a prediction counts if it is off by exactly
        most_common_offset. False: it must match exactly.

    Returns
    -------
    float
        Between 0 and 1.
    """
    offset = most_common_offset(predicted_starts, true_starts) if allow_offset else 0
    planted = [(predicted, true) for predicted, true in zip(predicted_starts, true_starts) if true is not None]
    if not planted:
        return float("nan")
    found = sum(predicted is not None and predicted - true == offset for predicted, true in planted)
    return found / len(planted)


def nucleotide_overlap_scores(predicted_starts: list[int | None], true_starts: list[int | None],
                              predicted_width: int, true_width: int) -> dict[str, float]:
    """Partial credit: how many bases the predicted and planted sites share (Tompa et al. 2005).

    Why: site_recovery_rate is all-or-nothing; this gives credit for a
    prediction that half-overlaps the real site, and penalises predicting
    sites that aren't there.
        shared bases = bases inside both a predicted and a planted site
        sensitivity  = shared / bases in planted sites   (how much of the truth was found)
        precision    = shared / bases in predicted sites (how much of the prediction was right)
    Used by: score_against_planted_motif.

    Parameters
    ----------
    predicted_starts, true_starts : list[int | None]
        Per-sequence starts; None = no site in that sequence.
    predicted_width : int
        Width of the predicted motif (MotifResult.pwm.shape[1]).
    true_width : int
        Width of the planted motif.

    Returns
    -------
    dict[str, float]
        {"sensitivity": ..., "precision": ...}, each between 0 and 1.
    """
    shared = planted_bases = predicted_bases = 0
    for predicted, true in zip(predicted_starts, true_starts):
        if true is not None:
            planted_bases += true_width
        if predicted is not None:
            predicted_bases += predicted_width
        if predicted is not None and true is not None:
            shared += max(0, min(predicted + predicted_width, true + true_width) - max(predicted, true))
    return {"sensitivity": shared / planted_bases if planted_bases else float("nan"),
            "precision": shared / predicted_bases if predicted_bases else float("nan")}


def pwm_similarity(found_pwm: np.ndarray, reference_pwm: np.ndarray,
                   min_overlap: int = 5, both_strands: bool = True) -> dict:
    """How alike two motifs are, trying every alignment (the comparison Tomtom makes).

    Why: on real data there are no known sites, only JASPAR's motif, so a
    method is judged by how closely its motif matches. The two may differ
    in width and be shifted or on opposite strands, hence trying
    alignments.
    How: for every offset with at least `min_overlap` overlapping columns
    (and the reverse complement of found_pwm, if both_strands), take the
    mean Pearson correlation of overlapping columns; keep the best.
    Used by: most_similar_pwm, score_against_planted_motif, real-data results.

    Parameters
    ----------
    found_pwm : np.ndarray
        (4, k1) a method's motif.
    reference_pwm : np.ndarray
        (4, k2) planted motif or JASPAR matrix.
    min_overlap : int
        Fewest overlapping columns allowed; stops a 1-2 column overlap
        from scoring a perfect match by luck.
    both_strands : bool
        Also try found_pwm's reverse complement.

    Returns
    -------
    dict
        similarity  best mean column correlation, -1 to 1 (1 = identical)
        offset      where found_pwm's first column sits relative to
                    reference_pwm's at the best alignment
        strand      "+" or "-"
        overlap     number of columns compared
    """
    found_width, reference_width = found_pwm.shape[1], reference_pwm.shape[1]
    min_overlap = min(min_overlap, found_width, reference_width)
    orientations = [("+", found_pwm)]
    if both_strands:
        orientations.append(("-", reverse_complement_pwm(found_pwm)))

    best = {"similarity": -np.inf, "offset": 0, "strand": "+", "overlap": 0}
    for strand, oriented in orientations:
        # found column i lines up with reference column i + offset
        for offset in range(-(found_width - min_overlap), reference_width - min_overlap + 1):
            first = max(0, -offset)                            # first overlapping found column
            stop = min(found_width, reference_width - offset)  # one past the last
            if stop - first < min_overlap:
                continue
            similarity = float(_column_correlations(
                oriented[:, first:stop], reference_pwm[:, first + offset:stop + offset]).mean())
            if similarity > best["similarity"]:
                best = {"similarity": similarity, "offset": offset,
                        "strand": strand, "overlap": stop - first}
    return best


def _column_correlations(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Pearson correlation of each pair of columns; 0 where a column is perfectly flat."""
    first_centred = first - first.mean(axis=0)
    second_centred = second - second.mean(axis=0)
    spread = np.sqrt((first_centred ** 2).sum(axis=0) * (second_centred ** 2).sum(axis=0))
    covariance = (first_centred * second_centred).sum(axis=0)
    return np.where(spread > 0, covariance / np.where(spread > 0, spread, 1.0), 0.0)


def most_similar_pwm(pwms: list[np.ndarray], reference_pwm: np.ndarray,
                     min_overlap: int = 5) -> tuple[int, float]:
    """Of several motifs (e.g. all CNN filters), the one most like the reference.

    Why: the CNN produces one motif per filter; this picks the closest.
    Caution: the best of many looks good even by chance, so also run it on
    an untrained network's filters and report both (trap 4 in docs/work-plan.md).
    Used by: cnn_motif_finder.best_filter_as_motif_result, CNN results.

    Parameters
    ----------
    pwms : list[np.ndarray]
        Candidate motifs.
    reference_pwm : np.ndarray
        (4, k).
    min_overlap : int
        See pwm_similarity.

    Returns
    -------
    (index, similarity)
        Position in `pwms` of the best match, and its similarity.
    """
    similarities = [pwm_similarity(pwm, reference_pwm, min_overlap)["similarity"] for pwm in pwms]
    best_index = int(np.argmax(similarities))
    return best_index, similarities[best_index]


def score_sequences_with_pwm(pwm: np.ndarray, positives_encoded: np.ndarray,
                             negatives_encoded: np.ndarray) -> np.ndarray:
    """Rate each sequence by its best match to a motif, so classical motifs can classify like the CNN.

    Why: the CNN outputs "how likely is this a binding site"; a PWM can
    answer the same question by its best-matching window. That puts
    classical methods and the CNN on one scale (area_under_roc).
    How: motif_matrices.best_window_per_sequence on both strands.
    Used by: area_under_roc, for each classical method.

    Parameters
    ----------
    pwm : np.ndarray
        (4, k) a method's motif.
    positives_encoded, negatives_encoded : np.ndarray
        (n_pos, length) and (n_neg, length) uint8 DNA: test peaks and the
        same shuffled negatives the CNN is tested on.

    Returns
    -------
    np.ndarray
        (n_pos + n_neg,) scores, positives first. Matching labels:
        [1] * n_pos + [0] * n_neg.
    """
    every_sequence = np.concatenate([positives_encoded, negatives_encoded])
    scores, _, _ = best_window_per_sequence(every_sequence, log_odds_matrix(pwm), both_strands=True)
    return scores


def area_under_roc(labels: np.ndarray, scores: np.ndarray) -> float:
    """How well scores rank binding sites above non-binding sequences: 1 = perfect, 0.5 = guessing.

    Why: one classification number for every method (CNN probabilities,
    or score_sequences_with_pwm for a classical motif).
    Equals the probability that a random positive scores higher than a
    random negative.
    Used by: final real-data comparison; also train_cnn's reported score.

    Parameters
    ----------
    labels : np.ndarray
        (n,) 1 = binding site, 0 = not.
    scores : np.ndarray
        (n,) higher = more likely a binding site.

    Returns
    -------
    float
        Between 0 and 1.
    """
    is_positive = np.asarray(labels).astype(bool)
    scores = np.asarray(scores, dtype=float)
    positive_count, negative_count = is_positive.sum(), (~is_positive).sum()
    if positive_count == 0 or negative_count == 0:
        raise ValueError("need at least one positive and one negative")
    # Rank all scores (tied scores share their average rank). AUROC is then the
    # Mann-Whitney U statistic: how often a positive outranks a negative.
    order = np.argsort(scores, kind="mergesort")
    _, first_index, group_sizes = np.unique(scores[order], return_index=True, return_counts=True)
    ranks = np.empty(len(scores))
    ranks[order] = np.repeat(first_index + (group_sizes + 1) / 2, group_sizes)
    positive_rank_sum = ranks[is_positive].sum()
    return float((positive_rank_sum - positive_count * (positive_count + 1) / 2)
                 / (positive_count * negative_count))


def score_against_planted_motif(result: MotifResult, dataset: PlantedMotifDataset) -> dict:
    """All planted-motif measures for one method run, as one row of the results table.

    Why: the data-size and noise sweeps run every method many times; this
    gives each run one comparable row.
    Used by: the sweeps in the notebook.

    Parameters
    ----------
    result : MotifResult
        What the method returned.
    dataset : PlantedMotifDataset
        The sequences it ran on, with the answer key.

    Returns
    -------
    dict
        method, site_recovery_rate, sensitivity, precision,
        pwm_similarity (vs a PWM built from the planted copies),
        consensus_mismatches (fewest differing letters between
        result.consensus and dataset.motif over small shifts and both strands).
    """
    planted_sites = [copy if strand == "+" else reverse_complement(copy)  # all in the motif's orientation
                     for copy, strand in zip(dataset.planted_copies, dataset.strands) if copy is not None]
    overlap = nucleotide_overlap_scores(result.starts, dataset.motif_starts,
                                        result.pwm.shape[1], len(dataset.motif))
    row = {
        "method": result.method,
        "site_recovery_rate": site_recovery_rate(result.starts, dataset.motif_starts),
        "sensitivity": overlap["sensitivity"],
        "precision": overlap["precision"],
        "pwm_similarity": (pwm_similarity(result.pwm, pwm_from_sites(planted_sites, 0.25))["similarity"]
                           if planted_sites else float("nan")),
        "consensus_mismatches": _fewest_consensus_mismatches(result.consensus, dataset.motif),
    }
    return row


def _fewest_consensus_mismatches(found: str, motif: str, max_shift: int = 2) -> int:
    """Differing letters between a found consensus and the planted motif, at the best
    shift (up to max_shift) and strand. Motif positions left uncovered by the shift count as mismatches."""
    best = len(motif)
    for oriented in (found, reverse_complement(found)):
        for shift in range(-max_shift, max_shift + 1):
            mismatches = 0
            for position, base in enumerate(motif):
                found_position = position + shift
                if not 0 <= found_position < len(oriented) or oriented[found_position] != base:
                    mismatches += 1
            best = min(best, mismatches)
    return best
