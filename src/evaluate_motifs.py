"""Scoring every method the same way: against planted motifs, against JASPAR, as classifiers.

Every comparison in the project goes through this file, so both halves
must agree on it (docs/work-plan.md, "Shared — evaluation"). Measures are
defined in docs/method-notes.md, "Evaluation".

Status: stubs only. Every function raises NotImplementedError until written.
"""

from __future__ import annotations

import numpy as np

from motif_matrices import MotifResult
from planted_motif_generator import PlantedMotifDataset


def most_common_offset(predicted_starts: list[int | None], true_starts: list[int | None]) -> int:
    """The shift between predicted and true starts that occurs most often.

    A method that found the right motif one base off register reports
    every start shifted by the same amount; that is a success, not a
    failure (trap 3 in docs/work-plan.md). Sequences where either start is
    None are skipped.

    Parameters
    ----------
    predicted_starts : list[int | None]
        From MotifResult.starts.
    true_starts : list[int | None]
        From PlantedMotifDataset.motif_starts.

    Returns
    -------
    int
        The most frequent value of predicted - true (0 if no pairs).
    """
    raise NotImplementedError


def site_recovery_rate(predicted_starts: list[int | None], true_starts: list[int | None],
                       allow_offset: bool = True) -> float:
    """Fraction of planted sites the method found.

    Parameters
    ----------
    predicted_starts : list[int | None]
        From MotifResult.starts.
    true_starts : list[int | None]
        From PlantedMotifDataset.motif_starts; sequences with None are not counted.
    allow_offset : bool
        If True, a prediction counts as correct when predicted - true equals
        most_common_offset. If False, it must match exactly.

    Returns
    -------
    float
        Between 0 and 1.
    """
    raise NotImplementedError


def nucleotide_overlap_scores(predicted_starts: list[int | None], true_starts: list[int | None],
                              predicted_width: int, true_width: int) -> dict[str, float]:
    """How many bases the predicted and planted sites share (Tompa et al. 2005).

    Treat each site as an interval of bases. Over all sequences:
        true positives  = bases in both a predicted and a planted site
        sensitivity     = true positives / bases in planted sites
        precision       = true positives / bases in predicted sites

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
    raise NotImplementedError


def pwm_similarity(found_pwm: np.ndarray, reference_pwm: np.ndarray,
                   min_overlap: int = 5, both_strands: bool = True) -> dict:
    """How alike two motifs are, sliding one along the other (the comparison Tomtom makes).

    For every alignment offset with at least `min_overlap` overlapping
    columns (and for the reverse complement of found_pwm if both_strands),
    compute the mean Pearson correlation of the overlapping columns. Keep
    the best.

    Parameters
    ----------
    found_pwm : np.ndarray
        (4, k1) motif from a method.
    reference_pwm : np.ndarray
        (4, k2) planted motif or JASPAR matrix.
    min_overlap : int
        Fewest overlapping columns an alignment may have; stops a 1-column
        overlap from scoring a perfect match by luck.
    both_strands : bool
        Also try the reverse complement of found_pwm.

    Returns
    -------
    dict
        similarity  best mean column correlation, between -1 and 1
        offset      position of found_pwm's first column relative to
                    reference_pwm's at the best alignment
        strand      "+" or "-"
        overlap     number of columns compared
    """
    raise NotImplementedError


def best_similarity_among(pwms: list[np.ndarray], reference_pwm: np.ndarray,
                          min_overlap: int = 5) -> tuple[int, float]:
    """The PWM in `pwms` most similar to the reference, e.g. the best CNN filter.

    Measure this for an untrained network too: best-of-many has a high
    floor (trap 4 in docs/work-plan.md).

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
        Index into `pwms` of the best match, and its pwm_similarity.
    """
    raise NotImplementedError


def area_under_roc(labels: np.ndarray, scores: np.ndarray) -> float:
    """How well `scores` rank positives above negatives: 1 = perfect, 0.5 = chance.

    Used for both the CNN (its probabilities) and every PWM (best window
    score per sequence), so all methods share one classification scale.

    Parameters
    ----------
    labels : np.ndarray
        (n,) 1 for positive, 0 for negative.
    scores : np.ndarray
        (n,) higher = more likely positive.

    Returns
    -------
    float
        AUROC between 0 and 1.
    """
    raise NotImplementedError


def pwm_classification_scores(pwm: np.ndarray, positives_encoded: np.ndarray,
                              negatives_encoded: np.ndarray) -> np.ndarray:
    """Score sequences with a PWM so a classical motif can be put through area_under_roc.

    Each sequence's score is its best window's log-odds on either strand
    (motif_matrices.best_window_per_sequence).

    Parameters
    ----------
    pwm : np.ndarray
        (4, k).
    positives_encoded, negatives_encoded : np.ndarray
        (n_pos, length) and (n_neg, length) uint8 DNA.

    Returns
    -------
    np.ndarray
        (n_pos + n_neg,) scores, positives first; pair with labels
        [1] * n_pos + [0] * n_neg.
    """
    raise NotImplementedError


def score_against_planted(result: MotifResult, dataset: PlantedMotifDataset) -> dict:
    """Every planted-motif measure for one method run, in one dict (one row of the results table).

    Parameters
    ----------
    result : MotifResult
        What the method returned.
    dataset : PlantedMotifDataset
        The sequences it was run on, with the answer key.

    Returns
    -------
    dict
        method, site_recovery_rate, sensitivity, precision,
        pwm_similarity (against a PWM built from the planted copies),
        consensus_distance (fewest mismatches between result.consensus and
        dataset.motif over small offsets and both strands).
    """
    raise NotImplementedError
