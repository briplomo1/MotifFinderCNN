"""The convolutional network: build it, train it, read its filters back out as motifs.

A Conv1d filter of width w sliding over one-hot DNA computes the same sum
as scoring windows with a log-odds matrix, so after training each filter
can be turned back into a PWM and compared with the classical methods and
JASPAR (see docs/method-notes.md).

Architecture (docs/work-plan.md): Conv1d(4, filter_count, filter_width)
-> ReLU -> max pooling -> dense -> sigmoid, giving P(sequence is a peak).

Input layout: one-hot (n_seqs, 4, length) float32, from
sequence_data.one_hot_encode. Labels: 1 = peak (positive), 0 = negative.

Status: stubs only. Every function raises NotImplementedError until written.
PyTorch is imported only when these run, so the rest of the project works
without it installed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from motif_matrices import MotifResult

if TYPE_CHECKING:
    import torch


@dataclass
class TrainingHistory:
    """What happened during train_cnn, for plotting and the report.

    Attributes
    ----------
    train_losses : list[float]
        Mean training loss per epoch.
    valid_losses : list[float]
        Validation loss per epoch.
    best_epoch : int
        Epoch with the lowest validation loss; its weights are the ones kept.
    stopped_early : bool
        True if training stopped because validation loss stopped improving.
    """

    train_losses: list[float] = field(default_factory=list)
    valid_losses: list[float] = field(default_factory=list)
    best_epoch: int = -1
    stopped_early: bool = False


def make_labelled_set(positives_one_hot: np.ndarray, negatives_one_hot: np.ndarray,
                      seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Combine positives and negatives into one shuffled, labelled training set.

    Parameters
    ----------
    positives_one_hot : np.ndarray
        (n_pos, 4, length) peaks.
    negatives_one_hot : np.ndarray
        (n_neg, 4, length) e.g. from negative_sequences.shuffled_negatives,
        one-hot encoded.
    seed : int
        Seed for the shuffle that mixes the two.

    Returns
    -------
    (inputs, labels)
        inputs  (n_pos + n_neg, 4, length) float32
        labels  (n_pos + n_neg,) float32, 1 for positives, 0 for negatives
    """
    raise NotImplementedError


def add_reverse_complements(inputs: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Double the training set with each sequence's reverse complement (same label).

    A site means the same on either strand, so this teaches the network
    that, and gives it twice the data. Apply to training data only.

    Parameters
    ----------
    inputs : np.ndarray
        (n, 4, length) one-hot, rows A C G T.
    labels : np.ndarray
        (n,).

    Returns
    -------
    (inputs, labels)
        (2n, 4, length) and (2n,): originals followed by reverse complements
        (one-hot reverse complement = flip both the base axis and the
        position axis).
    """
    raise NotImplementedError


def build_motif_cnn(filter_count: int = 32, filter_width: int = 20,
                    pool_width: int | None = None, sequence_length: int = 200) -> "torch.nn.Module":
    """Create the untrained network.

    Parameters
    ----------
    filter_count : int
        Number of first-layer filters, i.e. candidate motifs it can learn.
    filter_width : int
        Width of each filter in bases. Should be at least the motif width
        (CTCF ~15-19, GATA ~7); wider is fine, the extra columns stay uninformative.
    pool_width : int | None
        Max-pooling window. None = global max pooling over the whole
        sequence. Narrow windows push filters to learn whole motifs rather
        than fragments (Koo & Eddy 2019); treat it as an experimental variable.
    sequence_length : int
        Input length, needed to size the dense layer.

    Returns
    -------
    torch.nn.Module
        Maps (batch, 4, sequence_length) -> (batch,) probabilities in (0, 1).
    """
    raise NotImplementedError


def train_cnn(model: "torch.nn.Module",
              train_inputs: np.ndarray, train_labels: np.ndarray,
              valid_inputs: np.ndarray, valid_labels: np.ndarray,
              max_epochs: int = 50, batch_size: int = 64, learning_rate: float = 1e-3,
              patience: int = 5, seed: int = 0, device: str = "cpu") -> TrainingHistory:
    """Train with binary cross-entropy and early stopping on validation loss.

    After each epoch, compute validation loss. If it hasn't improved for
    `patience` epochs, stop. Either way, put the weights from the best
    epoch back into `model` before returning.

    Parameters
    ----------
    model : torch.nn.Module
        From build_motif_cnn. Trained in place.
    train_inputs, train_labels : np.ndarray
        (n, 4, length) float32 and (n,) float32 from make_labelled_set.
    valid_inputs, valid_labels : np.ndarray
        Same, from the validation chromosomes (never the test ones).
    max_epochs : int
        Upper limit on passes over the training data.
    batch_size : int
        Sequences per gradient step.
    learning_rate : float
        Adam learning rate.
    patience : int
        Epochs without validation improvement before stopping.
    seed : int
        Seeds PyTorch and the batch order, for reproducible runs.
    device : str
        "cpu" or "cuda".

    Returns
    -------
    TrainingHistory
        Per-epoch losses, the best epoch, and whether it stopped early.
    """
    raise NotImplementedError


def predict_probabilities(model: "torch.nn.Module", inputs: np.ndarray,
                          batch_size: int = 256, device: str = "cpu") -> np.ndarray:
    """P(peak) for each sequence.

    Parameters
    ----------
    model : torch.nn.Module
        Trained (or, for the floor measurement, untrained) network.
    inputs : np.ndarray
        (n, 4, length) one-hot.
    batch_size : int
        Sequences per forward pass.
    device : str
        "cpu" or "cuda".

    Returns
    -------
    np.ndarray
        (n,) float probabilities in (0, 1). Feed to evaluate_motifs.area_under_roc.
    """
    raise NotImplementedError


def filter_activations(model: "torch.nn.Module", inputs: np.ndarray,
                       device: str = "cpu") -> np.ndarray:
    """First-layer output (after ReLU) for every filter at every position.

    Parameters
    ----------
    model : torch.nn.Module
        Trained network.
    inputs : np.ndarray
        (n, 4, length) one-hot, typically positive sequences.
    device : str
        "cpu" or "cuda".

    Returns
    -------
    np.ndarray
        (n, filter_count, length - filter_width + 1) activations.
    """
    raise NotImplementedError


def filters_to_pwms(model: "torch.nn.Module", inputs: np.ndarray,
                    activation_threshold_fraction: float = 0.5,
                    pseudocount: float = 0.25) -> list[np.ndarray]:
    """Turn each first-layer filter into a PWM using the windows that switch it on.

    For each filter: find every window whose activation is above
    `activation_threshold_fraction` * that filter's maximum activation
    over `inputs`, stack those windows, count bases per position and
    normalise (motif_matrices.counts_to_pwm).

    Parameters
    ----------
    model : torch.nn.Module
        Trained network.
    inputs : np.ndarray
        (n, 4, length) one-hot positives to collect windows from.
    activation_threshold_fraction : float
        Between 0 and 1. Higher = fewer, more confident windows.
    pseudocount : float
        See motif_matrices.counts_to_pwm.

    Returns
    -------
    list[np.ndarray]
        filter_count PWMs, each (4, filter_width). A filter that never
        activates gives a uniform matrix.
    """
    raise NotImplementedError


def cnn_motif_result(model: "torch.nn.Module", inputs: np.ndarray,
                     reference_pwm: np.ndarray | None = None,
                     validation_auroc: float = float("nan")) -> MotifResult:
    """Package the CNN's single best motif as a MotifResult, like the classical methods.

    Picks one filter: the best match to `reference_pwm` if given
    (evaluate_motifs.pwm_similarity), otherwise the filter with the
    highest information content. Remember trap 4 in docs/work-plan.md:
    picking the best of many filters scores well even untrained, so
    compare against the same pick from an untrained model.

    Parameters
    ----------
    model : torch.nn.Module
        Trained network.
    inputs : np.ndarray
        (n, 4, length) one-hot positives.
    reference_pwm : np.ndarray | None
        (4, k) JASPAR or planted motif to choose the filter by.
    validation_auroc : float
        Stored as the result's score.

    Returns
    -------
    MotifResult
        starts     strongest-activation position of the chosen filter in each sequence
        pwm        that filter's PWM from filters_to_pwms
        score      validation_auroc
        method     "cnn"
        consensus  consensus of pwm
    """
    raise NotImplementedError
