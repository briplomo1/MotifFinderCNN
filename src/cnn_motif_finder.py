"""The neural-network motif finder: build a CNN, train it, read its filters back out as motifs.

Where this fits
---------------
The classical methods search sequences for a shared pattern directly.
The CNN takes a different route: it is trained to tell binding sites
(label 1, the peaks) from non-binding sequences (label 0, from
cnn_negative_examples.py). To do that well, its first-layer filters have
to learn the motif. Afterwards we turn each filter back into a PWM and
compare it with the classical methods and JASPAR.

Why a filter is a motif
-----------------------
A Conv1d filter of width w sliding over one-hot DNA computes, at each
position, a weighted sum over w bases: the same arithmetic as scoring a
window with a log-odds matrix. A trained filter is therefore a motif
detector, and the windows that excite it most spell out the motif.

Order of use
------------
    peaks + negatives -> combine_positives_and_negatives -> add_reverse_strand_copies
    -> build_motif_cnn -> train_cnn -> predict_probabilities  (classification score)
                                    -> filters_to_pwms -> best_filter_as_motif_result (motif)

Architecture (docs/work-plan.md): Conv1d(4, filter_count, filter_width)
-> ReLU -> max pooling -> dense -> sigmoid = P(sequence is a binding site).

Input layout: one-hot (n_seqs, 4, length) float32 from
sequence_data.one_hot_encode. Labels: 1 = peak, 0 = negative.

Status: implemented. Needs PyTorch (pip install -r requirements-cnn.txt);
only this module and the scripts that train the CNN import it.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import torch
from numpy.lib.stride_tricks import sliding_window_view
from torch import nn

from evaluate_motifs import area_under_roc, most_similar_pwm
from motif_matrices import MotifResult, consensus_sequence, counts_to_pwm, total_information_content


@dataclass
class TrainingHistory:
    """A record of one training run, for loss plots and the report.

    Attributes
    ----------
    train_losses : list[float]
        Mean training loss per epoch. Should fall steadily.
    valid_losses : list[float]
        Validation loss per epoch. When it stops falling while training
        loss keeps falling, the network has started memorising.
    valid_aurocs : list[float]
        Validation AUROC per epoch: the readable version of valid_losses.
    best_epoch : int
        Epoch with the lowest validation loss; its weights are the ones kept.
    stopped_early : bool
        True if training stopped because validation loss stopped improving.
    """

    train_losses: list[float] = field(default_factory=list)
    valid_losses: list[float] = field(default_factory=list)
    valid_aurocs: list[float] = field(default_factory=list)
    best_epoch: int = -1
    stopped_early: bool = False


class MotifCNN(nn.Module):
    """One convolution layer of motif detectors, then a single yes/no output. Built by build_motif_cnn."""

    def __init__(self, filter_count: int, filter_width: int, pool_width: int | None,
                 sequence_length: int):
        super().__init__()
        positions_after_conv = sequence_length - filter_width + 1
        if positions_after_conv < 1:
            raise ValueError("filter_width is longer than the sequences")
        self.conv = nn.Conv1d(in_channels=4, out_channels=filter_count, kernel_size=filter_width)
        self.relu = nn.ReLU()
        if pool_width is None:
            self.pool = nn.AdaptiveMaxPool1d(1)  # one max over the whole sequence
            positions_after_pool = 1
        else:
            self.pool = nn.MaxPool1d(kernel_size=pool_width)  # non-overlapping windows
            positions_after_pool = positions_after_conv // pool_width
            if positions_after_pool < 1:
                raise ValueError("pool_width is wider than the convolution output")
        self.dense = nn.Linear(filter_count * positions_after_pool, 1)

    def forward(self, one_hot: torch.Tensor) -> torch.Tensor:
        responses = self.relu(self.conv(one_hot))            # (batch, filters, positions)
        pooled = self.pool(responses).flatten(start_dim=1)  # (batch, filters * pooled positions)
        return self.dense(pooled).squeeze(1)                # (batch,) logits


def combine_positives_and_negatives(positives_one_hot: np.ndarray, negatives_one_hot: np.ndarray,
                                    seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Merge binding sites (1) and non-binding sequences (0) into one shuffled, labelled set.

    Why: training needs both classes mixed together with a label for each;
    without mixing, each batch would contain only one class.
    Used by: train_cnn (build one set from train chromosomes, one from valid).

    Parameters
    ----------
    positives_one_hot : np.ndarray
        (n_pos, 4, length) peaks.
    negatives_one_hot : np.ndarray
        (n_neg, 4, length) from cnn_negative_examples.make_negative_examples_by_shuffling,
        one-hot encoded.
    seed : int
        Seed for the shuffle that mixes the two classes.

    Returns
    -------
    (inputs, labels)
        inputs  (n_pos + n_neg, 4, length) float32
        labels  (n_pos + n_neg,) float32: 1 for peaks, 0 for negatives
    """
    inputs = np.concatenate([positives_one_hot, negatives_one_hot]).astype(np.float32, copy=False)
    labels = np.concatenate([np.ones(len(positives_one_hot), dtype=np.float32),
                             np.zeros(len(negatives_one_hot), dtype=np.float32)])
    mixed_order = np.random.default_rng(seed).permutation(len(labels))
    return inputs[mixed_order], labels[mixed_order]


def add_reverse_strand_copies(inputs: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Add each sequence as read from the other DNA strand, with the same label.

    Why: a binding site works on either strand, so a motif can appear
    forwards or reverse-complemented. Showing the network both teaches it
    that, and doubles the training data. Apply to training data only.
    Used by: before train_cnn.

    Parameters
    ----------
    inputs : np.ndarray
        (n, 4, length) one-hot, rows A C G T.
    labels : np.ndarray
        (n,).

    Returns
    -------
    (inputs, labels)
        (2n, 4, length) and (2n,): originals then reverse complements.
        On one-hot input, the reverse complement is a flip of both the
        base axis (A<->T, C<->G) and the position axis.
    """
    # Reversing the base axis (A C G T -> T G C A) complements; reversing positions reverses.
    reverse_strand = inputs[:, ::-1, ::-1]
    return np.concatenate([inputs, reverse_strand]), np.concatenate([labels, labels])


def build_motif_cnn(filter_count: int = 32, filter_width: int = 20,
                    pool_width: int | None = None, sequence_length: int = 200) -> MotifCNN:
    """Create the untrained network.

    Why: kept separate from training so the same untrained network can be
    measured as a baseline (trap 4 in docs/work-plan.md).
    Used by: train_cnn, and directly for the untrained baseline.

    Parameters
    ----------
    filter_count : int
        Number of first-layer filters = how many candidate motifs it can learn.
    filter_width : int
        Width of each filter in bases. At least the motif width (CTCF
        ~15-19, GATA ~7); wider is fine, the extra columns stay uninformative.
    pool_width : int | None
        Max-pooling window size. None = one max over the whole sequence.
        Narrow windows push filters to learn whole motifs rather than
        fragments (Koo & Eddy 2019); treat it as an experimental variable.
    sequence_length : int
        Input length in bases, needed to size the dense layer.

    Returns
    -------
    MotifCNN
        Maps (batch, 4, sequence_length) -> (batch,) logits (log-odds of
        "binding site"). predict_probabilities applies the sigmoid; the
        logits are kept for training because BCEWithLogitsLoss is
        numerically stable where sigmoid-then-log is not.
    """
    return MotifCNN(filter_count, filter_width, pool_width, sequence_length)


def _logits_in_batches(model: MotifCNN, inputs: torch.Tensor, batch_size: int) -> torch.Tensor:
    """Forward pass in evaluation mode, without gradients, a batch at a time."""
    model.eval()
    with torch.no_grad():
        return torch.cat([model(inputs[start:start + batch_size])
                          for start in range(0, len(inputs), batch_size)])


def train_cnn(model: "torch.nn.Module",
              train_inputs: np.ndarray, train_labels: np.ndarray,
              valid_inputs: np.ndarray, valid_labels: np.ndarray,
              max_epochs: int = 50, batch_size: int = 64, learning_rate: float = 1e-3,
              patience_epochs: int = 5, seed: int = 0, device: str = "cpu",
              print_progress: bool = True) -> TrainingHistory:
    """Fit the network to separate 1s from 0s, stopping when validation loss stops improving.

    Why early stopping: past a point the network memorises the training
    peaks instead of learning the motif; validation loss rising is the sign.
    How: binary cross-entropy loss, Adam optimiser. After each epoch,
    compute validation loss; stop after `patience_epochs` without
    improvement; restore the weights from the best epoch.
    Used by: after build_motif_cnn; before predict_probabilities and filters_to_pwms.

    Parameters
    ----------
    model : torch.nn.Module
        From build_motif_cnn. Trained in place.
    train_inputs, train_labels : np.ndarray
        (n, 4, length) float32 and (n,) float32 from
        combine_positives_and_negatives (+ add_reverse_strand_copies).
    valid_inputs, valid_labels : np.ndarray
        Same, from the validation chromosome. Never the test chromosomes:
        those are kept for the final score.
    max_epochs : int
        Upper limit on full passes over the training data.
    batch_size : int
        Sequences per weight update.
    learning_rate : float
        Adam step size.
    patience_epochs : int
        Epochs without validation improvement before stopping.
    seed : int
        Seeds PyTorch and batch order, so a run can be repeated exactly.
    device : str
        "cpu" or "cuda" (GPU).
    print_progress : bool
        Print one line per epoch (loss, validation loss, validation AUROC).

    Returns
    -------
    TrainingHistory
        Losses per epoch, the best epoch, and whether it stopped early.
    """
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True  # same seed -> same result on GPU too
    torch.backends.cudnn.benchmark = False
    batch_order_rng = np.random.default_rng(seed)

    model.to(device)
    train_x = torch.as_tensor(train_inputs, dtype=torch.float32, device=device)
    train_y = torch.as_tensor(train_labels, dtype=torch.float32, device=device)
    valid_x = torch.as_tensor(valid_inputs, dtype=torch.float32, device=device)
    valid_y = torch.as_tensor(valid_labels, dtype=torch.float32, device=device)

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_function = nn.BCEWithLogitsLoss()

    history = TrainingHistory()
    best_valid_loss = float("inf")
    best_weights = copy.deepcopy(model.state_dict())
    epochs_since_improvement = 0

    for epoch in range(max_epochs):
        # --- one pass over the training data, in a new random order ---
        model.train()
        batch_order = torch.as_tensor(batch_order_rng.permutation(len(train_x)), device=device)
        summed_loss = torch.zeros((), device=device)
        for batch_start in range(0, len(train_x), batch_size):
            batch = batch_order[batch_start:batch_start + batch_size]
            loss = loss_function(model(train_x[batch]), train_y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            summed_loss += loss.detach() * len(batch)  # stays on the GPU: no sync per batch
        history.train_losses.append(summed_loss.item() / len(train_x))

        # --- how well it does on the validation chromosome ---
        valid_logits = _logits_in_batches(model, valid_x, batch_size=1024)
        valid_loss = loss_function(valid_logits, valid_y).item()
        # AUROC only depends on ranking, so logits work as well as probabilities.
        valid_auroc = area_under_roc(valid_labels, valid_logits.cpu().numpy())
        history.valid_losses.append(valid_loss)
        history.valid_aurocs.append(valid_auroc)

        # --- early stopping: keep the best weights, stop when they stop improving ---
        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            best_weights = copy.deepcopy(model.state_dict())
            history.best_epoch = epoch
            epochs_since_improvement = 0
        else:
            epochs_since_improvement += 1
        if print_progress:
            marker = "  *best" if epochs_since_improvement == 0 else ""
            print(f"epoch {epoch + 1:3d}  train loss {history.train_losses[-1]:.4f}  "
                  f"valid loss {valid_loss:.4f}  valid AUROC {valid_auroc:.4f}{marker}", flush=True)
        if epochs_since_improvement >= patience_epochs:
            history.stopped_early = True
            break

    model.load_state_dict(best_weights)
    return history


def predict_probabilities(model: "torch.nn.Module", inputs: np.ndarray,
                          batch_size: int = 256, device: str = "cpu") -> np.ndarray:
    """The network's probability that each sequence is a binding site.

    Why: this is the CNN's classification score, compared with the
    classical motifs' scores on one scale (evaluate_motifs.area_under_roc).
    Used by: after train_cnn, on the test chromosomes; also on an
    untrained model for the baseline.

    Parameters
    ----------
    model : torch.nn.Module
        Trained (or untrained, for the baseline) network.
    inputs : np.ndarray
        (n, 4, length) one-hot.
    batch_size : int
        Sequences per forward pass (memory only, no effect on results).
    device : str
        "cpu" or "cuda".

    Returns
    -------
    np.ndarray
        (n,) probabilities in (0, 1).
    """
    model.to(device)
    inputs_on_device = torch.as_tensor(inputs, dtype=torch.float32, device=device)
    return torch.sigmoid(_logits_in_batches(model, inputs_on_device, batch_size)).cpu().numpy()


def filter_activations(model: "torch.nn.Module", inputs: np.ndarray,
                       batch_size: int = 256, device: str = "cpu") -> np.ndarray:
    """How strongly each first-layer filter responds at every position of every sequence.

    Why: a filter fires where it sees its motif, so these responses
    locate motif occurrences; filters_to_pwms reads the motif off them.
    Used by: filters_to_pwms, best_filter_as_motif_result.

    Parameters
    ----------
    model : torch.nn.Module
        Trained network.
    inputs : np.ndarray
        (n, 4, length) one-hot, normally peaks.
    batch_size : int
        Sequences per forward pass (memory only, no effect on results).
    device : str
        "cpu" or "cuda".

    Returns
    -------
    np.ndarray
        (n, filter_count, length - filter_width + 1) responses after ReLU
        (0 = no response).
    """
    model.to(device)
    model.eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(inputs), batch_size):
            batch = torch.as_tensor(inputs[start:start + batch_size], dtype=torch.float32, device=device)
            chunks.append(model.relu(model.conv(batch)).cpu().numpy())
    return np.concatenate(chunks)


def _pwms_from_activations(inputs: np.ndarray, activations: np.ndarray,
                           activation_threshold_fraction: float, pseudocount: float) -> list[np.ndarray]:
    """One PWM per filter from the windows that excite it. Shared by filters_to_pwms
    and best_filter_as_motif_result, so activations are computed once."""
    filter_width = inputs.shape[2] - activations.shape[2] + 1
    windows = sliding_window_view(inputs, filter_width, axis=2)  # (n, 4, positions, width), no copy
    pwms = []
    for filter_index in range(activations.shape[1]):
        responses = activations[:, filter_index, :]
        strongest = responses.max()
        if strongest <= 0:  # filter never fired: no evidence for any base
            pwms.append(np.full((4, filter_width), 0.25))
            continue
        sequence_indices, positions = np.nonzero(responses > activation_threshold_fraction * strongest)
        counts = windows[sequence_indices, :, positions, :].sum(axis=0)  # (4, width) base counts
        pwms.append(counts_to_pwm(counts, pseudocount))
    return pwms


def filters_to_pwms(model: "torch.nn.Module", inputs: np.ndarray,
                    activation_threshold_fraction: float = 0.5,
                    pseudocount: float = 0.25, device: str = "cpu") -> list[np.ndarray]:
    """Turn every first-layer filter into a motif (PWM) using the windows that excite it.

    Why: a PWM is the form every method's answer is compared in. The
    filter's raw weights aren't probabilities; the windows it responds to
    are real DNA, and counting bases in them gives a proper PWM.
    How: for each filter, take every window whose response is above
    `activation_threshold_fraction` x that filter's strongest response,
    stack them, count bases per position, normalise.
    Used by: best_filter_as_motif_result, evaluate_motifs.most_similar_pwm.

    Parameters
    ----------
    model : torch.nn.Module
        Trained network.
    inputs : np.ndarray
        (n, 4, length) one-hot peaks to collect windows from.
    activation_threshold_fraction : float
        Between 0 and 1. Higher = fewer windows, each a stronger match.
    pseudocount : float
        Added to every count so no base gets probability 0
        (motif_matrices.counts_to_pwm).
    device : str
        "cpu" or "cuda".

    Returns
    -------
    list[np.ndarray]
        filter_count PWMs, each (4, filter_width). A filter that never
        responds gives a uniform matrix.
    """
    activations = filter_activations(model, inputs, device=device)
    return _pwms_from_activations(inputs, activations, activation_threshold_fraction, pseudocount)


def best_filter_as_motif_result(model: "torch.nn.Module", inputs: np.ndarray,
                                reference_pwm: np.ndarray | None = None,
                                validation_auroc: float = float("nan"),
                                device: str = "cpu") -> MotifResult:
    """Pick the CNN's single best motif and package it like the classical methods' answers.

    Why: the classical methods each return one motif in a MotifResult;
    this makes the CNN's answer the same shape so evaluate_motifs treats
    all methods identically.
    How: choose the filter most similar to `reference_pwm` if given,
    otherwise the one with the highest information content. Caution
    (trap 4, docs/work-plan.md): the best of many filters looks good even
    untrained, so run this on an untrained model too and report both.
    Used by: evaluation and the results table.

    Parameters
    ----------
    model : torch.nn.Module
        Trained network.
    inputs : np.ndarray
        (n, 4, length) one-hot peaks.
    reference_pwm : np.ndarray | None
        (4, k) planted motif or JASPAR matrix to choose the filter by.
    validation_auroc : float
        Stored as the result's score.
    device : str
        "cpu" or "cuda".

    Returns
    -------
    MotifResult
        starts     position of the chosen filter's strongest response in each sequence
        pwm        that filter's PWM from filters_to_pwms
        score      validation_auroc
        method     "cnn"
        consensus  most likely base at each position of pwm
    """
    activations = filter_activations(model, inputs, device=device)
    pwms = _pwms_from_activations(inputs, activations, 0.5, 0.25)
    if reference_pwm is not None:
        chosen, _ = most_similar_pwm(pwms, reference_pwm)
    else:
        chosen = int(np.argmax([total_information_content(pwm) for pwm in pwms]))
    responses = activations[:, chosen, :]
    strongest_positions = responses.argmax(axis=1)
    starts = [int(position) if responses[row, position] > 0 else None
              for row, position in enumerate(strongest_positions)]
    return MotifResult(starts=starts, pwm=pwms[chosen], score=validation_auroc,
                       method="cnn", consensus=consensus_sequence(pwms[chosen]))
