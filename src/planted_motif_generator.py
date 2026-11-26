"""Make random DNA sequences with a known motif hidden in them.

Real ChIP-seq peaks never tell you exactly where the binding site is, so
a motif finder can't be scored precisely on them. Here we write the answer
key ourselves: choose a motif, hide a slightly mutated copy of it in each
random sequence, and record where every copy went. A motif finder gets
only the sequences; we check whether it recovers the motif and positions.

This is the "planted (k, d)-motif" setup from Pevzner & Sze (2000):
    k = motif length
    d = number of letters changed in every planted copy

The knobs (sequence count, length, k, d, the fraction of sequences that
get a copy) let us measure how discovery degrades as the problem gets
harder, which is one of the questions in the course brief.

Conventions (see docs/work-plan.md):
    a sequence    uppercase str over ACGT
    a start       0-based position of the copy's first base, forward strand

Status: stubs only. Every function raises NotImplementedError until
written. Acceptance checks are listed in docs/work-plan.md.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BASES = "ACGT"
UNIFORM_BASE_PROBABILITIES = (0.25, 0.25, 0.25, 0.25)


@dataclass
class PlantedMotifDataset:
    """Everything generate_sequences_with_planted_motif() makes: the input and its answer key.

    Attributes
    ----------
    sequences : list[str]
        The sequences to give a motif finder, all the same length.
    motif : str
        The unmutated motif (the consensus) that copies were made from.
    substitution_count : int
        d: letters changed in every planted copy.
    motif_starts : list[int | None]
        One entry per sequence: 0-based start of the planted copy, or
        None if that sequence got no copy (see fraction_with_motif).
    planted_copies : list[str | None]
        One entry per sequence: the mutated copy exactly as it reads on
        the forward strand of that sequence, or None if none was planted.
    strands : list[str | None]
        One entry per sequence: "+" if the copy was planted as written,
        "-" if planted as its reverse complement, None if no copy.
    seed : int | None
        The random seed used, so the dataset can be made again exactly.
    """

    sequences: list[str]
    motif: str
    substitution_count: int
    motif_starts: list[int | None]
    planted_copies: list[str | None]
    strands: list[str | None]
    seed: int | None


def random_dna_sequences(sequence_count: int, sequence_length: int,
                         rng: np.random.Generator,
                         base_probabilities: tuple[float, float, float, float]
                         = UNIFORM_BASE_PROBABILITIES) -> list[str]:
    """Make background DNA: random sequences with no motif in them.

    Parameters
    ----------
    sequence_count : int
        How many sequences to make.
    sequence_length : int
        Length of each sequence, in bases.
    rng : np.random.Generator
        Source of randomness, e.g. np.random.default_rng(seed). Passing it
        in (rather than seeding inside) keeps a whole run reproducible
        from one seed.
    base_probabilities : (float, float, float, float)
        Probability of A, C, G, T at each position; must sum to 1.
        Default uniform. Use e.g. (0.3, 0.2, 0.2, 0.3) to imitate an
        AT-rich genome.

    Returns
    -------
    list[str]
        `sequence_count` strings over ACGT, each `sequence_length` long.
    """
    raise NotImplementedError


def random_motif(motif_length: int, rng: np.random.Generator) -> str:
    """Pick a random motif to hide, each base equally likely.

    Parameters
    ----------
    motif_length : int
        k, the motif length in bases.
    rng : np.random.Generator
        Source of randomness.

    Returns
    -------
    str
        A random ACGT string of length `motif_length`.
    """
    raise NotImplementedError


def mutate_exactly(motif: str, substitution_count: int, rng: np.random.Generator) -> str:
    """Return a copy of `motif` with exactly `substitution_count` letters changed.

    Picks `substitution_count` distinct positions and replaces each base
    with one of the three *other* bases, so the copy is always exactly
    that Hamming distance from the motif (never fewer, which would happen
    if a "substitution" could pick the same base).

    Parameters
    ----------
    motif : str
        The motif to copy (ACGT).
    substitution_count : int
        d, how many positions to change. 0 returns the motif unchanged.
        Must be between 0 and len(motif).
    rng : np.random.Generator
        Source of randomness.

    Returns
    -------
    str
        Same length as `motif`, differing from it at exactly
        `substitution_count` positions.

    Raises
    ------
    ValueError
        If substitution_count < 0 or > len(motif).
    """
    raise NotImplementedError


def reverse_complement(sequence: str) -> str:
    """The same DNA read from the other strand: reversed, with A<->T and C<->G swapped.

    A transcription factor binds double-stranded DNA, so on the strand we
    read, a binding site appears as the motif or as its reverse
    complement.

    Parameters
    ----------
    sequence : str
        ACGT string.

    Returns
    -------
    str
        The reverse complement, e.g. "AACG" -> "CGTT".
    """
    raise NotImplementedError


def insert_motif_copy(sequence: str, motif_copy: str, start: int) -> str:
    """Overwrite `sequence` at `start` with `motif_copy`.

    The copy *replaces* bases (it is not inserted between them), so the
    sequence length stays the same.

    Parameters
    ----------
    sequence : str
        Background sequence.
    motif_copy : str
        The (already mutated, already oriented) copy to write in.
    start : int
        0-based position where the copy's first base goes.
        Must satisfy 0 <= start <= len(sequence) - len(motif_copy).

    Returns
    -------
    str
        `sequence` with positions start .. start + len(motif_copy) - 1
        replaced by `motif_copy`.

    Raises
    ------
    ValueError
        If the copy would run past either end of the sequence.
    """
    raise NotImplementedError


def hamming_distance(first: str, second: str) -> int:
    """Number of positions at which two equal-length strings differ.

    Parameters
    ----------
    first, second : str
        Strings of the same length.

    Returns
    -------
    int
        Count of positions i where first[i] != second[i].

    Raises
    ------
    ValueError
        If the lengths differ.
    """
    raise NotImplementedError


def generate_sequences_with_planted_motif(
    sequence_count: int,
    sequence_length: int,
    motif_length: int,
    substitution_count: int,
    fraction_with_motif: float = 1.0,
    allow_reverse_strand: bool = False,
    motif: str | None = None,
    base_probabilities: tuple[float, float, float, float] = UNIFORM_BASE_PROBABILITIES,
    seed: int | None = None,
) -> PlantedMotifDataset:
    """Make a full test set: random sequences, motif copies hidden in them, and the answer key.

    For each sequence chosen to carry a copy: make a copy of the motif
    with exactly `substitution_count` changes (mutate_exactly), flip it
    to the reverse strand with probability 0.5 if allowed
    (reverse_complement), and write it at a uniformly random start
    (insert_motif_copy).

    Parameters
    ----------
    sequence_count : int
        How many sequences (the work plan's easy case uses 20).
    sequence_length : int
        Length of each sequence in bases (easy case: 200).
    motif_length : int
        k. Ignored if `motif` is given (its length is used instead).
    substitution_count : int
        d, letters changed in every planted copy. 0 plants exact copies.
    fraction_with_motif : float
        Share of sequences that get a copy, between 0 and 1. 1.0 means
        every sequence has exactly one (the "one occurrence per sequence"
        assumption EM and Gibbs make). Lower values add noise: some
        sequences are pure background, as in real data. 0.0 gives the
        negative control (nothing planted anywhere). The number of
        sequences with a copy is round(fraction_with_motif * sequence_count).
    allow_reverse_strand : bool
        If True, each copy is planted as its reverse complement with
        probability 0.5, as real binding sites are. Methods that scan only
        one strand will do worse on this; that is the point of the switch.
    motif : str | None
        Hide this motif instead of a random one (e.g. a JASPAR consensus).
    base_probabilities : (float, float, float, float)
        Background base composition, A C G T. Default uniform.
    seed : int | None
        Random seed. The same seed and arguments always give the same
        dataset. None picks a fresh random seed (recorded in the result).

    Returns
    -------
    PlantedMotifDataset
        The sequences plus, per sequence, the start, the exact copy and
        the strand of what was planted (None where nothing was).

    Raises
    ------
    ValueError
        If motif_length > sequence_length, substitution_count is outside
        0..motif_length, or fraction_with_motif is outside 0..1.
    """
    raise NotImplementedError
