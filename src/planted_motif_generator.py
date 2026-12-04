"""Make test data with a known answer: random DNA with a motif hidden in it.

Where this fits
---------------
Real ChIP-seq peaks never say exactly where the binding site is, so a
motif finder can't be scored precisely on them. Here we write the answer
key ourselves: choose a motif, hide a slightly changed copy of it in each
random sequence, and record where every copy went. A motif finder gets
only the sequences; evaluate_motifs.py checks whether it recovered the
motif and the positions.

This is the "planted (k, d)-motif" problem (Pevzner & Sze 2000):
    k = motif length
    d = letters changed in every planted copy (real sites are never exact copies)

Varying the settings (number and length of sequences, k, d, share of
sequences that get a copy) measures how discovery degrades as the problem
gets harder: the course brief's questions on accuracy and noise.

Order of use
------------
    generate_sequences_with_planted_motif  (calls the helpers below)
    -> a motif finder -> evaluate_motifs.score_against_planted_motif

Conventions (docs/work-plan.md):
    a sequence    uppercase str over ACGT
    a start       0-based position of the copy's first base, forward strand

Status: implemented. Acceptance checks are in docs/work-plan.md.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BASES = "ACGT"
UNIFORM_BASE_PROBABILITIES = (0.25, 0.25, 0.25, 0.25)


@dataclass
class PlantedMotifDataset:
    """The sequences to give a motif finder, together with the answer key.

    Attributes
    ----------
    sequences : list[str]
        The input for a motif finder, all the same length.
    motif : str
        The original motif every copy was made from.
    substitution_count : int
        d: letters changed in every planted copy.
    motif_starts : list[int | None]
        Per sequence: 0-based start of its planted copy, or None if it got
        no copy (see fraction_with_motif).
    planted_copies : list[str | None]
        Per sequence: the changed copy exactly as it reads in that
        sequence, or None.
    strands : list[str | None]
        Per sequence: "+" if planted as written, "-" if planted as its
        reverse complement, None if no copy.
    seed : int | None
        The random seed used, so the exact same dataset can be remade.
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
    """Make background DNA: random sequences that the motif will be hidden in.

    Why: the "haystack". Anything a method finds in it beyond the planted
    copies is noise.
    Used by: generate_sequences_with_planted_motif.

    Parameters
    ----------
    sequence_count : int
        How many sequences.
    sequence_length : int
        Length of each, in bases.
    rng : np.random.Generator
        Source of randomness, e.g. np.random.default_rng(seed). Passed in
        rather than seeded here, so one seed reproduces a whole run.
    base_probabilities : (float, float, float, float)
        Chance of A, C, G, T at each position; must sum to 1. Default
        uniform; e.g. (0.3, 0.2, 0.2, 0.3) imitates AT-rich DNA.

    Returns
    -------
    list[str]
        `sequence_count` ACGT strings, each `sequence_length` long.
    """
    codes = rng.choice(4, size=(sequence_count, sequence_length), p=base_probabilities)
    letters = np.array(list(BASES))[codes]
    return ["".join(row) for row in letters]


def random_motif(motif_length: int, rng: np.random.Generator) -> str:
    """Pick a random motif to hide (each base equally likely).

    Why: the "needle". Random, so results don't depend on one lucky motif.
    Used by: generate_sequences_with_planted_motif when no motif is given.

    Parameters
    ----------
    motif_length : int
        k, in bases.
    rng : np.random.Generator
        Source of randomness.

    Returns
    -------
    str
        Random ACGT string of length `motif_length`.
    """
    return random_dna_sequences(1, motif_length, rng)[0]


def copy_with_exact_substitutions(motif: str, substitution_count: int,
                                  rng: np.random.Generator) -> str:
    """Copy a motif, changing exactly `substitution_count` letters to different letters.

    Why: real binding sites are variations on the motif, never exact
    copies; d controls how hard the problem is.
    How: pick `substitution_count` different positions; replace each base
    with one of the three *other* bases (never the same one, otherwise
    the copy could end up closer to the motif than d).
    Used by: generate_sequences_with_planted_motif, once per planted copy.

    Parameters
    ----------
    motif : str
        ACGT motif to copy.
    substitution_count : int
        d, letters to change: 0 returns an exact copy; at most len(motif).
    rng : np.random.Generator
        Source of randomness.

    Returns
    -------
    str
        Same length as `motif`, differing at exactly `substitution_count` positions.

    Raises
    ------
    ValueError
        If substitution_count < 0 or > len(motif).
    """
    if not 0 <= substitution_count <= len(motif):
        raise ValueError(f"substitution_count must be between 0 and {len(motif)}, got {substitution_count}")
    letters = list(motif)
    for position in rng.choice(len(motif), size=substitution_count, replace=False):
        other_bases = [base for base in BASES if base != letters[position]]  # never the same base
        letters[position] = str(rng.choice(other_bases))
    return "".join(letters)


def reverse_complement(sequence: str) -> str:
    """The same piece of DNA read from the opposite strand: reversed, with A<->T and C<->G.

    Why: DNA is double-stranded, so a binding site on the strand we read
    can appear as the motif or as its reverse complement.
    Used by: generate_sequences_with_planted_motif when allow_reverse_strand is True.

    Parameters
    ----------
    sequence : str
        ACGT string.

    Returns
    -------
    str
        Reverse complement, e.g. "AACG" -> "CGTT".
    """
    return sequence.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def insert_motif_copy(sequence: str, motif_copy: str, start: int) -> str:
    """Write a motif copy into a sequence at a given position, replacing the bases there.

    Why: hides the copy without changing the sequence length (all
    sequences must stay the same length).
    Used by: generate_sequences_with_planted_motif.

    Parameters
    ----------
    sequence : str
        Background sequence.
    motif_copy : str
        The copy to write (already changed and oriented).
    start : int
        0-based position of the copy's first base.
        0 <= start <= len(sequence) - len(motif_copy).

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
    if start < 0 or start + len(motif_copy) > len(sequence):
        raise ValueError(f"a copy of length {len(motif_copy)} at start {start} does not fit in a sequence of length {len(sequence)}")
    return sequence[:start] + motif_copy + sequence[start + len(motif_copy):]


def hamming_distance(first: str, second: str) -> int:
    """Count the positions where two equal-length strings have different letters.

    Why: checks copy_with_exact_substitutions changed exactly d letters,
    and measures how close a found consensus is to the planted motif.
    Used by: acceptance tests, evaluate_motifs.score_against_planted_motif.

    Parameters
    ----------
    first, second : str
        Strings of the same length.

    Returns
    -------
    int
        Number of positions i where first[i] != second[i].

    Raises
    ------
    ValueError
        If the lengths differ.
    """
    if len(first) != len(second):
        raise ValueError(f"lengths differ: {len(first)} vs {len(second)}")
    return sum(a != b for a, b in zip(first, second))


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
    """Make one complete test set: random sequences with motif copies hidden in them, plus the answer key.

    Why: the main entry point; one call gives a motif finder its input and
    evaluation its answers.
    How: make background (random_dna_sequences); pick the motif
    (random_motif, unless given); for each sequence chosen to carry a
    copy, make a changed copy (copy_with_exact_substitutions), flip it to
    the other strand half the time if allowed (reverse_complement), and
    write it at a random position (insert_motif_copy).

    Parameters
    ----------
    sequence_count : int
        How many sequences (the work plan's easy case: 20).
    sequence_length : int
        Length of each, in bases (easy case: 200).
    motif_length : int
        k. Ignored if `motif` is given (its length is used).
    substitution_count : int
        d, letters changed in every copy. 0 plants exact copies.
    fraction_with_motif : float
        Share of sequences that get a copy, 0 to 1. 1.0 = every sequence
        has one (what EM and Gibbs assume). Lower = noisier: some
        sequences are pure background, as in real data. 0.0 = negative
        control, nothing planted. Copies go into
        round(fraction_with_motif * sequence_count) sequences.
    allow_reverse_strand : bool
        If True, each copy is planted reverse-complemented with probability
        0.5, as real sites are. Methods that search one strand only will do
        worse: that is what this setting tests.
    motif : str | None
        Hide this motif instead of a random one (e.g. a JASPAR consensus).
    base_probabilities : (float, float, float, float)
        Background composition, A C G T. Default uniform.
    seed : int | None
        Random seed: the same seed and settings always give the same
        dataset. None picks a fresh seed (recorded in the result).

    Returns
    -------
    PlantedMotifDataset
        The sequences plus, per sequence, where the copy went, what it was
        and which strand (None where nothing was planted).

    Raises
    ------
    ValueError
        If motif_length > sequence_length, substitution_count is outside
        0..motif_length, or fraction_with_motif is outside 0..1.
    """
    if seed is None:
        seed = int(np.random.default_rng().integers(2**32))  # fresh seed, recorded in the result
    rng = np.random.default_rng(seed)
    if motif is None:
        motif = random_motif(motif_length, rng)
    motif_length = len(motif)

    if motif_length > sequence_length:
        raise ValueError(f"motif_length {motif_length} is longer than sequence_length {sequence_length}")
    if not 0 <= substitution_count <= motif_length:
        raise ValueError(f"substitution_count must be between 0 and {motif_length}, got {substitution_count}")
    if not 0 <= fraction_with_motif <= 1:
        raise ValueError(f"fraction_with_motif must be between 0 and 1, got {fraction_with_motif}")

    sequences = random_dna_sequences(sequence_count, sequence_length, rng, base_probabilities)
    motif_starts = [None] * sequence_count
    planted_copies = [None] * sequence_count
    strands = [None] * sequence_count

    sequences_with_copy = rng.choice(sequence_count, size=round(fraction_with_motif * sequence_count),
                                     replace=False)
    for i in sequences_with_copy:
        copy = copy_with_exact_substitutions(motif, substitution_count, rng)
        strand = "+"
        if allow_reverse_strand and rng.random() < 0.5:
            copy, strand = reverse_complement(copy), "-"
        start = int(rng.integers(sequence_length - motif_length + 1))  # any start where the copy fits
        sequences[i] = insert_motif_copy(sequences[i], copy, start)
        motif_starts[i], planted_copies[i], strands[i] = start, copy, strand

    return PlantedMotifDataset(sequences=sequences, motif=motif, substitution_count=substitution_count,
                               motif_starts=motif_starts, planted_copies=planted_copies,
                               strands=strands, seed=seed)
