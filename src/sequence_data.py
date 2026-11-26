"""Loading and encoding DNA sequence sets in the shared project conventions.

    A sequence       uppercase str over ACGT
    Integer-encoded  np.ndarray (n_seqs, length) uint8, A=0 C=1 G=2 T=3
    One-hot          np.ndarray (n_seqs, 4, length) float32, the Conv1d layout

Typical use:

    from sequence_data import load_peak_split, one_hot_encode
    peaks = load_peak_split("CTCF_K562", "train")      # dict of arrays
    x = one_hot_encode(peaks["encoded"])               # (n, 4, 200) for the CNN
    sequences = peaks["sequences"]                     # list[str] for the classical methods
"""

from __future__ import annotations

import pathlib

import numpy as np

BASES = "ACGT"
INVALID_BASE_CODE = 255
# Maps an ASCII byte to its base code (A=0 C=1 G=2 T=3); anything else -> 255.
_ASCII_TO_BASE_CODE = np.full(256, INVALID_BASE_CODE, dtype=np.uint8)
for _code, _base in enumerate(BASES):
    _ASCII_TO_BASE_CODE[ord(_base)] = _code
    _ASCII_TO_BASE_CODE[ord(_base.lower())] = _code

PROCESSED_DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "data" / "processed"


def encode_sequences(sequences: list[str]) -> np.ndarray:
    """Equal-length ACGT strings -> (n, length) uint8 with A=0 C=1 G=2 T=3."""
    if not sequences:
        return np.zeros((0, 0), dtype=np.uint8)
    length = len(sequences[0])
    if any(len(sequence) != length for sequence in sequences):
        raise ValueError("sequences differ in length")
    ascii_bytes = np.frombuffer("".join(sequences).encode("ascii"), dtype=np.uint8)
    base_codes = _ASCII_TO_BASE_CODE[ascii_bytes]
    if (base_codes == INVALID_BASE_CODE).any():
        bad_characters = sorted({chr(c) for c in ascii_bytes[base_codes == INVALID_BASE_CODE]})
        raise ValueError(f"non-ACGT characters: {bad_characters}")
    return base_codes.reshape(len(sequences), length)


def decode_sequences(encoded: np.ndarray) -> list[str]:
    """(n, length) uint8 -> list of ACGT strings. Inverse of encode_sequences."""
    code_to_ascii = np.frombuffer(BASES.encode(), dtype=np.uint8)
    return [row.tobytes().decode("ascii") for row in code_to_ascii[encoded]]


def one_hot_encode(encoded: np.ndarray) -> np.ndarray:
    """(n, length) uint8 -> (n, 4, length) float32; row b is 1 where the base is b."""
    return np.eye(4, dtype=np.float32)[encoded].transpose(0, 2, 1).copy()


def read_fasta(path: str | pathlib.Path) -> tuple[list[str], list[str]]:
    """Return (headers, sequences); headers without the leading '>'."""
    headers, sequences, current_lines = [], [], []
    with open(path) as fasta_file:
        for line in fasta_file:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_lines:
                    sequences.append("".join(current_lines))
                    current_lines = []
                headers.append(line[1:])
            else:
                current_lines.append(line.upper())
    if current_lines:
        sequences.append("".join(current_lines))
    return headers, sequences


def load_peak_split(dataset_name: str, split: str,
                    processed_dir: str | pathlib.Path | None = None,
                    strongest: int | None = None,
                    central_width: int | None = None) -> dict:
    """Load one split written by scripts/build_peak_datasets.py.

    dataset_name   e.g. "CTCF_K562"
    split          "train", "valid" or "test"
    strongest      keep only the `strongest` peaks of this split
    central_width  trim every window to its central `central_width` bp (e.g.
                   100 for the classical methods: a shorter window means
                   less background around the motif)

    Returns a dict:
        encoded    (n, length) uint8
        sequences  list[str]
        signal     peak signal from ENCODE
        rank       0 = strongest peak in the whole dataset
        chrom, start   genomic position of the first base of each window
                       (adjusted when trimming)
    """
    path = pathlib.Path(processed_dir or PROCESSED_DATA_DIR) / dataset_name / f"{split}.npz"
    with np.load(path) as saved:
        arrays = {key: saved[key] for key in saved.files}
    strongest_first = np.argsort(arrays["rank"], kind="stable")
    if strongest is not None:
        strongest_first = strongest_first[:strongest]
    arrays = {key: values[strongest_first] for key, values in arrays.items()}

    if central_width is not None:
        window_length = arrays["encoded"].shape[1]
        if central_width > window_length:
            raise ValueError(f"central_width {central_width} > window length {window_length}")
        trim_left = (window_length - central_width) // 2
        arrays["encoded"] = arrays["encoded"][:, trim_left : trim_left + central_width]
        arrays["start"] = arrays["start"] + trim_left
    arrays["sequences"] = decode_sequences(arrays["encoded"])
    return arrays
