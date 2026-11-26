#!/usr/bin/env python3
"""Checks for the download scripts' parsing, using local fixtures.

These run without network access, so everything after the HTTP call is
verified: gzip handling, the narrowPeak columns, summit arithmetic,
window sequence lookup, and the JASPAR count matrix conversion.

Run: python tests/test_download_scripts.py
"""

from __future__ import annotations

import json
import pathlib
import sys

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import download_encode_peaks as encode  # noqa: E402
import download_jaspar_motifs as jaspar  # noqa: E402

FIXTURES = pathlib.Path(__file__).resolve().parent / "fixtures"
failure_count = 0


def check(name: str, passed: bool, detail: str = "") -> None:
    global failure_count
    if not passed:
        failure_count += 1
    print(f"{'PASS' if passed else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))


# --- reading narrowPeak files -----------------------------------------------
peaks = encode.read_peaks_strongest_first(FIXTURES / "peaks.bed.gz", keep_top=10)
check("narrowPeak: gzip file parses", len(peaks) == 10, f"{len(peaks)} peaks")
check("narrowPeak: sorted by signal, strongest first",
      all(a["signal"] >= b["signal"] for a, b in zip(peaks, peaks[1:])))
check("narrowPeak: summit = start + column 10",
      peaks[0]["summit"] == peaks[0]["start"] + 150,
      f"summit {peaks[0]['summit']}, start {peaks[0]['start']}")
check("narrowPeak: track and comment lines skipped",
      all(peak["chrom"].startswith("chr") for peak in peaks))

# --- summit windows and sequence lookup -------------------------------------
windows = list(encode.summit_centred_windows(peaks, half_width=100))
check("windows: every window is 2 x half_width",
      all(window["end"] - window["start"] == 200 for window in windows))
fasta_out_path = FIXTURES / "_out.fa"
written_count = encode.write_window_sequences_fasta(windows, str(FIXTURES / "mini.fa"),
                                                    fasta_out_path)
sequences = [line.strip() for line in open(fasta_out_path) if not line.startswith(">")]
check("FASTA: one record per window", written_count == len(sequences), f"{written_count} written")
check("FASTA: every sequence is the full width",
      all(len(sequence) == 200 for sequence in sequences),
      f"lengths {sorted(set(len(sequence) for sequence in sequences))}")
check("FASTA: sequences are uppercase ACGT only",
      all(set(sequence) <= set("ACGT") for sequence in sequences))
fasta_out_path.unlink(missing_ok=True)

# --- JASPAR count matrix ----------------------------------------------------
matrix_record = json.load(open(FIXTURES / "jaspar_MA0139.1.json"))
base_counts = jaspar.base_counts_from_record(matrix_record)
probabilities = jaspar.counts_to_probabilities(base_counts)
check("JASPAR: counts parse to a 4 x width array", base_counts.shape[0] == 4, str(base_counts.shape))
check("JASPAR: columns of the probability matrix sum to 1",
      abs(probabilities.sum(axis=0) - 1).max() < 1e-9)
bits = jaspar.information_content_bits(probabilities)
check("JASPAR: information content is in the expected range for CTCF", 10 < bits < 25,
      f"{bits:.2f} bits, consensus {jaspar.most_likely_sequence(probabilities)}")

print(f"\n{'all checks passed' if not failure_count else f'{failure_count} FAILED'}")
raise SystemExit(1 if failure_count else 0)
