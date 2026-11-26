#!/usr/bin/env python3
"""Checks for ENCODE file selection, dataset building and the sequence loaders.

No network needed. Run: python tests/test_build_peak_datasets.py
"""

from __future__ import annotations

import json
import pathlib
import shutil
import sys
import tempfile

import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import build_peak_datasets as builder  # noqa: E402
import download_encode_peaks as encode  # noqa: E402
from sequence_data import (  # noqa: E402
    decode_sequences, encode_sequences, load_peak_split, one_hot_encode, read_fasta)

FIXTURES = pathlib.Path(__file__).resolve().parent / "fixtures"
failure_count = 0


def check(name: str, passed: bool, detail: str = "") -> None:
    global failure_count
    if not passed:
        failure_count += 1
    print(f"{'PASS' if passed else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))


# --- choosing the ENCODE peak file -------------------------------------------
# Mirrors ENCSR000EFT (GATA1, K562): two analyses, and inside the current one
# a single-replicate "IDR thresholded peaks" file listed before the merged one.
def fake_peak_file(accession, output_type, replicates, analysis,
                   preferred_default=None, assembly="GRCh38"):
    return {"accession": accession, "file_format": "bed", "file_type": "bed narrowPeak",
            "assembly": assembly, "status": "released", "output_type": output_type,
            "biological_replicates": replicates, "preferred_default": preferred_default,
            "analyses": [{"@id": analysis}],
            "href": f"/files/{accession}/@@download/{accession}.bed.gz"}


OLD_ANALYSIS, CURRENT_ANALYSIS = "/analyses/OLD/", "/analyses/NEW/"
experiment = {
    "default_analysis": CURRENT_ANALYSIS,
    "files": [
        fake_peak_file("OLD_OPTIMAL", "optimal IDR thresholded peaks", [1, 2], OLD_ANALYSIS, True),
        fake_peak_file("NEW_REP1", "IDR thresholded peaks", [1], CURRENT_ANALYSIS),
        fake_peak_file("NEW_REP2", "IDR thresholded peaks", [2], CURRENT_ANALYSIS),
        fake_peak_file("NEW_MERGED", "IDR thresholded peaks", [1, 2], CURRENT_ANALYSIS, True),
        fake_peak_file("HG19", "IDR thresholded peaks", [1, 2], CURRENT_ANALYSIS, True,
                       assembly="hg19"),
    ],
}
chosen = encode.choose_default_peak_file(experiment)
check("ENCODE: picks preferred_default file in the default analysis",
      chosen and chosen["accession"] == "NEW_MERGED", chosen and chosen["accession"])

experiment_without_flags = {
    "default_analysis": CURRENT_ANALYSIS,
    "files": [fake_peak_file("NEW_REP1", "IDR thresholded peaks", [1], CURRENT_ANALYSIS),
              fake_peak_file("NEW_MERGED", "IDR thresholded peaks", [1, 2], CURRENT_ANALYSIS)]}
chosen = encode.choose_default_peak_file(experiment_without_flags)
check("ENCODE: fallback never picks a single-replicate file",
      chosen and chosen["accession"] == "NEW_MERGED", chosen and chosen["accession"])

ranked = sorted(
    [{"accession": "B", "audit": {"NOT_COMPLIANT": [{}]}},
     {"accession": "C", "audit": {"ERROR": [{}]}},
     {"accession": "A", "audit": {"WARNING": [{}]}}],
    key=encode.best_quality_first)
check("ENCODE: experiments ranked clean, then NOT_COMPLIANT, then ERROR",
      [experiment["accession"] for experiment in ranked] == ["A", "B", "C"])


# --- filtering ---------------------------------------------------------------
def fake_peak(chrom, summit, signal):
    return {"chrom": chrom, "summit": summit, "signal": signal,
            "start": summit - 50, "end": summit + 50}


mixed_chromosomes = [fake_peak(chrom, 1000, 1.0) for chrom in [
    "chr1", "chrX", "chrY", "chrM", "chrUn_KI270302v1",
    "chr1_KI270706v1_random", "chr17_GL000205v2_alt"]]
check("filter: only chr1-22 and chrX kept",
      [peak["chrom"] for peak in builder.keep_main_chromosomes(mixed_chromosomes)]
      == ["chr1", "chrX"])

peaks_strongest_first = [
    fake_peak("chr1", 1000, 9.0), fake_peak("chr1", 1150, 8.0), fake_peak("chr1", 1200, 7.0),
    fake_peak("chr1", 800, 6.0), fake_peak("chr2", 1000, 5.0), fake_peak("chr1", 1400, 4.0)]
kept = builder.drop_overlapping_peaks(peaks_strongest_first, half_width=100)
kept_positions = [(peak["chrom"], peak["summit"]) for peak in kept]
check("overlap: strongest summit wins, overlapping weaker ones dropped",
      kept_positions == [("chr1", 1000), ("chr1", 1200), ("chr1", 800),
                         ("chr2", 1000), ("chr1", 1400)],
      str(kept_positions))
summits_by_chrom: dict = {}
for peak in kept:
    summits_by_chrom.setdefault(peak["chrom"], []).append(peak["summit"])
check("overlap: no two kept windows overlap",
      all(b - a >= 200 for summits in summits_by_chrom.values()
          for a, b in zip(sorted(summits), sorted(summits)[1:])))

check("split: chromosome decides the split",
      [builder.split_for_chromosome(chrom, {"chr7"}, {"chr8", "chr9"})
       for chrom in ["chr7", "chr8", "chr9", "chr1"]] == ["valid", "test", "test", "train"])

# --- encoding ----------------------------------------------------------------
sequences = ["ACGTACGT", "TTTTGGGG"]
encoded = encode_sequences(sequences)
check("encode: A=0 C=1 G=2 T=3, uint8",
      encoded.dtype == np.uint8 and encoded[0].tolist() == [0, 1, 2, 3] * 2)
check("decode: round trip", decode_sequences(encoded) == sequences)
one_hot = one_hot_encode(encoded)
check("one-hot: (n, 4, L) float32, one 1 per column",
      one_hot.shape == (2, 4, 8) and one_hot.dtype == np.float32
      and (one_hot.sum(axis=1) == 1).all())
check("one-hot: row index is the base", one_hot[1, 3, 0] == 1 and one_hot[1, 2, 7] == 1)
try:
    encode_sequences(["ACGN"])
    check("encode: rejects N", False)
except ValueError:
    check("encode: rejects N", True)

# --- end to end on the fixtures ---------------------------------------------
temp_dir = pathlib.Path(tempfile.mkdtemp())
try:
    encode_dir = temp_dir / "encode" / "TEST_CELL"
    encode_dir.mkdir(parents=True)
    shutil.copy(FIXTURES / "peaks.bed.gz", encode_dir / "peaks.bed.gz")
    (encode_dir / "manifest.json").write_text(json.dumps(
        {"target": "TEST", "biosample": "CELL", "peak_file": "peaks.bed.gz",
         "source_url": "local"}))
    summary = builder.build_peak_dataset(encode_dir, str(FIXTURES / "mini.fa"),
                                         temp_dir / "processed", 100,
                                         valid_chromosomes=["chr7"], test_chromosomes=["chr21"])
    out_dir = temp_dir / "processed" / "TEST_CELL"
    check("build: every fixture peak lands in test (chr21)",
          summary["splits"]["test"]["n"] == 50 and summary["splits"]["train"]["n"] == 0,
          str({split: stats["n"] for split, stats in summary["splits"].items()}))

    loaded = load_peak_split("TEST_CELL", "test", processed_dir=temp_dir / "processed")
    _, fasta_sequences = read_fasta(out_dir / "test.fa")
    check("build: npz and FASTA agree", loaded["sequences"] == fasta_sequences)
    check("build: strongest peak first, summit centred",
          loaded["rank"][0] == 0 and loaded["start"][0] == 1150 - 100,
          f"start {loaded['start'][0]}")
    genome = read_fasta(FIXTURES / "mini.fa")[1][0]
    check("build: sequence matches the genome at chrom:start",
          all(genome[start : start + 200] == sequence
              for start, sequence in zip(loaded["start"], loaded["sequences"])))

    trimmed = load_peak_split("TEST_CELL", "test", processed_dir=temp_dir / "processed",
                              strongest=5, central_width=100)
    check("load: strongest and central_width trim, start still genomic",
          len(trimmed["sequences"]) == 5 and trimmed["encoded"].shape == (5, 100)
          and all(genome[start : start + 100] == sequence
                  for start, sequence in zip(trimmed["start"], trimmed["sequences"])))
finally:
    shutil.rmtree(temp_dir, ignore_errors=True)

print(f"\n{'all checks passed' if not failure_count else f'{failure_count} FAILED'}")
raise SystemExit(1 if failure_count else 0)
