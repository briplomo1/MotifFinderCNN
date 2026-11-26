#!/usr/bin/env python3
"""Turn a downloaded ENCODE peak file into train / valid / test sequence sets.

Runs after ``download_encode_peaks.py``. Reads the manifest and peak file
it left in ``data/encode/<target>_<biosample>/`` and writes, to
``data/processed/<target>_<biosample>/``:

    train.fa  valid.fa  test.fa     summit-centred windows, strongest first
    train.npz valid.npz test.npz    the same, integer-encoded (see src/sequence_data.py)
    summary.json                    counts after each filter, provenance

Steps, in order:

1. Keep main chromosomes only (chr1-22, chrX). Alternative contigs,
   chrUn, _random, chrM and chrY are dropped.
2. Remove overlapping windows. ENCODE peak files often report the same
   region more than once with different summits; two overlapping 200 bp
   windows share most of their sequence and would count one binding site
   twice. Greedy by signal: keep the strongest summit, drop any later
   summit whose window overlaps one already kept.
3. Look up the sequence; drop any window containing N (convention: ACGT only).
4. Split by whole chromosome so near-duplicate peaks can't straddle the
   train/test boundary. Default follows DeepSEA (Zhou & Troyanskaya 2015):
   chr7 for validation, chr8 and chr9 for test, everything else train.

Only peaks (positives) are written. Negatives are generated downstream.

Usage
-----
    python scripts/build_peak_datasets.py --encode-dirs data/encode/CTCF_K562 \
        --genome data/genome/hg38.fa --out data/processed
"""

from __future__ import annotations

import argparse
import bisect
import json
import pathlib
import sys

import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from download_encode_peaks import read_peaks_strongest_first  # noqa: E402
from sequence_data import encode_sequences  # noqa: E402

MAIN_CHROMOSOMES = {f"chr{i}" for i in range(1, 23)} | {"chrX"}
DEFAULT_VALID_CHROMOSOMES = ["chr7"]
DEFAULT_TEST_CHROMOSOMES = ["chr8", "chr9"]


def keep_main_chromosomes(peaks: list[dict]) -> list[dict]:
    return [peak for peak in peaks if peak["chrom"] in MAIN_CHROMOSOMES]


def drop_overlapping_peaks(peaks_strongest_first: list[dict], half_width: int) -> list[dict]:
    """Keep the strongest peak in each cluster of overlapping windows.

    Input must be sorted strongest first. Two windows of width
    2 * half_width overlap when their summits are less than 2 * half_width
    apart.
    """
    min_summit_distance = 2 * half_width
    kept_summits_by_chrom: dict[str, list[int]] = {}
    kept_peaks = []
    for peak in peaks_strongest_first:
        kept_summits = kept_summits_by_chrom.setdefault(peak["chrom"], [])  # kept sorted
        insert_at = bisect.bisect_left(kept_summits, peak["summit"])
        clear_of_left = (insert_at == 0
                         or peak["summit"] - kept_summits[insert_at - 1] >= min_summit_distance)
        clear_of_right = (insert_at == len(kept_summits)
                          or kept_summits[insert_at] - peak["summit"] >= min_summit_distance)
        if clear_of_left and clear_of_right:
            kept_summits.insert(insert_at, peak["summit"])
            kept_peaks.append(peak)
    return kept_peaks


def split_for_chromosome(chrom: str, valid_chromosomes: set[str],
                         test_chromosomes: set[str]) -> str:
    if chrom in test_chromosomes:
        return "test"
    if chrom in valid_chromosomes:
        return "valid"
    return "train"


def look_up_window_sequences(peaks: list[dict], genome_fasta_path: str, half_width: int):
    """Yield (peak, window_start, sequence) for each window with no N."""
    from pyfaidx import Fasta

    genome = Fasta(genome_fasta_path, as_raw=True, sequence_always_upper=True)
    window_length = 2 * half_width
    for peak in peaks:
        window_start = peak["summit"] - half_width
        if window_start < 0 or peak["chrom"] not in genome:
            continue
        sequence = genome[peak["chrom"]][window_start : window_start + window_length]
        if len(sequence) != window_length or "N" in sequence:
            continue
        yield peak, window_start, sequence


def write_split_files(windows: list[dict], out_dir: pathlib.Path, split: str) -> dict:
    """Write <split>.fa and <split>.npz; return counts and GC for the summary.

    Each window is {rank, peak, start, sequence}, already strongest first.
    """
    sequences = [window["sequence"] for window in windows]
    window_length = len(sequences[0]) if sequences else 0
    with open(out_dir / f"{split}.fa", "w") as fasta_file:
        for window in windows:
            peak, start = window["peak"], window["start"]
            fasta_file.write(f">{peak['chrom']}:{start}-{start + window_length}"
                             f"|signal={peak['signal']:.2f}|rank={window['rank']}\n"
                             f"{window['sequence']}\n")
    np.savez_compressed(
        out_dir / f"{split}.npz",
        encoded=encode_sequences(sequences),
        signal=np.array([w["peak"]["signal"] for w in windows], dtype=np.float32),
        rank=np.array([w["rank"] for w in windows], dtype=np.int32),
        chrom=np.array([w["peak"]["chrom"] for w in windows]),
        start=np.array([w["start"] for w in windows], dtype=np.int64),
    )
    gc_fraction = (float(np.mean([(s.count("G") + s.count("C")) / len(s) for s in sequences]))
                   if sequences else 0.0)
    return {
        "n": len(windows),
        "chroms": sorted({w["peak"]["chrom"] for w in windows}, key=chromosome_sort_key),
        "gc_fraction": round(gc_fraction, 4),
    }


def chromosome_sort_key(chrom: str):
    """chr1, chr2, ..., chr22, chrX instead of alphabetical chr1, chr10, chr11, ..."""
    suffix = chrom[3:]
    return (0, int(suffix)) if suffix.isdigit() else (1, suffix)


def build_peak_dataset(encode_dir: pathlib.Path, genome_fasta_path: str,
                       processed_dir: pathlib.Path, half_width: int,
                       valid_chromosomes: list[str], test_chromosomes: list[str]) -> dict:
    """Filter, split and write one ENCODE download. Returns the summary dict."""
    manifest = json.loads((encode_dir / "manifest.json").read_text())
    peak_file_path = encode_dir / manifest.get(
        "peak_file", pathlib.Path(manifest["source_url"]).name)

    peaks = read_peaks_strongest_first(peak_file_path)
    count_in_file = len(peaks)
    peaks = keep_main_chromosomes(peaks)
    count_on_main_chromosomes = len(peaks)
    peaks = drop_overlapping_peaks(peaks, half_width)
    count_non_overlapping = len(peaks)

    valid_set, test_set = set(valid_chromosomes), set(test_chromosomes)
    if valid_set & test_set:
        raise ValueError(f"chromosomes in both valid and test: {valid_set & test_set}")
    windows_by_split: dict[str, list[dict]] = {"train": [], "valid": [], "test": []}
    count_without_n = 0
    for peak, window_start, sequence in look_up_window_sequences(peaks, genome_fasta_path,
                                                                 half_width):
        # rank is global (0 = strongest peak in the whole dataset), so "top N"
        # means the same thing whichever split you are looking at.
        split = split_for_chromosome(peak["chrom"], valid_set, test_set)
        windows_by_split[split].append(
            {"rank": count_without_n, "peak": peak, "start": window_start, "sequence": sequence})
        count_without_n += 1

    dataset_name = f"{manifest['target']}_{manifest['biosample']}"
    out_dir = processed_dir / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)
    split_stats = {split: write_split_files(windows, out_dir, split)
                   for split, windows in windows_by_split.items()}

    summary = {
        "name": dataset_name,
        "window_bp": 2 * half_width,
        "filters": {
            "peaks_in_file": count_in_file,
            "after_canonical_chroms": count_on_main_chromosomes,
            "after_removing_overlaps": count_non_overlapping,
            "after_dropping_N": count_without_n,
        },
        "split_chroms": {"valid": sorted(valid_set, key=chromosome_sort_key),
                         "test": sorted(test_set, key=chromosome_sort_key)},
        "splits": split_stats,
        "source": {key: manifest.get(key) for key in (
            "experiment_accession", "file_accession", "output_type",
            "biological_replicates", "assembly", "source_url")},
        "genome": str(genome_fasta_path),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--encode-dirs", required=True, nargs="+",
                        help="one or more data/encode/<target>_<biosample> directories")
    parser.add_argument("--genome", required=True, help="hg38 FASTA (.fai index alongside)")
    parser.add_argument("--out", default="data/processed")
    parser.add_argument("--half-width", type=int, default=100)
    parser.add_argument("--valid-chroms", nargs="+", default=DEFAULT_VALID_CHROMOSOMES)
    parser.add_argument("--test-chroms", nargs="+", default=DEFAULT_TEST_CHROMOSOMES)
    args = parser.parse_args()

    for encode_dir in args.encode_dirs:
        summary = build_peak_dataset(pathlib.Path(encode_dir), args.genome, pathlib.Path(args.out),
                                     args.half_width, args.valid_chroms, args.test_chroms)
        counts = summary["filters"]
        print(f"{summary['name']}: {counts['peaks_in_file']} peaks "
              f"-> {counts['after_canonical_chroms']} on main chromosomes "
              f"-> {counts['after_removing_overlaps']} non-overlapping "
              f"-> {counts['after_dropping_N']} without N")
        for split, stats in summary["splits"].items():
            print(f"  {split:5s} n={stats['n']:6d}  GC={stats['gc_fraction']:.3f}  "
                  f"{' '.join(stats['chroms'])}")
        print(f"  -> {pathlib.Path(args.out) / summary['name']}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
