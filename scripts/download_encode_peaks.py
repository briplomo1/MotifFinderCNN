#!/usr/bin/env python3
"""Find and download an ENCODE TF ChIP-seq peak file.

Nothing is hard-coded: the script searches ENCODE for released TF
ChIP-seq experiments for a factor in a cell type, ranks them by ENCODE's
own quality audits, and downloads the peak file ENCODE designates as the
default for the best one. Every choice is written to ``manifest.json``,
the record of exactly which data the project ran on.

Usage
-----
    python scripts/download_encode_peaks.py --target CTCF --biosample K562 --out data/encode
    python scripts/download_encode_peaks.py --target CTCF --biosample K562 \
        --genome data/genome/hg38.fa --out data/encode

With --genome it also writes the sequence under each peak as FASTA. That
is optional: scripts/build_peak_datasets.py does the full clean-up and
train/valid/test split from the downloaded peak file.
"""

from __future__ import annotations

import argparse
import gzip
import json
import pathlib
import sys

import requests

ENCODE_URL = "https://www.encodeproject.org"
JSON_HEADERS = {"accept": "application/json"}


def search_tf_chipseq_experiments(target: str, biosample: str, limit: str = "all",
                                  timeout: int = 60) -> list[dict]:
    """All released TF ChIP-seq experiments for `target` in `biosample`."""
    params = {
        "type": "Experiment",
        "assay_title": "TF ChIP-seq",
        "target.label": target,
        "biosample_ontology.term_name": biosample,
        "status": "released",
        "format": "json",
        "limit": str(limit),
    }
    response = requests.get(f"{ENCODE_URL}/search/", params=params,
                            headers=JSON_HEADERS, timeout=timeout)
    response.raise_for_status()
    return response.json().get("@graph", [])


def best_quality_first(experiment: dict) -> tuple:
    """Sort key: experiments without ERROR / NOT_COMPLIANT audits first.

    The search returns experiments in no meaningful order, and taking the
    first can land on a run ENCODE itself flags as below standard (low
    read depth, short reads). Accession breaks ties so the choice is
    deterministic.
    """
    audits = experiment.get("audit", {}) or {}
    return (
        len(audits.get("ERROR", [])),
        len(audits.get("NOT_COMPLIANT", [])),
        experiment["accession"],
    )


def quality_problems(experiment: dict) -> list[str]:
    """The ERROR and NOT_COMPLIANT audit categories ENCODE raised, e.g. 'insufficient read depth'."""
    audits = experiment.get("audit", {}) or {}
    return sorted({
        audit.get("category", "?")
        for severity in ("ERROR", "NOT_COMPLIANT")
        for audit in audits.get(severity, [])
    })


def download_experiment_metadata(accession: str, timeout: int = 60) -> dict:
    """Full metadata for one experiment, including its list of files."""
    response = requests.get(f"{ENCODE_URL}/experiments/{accession}/",
                            headers=JSON_HEADERS, timeout=timeout)
    response.raise_for_status()
    return response.json()


def analysis_ids_of_file(file_metadata: dict) -> set[str]:
    """Which ENCODE processing runs ('analyses') produced this file."""
    ids = set()
    for analysis in file_metadata.get("analyses", []) or []:
        ids.add(analysis.get("@id") if isinstance(analysis, dict) else analysis)
    return ids


def choose_default_peak_file(experiment: dict) -> dict | None:
    """Pick the peak file ENCODE itself designates as the default.

    An experiment typically carries several GRCh38 narrowPeak files: an
    archived older analysis and the current one, and within each,
    merged-replicate and single-replicate files that share the same
    ``output_type``. Matching on ``output_type`` alone can pick a
    single-replicate file. The reliable signal is ``preferred_default``
    within the experiment's ``default_analysis``; the label list is only a
    fallback, restricted to files covering more than one replicate.
    """
    released_grch38_peak_files = [
        file_metadata
        for file_metadata in experiment.get("files", [])
        if isinstance(file_metadata, dict)
        and file_metadata.get("file_format") == "bed"
        and file_metadata.get("file_type") == "bed narrowPeak"
        and file_metadata.get("assembly") == "GRCh38"
        and file_metadata.get("status") == "released"
    ]
    default_analysis = experiment.get("default_analysis")
    files_in_default_analysis = [
        file_metadata for file_metadata in released_grch38_peak_files
        if default_analysis and default_analysis in analysis_ids_of_file(file_metadata)
    ]

    for pool in (files_in_default_analysis, released_grch38_peak_files):
        marked_default = [f for f in pool if f.get("preferred_default")]
        if marked_default:
            return marked_default[0]

    output_types_best_first = [
        "IDR thresholded peaks",
        "optimal IDR thresholded peaks",
        "conservative IDR thresholded peaks",
        "pseudoreplicated peaks",
        "replicated peaks",
    ]
    multi_replicate_files = [
        f for f in (files_in_default_analysis or released_grch38_peak_files)
        if len(f.get("biological_replicates", [])) > 1
    ]
    for output_type in output_types_best_first:
        for file_metadata in multi_replicate_files:
            if file_metadata.get("output_type") == output_type:
                return file_metadata
    return None


def download_file(url: str, destination: pathlib.Path, timeout: int = 300) -> pathlib.Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        with open(destination, "wb") as out_file:
            for chunk in response.iter_content(1 << 20):
                out_file.write(chunk)
    return destination


def read_peaks_strongest_first(path: pathlib.Path, keep_top: int | None = None) -> list[dict]:
    """Read a narrowPeak file (plain or .gz), sorted by signal, strongest first.

    narrowPeak columns: chrom, start, end, name, score, strand,
    signalValue, pValue, qValue, summit offset from start.
    Each peak becomes {chrom, start, end, signal, qvalue, summit}, where
    ``summit`` is the absolute genomic position of the strongest point.
    """
    open_file = gzip.open if str(path).endswith(".gz") else open
    peaks = []
    with open_file(path, "rt") as lines:
        for line in lines:
            if not line.strip() or line.startswith(("#", "track", "browser")):
                continue
            columns = line.rstrip("\n").split("\t")
            if len(columns) < 10:
                continue
            start, end, summit_offset = int(columns[1]), int(columns[2]), int(columns[9])
            peaks.append({
                "chrom": columns[0],
                "start": start,
                "end": end,
                "signal": float(columns[6]),
                "qvalue": float(columns[8]),
                # offset -1 means "no summit called": fall back to the midpoint
                "summit": start + summit_offset if summit_offset >= 0 else (start + end) // 2,
            })
    peaks.sort(key=lambda peak: -peak["signal"])
    return peaks[:keep_top] if keep_top else peaks


def summit_centred_windows(peaks: list[dict], half_width: int = 100):
    """Yield a window of 2 * half_width bp around each peak's summit."""
    for peak in peaks:
        yield {
            "chrom": peak["chrom"],
            "start": max(0, peak["summit"] - half_width),
            "end": peak["summit"] + half_width,
            "signal": peak["signal"],
        }


def write_window_sequences_fasta(windows, genome_fasta_path: str,
                                 out_path: pathlib.Path) -> int:
    """Look up each window's sequence in the genome and write FASTA.

    Windows that run off a chromosome end or contain any N are skipped
    (the shared convention is ACGT only). Returns the number written.
    """
    from pyfaidx import Fasta

    genome = Fasta(genome_fasta_path, as_raw=True, sequence_always_upper=True)
    written_count = 0
    with open(out_path, "w") as fasta_file:
        for window in windows:
            if window["chrom"] not in genome:
                continue
            sequence = genome[window["chrom"]][window["start"] : window["end"]]
            if len(sequence) < (window["end"] - window["start"]) or "N" in sequence:
                continue
            fasta_file.write(f">{window['chrom']}:{window['start']}-{window['end']}"
                             f"|signal={window['signal']:.2f}\n")
            fasta_file.write(sequence + "\n")
            written_count += 1
    return written_count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", default="CTCF", help="transcription factor, e.g. CTCF")
    parser.add_argument("--biosample", default="K562", help="cell type, e.g. K562")
    parser.add_argument("--out", default="data/encode")
    parser.add_argument("--top", type=int, default=None,
                        help="strongest peaks to keep in the FASTA (default: all)")
    parser.add_argument("--half-width", type=int, default=100)
    parser.add_argument("--genome", default=None,
                        help="hg38 FASTA; give it to also write peak sequences as FASTA")
    parser.add_argument("--experiment", default=None,
                        help="use this ENCODE experiment accession instead of choosing one")
    args = parser.parse_args()

    out_dir = pathlib.Path(args.out) / f"{args.target}_{args.biosample}"
    out_dir.mkdir(parents=True, exist_ok=True)

    experiments = sorted(search_tf_chipseq_experiments(args.target, args.biosample),
                         key=best_quality_first)
    if not experiments and not args.experiment:
        print(f"no released {args.target} TF ChIP-seq in {args.biosample}", file=sys.stderr)
        return 1
    experiment_summaries = [
        {"accession": experiment["accession"],
         "lab": (experiment.get("lab") or {}).get("title"),
         "flagged_audits": quality_problems(experiment)}
        for experiment in experiments
    ]
    print("experiments found (best first):")
    for summary in experiment_summaries:
        problems = ", ".join(summary["flagged_audits"]) or "no ERROR/NOT_COMPLIANT audits"
        print(f"  {summary['accession']}  {summary['lab']}  {problems}")

    accessions_to_try = ([args.experiment] if args.experiment
                         else [experiment["accession"] for experiment in experiments])
    chosen_accession = peak_file = None
    for accession in accessions_to_try:
        peak_file = choose_default_peak_file(download_experiment_metadata(accession))
        if peak_file is not None:
            chosen_accession = accession
            break
        print(f"  {accession}: no default GRCh38 narrowPeak file, trying next", file=sys.stderr)
    if peak_file is None:
        print("no usable GRCh38 narrowPeak file found", file=sys.stderr)
        return 1

    url = ENCODE_URL + peak_file["href"]
    local_peak_path = out_dir / pathlib.Path(peak_file["href"]).name
    print(f"chose experiment {chosen_accession}  file {peak_file['accession']}  "
          f"({peak_file['output_type']}, replicates {peak_file.get('biological_replicates')})")
    download_file(url, local_peak_path)
    print(f"downloaded {local_peak_path} ({local_peak_path.stat().st_size / 1e6:.1f} MB)")

    peaks = read_peaks_strongest_first(local_peak_path, keep_top=args.top)
    print(f"parsed {len(peaks)} peaks" + (f" (top {args.top} by signal)" if args.top else ""))

    manifest = {
        "target": args.target,
        "biosample": args.biosample,
        "experiment_accession": chosen_accession,
        "experiment_candidates": experiment_summaries,
        "file_accession": peak_file["accession"],
        "output_type": peak_file["output_type"],
        "biological_replicates": peak_file.get("biological_replicates"),
        "analysis": sorted(analysis_ids_of_file(peak_file)),
        "assembly": peak_file.get("assembly"),
        "peak_file": local_peak_path.name,
        "peaks_kept": len(peaks),
        "half_width": args.half_width,
        "source_url": url,
    }

    if args.genome:
        fasta_path = out_dir / f"{args.target}_{args.biosample}_peaks.fa"
        written_count = write_window_sequences_fasta(
            summit_centred_windows(peaks, args.half_width), args.genome, fasta_path)
        manifest["fasta"] = str(fasta_path)
        manifest["sequences_written"] = written_count
        print(f"wrote {written_count} sequences of {2 * args.half_width} bp to {fasta_path}")

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"manifest: {out_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
