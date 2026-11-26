#!/usr/bin/env python3
"""Download reference motif matrices from JASPAR.

JASPAR is the curated answer key: for each transcription factor it holds
a matrix of base counts built from validated binding sites. Every motif
our methods discover is scored against a matrix downloaded here.

Usage
-----
    python scripts/download_jaspar_motifs.py --factors CTCF GATA1 --out data/jaspar
    python scripts/download_jaspar_motifs.py --matrix-ids MA0139.1 --out data/jaspar

A factor name is looked up through JASPAR's search endpoint, so no matrix
id has to be hard-coded or guessed. Every matrix downloaded is recorded in
``<out>/index.json``; later runs add to that file rather than replace it.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import requests

JASPAR_API_URL = "https://jaspar.elixir.no/api/v1"
BASES = "ACGT"


def find_latest_matrix_for_factor(factor_name: str, taxonomic_group: str = "vertebrates",
                                  timeout: int = 30) -> dict:
    """Search JASPAR CORE for the newest matrix of a transcription factor.

    Prefers a result whose name matches exactly (so "GATA1" does not
    return "GATA1::TAL1").
    """
    response = requests.get(
        f"{JASPAR_API_URL}/matrix/",
        params={
            "search": factor_name,
            "collection": "CORE",
            "tax_group": taxonomic_group,
            "version": "latest",
            "format": "json",
        },
        timeout=timeout,
    )
    response.raise_for_status()
    search_results = response.json().get("results", [])
    exact_name_matches = [
        result for result in search_results
        if result.get("name", "").upper() == factor_name.upper()
    ]
    if not (exact_name_matches or search_results):
        raise LookupError(f"no JASPAR CORE {taxonomic_group} matrix found for {factor_name!r}")
    return (exact_name_matches or search_results)[0]


def download_matrix_record(matrix_id: str, timeout: int = 30) -> dict:
    """Download one JASPAR matrix (e.g. "MA0139.2") with its metadata."""
    response = requests.get(f"{JASPAR_API_URL}/matrix/{matrix_id}/",
                            params={"format": "json"}, timeout=timeout)
    response.raise_for_status()
    return response.json()


def base_counts_from_record(matrix_record: dict) -> np.ndarray:
    """JASPAR's {'A': [...], 'C': [...], ...} -> (4, motif_width) count array, rows ACGT."""
    counts_by_base = matrix_record["pfm"]
    rows = [np.asarray(counts_by_base[base], dtype=float) for base in BASES]
    row_lengths = {len(row) for row in rows}
    if len(row_lengths) != 1:
        raise ValueError(f"rows of unequal length for {matrix_record.get('matrix_id')}: {row_lengths}")
    return np.vstack(rows)


def counts_to_probabilities(base_counts: np.ndarray, pseudocount: float = 0.25) -> np.ndarray:
    """Base counts -> position weight matrix (each column sums to 1).

    The pseudocount keeps unseen bases from getting probability zero.
    """
    smoothed = base_counts + pseudocount
    return smoothed / smoothed.sum(axis=0, keepdims=True)


def information_content_bits(position_weight_matrix: np.ndarray) -> float:
    """Total information content: sum over columns of (2 - entropy), in bits."""
    with np.errstate(divide="ignore", invalid="ignore"):
        log2_probabilities = np.where(position_weight_matrix > 0,
                                      np.log2(position_weight_matrix), 0.0)
    column_bits = 2.0 + (position_weight_matrix * log2_probabilities).sum(axis=0)
    return float(column_bits.sum())


def most_likely_sequence(position_weight_matrix: np.ndarray) -> str:
    """The consensus string: the most probable base at each position."""
    return "".join(BASES[i] for i in position_weight_matrix.argmax(axis=0))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--factors", nargs="*", default=["CTCF", "GATA1"],
                        help="factor names to look up (newest CORE matrix for each)")
    parser.add_argument("--matrix-ids", nargs="+", default=None,
                        help="download these exact ids instead of searching by name")
    parser.add_argument("--out", default="data/jaspar")
    args = parser.parse_args()

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    requested = list(args.matrix_ids) if args.matrix_ids else list(args.factors)
    index_path = out_dir / "index.json"
    matrix_index = json.loads(index_path.read_text()) if index_path.exists() else {}
    downloaded_count = 0

    for requested_name_or_id in requested:
        try:
            if args.matrix_ids:
                matrix_record = download_matrix_record(requested_name_or_id)
            else:
                search_hit = find_latest_matrix_for_factor(requested_name_or_id)
                matrix_record = download_matrix_record(search_hit["matrix_id"])
            base_counts = base_counts_from_record(matrix_record)
        except Exception as error:  # network failure, 404, changed response format
            print(f"FAILED {requested_name_or_id}: {type(error).__name__}: {error}", file=sys.stderr)
            continue

        position_weight_matrix = counts_to_probabilities(base_counts)
        matrix_id, factor_name = matrix_record["matrix_id"], matrix_record["name"]
        np.save(out_dir / f"{matrix_id}.npy", base_counts)
        downloaded_count += 1
        bits = information_content_bits(position_weight_matrix)
        consensus = most_likely_sequence(position_weight_matrix)

        # Keyed by factor name when found by search, by matrix id when asked
        # for explicitly, so an alternative matrix never replaces the
        # factor's primary entry.
        index_key = matrix_id if args.matrix_ids else factor_name
        matrix_index[index_key] = {
            "matrix_id": matrix_id,
            "name": factor_name,
            "length": int(base_counts.shape[1]),
            "n_sites": int(base_counts.sum(axis=0)[0]),
            "consensus": consensus,
            "information_content_bits": round(bits, 2),
            "source": matrix_record.get("source"),
            "data_type": matrix_record.get("type"),
        }
        print(f"{factor_name:8s} {matrix_id:10s} width={base_counts.shape[1]:2d} "
              f"IC={bits:5.2f} bits  consensus={consensus}")

    index_path.write_text(json.dumps(matrix_index, indent=2))
    print(f"\nwrote {downloaded_count} matrices to {out_dir}/ (index.json lists the ids)")
    return 0 if downloaded_count == len(requested) else 1


if __name__ == "__main__":
    raise SystemExit(main())
