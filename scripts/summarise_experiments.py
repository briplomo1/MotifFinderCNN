#!/usr/bin/env python3
"""Turn the experiment CSVs into summary tables and report figures.

Run from the project root, after run_planted_experiments.py and run_real_data_experiments.py:
    python scripts/summarise_experiments.py

Reads   results/experiments/planted_runs*.csv, results/experiments/real_data_runs.csv
Writes  results/experiments/summary.md        markdown tables (mean +- sd over seeds)
        results/experiments/planted_summary.csv
        results/figures/*.png                 one figure per question in the report
"""

from __future__ import annotations

import csv
import math
import pathlib
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
EXPERIMENTS = PROJECT_ROOT / "results" / "experiments"
FIGURES = PROJECT_ROOT / "results" / "figures"

# Fixed method -> colour/marker (colour follows the method in every figure, never its rank).
METHODS = ["median_string", "em", "gibbs", "cnn"]
LABELS = {"median_string": "Median string", "em": "EM", "gibbs": "Gibbs", "cnn": "CNN"}
COLOURS = {"median_string": "#2a78d6", "em": "#eb6834", "gibbs": "#1baf7a", "cnn": "#eda100"}
MARKERS = {"median_string": "o", "em": "s", "gibbs": "^", "cnn": "D"}
INK, INK_SECONDARY, GRID, SURFACE, REFERENCE_GREY = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb", "#8a8984"

SWEEP_TITLES = {
    "substitutions": ("Substitutions per copy (d)", "substitution_count"),
    "sequence_count": ("Number of sequences (d = 2)", "sequence_count"),
    "sequence_count_easy": ("Number of sequences (d = 1)", "sequence_count"),
    "fraction_with_motif": ("Share of sequences with a copy", "fraction_with_motif"),
    "sequence_length": ("Sequence length (bp)", "sequence_length"),
    "reverse_strand": ("Copies on both strands", "allow_reverse_strand"),
}
PLANTED_METRICS = ["site_recovery_rate", "sensitivity", "precision", "pwm_similarity",
                   "consensus_exact", "test_auroc", "fit_seconds", "scan_seconds_per_1000"]


def read_rows(path: pathlib.Path) -> list[dict]:
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def number(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def style_axes(axes, title: str, x_label: str, y_label: str) -> None:
    axes.set_facecolor(SURFACE)
    axes.set_title(title, color=INK, fontsize=10, loc="left")
    axes.set_xlabel(x_label, color=INK_SECONDARY, fontsize=9)
    axes.set_ylabel(y_label, color=INK_SECONDARY, fontsize=9)
    axes.grid(True, color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(GRID)
    axes.tick_params(colors=INK_SECONDARY, labelsize=8)


def summarise_planted(rows: list[dict]) -> dict:
    """(sweep, value, method) -> {metric: (mean, sd, n)}"""
    grouped = defaultdict(list)
    for row in rows:
        setting = SWEEP_TITLES[row["sweep"]][1]
        grouped[(row["sweep"], row[setting], row["method"])].append(row)
    summary = {}
    for key, group in grouped.items():
        summary[key] = {}
        for metric in PLANTED_METRICS + ["cnn_oracle_filter_similarity", "cnn_untrained_oracle_filter_similarity",
                                         "cnn_untrained_test_auroc"]:
            values = np.array([number(r.get(metric)) for r in group])
            values = values[~np.isnan(values)]
            if len(values):
                summary[key][metric] = (values.mean(), values.std(ddof=1) if len(values) > 1 else 0.0, len(values))
    return summary


def sweep_values(summary: dict, sweep: str) -> list[str]:
    values = sorted({key[1] for key in summary if key[0] == sweep},
                    key=lambda v: (v not in ("False", "True"), float(v == "True") if v in ("False", "True") else float(v)))
    return values


def plot_planted_metric(summary: dict, metric: str, y_label: str, path: pathlib.Path,
                        y_limits=(0, 1.05), reference_line: float | None = None) -> None:
    figure, grid = plt.subplots(1, len(SWEEP_TITLES), figsize=(3.4 * len(SWEEP_TITLES), 3.6), facecolor="white")
    for axes, (sweep, (title, _)) in zip(grid, SWEEP_TITLES.items()):
        values = sweep_values(summary, sweep)
        positions = np.arange(len(values))
        for method in METHODS:
            means = [summary.get((sweep, v, method), {}).get(metric, (math.nan, 0, 0))[0] for v in values]
            sds = [summary.get((sweep, v, method), {}).get(metric, (math.nan, 0, 0))[1] for v in values]
            axes.errorbar(positions, means, yerr=sds, color=COLOURS[method], marker=MARKERS[method],
                          markersize=6, linewidth=2, capsize=2, elinewidth=1, label=LABELS[method],
                          markeredgecolor=SURFACE, markeredgewidth=1.2)
        if reference_line is not None:
            axes.axhline(reference_line, color=REFERENCE_GREY, linestyle="--", linewidth=1)
        axes.set_xticks(positions, ["no" if v == "False" else "yes" if v == "True" else v for v in values])
        style_axes(axes, title, "", y_label if axes is grid[0] else "")
        if y_limits:
            axes.set_ylim(*y_limits)
    handles, labels = grid[0].get_legend_handles_labels()
    figure.legend(handles, labels, frameon=False, fontsize=9, loc="upper center", ncol=len(METHODS))
    figure.tight_layout(rect=(0, 0, 1, 0.9))
    figure.savefig(path, dpi=160)
    plt.close(figure)


def plot_runtime_vs_data(summary: dict, path: pathlib.Path) -> None:
    figure, axes = plt.subplots(figsize=(6, 4.2), facecolor="white")
    values = sweep_values(summary, "sequence_count_easy")
    for method in METHODS:
        x = [float(v) for v in values]
        y = [summary.get(("sequence_count_easy", v, method), {}).get("fit_seconds", (math.nan,))[0] for v in values]
        axes.plot(x, y, color=COLOURS[method], marker=MARKERS[method], linewidth=2, markersize=6,
                  markeredgecolor=SURFACE, markeredgewidth=1.2, label=LABELS[method])
        axes.annotate(LABELS[method], (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points",
                      color=INK_SECONDARY, fontsize=8, va="center")
    axes.set_xscale("log")
    axes.set_yscale("log")
    style_axes(axes, "Discovery time vs data (200 bp, k = 8, d = 1, one CPU thread)",
               "Number of sequences", "Seconds to find the motif")
    axes.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def plot_latency_vs_accuracy(rows: list[dict], path: pathlib.Path) -> None:
    figure, axes = plt.subplots(figsize=(6.5, 4.4), facecolor="white")
    for method in METHODS:
        method_rows = [r for r in rows if r["method"] == method]
        axes.scatter([number(r["fit_seconds"]) for r in method_rows],
                     [number(r["site_recovery_rate"]) for r in method_rows],
                     color=COLOURS[method], marker=MARKERS[method], s=36, alpha=0.75,
                     edgecolors=SURFACE, linewidths=1, label=LABELS[method])
    axes.set_xscale("log")
    style_axes(axes, "Every planted-motif run: time vs sites recovered",
               "Seconds to find the motif (log)", "Planted sites recovered")
    axes.set_ylim(-0.03, 1.05)
    axes.legend(frameon=False, fontsize=8, loc="center right")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def plot_real_data(rows: list[dict], path: pathlib.Path) -> None:
    datasets = list(dict.fromkeys(r["dataset"] for r in rows))
    figure, grid = plt.subplots(1, len(datasets), figsize=(6 * len(datasets), 3.8), facecolor="white")
    grid = np.atleast_1d(grid)
    order = [("median_string", "median_string"), ("em", "em"), ("gibbs", "gibbs"),
             ("cnn:most_informative_filter", "cnn"), ("cnn:filter_closest_to_jaspar", "cnn")]
    names = ["Median\nstring", "EM", "Gibbs", "CNN filter\n(by info.)", "CNN filter\n(by JASPAR)"]
    for axes, dataset in zip(grid, datasets):
        by_method = {r["method"]: r for r in rows if r["dataset"] == dataset}
        jaspar = [r for r in rows if r["dataset"] == dataset and r["method"].startswith("jaspar_")]
        best_jaspar = max(jaspar, key=lambda r: number(r["test_auroc"]))
        positions = np.arange(len(order) + 1)
        heights = [number(by_method.get(method, {}).get("test_auroc")) for method, _ in order]
        network = number(by_method.get("cnn:most_informative_filter", {}).get("network_test_auroc"))
        heights.append(network)
        colours = [COLOURS[colour] for _, colour in order] + [COLOURS["cnn"]]
        # Bars grow from 0.5 (chance), so a bar's length is skill above guessing.
        bars = axes.bar(positions, [h - 0.5 for h in heights], bottom=0.5, color=colours, width=0.7,
                        edgecolor="white", linewidth=2)
        bars[-1].set_hatch("///")
        for bar, height in zip(bars, heights):
            if not math.isnan(height):
                axes.annotate(f"{height:.3f}", (bar.get_x() + bar.get_width() / 2, height), xytext=(0, 3),
                              textcoords="offset points", ha="center", fontsize=8, color=INK)
        axes.axhline(number(best_jaspar["test_auroc"]), color=REFERENCE_GREY, linestyle="--", linewidth=1)
        axes.annotate(f"JASPAR {best_jaspar['method'][7:]} PWM", (-0.45, number(best_jaspar["test_auroc"])),
                      xytext=(0, 4), textcoords="offset points", ha="left", fontsize=8, color=INK_SECONDARY)
        axes.set_xticks(positions, names + ["CNN\nnetwork"])
        style_axes(axes, f"{dataset}: peaks vs shuffled peaks, test chromosomes", "",
                   "Test AUROC (0.5 = chance)")
        axes.set_ylim(0.5, 1.02)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def format_cell(stats) -> str:
    if not stats:
        return "–"
    mean, sd, _ = stats
    return f"{mean:.2f} ± {sd:.2f}" if sd else f"{mean:.2f}"


def format_seconds(stats) -> str:
    if not stats:
        return "–"
    mean = stats[0]
    return f"{mean:.2f}" if mean < 10 else f"{mean:.0f}"


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    lines = ["# Experiment summary (generated by scripts/summarise_experiments.py)", ""]

    planted_paths = sorted(EXPERIMENTS.glob("planted_runs*.csv"))
    if planted_paths:
        rows = [row for path in planted_paths for row in read_rows(path)]
        summary = summarise_planted(rows)
        with open(EXPERIMENTS / "planted_summary.csv", "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["sweep", "value", "method", "metric", "mean", "sd", "runs"])
            for (sweep, value, method), metrics in sorted(summary.items()):
                for metric, (mean, sd, n) in metrics.items():
                    writer.writerow([sweep, value, method, metric, f"{mean:.4f}", f"{sd:.4f}", n])
        seeds = len({r["seed"] for r in rows})
        lines += [f"## Planted motifs ({len(rows)} method runs, {seeds} seeds per condition, mean ± sd)", ""]
        for sweep, (title, _) in SWEEP_TITLES.items():
            lines += [f"### {title}", "",
                      "| value | method | sites recovered | nt sensitivity | nt precision | PWM similarity "
                      "| exact consensus | test AUROC | fit s | scan s / 1000 seqs |",
                      "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
            for value in sweep_values(summary, sweep):
                for method in METHODS:
                    stats = summary.get((sweep, value, method), {})
                    lines.append(
                        f"| {value} | {LABELS[method]} | {format_cell(stats.get('site_recovery_rate'))} "
                        f"| {format_cell(stats.get('sensitivity'))} | {format_cell(stats.get('precision'))} "
                        f"| {format_cell(stats.get('pwm_similarity'))} | {format_cell(stats.get('consensus_exact'))} "
                        f"| {format_cell(stats.get('test_auroc'))} | {format_seconds(stats.get('fit_seconds'))} "
                        f"| {format_seconds(stats.get('scan_seconds_per_1000'))} |")
            lines.append("")
        lines += ["### CNN: best filter given the answer vs the untrained network (trap 4)", "",
                  "| sweep | value | trained best-filter similarity | untrained best-filter similarity "
                  "| trained AUROC | untrained AUROC |", "| --- | --- | --- | --- | --- | --- |"]
        for sweep in SWEEP_TITLES:
            for value in sweep_values(summary, sweep):
                stats = summary.get((sweep, value, "cnn"), {})
                lines.append(f"| {sweep} | {value} | {format_cell(stats.get('cnn_oracle_filter_similarity'))} "
                             f"| {format_cell(stats.get('cnn_untrained_oracle_filter_similarity'))} "
                             f"| {format_cell(stats.get('test_auroc'))} "
                             f"| {format_cell(stats.get('cnn_untrained_test_auroc'))} |")
        lines.append("")
        plot_planted_metric(summary, "site_recovery_rate", "Planted sites recovered",
                            FIGURES / "planted_site_recovery.png")
        plot_planted_metric(summary, "test_auroc", "Test AUROC", FIGURES / "planted_test_auroc.png",
                            y_limits=(0.4, 1.02), reference_line=0.5)
        plot_planted_metric(summary, "pwm_similarity", "Similarity to planted PWM",
                            FIGURES / "planted_pwm_similarity.png", y_limits=(-0.1, 1.05))
        plot_runtime_vs_data(summary, FIGURES / "planted_runtime_vs_sequences.png")
        plot_latency_vs_accuracy(rows, FIGURES / "planted_latency_vs_accuracy.png")

    real_path = EXPERIMENTS / "real_data_runs.csv"
    if real_path.exists():
        rows = read_rows(real_path)
        similarity_columns = [c for c in rows[0] if c.startswith("similarity_")]
        lines += ["## Real ChIP-seq peaks (test chromosomes chr8 + chr9)", "",
                  "| dataset | method | k | consensus | bits | " + " | ".join(
                      f"sim. {c[11:]}" for c in similarity_columns)
                  + " | PWM test AUROC | network AUROC | central enrichment | fit s | scan s / 1000 |",
                  "| --- | --- | --- | --- | --- | " + " | ".join("---" for _ in similarity_columns)
                  + " | --- | --- | --- | --- | --- |"]
        for row in rows:
            similarities = " | ".join("–" if row.get(c, "") == "" else f"{number(row[c]):.3f}"
                                      for c in similarity_columns)
            network = row.get("network_test_auroc", "")
            network_scan = row.get("network_scan_seconds_per_1000", "")
            fit = row.get("fit_seconds", "")
            lines.append(
                f"| {row['dataset']} | {row['method']} | {row['motif_length']} | `{row['consensus']}` "
                f"| {number(row['information_bits']):.1f} | {similarities} | {number(row['test_auroc']):.3f} "
                f"| {'–' if network == '' else f'{number(network):.3f}'} "
                f"| {number(row['central_enrichment']):.2f}× | {'–' if fit == '' else f'{number(fit):.1f}'} "
                f"| {number(row['scan_seconds_per_1000']):.3f}"
                + ("" if network_scan == "" else f" (network {number(network_scan):.3f})") + " |")
        lines.append("")
        plot_real_data(rows, FIGURES / "real_data_test_auroc.png")

    (EXPERIMENTS / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {EXPERIMENTS / 'summary.md'} and figures in {FIGURES}")


if __name__ == "__main__":
    main()
