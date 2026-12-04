# Running the experiments and producing the metrics

Everything below runs from the project root. Each step writes files the
next one reads; nothing needs editing in between. Total time on one
desktop CPU: about 35 minutes. No GPU is needed (see "GPU server" at the end
for when one helps).

```
data/processed/  ──►  tests  ──►  train_cnn.py  ──►  run_real_data_experiments.py ─┐
                                                                                   ├─► summarise_experiments.py
                      run_planted_experiments.py  ─────────────────────────────────┘     -> summary.md + figures
```

## 0. Setup (once)

```bash
python -m venv .venv
.venv/Scripts/activate                  # Linux/macOS/Colab: source .venv/bin/activate
pip install -r requirements-cnn.txt     # numpy, requests, pyfaidx, matplotlib + PyTorch
```

PyTorch on a machine without a GPU: `pip install torch --index-url
https://download.pytorch.org/whl/cpu` is a much smaller download.

You also need `data/processed/` and `data/jaspar/` (top-level README,
"Getting the data"). The genome is only needed to rebuild those, not for
any experiment.

## 1. Check everything works (about 30 s)

```bash
python tests/test_download_scripts.py
python tests/test_build_peak_datasets.py
python tests/test_classical_motif_finders.py   # generator, median string, EM, Gibbs, planted scoring
python tests/test_cnn_pipeline.py              # negatives, PWM helpers, AUROC, a small CNN training run
```

Every line should say `PASS`. The classical test includes the work plan's
acceptance checks: each finder recovers a planted (8,1) motif from 20 x
200 bp, and reports less information when nothing is planted.

## 2. Planted-motif experiments (about 9 min on 10 cores, plus 15 min for the large data-size sweep)

```bash
python scripts/run_planted_experiments.py
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--sweeps` | all six | `substitutions sequence_count sequence_count_easy fraction_with_motif sequence_length reverse_strand` |
| `--seeds` | `0 1 2` | one replicate per seed; same seed = identical sequences |
| `--workers` | 8 | parallel runs; each run uses one CPU thread, so timings stay comparable |

What it does: for each condition and seed, generate one planted dataset
(`planted_motif_generator.generate_sequences_with_planted_motif`) and run
**all four methods on the identical sequences**. The base case is 20
sequences x 200 bp, motif length k = 8, d = 1 substitution per copy, a copy
in every sequence, forward strand. Each sweep changes one setting. The
sequence-count sweep uses d = 2, where 20 sequences are not enough;
`sequence_count_easy` repeats it at d = 1 up to 2,500 sequences, to find how
much data the CNN needs. That sweep is slow (median string and Gibbs take
5–10 min per run at 2,500), so you may want it in its own file:
`--sweeps sequence_count_easy --out results/experiments/planted_runs_data_size.csv`.
`summarise_experiments.py` reads every `planted_runs*.csv`.

The CNN trains on 80% of the dataset's sequences against their
dinucleotide shuffles and early-stops on the other 20%. Its filter is
chosen *without* the answer (highest information content) and trimmed to
k columns, so it is scored like the classical methods.

Output: `results/experiments/planted_runs.csv`, one row per (condition, seed, method).

## 3. CNN on real peaks (about 2 min per dataset on CPU)

```bash
python scripts/train_cnn.py --dataset GATA1_K562
python scripts/train_cnn.py --dataset CTCF_K562
```

Prints one line per epoch and a summary. It writes
`results/cnn/<dataset>/filters32_width20_poolall_seed0/` (weights, per-epoch
history, filter PWMs, `results.json`). The first run per dataset also writes
the shuffled negatives to `data/processed/<dataset>/negatives_*.npz`. Every
later step reuses those files, so all methods are tested against the same
negatives.

Useful options: `--pool-width 10` (Koo & Eddy pooling experiment),
`--filter-count`, `--filter-width`, `--seed`, `--train-peaks 5000 --max-epochs 3`
(quick check). Each setting combination gets its own results folder.

## 4. Real-data comparison (about 5 min)

```bash
python scripts/run_real_data_experiments.py
```

Classical methods discover on the 500 strongest *training-chromosome*
peaks, using the central 100 bp. Every method, the CNN and JASPAR's own
matrix are then scored on the same *test-chromosome* peaks (chr8, chr9)
and negatives. It reads the CNN rows from step 3; run that first.

Output: `results/experiments/real_data_runs.csv`.

## 5. Tables and figures

```bash
python scripts/summarise_experiments.py
```

Writes `results/experiments/summary.md` (every table, mean ± sd over seeds),
`results/experiments/planted_summary.csv`, and `results/figures/`:

| Figure | Question it answers |
| --- | --- |
| `planted_site_recovery.png` | How does accuracy fall as the problem gets harder (d, data size, noise, length, strand)? |
| `planted_pwm_similarity.png` | Same, measured by how close the found motif is to the planted one |
| `planted_test_auroc.png` | Can the found motif classify new sequences? |
| `planted_runtime_vs_sequences.png` | How does runtime scale with data? |
| `planted_latency_vs_accuracy.png` | Time vs sites recovered, every run |
| `real_data_test_auroc.png` | Real peaks: which method separates peaks from shuffled peaks best? |

## The metrics, and why each is there

| Metric | Data | What it measures |
| --- | --- | --- |
| Site recovery rate | planted | Share of planted sites found, allowing one constant offset (trap 3) |
| Nucleotide sensitivity / precision | planted | Tompa et al. 2005: partial credit for overlapping sites; precision penalises sites predicted where nothing was planted |
| PWM similarity | both | Mean column correlation at the best alignment and strand (Tomtom-style), against the planted motif or JASPAR |
| Exact consensus | planted | Found consensus equals the planted motif, allowing a shift of up to 2 and either strand |
| Information content (bits) | both | How distinctive the found motif is; the negative-control check |
| Test AUROC | both | Ranks held-out sequences: positives vs dinucleotide-shuffled negatives. Classical methods and CNN filters score by best PWM match; the CNN network also scores directly |
| Central enrichment | real | Share of best matches within 25 bp of the peak summit, divided by the share expected by chance. Real binding sites cluster at the summit |
| Fit seconds | both | Wall-clock time to discover the motif (CNN: training plus filter extraction). Planted runs: one CPU thread. Real data: classical on one thread, CNN on 8 |
| Scan seconds / 1000 seqs | both | Time to score new sequences once the motif is known (the latency of using it) |
| Untrained CNN baseline | both | The same metric on the network before training: the floor every CNN number is read against (trap 4) |

## GPU server

The CNN here has about 2,600 weights; one CTCF run took 82 s on 8 CPU
threads. A GPU only pays off for sweeps (many pool widths, filter counts or
seeds). On a Linux server:

```bash
scp -r src scripts tests requirements.txt requirements-cnn.txt user@server:BioProject/
scp -r data/processed data/jaspar user@server:BioProject/data/
ssh user@server
cd BioProject && python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-cnn.txt
python -c "import torch; print(torch.cuda.is_available())"
for pool in 4 10 25; do python scripts/train_cnn.py --dataset CTCF_K562 --pool-width $pool; done
# back home:
scp -r user@server:BioProject/results/cnn ./results/
```

`train_cnn.py` picks the GPU automatically when one is visible (`--device`
overrides).
