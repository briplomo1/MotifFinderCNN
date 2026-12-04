# Motif discovery — CS 4223 final project, group 17

Bryan Palomo, Dominic Miller. Option C: Motif Discovery.

Classical motif finders (median string, EM, Gibbs sampling) and a CNN,
compared on planted-motif data with a known answer and on real ChIP-seq
peaks (CTCF and GATA1 in K562).

- CNN and filter interpretation — Bryan
- Median string, EM, Gibbs sampling, planted-motif generator — Dominic

**To run the experiments and produce every table and figure, see
[`docs/experiments.md`](docs/experiments.md).** Results:
[`docs/results-report.md`](docs/results-report.md).

## What is here

```
docs/                               project plans, milestone reports, method notes
scripts/download_jaspar_motifs.py   reference motif matrices (the answer key)
scripts/download_encode_peaks.py    ENCODE ChIP-seq peak file for a factor + cell type
scripts/build_peak_datasets.py      peaks -> de-duplicated, chromosome-split train/valid/test sets
src/sequence_data.py                load_peak_split, encode/decode_sequences, one_hot_encode, read_fasta
src/planted_motif_generator.py      random DNA with a known motif hidden in it
src/motif_matrices.py               MotifResult, PWM building, information content, scanning
src/classical_motif_finders.py      median string, EM, Gibbs sampling
src/cnn_negative_examples.py        shuffled peaks = the CNN's "not a binding site" examples
src/cnn_motif_finder.py             CNN build, training, filters -> PWMs
src/evaluate_motifs.py              scoring against planted motifs, JASPAR, AUROC
scripts/train_cnn.py                train the CNN on one peak dataset, save weights + metrics
scripts/run_planted_experiments.py  all four methods on planted-motif sweeps
scripts/run_real_data_experiments.py all methods + JASPAR on CTCF / GATA1 test chromosomes
scripts/summarise_experiments.py    tables (results/experiments/summary.md) and figures
tests/test_download_scripts.py      parsing checks against local fixtures, no network
tests/test_build_peak_datasets.py   file selection, filtering, splits, encoding, no network
tests/test_classical_motif_finders.py  generator + finder acceptance checks
tests/test_cnn_pipeline.py          negatives, PWM helpers, AUROC, small CNN training run
tests/fixtures/                     small stand-ins for the real file formats
```

Start with `docs/work-plan.md`: it has the shared data conventions, who
builds what, the acceptance check for each piece, and four failure modes
worth knowing before you hit them.

## Setup

```bash
python -m venv .venv && .venv/Scripts/activate     # (source .venv/bin/activate on Linux/Colab)
pip install -r requirements.txt            # data scripts, classical methods, figures
pip install -r requirements-cnn.txt        # adds PyTorch for the CNN
python tests/test_download_scripts.py      # parsing, no network needed
python tests/test_build_peak_datasets.py  # file selection, filtering, splits, encoding
python tests/test_classical_motif_finders.py
python tests/test_cnn_pipeline.py
```

## Getting the data (about 10 minutes, about 4 GB of disk)

Nothing under `data/` is committed. From a clean checkout:

```bash
# 1. Genome (about 940 MB download, 3.3 GB unpacked; pyfaidx builds the .fai on first use)
mkdir -p data/genome
curl -o data/genome/hg38.fa.gz https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz
gunzip data/genome/hg38.fa.gz

# 2. Reference matrices: primary ones by name, plus alternatives by id
python scripts/download_jaspar_motifs.py --factors CTCF GATA1 GATA2 --out data/jaspar
python scripts/download_jaspar_motifs.py --matrix-ids MA0139.1 MA0035.4 MA0140.3 --out data/jaspar

# 3. Peaks
python scripts/download_encode_peaks.py --target CTCF  --biosample K562 --out data/encode
python scripts/download_encode_peaks.py --target GATA1 --biosample K562 --out data/encode

# 4. Clean, split by chromosome, encode
python scripts/build_peak_datasets.py --encode-dirs data/encode/CTCF_K562 data/encode/GATA1_K562 \
    --genome data/genome/hg38.fa --out data/processed
```

Neither download script hard-codes an accession. `download_encode_peaks.py` ranks the
released experiments by ENCODE's own audits (no ERROR / NOT_COMPLIANT
first), then takes the file ENCODE marks `preferred_default` in the
experiment's default analysis: the merged-replicate IDR peaks from the
current pipeline. Use `--experiment ENCSR...` to pin one. Every choice is
written down in `data/jaspar/index.json` and
`data/encode/<target>_<biosample>/manifest.json`.

### What the current data is (pulled 2026-11-24)

| | Experiment | Peak file | Peaks | After filtering | train / valid / test |
| --- | --- | --- | --- | --- | --- |
| CTCF, K562 | ENCSR000EGM | ENCFF660GHM | 58,684 | 58,665 | 50,585 / 3,339 / 4,741 |
| GATA1, K562 | ENCSR000EFT | ENCFF657CTC | 14,676 | 14,661 | 12,650 / 892 / 1,119 |

Splits are by chromosome: valid = chr7, test = chr8 + chr9, train = the
rest (DeepSEA's convention). Windows are 200 bp centred on the summit;
overlapping windows are merged (strongest kept), non-canonical
chromosomes and any window containing N are dropped.

| Factor | Reference | Width | IC (bits) | Note |
| --- | --- | --- | --- | --- |
| CTCF | MA0139.2 | 15 | 16.1 | primary |
| CTCF | MA0139.1 | 19 | 17.2 | older, widely cited 19-bp version |
| GATA1 | MA0035.5 | 7 | 9.8 | primary. **Argmax consensus `CTAATCT` is misleading, see below** |
| GATA1 | MA0035.4 | 11 | 10.1 | same core plus flanks |
| GATA2 | MA0036.4 | 7 | 10.6 | `CTTATCT`, matches what the K562 GATA1 peaks contain |
| GATA1::TAL1 | MA0140.3 | 17 | 14.2 | GATA–E-box composite, common in erythroid cells |

**Sanity check on the real data.** Using a threshold that 1% of random
genomic windows pass, 75.6% of the top 1,000 CTCF peaks contain a strong
MA0139.2 match (0.9% of random windows), and 69% of those matches lie
within 25 bp of the summit. For GATA1, 77.5% of the top 2,000 peaks
contain `AGATAA`/`TTATCT` against 12.5% after shuffling, with 52% of hits
in the central 50 bp. But these peaks contain `CTTATCT` eight times as
often as `CTAATCT`, while MA0035.5 weights the A about 2.4× above the T
at that position. Score GATA1 results against MA0036.4 as well.

## Output

`data/processed/<target>_<biosample>/` holds `{train,valid,test}.fa`,
the same as `.npz`, and `summary.json` (filter counts, GC, provenance).
FASTA headers carry coordinates, signal and global rank (0 = strongest):

```
>chr12:53676126-53676326|signal=592.70|rank=0
```

Load it from Python:

```python
import sys; sys.path.insert(0, "src")
from sequence_data import load_peak_split, one_hot_encode

peaks = load_peak_split("CTCF_K562", "train")         # all peaks, strongest first
x = one_hot_encode(peaks["encoded"])                  # (n, 4, 200) float32 for Conv1d
small = load_peak_split("CTCF_K562", "train", strongest=200, central_width=100)
small["sequences"]                                    # list[str] for median string / EM / Gibbs
```

Only positives are stored. Negatives (dinucleotide shuffles) are made by
`src/cnn_negative_examples.py` and cached by `scripts/train_cnn.py` as
`data/processed/<dataset>/negatives_<split>_n<count>_seed<seed>.npz`.
