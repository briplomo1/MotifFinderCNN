# Work plan

Where things stand and what to build next. The point of the shared
interface below is that both halves can be written in parallel and scored
by the same code.

## Current state

Done (Nov 24): retrieval scripts run against the live APIs; CTCF and
GATA1 K562 peaks pulled, cleaned and split by chromosome into
`data/processed/` (`scripts/build_peak_datasets.py`, loaders in `src/sequence_data.py`).
Accessions and counts are in the top-level README. 28 checks across
`tests/test_download_scripts.py` and `tests/test_build_peak_datasets.py`.

Done (Dec 2): planted-motif generator, PWM toolbox, the three classical
methods, negatives, the CNN, the evaluation code, and the experiment
scripts (`docs/experiments.md`). Acceptance checks are in
`tests/test_classical_motif_finders.py` and `tests/test_cnn_pipeline.py`.
Results: `docs/results-report.md`.

Not done: MEME Suite baseline, the notebook, the video.

## Shared conventions

Agree on these before writing anything, or the two halves will not plug
into the same evaluation.

| Thing | Convention |
| --- | --- |
| A sequence | Uppercase `str` over `ACGT`, no `N` |
| A set of sequences | `list[str]`, all the same length |
| Encoded | `np.ndarray` `(n_seqs, length)` of `uint8`, A=0 C=1 G=2 T=3 |
| One-hot | `np.ndarray` `(n_seqs, 4, length)` `float32` — the layout `Conv1d` wants |
| A PWM | `np.ndarray` `(4, k)`, columns sum to 1, rows in ACGT order |
| A result | `MotifResult(starts, pwm, score, method, consensus)`, defined in `src/motif_matrices.py` |

`starts` is one 0-based start position per sequence (`None` where a method
picked no site). Every method returns the same object, so
`evaluate_motifs.py` never needs to know which method ran.

## Division

**Bryan — network and retrieval**

1. Run `download_jaspar_motifs.py` and `download_encode_peaks.py`; record the
   accessions in `data/*/manifest.json`. This is the one blocking task:
   nothing real-data happens until it is done.
2. `src/cnn_motif_finder.py`: one `Conv1d(4, n_filters, filter_width)`, ReLU, pooling,
   dense, sigmoid (`build_motif_cnn`). Training loop with early stopping
   on validation loss (`train_cnn`).
3. Filter-to-PWM conversion (`filters_to_pwms`, same file): for each filter, collect the subsequences
   that activate it above a threshold, count bases per position, normalize.
4. `src/cnn_negative_examples.py`: the CNN's "not a binding site" examples,
   made by shuffling each peak while keeping its adjacent-pair counts
   (Altschul–Erikson), so the network can't win on GC content alone.

**Dominic — classical methods and planted-motif generator**

1. `src/planted_motif_generator.py`: makes random DNA sequences with a
   known (k, d)-motif hidden in them, so every answer is known. Choose a consensus,
   plant one copy per sequence with exactly d substitutions at a random
   position, return the sequences, the start positions and the consensus.
2. `src/classical_motif_finders.py`: `median_string`, `em_motif`, `gibbs_motif`, each
   returning a `MotifResult`.
3. `src/motif_matrices.py`: PWM from counts with pseudocounts, consensus,
   information content, log-odds scan.

**Shared — evaluation**

`src/evaluate_motifs.py`: site-level and nucleotide-level accuracy, PWM
similarity against a reference, and the classification scores. Write this
together; it decides every comparison in the project.

## Acceptance checks

Write these before the code they test. A piece is done when its check
passes.

- **Planted-motif generator.** With d=0 the planted word appears exactly at each
  recorded start. With d=3 every instance is exactly 3 substitutions from
  the consensus.
- **Information content.** A uniform column gives 0 bits, a 50/50 column
  1 bit, a fixed base 2 bits.
- **Scan.** The vectorized log-odds scan equals a plain nested loop.
- **Shuffle.** Dinucleotide counts preserved, base composition preserved,
  sequence actually changed.
- **Each finder.** Recovers an easy planted (8,1) motif from 20 sequences
  of 200 bp.
- **Negative control.** On sequences with nothing planted, every method
  reports lower information content than on a real motif.

## Four traps worth knowing in advance

These are real failure modes in this exact problem, not hypotheticals.

1. **EM seeded from random sites goes nowhere.** A PWM built from a random
   set of positions is nearly uniform, and the uniform matrix is a fixed
   point: the E-step then weights every window equally and the M-step
   returns the background. Seed each restart from one actual k-mer drawn
   from the data, with ~0.7 probability on the observed base, as Bailey and
   Elkan do.
2. **Gibbs needs far more iterations than feels necessary.** Roughly 100
   passes over the sequence set, not 20. Too few and it looks broken when
   it is merely unconverged.
3. **A motif found one base off register is a success, not a failure.**
   Scoring only exact start positions reports 0/20 for a method that found
   the right motif. Take the most common offset between predicted and
   planted starts and measure agreement with that, and allow an offset when
   comparing consensus strings.
4. **"Best of N filters" has a high floor.** Taking the maximum similarity
   over many filters and every alignment offset scores well even for an
   untrained network. Measure that floor explicitly — run the same metric
   on an untrained model — and read every network number against it.

## Order of work

1. Run the downloads (blocks everything real).
2. Planted-motif generator and evaluation (block everything measurable).
3. Classical methods and network, in parallel, each checked on planted-motif data.
4. Sweep across data sizes on planted-motif data.
5. CTCF, then GATA1.
6. MEME Suite baseline.
7. Notebook, figures, video.
