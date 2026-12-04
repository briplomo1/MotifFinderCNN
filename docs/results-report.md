# Results: classical motif finders vs a CNN

Group 17 (Bryan Palomo, Dominic Miller), CS 4223 Option C. Generated
Dec 2, 2026 from the runs described in [`experiments.md`](experiments.md).
Every number below comes from `results/experiments/` and can be regenerated
with the commands there. Full tables: `results/experiments/summary.md`.

This is the analysis we write the final report from. It answers the
brief's four questions, compares the methods on accuracy and cost, and
lists what is still weak.

## Headline findings

1. **On planted motifs with little data, the classical methods win.** With
   20 sequences of 200 bp and an (8,1) motif, median string, EM and Gibbs
   recover 98–100% of planted sites and the exact motif in every run. The
   CNN recovers nothing (motif similarity 0.32, AUROC 0.50, i.e. chance).
2. **The CNN needs about 50× more data, then catches up.** With the same
   (8,1) motif, the CNN finds the exact motif at 1,000–2,500 sequences
   (PWM similarity 1.00) and reaches test AUROC 0.92, against 0.93 for the
   classical methods.
3. **On real ChIP-seq peaks, the CNN is the best classifier.** Test AUROC
   0.970 for CTCF and 0.960 for GATA1, above JASPAR's own curated motif
   (0.902 and 0.880) and above every classical method (best 0.836 and 0.848).
   Its best filter matches JASPAR almost exactly (similarity 0.98 for CTCF,
   0.999 for GATA). An untrained copy of the same network scores 0.50.
4. **EM gives the best speed for its accuracy among the classical
   methods.** It is the fastest classical method in every condition. It ties the
   others when the problem is solvable, and on real CTCF data it recovers a
   15-bp motif matching JASPAR's consensus at 14 of 15 positions, in 12 s. Median string is the most accurate under hard
   conditions, but its cost is 4^k, which limits it to k ≤ 8–10. Gibbs is
   the least reliable as implemented (see "What went wrong").
5. **Some planted sites cannot be found by any method.** At d = 2, even
   the true planted motif points to the wrong window in about 30% of
   sequences: chance 8-mers match it as well as the planted copy does.
   Median string's 66% site recovery is at that ceiling.

## Setup in one paragraph

**Planted data:** random DNA with an 8-bp motif hidden once per sequence,
with exactly d substitutions per copy (Pevzner & Sze's (k, d) problem).
- The base case is 20 sequences × 200 bp, d = 1, a copy in every sequence,
  forward strand.
- Each sweep varies one setting; there are 3 seeds per condition, and all
  four methods see identical sequences.
- AUROC is measured on an independent set of 1,000 planted sequences
  against their dinucleotide shuffles.

**Real data:** ENCODE K562 ChIP-seq peaks (CTCF ENCFF660GHM, GATA1
ENCFF657CTC) as 200-bp summit-centred windows, split by chromosome.
- The classical methods discover motifs on the 500 strongest
  training-chromosome peaks (central 100 bp).
- The CNN trains on all training peaks (50,585 CTCF, 12,650 GATA1) against
  their shuffles.
- Everything is scored on the test chromosomes (chr8, chr9) against the
  same shuffled negatives.

**The CNN:** one convolution layer (32 filters, width 20), global max
pooling and one output, about 2,600 weights. It uses early stopping on
chr7 and reverse-strand augmentation.

## 1. Can the methods recover known motifs from simulated DNA?

Yes, the classical methods can, as long as the problem is solvable. The
CNN can only with enough data.

| Base case: 20 × 200 bp, (8,1) | Sites recovered | Exact motif | PWM similarity | Test AUROC | Time |
| --- | --- | --- | --- | --- | --- |
| Median string | 0.98 | 3/3 | 1.00 | 0.93 | 5.3 s |
| EM | 0.98 | 3/3 | 1.00 | 0.89 | 1.4 s |
| Gibbs | 1.00 | 3/3 | 1.00 | 0.93 | 3.1 s |
| CNN | 0.08 (chance) | 0/3 | 0.32 | 0.50 | 0.1 s |

All three classical methods also pass the work plan's negative control.
On sequences with nothing planted, each reports a less informative motif:

| Method | No motif planted (bits) | Motif planted (bits) |
| --- | --- | --- |
| Median string | 5.8 | 7.3 |
| EM | 7.7 | 9.7 |
| Gibbs | 5.4 | 7.3 |

![Sites recovered per sweep](../results/figures/planted_site_recovery.png)
![Motif similarity per sweep](../results/figures/planted_pwm_similarity.png)

### How much data the CNN needs (d = 1)

| Sequences | CNN PWM similarity | CNN exact motif | CNN test AUROC | Classical test AUROC |
| --- | --- | --- | --- | --- |
| 20 | 0.32 | 0/3 | 0.50 | 0.89–0.93 |
| 100 | 0.42 | 0/3 | 0.51 | 0.93 |
| 250 | 0.56 | 1/3 | 0.64 | 0.93 |
| 1,000 | 1.00 | 2/3 | 0.90 | 0.93 |
| 2,500 | 1.00 | 3/3 | 0.92 | 0.93 |

Why: a classical method is told what a motif is, a short word repeated
across sequences, and only has to find it. The CNN has to learn that from
labelled examples. With 16 training sequences it has nothing to learn from.

## 2. How do the methods compare in accuracy, and at what cost?

### Latency vs accuracy, planted data (d = 1, one CPU thread each)

| Sequences | Median string | EM | Gibbs | CNN |
| --- | --- | --- | --- | --- |
| 20 | 6.0 s ✓ | **1.2 s ✓** | 3.1 s ✓ | 3.0 s ✗ |
| 100 | 25 s ✓ | **3.2 s ✓** | 15 s ✓ | 2.9 s ✗ |
| 250 | 60 s ✓ | **6.8 s ✓** | 36 s ✓ | 4.7 s ✗ |
| 1,000 | 244 s ✓ | 22 s ✓ | 129 s ✓ | **12 s ✓** |
| 2,500 | 579 s ✓ | 48 s ✓ | 304 s ✓ | **27 s ✓** |

✓ = exact motif found in most runs; ✗ = not found. Bold = fastest method
that succeeds.

![Runtime vs data](../results/figures/planted_runtime_vs_sequences.png)
![Every run: time vs accuracy](../results/figures/planted_latency_vs_accuracy.png)

**How each cost grows (from the slopes above):**
- **Median string**: O(4^k × n × L × k). Linear in data, exponential in
  motif length. At k = 8 there are 65,536 candidate words. At CTCF's
  k = 15 there would be about 10^9, so on real data we could only run it
  at k = 8.
- **EM**: O(iterations × restarts × n × L × k). Linear in data. It is
  10–20× faster than median string here because the starting words are
  screened once and only the best 20 run to convergence.
- **Gibbs**: O(passes × restarts × n × L × k), with a Python loop over
  sequences. Linear, but with a large constant.
- **CNN**: O(epochs × n × L × filters × width). Roughly flat for small n,
  where early stopping ends training quickly, then linear. Per sequence it
  is the cheapest, because the work is batched matrix arithmetic.

**Latency of using a found motif** (scoring new sequences) is not a
differentiator. A PWM scan costs 0.01–0.04 s per 1,000 sequences and the
CNN 0.02–0.04 s per 1,000 on one thread, so every method scores tens of
thousands of sequences per second.

### Real data

| CTCF (test: 4,741 peaks + 4,741 shuffles) | Motif found | Similarity to JASPAR MA0139.2 | Test AUROC | Central enrichment | Discovery time |
| --- | --- | --- | --- | --- | --- |
| JASPAR MA0139.2 (reference) | `GCCACCAGGGGGCGC` | 1.000 | 0.902 | 3.06× | – |
| Median string (k = 8 only) | `CAGGGGGC` | 0.944 | 0.635 | 2.29× | 54 s |
| EM (k = 15) | `GCCACCAGGTGGCGC` | 0.903 | 0.836 | 2.93× | **12 s** |
| Gibbs (k = 15) | `CGCCACCTGGTGGCG` | 0.895 | 0.836 | 2.91× | 60 s |
| CNN, filter picked by information | `CCACTAGGGGGCACT` | 0.981 | 0.900 | 3.06× | 82 s* |
| **CNN network** | – | – | **0.970** | – | 82 s* |
| CNN untrained (floor) | – | 0.607 best of 32 | 0.497 | 1.73× | – |

| GATA1 (test: 1,119 peaks + 1,119 shuffles) | Motif found | Similarity to MA0035.5 / MA0036.4 | Test AUROC | Central enrichment | Discovery time |
| --- | --- | --- | --- | --- | --- |
| JASPAR MA0035.5 (GATA1) | `CTAATCT` | 1.000 / 0.871 | 0.788 | 1.87× | – |
| JASPAR MA0036.4 (GATA2) | `CTTATCT` | 0.871 / 1.000 | 0.880 | 1.96× | – |
| Median string | `CAGATAAG` | 0.863 / 0.999 | 0.848 | 1.90× | 56 s |
| EM | `CTGATAAG` | 0.651 / 0.799 | 0.803 | 1.81× | **14 s** |
| Gibbs | `CTGATAAG` | 0.663 / 0.816 | 0.805 | 1.81× | 63 s |
| CNN, filter picked by information | `TCTTATCT` | 0.865 / 0.999 | 0.882 | 2.00× | 34 s* |
| **CNN network** | – | – | **0.960** | – | 34 s* |
| CNN untrained (floor) | – | 0.293 / 0.501 | 0.484 | 0.99× | – |

\* CNN times are training on 8 CPU threads over 50,585 / 12,650 peaks; the
classical times are one thread over 500 peaks. **They are not
like-for-like**, and the report should say so. Section 2's planted table is
the fair runtime comparison.

![Real-data AUROC](../results/figures/real_data_test_auroc.png)

What the real-data results show:

- **Every method found the right factor.** The consensus strings speak
  for themselves: EM's `GCCACCAGGTGGCGC` differs from JASPAR's
  `GCCACCAGGGGGCGC` at one position. Median string's `CAGATAAG` is the reverse complement of GATA's
  `CTTATCTG`.
- **The motifs sit where the protein binds.** Their best matches fall
  within ±25 bp of the peak summit 1.8–3× more often than chance. For an
  untrained filter the figure is 1.0×.
- **The GATA1 data matches GATA2's matrix better than GATA1's.** JASPAR's
  GATA1 matrix (MA0035.5) separates the peaks less well (0.788) than
  GATA2's (0.880). Our methods all converge on the `CTTATCT` form, matching
  GATA2's matrix at similarity 0.80–0.999. This is the same issue the data
  README flagged, now confirmed by the motifs we discovered.
- **The CNN network beats any single PWM by 0.07–0.08 AUROC.** Its best
  filter alone (0.90 / 0.88) only matches JASPAR's PWM, so the extra
  accuracy comes from combining 32 filters. Likely sources are partner
  motifs (e.g. GATA1::TAL1, MA0140.3), several weak sites per peak, and
  flanking preferences. **This is a hypothesis we have not tested.** The
  test would be to compare the other 31 filters with all of JASPAR.
- **The cheapest discovered motif is EM's.** It took 12 s and reached
  0.836 AUROC on CTCF, 93% of JASPAR's 0.902.

## 3. How do noise and sequence variation affect discovery?

| Change from base | Median string | EM | Gibbs | What happens |
| --- | --- | --- | --- | --- |
| d 0 → 1 | 1.00 → 0.98 | 1.00 → 0.98 | 1.00 → 1.00 | Still easy |
| d 1 → 2 (n = 20) | 0.98 → 0.07 | 0.98 → 0.08 | 1.00 → 0.10 | **Cliff: every method fails** |
| d = 2, n 20 → 100 | 0.07 → 0.67 | 0.08 → 0.31 | 0.10 → 0.27 | More data rescues it; median string first (n ≥ 50) |
| Copies in 75% of sequences | 0.98 | 0.91 | 0.89 | Robust; precision falls to ~0.7 |
| Copies in 50% / 25% | 0.40 / 0.20 | 0.40 / 0.20 | 0.30 / 0.20 | Collapse (1 of 3 seeds succeeds at 50%) |
| Length 200 → 800 bp | 0.98 → 0.83 | 0.98 → 0.80 | 1.00 → 0.07 | Graceful, except Gibbs |
| Copies on both strands | 0.53 | 0.55 | 0.53 | Motif still exact; half the sites missed |

Why each effect happens:

- **The d = 2 cliff is about information, not the algorithms.**
  - An 8-mer has 277 words within 2 substitutions of it, out of 65,536.
  - Each 200-bp sequence has 193 windows, so it contains about 0.8 chance
    near-copies on top of the planted one.
  - With 20 sequences, a wrong word can fit the data as well as the real
    motif. Median string fails too, even though it checks every word.
- **The ~70% ceiling at d = 2** has the same cause. Scanning with the
  *true* planted motif finds the planted copy in only 69–71% of sequences;
  the rest contain a decoy that fits equally well. Median string and EM
  reach 0.66 at 250–1,000 sequences, which is the ceiling. The test AUROC
  ceiling in that regime is 0.62.
- **Partial occupancy.** All three methods assume exactly one site per
  sequence (the "OOPS" model), so they must report a site even in empty
  sequences. Nucleotide precision therefore equals roughly the share of
  sequences that carry a copy: 0.67–0.73 at 75%. MEME's "ZOOPS" model
  removes this assumption and is the natural extension.
- **Both strands.** Our classical implementations search the forward
  strand only. They still recover the exact motif from the forward half of
  the copies, but miss the reverse-strand sites (recovery 0.53–0.55).
  Scanning both strands is a small change and the biggest easy gain
  available.

![AUROC per sweep](../results/figures/planted_test_auroc.png)

## 4. Can known motifs be found in real data?

Yes. All four methods recovered CTCF and GATA motifs from real peaks
without being told what to look for. Section 2 gives the evidence:
consensus strings, similarity to JASPAR, classification of held-out
chromosomes, and enrichment at the summit. The CNN does it best, but only
with tens of thousands of training peaks. EM does it well from 500 peaks
in 12 seconds.

## The untrained-network floor (trap 4)

Picking "the filter most like the answer" flatters a CNN:

| | Best-of-32 similarity, trained | Same, untrained | Test AUROC, trained | Untrained |
| --- | --- | --- | --- | --- |
| CTCF | 0.986 | 0.607 | 0.970 | 0.497 |
| GATA1 | 0.999 | 0.501 | 0.960 | 0.484 |
| Planted, 20 seqs | 0.63 | 0.63 | 0.50 | 0.50 |
| Planted, 2,500 seqs | 1.00 | 0.68 | 0.92 | 0.50 |

A random network already reaches 0.5–0.7 similarity "by luck". Every CNN
motif number in the final report must sit next to this floor. The
headline CNN motif in this report is therefore the filter chosen *without*
the answer (highest information content). It still matches JASPAR at 0.98
and 0.999.

## What went wrong or is weak (say it before a grader does)

1. **Gibbs reports shifted or unconverged sites.**
   - At d = 2 with 250–1,000 sequences its motif is right (similarity
     0.96–0.99), but it recovers only 30% of sites.
   - In one of the two runs inspected by hand it had converged to the motif
     shifted by one base (`CAATTGGC` for `GCAATTGG`). Lawrence et al.'s
     phase-shift move exists for exactly this. In the other its motif was
     exact, but the sites it sampled last were not the best-scoring ones.
   - At 800 bp it fails outright (0.07): 100 passes are not enough when
     each sequence has 793 positions (trap 2).
   - Re-reading Gibbs's sites with its own final motif raises recovery from
     0.30 to 0.37–0.45 in those two runs (250 sequences), still below EM.
   - These are known, fixable weaknesses of our implementation, not of
     Gibbs sampling. We report them rather than retune after seeing the
     results.
2. **The CNN's reported site positions are weak even when its motif is
   right.** At 2,500 sequences its site recovery is 0.37, despite a
   perfect motif. The filter is trained on both strands and fires on
   either orientation, but site recovery credits only one constant offset.
   Treat CNN site recovery as a lower bound.
3. **Median string on CTCF was run at k = 8, not 15.** 4^15 is out of
   reach, so it found half the motif and scored only 0.635 AUROC. This
   limitation is the result, not a bug.
4. **Real-data runtimes are not like-for-like** (8 threads vs 1; 50k vs
   500 peaks). The planted sweep is the fair runtime comparison.
5. **There is one CNN seed per real dataset.** Planted results have 3
   seeds each. The real-data CNN numbers are a single run, so add 2 more
   seeds for an error bar (about 3 min on CPU).
6. **We have no MEME/STREME baseline yet** (work plan step 6). It would
   show whether our EM matches the reference implementation.

## Metrics: what we report and what to add

Already measured (definitions in [`experiments.md`](experiments.md)):

| Category | Metrics |
| --- | --- |
| Site-level accuracy | Site recovery rate (offset-tolerant) |
| Nucleotide-level accuracy | Sensitivity, precision |
| Motif accuracy | Exact consensus, PWM similarity (Tomtom-style), information content |
| Classification | Test AUROC: PWM scan for every method, network for the CNN |
| Biology | Central enrichment around the summit |
| Cost | Discovery time, scan time per 1,000 sequences, epochs to stop |
| Controls | Untrained-CNN floor, negative control (nothing planted), the ~70% ceiling at d = 2 |
| Stability | Mean ± sd over 3 seeds per condition |

Worth adding for the final report, cheapest first:

1. **auPRC** alongside AUROC. It barely matters at 1:1 classes, but graders
   expect it in genomics.
2. **Sequence logos** of each method's CTCF and GATA motifs next to
   JASPAR's. This is the single most persuasive figure (`logomaker` draws
   them from our `.npy` PWMs).
3. **Learning curves** from `results/cnn/*/history.json`: train and valid
   loss, and AUROC per epoch.
4. **Both-strand classical search**, rerun on the reverse-strand sweep.
5. **Seed variance on the real-data CNN** (3 seeds).
6. **Peak memory** per method (`tracemalloc` / `torch.cuda.max_memory_allocated`),
   if the report discusses scaling.
7. **MEME and STREME** on the same 500 peaks, scored by the same code.
8. **Tomtom p-values** against all of JASPAR, to name the CNN's other filters.

## Reproducing

```bash
python scripts/run_planted_experiments.py                                   # ~9 min, 10 workers
python scripts/run_planted_experiments.py --sweeps sequence_count_easy \
    --out results/experiments/planted_runs_data_size.csv                    # ~15 min (n up to 2500)
python scripts/train_cnn.py --dataset GATA1_K562                            # ~1 min
python scripts/train_cnn.py --dataset CTCF_K562                             # ~2 min
python scripts/run_real_data_experiments.py                                 # ~5 min
python scripts/summarise_experiments.py                                     # tables + figures
```

Hardware for these numbers: AMD Ryzen desktop CPU (32 logical cores), Windows 11,
Python 3.13, NumPy 2.5.3, PyTorch 2.15 (CPU). No GPU was used.
