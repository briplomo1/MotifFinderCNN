# CS 4223 Milestone 2: Feasibility Demonstration

Group 17 · Bryan Palomo, Dominic Miller · Option C: Motif Discovery

## 1. Project summary

**Goal and question.** A *transcription factor* binds a short stretch of DNA to switch genes on or off. No two copies of that stretch are identical, so the pattern, called a *motif*, is a matrix of base frequencies rather than one string. We compare the course's three motif finders with a convolutional neural network, asking **at what data size the network overtakes them, and whether that holds on real data.** Data: simulated sequences with a motif we hide ourselves, so every answer is known, plus real binding regions for CTCF and GATA1 (section 2). Dominic implements the classical methods, Bryan the network; the data acquisition layer is written and tested, which this report demonstrates. Two members, three weeks remaining (section 4).

## 2. Data acquisition

Real data needs three things: where a factor binds, the sequence there, and a record of the right answer. **ENCODE** publishes *ChIP-seq* results, the lab method that finds everywhere a factor binds, reported as regions called *peaks* with their strongest point marked as a *summit*; it supplies peaks for CTCF (long, distinctive motif, our control) and GATA1 (short and variable, the hard case). **UCSC** distributes the reference genome, assembly hg38, since a peak is only coordinates. **JASPAR** is a curated database of motifs from validated binding sites: the answer key.

**Plan.** Neither script hard-codes an identifier. `fetch_jaspar.py` looks a factor up by name and records the accession used. `fetch_encode.py` queries ENCODE for released experiments, takes the peak file marked reproducible across replicates, keeps the strongest peaks, and writes 200-base windows centred on each summit as FASTA. Both save a manifest of what they used.

**Evidence.** These machines cannot reach ENCODE, UCSC or JASPAR, so the downloads have not run. Everything downstream is tested against local files imitating the real formats, and all eleven checks in `tests/test_retrieval.py` pass:

```
PASS  narrowPeak: summit = start + column 10  [summit 1150, start 1000]
PASS  JASPAR: information content in range for CTCF  [17.15 bits]
```

The second matters most: the test matrix gives a 19-base consensus carrying 17 bits, matching the published description of CTCF. Running both scripts where the sites are reachable is this week's first task.

## 3. Methods and preliminary work

**Classical** (Dominic). *Median string search* keeps the word closest to all sequences: exhaustive, but costs 4 raised to the motif length. *Expectation-maximization* alternates between locating occurrences and re-estimating the pattern; fast, but can settle on a wrong answer. *Gibbs sampling* does the same while drawing each position at random in proportion to its score, which lets it escape one.

**Network** (Bryan). A filter sliding along DNA computes the same arithmetic as scoring against a frequency matrix, so each trained filter reads back out as a motif. Negatives come from shuffling real sequences while keeping base-pair composition, so it cannot win on G and C content alone.

**Software.** Python 3.13; NumPy, requests and pyfaidx for retrieval; PyTorch and scikit-learn for the network. Versions pinned in `requirements.txt`; MEME Suite to follow as an outside baseline. The retrieval layer works, eleven checks passing; its core:

```python
start, summit = int(fields[1]), int(fields[9])   # narrowPeak columns
window = {"start": start + summit - 100, "end": start + summit + 100}
```

Both finders are built against simulated data first, so each is checked against a known answer before touching real data.

## 4. Team organization and timeline

Bryan owns the network and the retrieval scripts, Dominic the three classical methods and the simulated generator; the scoring code is shared. We review each other's pull requests before merging and meet Tuesdays and Fridays, which matters because the December 7 defense is individual.

- **Nov 18 to 24.** Downloads and CTCF sequence set; simulated generator; median string and EM; network training loop.
- **Nov 25 to Dec 1.** Gibbs sampler; both halves validated on simulated data; CTCF and GATA1 runs; comparison across data sizes.
- **Dec 2.** Notebook, figures, presentation video.
- **Dec 3 to 7.** Cross-teaching, then the individual defense.

## 5. Feasibility assessment

**Done.** The acquisition layer, every parsing step verified; sources identified, labour divided, both halves under way. **Remaining:** run the downloads, finish both implementations, validate on simulated data, run CTCF and GATA1, add a baseline, assemble the notebook and video.

- *Downloads not yet run.* First task this week; the parsing is already tested, so a problem lands in code we can fix.
- *Two implementations in three weeks.* Both validated on simulated data first, so errors show immediately; scope capped at two factors.
- *The defense is individual.* Pull-request review on every merge, plus cross-teaching in the final week.
