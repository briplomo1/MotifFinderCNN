# Method notes

Definitions and algorithm sketches, kept here so both of us work from the
same statements. Useful for the individual defense on Dec 7.

## Representing a motif

A **position weight matrix (PWM)** is a 4 × k table giving the probability
of each base at each position of the motif. Counts make a position
frequency matrix; normalized, a PWM.

**Pseudocounts matter.** Without them a base absent from a column gets
probability zero, the log-odds score becomes −∞, and both EM and Gibbs
can never recover from a bad start. Add 1 (Laplace) when building from
few sites; a smaller value, around 0.25, when the matrix should be
allowed to sharpen.

**Information content** per column is `2 − H`, where
`H = −Σ p log2 p`. Uniform gives 0 bits, a fixed base 2 bits. Summed over
columns it predicts how often the motif appears by chance: roughly once
every `2^IC` bases.

**Log-odds score** of a base is `log(p_motif / p_background)`. The score
of a window is the sum over its positions, which is what makes the search
additive and therefore tractable.

## Median string search

Try all 4^k words. For each, compute `TotalDistance` = the sum over
sequences of the smallest Hamming distance from the word to any k-mer in
that sequence. Keep the minimum.

Exhaustive, so it cannot miss the best word. Cost is `O(4^k · N · k)`,
which is why it is capped around k = 10 in practice. Worth running at
small k precisely because it is a guaranteed answer to compare the
heuristics against.

## Expectation-maximization

A two-component model: each sequence contains exactly one motif
occurrence; every other position comes from the background.

- **E-step.** `Z[i, j] = P(the motif in sequence i starts at j)`. Only the
  k motif positions differ from background, so the log-odds scan gives the
  unnormalized log posterior; softmax across positions gives Z.
- **M-step.** Re-estimate the PWM as Z-weighted base counts.

Deterministic, fast, and prone to local optima. Seed each restart from a
real k-mer (see trap 1 in the work plan).

## Gibbs sampling

Same alternation, one change: hold out one sequence, rebuild the PWM from
the sites of the others, score every window of the held-out sequence, then
**sample** a start position in proportion to that score rather than taking
the best.

The sampling is the whole point. It lets the chain leave a configuration
that EM would be stuck in. Track the best-scoring configuration seen, not
the final one.

## Convolutional network

A `Conv1d` filter of width w over one-hot DNA computes, at each position,
`Σ_j Σ_b W[b, j] · x[b, pos+j]` — the same arithmetic as a PWM log-odds
scan, with the filter weights playing the role of the log-odds matrix.
That equivalence is why a trained filter can be read back out as a motif,
and it is the link that makes the comparison in this project meaningful
rather than cosmetic.

**Pooling width matters.** Global max pooling over the whole sequence lets
a filter specialize on a fragment of the motif and still win, so filters
often learn partial motifs. A narrower pooling window pushes them toward
whole motifs. Treat it as an experimental variable, not a default.

**Negatives decide what is learned.** Shuffle real sequences while
preserving dinucleotide frequencies, so the network cannot separate the
classes on base composition. Random genomic background makes the task look
easier than it is; report both if time allows.

## Evaluation

- **Site level.** Fraction of planted sites recovered, allowing a constant
  offset.
- **Nucleotide level.** Overlap in bases between predicted and planted
  intervals, as sensitivity and precision (Tompa et al.).
- **Motif level.** Best correlation between the recovered PWM and the
  reference across all ungapped offsets and both strands — the comparison
  Tomtom makes.
- **Classification.** Area under the ROC curve on held-out sequences, for
  the network and for PWM scanning alike, so the two are on one scale.
- **Floor.** What each measure gives when nothing has been learned.

Split held-out data by whole chromosome. Peaks from the same chromosome
can be near-duplicates, and a random split inflates accuracy.

## References

1. Lawrence CE, et al. Detecting subtle sequence signals: a Gibbs sampling
   strategy for multiple alignment. *Science*, 1993.
2. Bailey TL, Elkan C. Fitting a mixture model by expectation maximization
   to discover motifs in biopolymers. *Proceedings of ISMB*, 1994.
3. Pevzner PA, Sze SH. Combinatorial approaches to finding subtle signals
   in DNA sequences. *Proceedings of ISMB*, 2000. — the planted (k, d)
   challenge, including the hard (15, 4) case.
4. Tompa M, et al. Assessing computational tools for the discovery of
   transcription factor binding sites. *Nature Biotechnology*, 2005.
5. Gupta S, et al. Quantifying similarity between motifs. *Genome
   Biology*, 2007. — Tomtom.
6. Alipanahi B, et al. Predicting the sequence specificities of DNA- and
   RNA-binding proteins by deep learning. *Nature Biotechnology*, 2015. —
   DeepBind.
7. Koo PK, Eddy SR. Representation learning of genomic sequence motifs
   with convolutional neural networks. *PLOS Computational Biology*, 2019.
   — why pooling width decides whether filters learn whole motifs.

Volume and page numbers to be filled in from the published records before
the final submission.
