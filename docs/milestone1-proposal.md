# CS 4223 Milestone 1: Team Formation and Project Proposal

**Group number.** 17

**Team name.** \[optional\]

**Member names.** Bryan Palomo, Dominic Miller

**Team-size justification.** Not applicable: two members.

## Tentative project topic

**Option C: Motif Discovery.** We will implement three motif-finding algorithms from the course, median string search, expectation-maximization and Gibbs sampling, and compare them against a convolutional neural network whose first-layer filters are converted back into position weight matrices.

Simulated sequences with planted (k, d)-motifs give exact ground truth, so we can measure accuracy as the number of sequences, the mutation rate and the motif length vary. We will then run the same methods on real ChIP-seq peaks for CTCF and GATA1, scoring the recovered motifs against JASPAR reference matrices.

The question we expect to answer: at what data size does the neural network overtake the classical algorithms, and does the same ordering hold on real data?
