# Presentation script: Bryan's part (slides 20–27)

About 525 words, roughly 3.6 minutes at a normal speaking pace (145 words/min). The same text is in each slide's speaker notes.

## Slide 20: Two kinds of data (~38 s)

Dominic covered the three classical methods. I'll cover our data, the neural network, and what we found when we put all four side by side. We used two kinds of data. Simulated sequences, where we hide an 8-letter motif with a set number of letters changed, so every answer is known, and we make the problem harder one setting at a time. And real ChIP-seq peaks from ENCODE for CTCF and GATA1, split by chromosome so the test chromosomes are never seen in training. JASPAR's curated matrices are the reference answer.

## Slide 21: The neural network approach (~34 s)

The network never sees the answer. We train it on a yes-or-no question: is this a real peak, or the same peak scrambled? The scramble keeps every pair of neighbouring bases, so GC content is identical and only the motif differs. It has one convolution layer of 32 filters. A filter sliding over DNA does the same arithmetic as a log-odds scan, so trained filters become motif detectors. We turn each filter back into a matrix and score it like every other method.

## Slide 22: One scorecard for every method (~22 s)

Every method returns the same result, so one scorecard covers all of them: did it find the planted sites, does its matrix match the true one, can it separate held-out peaks from scrambled ones, measured by AUROC, and how long did it take. Every network number is compared to the same network before training.

## Slide 23: Results: simulated data (~31 s)

With 20 simulated sequences, all three classical methods find essentially every planted site. The network is at chance: it has only 16 training sequences and must learn what a motif is. Changing two letters per copy instead of one is a cliff for every method, even median string. That's a limit of the data: each sequence holds about one chance look-alike as good as the real site, so even the true motif misses about 30 percent.

## Slide 24: Results: data size and speed (~27 s)

How much data does the network need? At 100 sequences it's still at chance. By a thousand it finds the exact motif, about fifty times the data. On the right is time on a log scale. At 2,500 sequences median string takes ten minutes, EM under one, and the network 27 seconds. So with little data use EM; with lots, the network is accurate and fastest.

## Slide 25: Results: real ChIP-seq peaks (~27 s)

On real peaks every method found the right factor without being told. EM recovered CTCF's motif one letter from JASPAR's, in 12 seconds. The network is the best classifier: 0.97 for CTCF and 0.96 for GATA1, above JASPAR's own matrix, the dashed line. Its best single filter only matches JASPAR, so the gain comes from combining filters, likely partner motifs, which we haven't tested yet.

## Slide 26: Conclusions and future work (~32 s)

To sum up: with little data, classical methods win, and EM gives the best speed for its accuracy. Gibbs can lock onto the motif a base or two off; phase-shift moves would fix that. Some failures are limits of the data, not the algorithms. With enough data, the network classifies best and its filters recover the known motifs. Next we'd add both-strand search, a MEME baseline, identify the network's other filters, and run larger sweeps on a GPU.

## Slide 27: References (~5 s)

Our references are listed here. Thank you, we're happy to take questions.
