# Docs

CS 4223 final project, group 17 — Bryan Palomo, Dominic Miller.
Option C: Motif Discovery.

| File | What it is |
| --- | --- |
| `project-requirements.md` | What the course asks for: deliverables, weighting, dates |
| `milestone1-proposal.md` | Milestone 1, submitted Nov 11 |
| `milestone2-feasibility.md` | Milestone 2, submitted Nov 18 |
| `milestone2-feasibility.docx` | The version that was handed in |
| `milestone2-feasibility.pdf` | Same, as PDF |
| `work-plan.md` | **Start here.** Shared conventions, who builds what, acceptance checks, known traps |
| `method-notes.md` | Algorithm definitions, evaluation measures, references |

## Where the project stands

Done: data acquisition. Downloads run on Nov 24; CTCF and GATA1 (K562)
peaks are in `data/processed/` as chromosome-split train/valid/test sets.
See the top-level README for accessions and the sanity check.

Not yet done: the planted-motif generator, the three classical methods, the network,
negatives, the evaluation code, the notebook, the video.

## Next three things

1. Build the planted-motif generator and the evaluation code. Everything else is scored
   by them.
2. Classical methods and network in parallel, each checked against a
   planted motif before it touches real data.
3. Real-data runs: CTCF first, then GATA1 (score against MA0036.4 as well
   as MA0035.5; see the README).

Dates and ownership are in `work-plan.md`; the deadline table is in
`project-requirements.md`.
