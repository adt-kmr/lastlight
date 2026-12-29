# The Sun Swaps Sides: A Natural Experiment for Direction Shortcuts in Learned Weather Models

*This was the outline. The full draft is now in the ICML 2027 template: [PDF](paper/main.pdf), [source](paper/main.tex). Edit that one. The submission checklist below still applies.*

After changing results or text, run `python -B research/sunswap/paper/build.py` from the repository root. It rebuilds the tables, checks each decimal in the text against `results/`, and writes a flat copy for Overleaf to `local-data/sunswap/paper/paper-source.zip`. The number check shows that a value exists in the results, not that the sentence around it is right.

## Abstract

Models of physical systems often receive a direction that matters, such as the position of the sun. High held-out accuracy does not show that a model uses it correctly, because the direction can coincide with a spurious one. At mid-latitude sunsets, the sun lies on the side from which weather usually arrives. We use a natural experiment to separate the two: at sunrise the sun changes sides and the prevailing weather does not. We build a public benchmark of 24,630 sunrises and sunsets at seven radiation stations, pairing one-minute solar measurements with 3 km cloud fields. On sunrises, a small north-up network falls from 0.866 AUC when trained on sunrises to 0.794 when trained on sunsets, and performs best when the weather is turned about half a circle. Group-robust training over stations does not help. The effect replicates on a second unseen year and in five larger backbones, including ImageNet and DINOv2 pretraining: north-up versions always lose more than sun-relative ones, although ordinary validation prefers north-up inputs every time. Supplying the sun's direction at every pixel does not reliably remove the gap. A ten-parameter slant-path model loses nothing and is not measurably worse than the sun-relative networks. We give a swap difference-in-differences that separates directional signal from prevailing-side bias, validate it on simulated labels, and show it is only valid with an equivariant probe. An orbit-decomposed network with a placebo-contrastive loss, our proposed remedy, gives no gain. The benchmark offers a shift that standard validation cannot detect and whose cause is known.

## 1. Introduction

- Problem: a right answer for the wrong reason, when cause and shortcut share a direction.
- Observation: they come apart twice a day.
- Contributions: (1) the swap as a natural experiment, (2) an audit with a stated assumption and a known failure mode, (3) a benchmark with a physical label, (4) evidence across six networks that ordinary validation prefers the inputs that fail, with a reported negative result for our own method.

## 2. Related work

Condense [RELATED_WORK.md](RELATED_WORK.md). Position against Lawrence et al. (2026) and Chiu et al. (2025) first. They are the closest.

## 3. The swap

Setup, Propositions 1 to 3 from [THEORY.md](THEORY.md), and the equivariant-probe condition. Say plainly that the proofs are elementary. Proposition 4 can go to the appendix with OCN.

## 4. Benchmark

Data, label, splits and exclusions from [RESEARCH.md](RESEARCH.md). State that the protocol was committed before the labels were downloaded, and list the amendments.

## 5. Experiments

1. Known-truth control. Figure `known-truth`.
2. Main swap result. Figure `swap-all` and the full table.
3. Tuning curves. Figure `tuning-all`.
4. Unseen stations. Figure `swap-held`.
5. Larger and pretrained backbones on 2025, with the replication. Figure `architectures` and [ARCHITECTURES.md](ARCHITECTURES.md). Report the ConvNeXt miss (p = .053) and the claims that did not repeat.
6. Remedies, including those that failed.
7. Transfer to sunset-posting labels, reported as not established.

## 6. Limitations

Use the lists in [RESEARCH.md](RESEARCH.md#limits) and [ARCHITECTURES.md](ARCHITECTURES.md#limits). Do not shorten it to the easy ones.

## Impact statement (required)

Better tests of directional reasoning may prevent failures in solar energy forecasting and other physical models. The data are public instrument and weather records with no personal information. The posting labels are city-level aggregates. A model passing this test is not thereby safe to deploy.

## AI disclosure statement (required)

*ICML 2027 requires this in every submission. It does not have to name a product, but it must be accurate. Edit it to match what you did.*

> Generative AI tools were used substantially in this work: to propose the research question and experimental design, search and summarize related literature, write and run the experimental code, analyze results, produce figures, state and prove the propositions, and draft the manuscript. Hypotheses were committed to version control before labels were downloaded. Headline metrics were recomputed with an independent implementation, and bibliographic records were checked against arXiv or Crossref where marked. [Authors: describe your own verification of the code, proofs, citations and claims here.] The authors take full responsibility for the content.

## Before submitting

- **Deadlines (AoE):** abstract 14 January 2027, paper 22 January 2027. The author list locks at the abstract deadline. Create OpenReview accounts by 31 December 2026, since activation can take two weeks. There is a $20 fee. Check the [call](https://icml.cc/Conferences/2027/CallForPapers).
- **Anonymity:** the review is double-blind. Submit an anonymized code archive, not a link to a personal repository.
- **Authorship:** agree credit with the owner of the original project, whose work this builds on.
- **Strengthen, most valuable first:** (1) stations outside the US, especially in monsoon climates, (2) a second domain with the same structure, (3) other low-sun elevations, (4) a pretrained weather model, (5) more seeds and intervals that include retraining.
- Repeat the literature search and check entries marked CHECK in `references.bib`.
