# The sun swaps sides: results

28 December 2026 · [Solution and how to run it](SOLUTION.md) · [Protocol](PROTOCOL.md) · [Related work](RELATED_WORK.md) · [Theory](THEORY.md) · [Paper draft](PAPER.md)

> **Updated 29 December 2026.** A [second study](ARCHITECTURES.md) with larger and pretrained models confirmed the main finding on 2025. It did not repeat the formula's lead over the sun-frame network.

## In short

A cloud model can look excellent on held-out sunsets and still have learned the wrong thing. We trained models to predict whether the low sun shines through the clouds, then tested them when the sun was on the other side of the sky.

- The usual north-up network was the best network in ordinary testing, averaged over both events. When trained on sunsets and tested at sunrise, it was the worst model of all, below one that sees only the clouds overhead.
- At sunrise, that sunset-trained network scored **best when the weather was turned about half a circle**, which puts the west where the east was. It had learned "west".
- A slant-path formula with 10 parameters lost nothing in the swap. Its lead over the sun-frame network on 2024 did not repeat on 2025.
- **Our proposed network did not help.** Neither its loss nor its structure beat a plain sun-frame network.

## The idea

At mid-latitude sunsets, the sun and the incoming weather are both in the west. No number of held-out sunsets can show which one a model uses. At sunrise the sun is in the east and the weather still arrives from the west. That is a natural experiment, repeated daily, and it needs no new data collection.

## Data

| | |
|---|---|
| Label | Mean direct sunlight above 120 W/m2 while the sun is 3 to 5 degrees up. Seven NOAA SURFRAD stations, one-minute data |
| Input | Low, middle and high cloud from the 3 km HRRR analysis, out to 192 km |
| Events | 20,454 scheduled, 727 without enough good minutes, 23 without clouds (these can overlap), **19,706 used**. No site was excluded |
| Split | Train 2021–2022, develop on 2023, test 2024 (2,512 sunsets and 2,310 sunrises) |

This is an analysis of conditions, not a forecast. It tests what models learn, not how far ahead they can see.

## Registered tests

Hypotheses were committed before labels were downloaded, and models were frozen before 2024 was opened. Differences are in AUC, with 95% intervals from 2,000 calendar-week resamples. `p` is one-sided and Holm-corrected across the four.

| | Hypothesis | All stations | Station left out | p | Verdict |
|---|---|---:|---:|---:|---|
| H1 | North-up loses more in the swap than sun-frame | +.051 [.037, .063] | +.039 [.026, .050] | .002 | **Supported** |
| H2 | Real labels depend on the sun's direction | +.028 [.021, .036] | +.027 [.021, .034] | .002 | **Supported** |
| H3 | Our network beats sun-frame at unseen stations after the swap | +.001 [−.001, .004] | −.002 [−.005, .001] | .89 | **Not supported** |
| H4 | The sun's direction helps on Stanford posting labels | +.025 [−.001, .051] | | .058 | **Not established** |

H3 was registered for left-out stations. Its other column is for reference.

## Every model on 2024

AUC averaged over seven stations and three seeds. Each pair of columns uses the same test events and differs only in what the model was trained on, so sunrises being harder does not affect the comparison.

| Model | Sunrises: trained on sunrises | trained on sunsets | Sunsets: trained on sunsets | trained on sunrises |
|---|---:|---:|---:|---:|
| Local clouds only | .831 | .831 | .836 | .836 |
| Direction-blind | .845 | .841 | .877 | .870 |
| **Slant-path formula** | .847 | **.851** | .884 | **.884** |
| Corridor trees (this project's earlier approach) | .852 | .849 | .890 | .881 |
| **North-up** | .866 | **.794** | .889 | **.840** |
| North-up, group DRO | .862 | .798 | .889 | .835 |
| North-up, random rotation | .848 | .839 | .879 | .865 |
| Sun-frame | .843 | .844 | .889 | .870 |
| Sun-frame with placebo loss | .843 | .843 | .890 | .872 |
| Orbit split | .846 | .844 | .888 | .873 |
| Orbit split with placebo loss (ours) | .845 | .842 | .889 | .874 |

![Swap results](figures/swap-all.png)

**It happens everywhere.** Mean AUC lost by crossing events:

| | Bondville | Boulder | Desert Rock | Fort Peck | Goodwin Creek | Penn State | Sioux Falls |
|---|---:|---:|---:|---:|---:|---:|---:|
| North-up | .057 | .079 | .130 | .057 | .054 | .013 | .032 |
| Sun-frame | .011 | .020 | .003 | .016 | .001 | −.001 | .016 |
| Slant path | −.007 | .007 | −.004 | −.002 | −.002 | −.002 | −.001 |

**What did it learn?** Below, the weather is turned under each model, with its sun input unchanged. For sun-frame models that is the same as moving the assumed sun. A model that uses the light path should peak at zero for both events. The north-up model turns upside down.

![Tuning curves](figures/tuning-all.png)

## Checking the audit on known answers

We simulated labels on real clouds. The common check, comparing the sun's direction with the opposite one at sunset, reports a large effect (+.061) even when labels depend only on the west. The swap estimate gives −.006 for the sun and +.067 for the west, which is right. When both matter equally it splits them evenly (.040 and .036).

This works only with a sun-frame probe. With a north-up probe it gave the wrong answer (+.096 for the sun on west-only labels). See [Theory](THEORY.md).

![Known-truth control](figures/known-truth.png)

## Follow-ups chosen after seeing the results

Exploratory, not corrected for multiple tests, 1,000 resamples.

- After the swap, the slant-path formula beat sun-frame by .011 [.004, .017] (not repeated on 2025) and north-up by .050 [.041, .060]. Corridor trees beat sun-frame by .008 [.001, .015].
- In ordinary testing north-up beat sun-frame by .011 [.003, .020]. Normal model selection would have picked the model that fails.
- Training on an equal-sized mix of both events removed the problem. North-up then scored .876 on sunsets and .845 on sunrises, against .887 and .847 for sun-frame.
- The formula placed low cloud at 1.2 km and high cloud at 11.6 km when fitted on sunsets, and at 0.7 and 11.5 km on sunrises. Plausible, but they were not checked against observed heights.

## What did not work

- **Our network (OCN).** The orbit split and placebo-contrastive loss had a tidy derivation and no benefit, in development or in test.
- **Mirror symmetry.** Light paths have no handedness, so we averaged each scene with its reflection. No useful gain in development. Dropped.
- **Group DRO over stations.** No protection, since the sun sets in the west at all of them.
- **Direction is worth less than expected.** After the swap, sun-frame beat a direction-blind network by only .001 [−.004, .006]. The labels do depend on direction, but the neural networks gained little from it. The formula and the trees gained more.

## What this means for Saanjh

- The earlier puzzle, where looking away from the sun scored as well as looking towards it, is what a prevailing-weather effect looks like. A sunset-only reversal test cannot settle it.
- Keep the project's sunward corridor. It transferred well here, unlike a free-form network.
- On the Stanford labels, frozen models reached only .555 to .592 AUC. **Beam sunlight is not sunset beauty.** Nothing here supports changing the public score.

## Limits

- Seven US stations, all mid-latitude. India's monsoon winds could change the west effect and need their own test.
- Weather is an analysis within 30 minutes of the event, not a forecast.
- The difference-in-differences assumes the west effect is equally strong at both events. It may not be.
- Intervals resample weeks with trained models held fixed. They omit retraining variation beyond three seeds.
- H4 did not name one model. We used `sun`, as in H2. Seven others are in `results/results-stanford.json`, and choosing among them would inflate the claim. Its weather is a six-hour mean on a 25 km grid.
- Before training, we looked at raw 2021 correlations for four stations (see the protocol amendments).
- This study tested one small network family. See [larger and pretrained models](ARCHITECTURES.md).
