# Larger and pretrained models

[First study](RESEARCH.md) · [Protocol, fixed in advance](PROTOCOL_ARCHITECTURES.md)

## In short

- **The shortcut is not a small-model quirk.** In all five larger backbones, three of them pretrained, the north-up version lost more in the swap than the sun-frame version. The original result also held on 2025, a year not used before.
- **Telling the model more clearly where the sun is did not reliably fix it.** A sun-direction channel at every pixel still lost more than the sun-frame in four of five backbones. The fifth, ConvNeXt, narrowly missed (p = .053).
- **Ordinary validation picked a north-up version every time.**
- **Two claims from the first study are weaker than we said.** See [corrections](#corrections-to-the-first-study).

## Setup

Train on 2021–2022, tune on 2023, test on 2025: 2,533 sunsets and 2,391 sunrises at the same seven stations. Hypotheses were pushed before the 2025 labels were downloaded, and settings were frozen before they were scored. Five backbones, three ways of giving the sun's direction, two training events, three seeds: 90 fits.

## Registered tests

"Swap loss" is the AUC lost by training on the other event, averaged over sunrises and sunsets. Intervals are 95%, from 2,000 calendar-week resamples. `p` is Holm-corrected within each column. A2 and A3 are one-sided, A4 two-sided.

**A1, replication: supported.** The original small north-up network loses +.062 [.044, .078] more than sun-frame, p < .001. Weights were unchanged from the first study.

| Backbone | A2: north-up minus sun-frame, swap loss | p | A3: sun map minus sun-frame, swap loss | p | A4: formula minus sun-frame, AUC after swap | p |
|---|---:|---:|---:|---:|---:|---:|
| ResNet-18, ImageNet | +.026 [.018, .035] | 0.003 | +.028 [.017, .038] | 0.003 | +.003 [−.005, .012] | 1.00 |
| ResNet-18, from scratch | +.053 [.038, .068] | 0.003 | +.011 [.003, .018] | 0.013 | −.000 [−.006, .006] | 1.00 |
| ConvNeXt-T, ImageNet | +.016 [.006, .026] | 0.003 | +.008 [−.002, .018] | 0.053 | +.008 [−.001, .017] | 0.29 |
| DINOv2-S, self-supervised | +.017 [.007, .027] | 0.003 | +.010 [.000, .019] | 0.041 | +.008 [−.000, .016] | 0.29 |
| Polar transformer, from scratch | +.038 [.023, .054] | 0.003 | +.035 [.022, .048] | 0.003 | +.004 [−.005, .014] | 1.00 |

- **A2: supported for all five.**
- **A3: supported for four, not established for ConvNeXt.**
- **A4: no difference established for any.** That is not proof they are equal.

## Every model on 2025

| Model | Sunrises: trained on sunrises | trained on sunsets | Sunsets: trained on sunsets | trained on sunrises | Swap loss |
|---|---:|---:|---:|---:|---:|
| Local clouds only | .822 | .822 | .833 | .831 | +.001 |
| Direction-blind | .854 | .843 | .886 | .878 | +.010 |
| Slant-path formula | .846 | .849 | .878 | .877 | −.001 |
| Corridor trees | .855 | .848 | .886 | .881 | +.006 |
| Small north-up | .879 | .790 | .903 | .842 | +.075 |
| Small sun-frame | .853 | .843 | .895 | .878 | +.013 |
| ResNet-18, ImageNet: North-up | .866 | .823 | .894 | .853 | +.042 |
| ResNet-18, ImageNet: North-up + sun map | .877 | .824 | .902 | .868 | +.044 |
| ResNet-18, ImageNet: Sun-frame | .858 | .848 | .894 | .872 | +.016 |
| ResNet-18, from scratch: North-up | .873 | .810 | .903 | .845 | +.060 |
| ResNet-18, from scratch: North-up + sun map | .882 | .857 | .902 | .892 | +.018 |
| ResNet-18, from scratch: Sun-frame | .853 | .845 | .887 | .881 | +.007 |
| ConvNeXt-T, ImageNet: North-up | .876 | .829 | .903 | .856 | +.047 |
| ConvNeXt-T, ImageNet: North-up + sun map | .889 | .839 | .907 | .878 | +.039 |
| ConvNeXt-T, ImageNet: Sun-frame | .875 | .847 | .898 | .863 | +.032 |
| DINOv2-S, self-supervised: North-up | .874 | .832 | .897 | .846 | +.046 |
| DINOv2-S, self-supervised: North-up + sun map | .885 | .839 | .907 | .875 | +.039 |
| DINOv2-S, self-supervised: Sun-frame | .871 | .847 | .898 | .863 | +.030 |
| Polar transformer, from scratch: North-up | .874 | .826 | .893 | .850 | +.045 |
| Polar transformer, from scratch: North-up + sun map | .884 | .838 | .904 | .866 | +.042 |
| Polar transformer, from scratch: Sun-frame | .850 | .844 | .883 | .875 | +.007 |

![Backbones](figures/architectures.png)

## Chosen after seeing the results

Exploratory, not corrected, 1,000 resamples.

- **The best model after the swap was north-up.** ResNet-18 from scratch with a sun map averaged .875, ahead of the slant-path formula by +.012 [.002, .021] and of its own sun-frame version by +.012 [.006, .017]. It is the best of many, so expect it to shrink on new data. Validation would not have found it, since it preferred the plain north-up version of that backbone.
- **A smaller swap loss is not always a better model.** For ConvNeXt and DINOv2, the sun map and sun-frame versions were level after the swap. The map version simply had more to lose, because it scored higher in ordinary testing.
- **Sun-frame is not immune.** The pretrained sun-frame ConvNeXt and DINOv2 lost about .03. Turning the scene removes "west" as a fixed place, but the clouds near the sun are upwind at sunset and downwind at sunrise, and a flexible model can learn that too. We did not test this explanation.
- **The backwards tuning curve repeats in most backbones.** Trained on sunsets and tested at sunrise, the plain north-up versions of ResNet, ConvNeXt and DINOv2 scored best with the weather turned 180 to 210 degrees while the sun input stayed fixed. The polar transformer's curve did not show this clearly.

## Corrections to the first study

| First study, 2024 | On 2025 |
|---|---|
| The formula beat sun-frame after the swap by .011 [.004, .017] | +.002 [−.005, .009]. **Not repeated** |
| Simple physics transfers best | It still loses nothing in the swap (−.001), but a ResNet with a sun map scored higher |
| Sunset-trained north-up is worse at sunrise than local clouds alone | True again for the small network (−.032). **Not for the larger backbones**, which are about level with it |

The formula and ranking claims were labelled exploratory at the time. This is why.

## Limits

- Same seven US stations. A new year tests time, not place.
- Two learning rates and one tuning seed per version. More tuning could change the rankings between backbones.
- No pretrained weather model was tested. The public ones need inputs this benchmark lacks.
- Images start from photo-trained weights, which may suit cloud maps poorly.
- Intervals hold the fitted models fixed and cover three seeds only.
- 2025 is now used. Further tuning needs new test data.

## Checks

Three finished models were refitted and matched their saved predictions exactly, after one training run hit a GPU driver fault. Headline AUCs agree with scikit-learn. Tests cover cloud positions at all seven stations, the direction of every rotation, and the faster AUC code.

## Reproduce

Needs the first study's data and final fits. Training took about two hours on a laptop RTX 4070.

```powershell
$py = ".\local-data\sunswap-env\Scripts\python.exe"
& $py -B -m unittest research.sunswap.test_arch
& $py -B -m research.sunswap.arch table
& $py -B -m research.sunswap.arch tune
& $py -B -m research.sunswap.fetch radiation --years 2025
& $py -B -m research.sunswap.fetch clouds --years 2025 --limit 32
& $py -B -m research.sunswap.arch table
& $py -B -m research.sunswap.arch final
& $py -B -m research.sunswap.arch_evaluate
& $py -B -m research.sunswap.arch_explore
```
