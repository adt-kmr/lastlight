# SunSwap protocol

Written before any radiation label was downloaded. Amendments go at the end with a reason. They never replace this text.

## Question

A model that predicts something about the sunset from clouds can use the light path (clouds towards the sun) or a shortcut (clouds on the side weather usually comes from). At sunset in mid-latitudes both lie to the west, so held-out sunsets cannot tell them apart. At sunrise the sun moves to the east and the prevailing weather does not. We use that swap as a natural experiment.

## Data

- **Label.** NOAA SURFRAD one-minute direct normal irradiance at seven US stations, 2021–2024. An event is a sunrise or a sunset. Its window is every minute with apparent solar elevation between 3 and 5 degrees. `y = 1` if mean direct normal irradiance over good-quality minutes exceeds 120 W/m2, the WMO sunshine threshold. Require 80% of the window's minutes.
- **Input.** HRRR analysis low, middle and high cloud cover at the whole hour nearest the 4 degree crossing. Resample onto 36 azimuths x 24 radii (8 km steps to 192 km) around the station.
- **Exclusions fixed now.** Drop a station and event type if fewer than 5% or more than 95% of its 2021–2022 labels are positive, because the horizon or the site then decides the label. Drop events with missing clouds. Report all counts.
- **Split.** Train 2021–2022, tune and stop early on 2023, test 2024. Test labels are read only by `evaluate.py`.

## Models

All learned models share one encoder, optimizer, budget and three seeds.

| Name | Frame | Sees the sun's direction |
|---|---|---|
| `local` | Central cells only | no |
| `orbit` | Rotation-invariant pooling | no |
| `north` | North up, sun azimuth as an input | yes |
| `north_dro` | As `north`, group DRO over stations | yes |
| `north_aug` | As `north`, field and azimuth rotated together at random | yes |
| `sun` | Rotationally equivariant encoder read at the sun's azimuth | yes |
| `ocn` (ours) | As `sun`, split into an orbit part and a zero-orbit-mean directional part, with a placebo-contrastive loss | yes |

A fixed slant-path formula with one fitted height per layer (`ray`) is a physical reference.

## Tests

Train on sunsets, test on sunsets (matched) and sunrises (swapped). Repeat in the reverse direction. Primary metric: AUC per station, averaged with equal weight. Secondary: log loss.

- **H1.** `north` loses more AUC from matched to swapped than `sun` does.
- **H2.** The swap difference-in-differences of sunward minus anti-sunward skill is positive for `sun`.
- **H3.** `ocn` beats `sun` on swapped events at stations left out of training.
- **H4.** On the Stanford sunset-posting labels, scoring a frozen SunSwap model at the true azimuth beats the same model at the anti-solar azimuth.

Intervals use 2,000 paired resamples of whole calendar weeks, shared by all stations. H1–H4 use a Holm correction. A result is reported whichever way it falls.

## Amendments

1. **28 December 2026, before any 2024 label was read.** Added `corridor`, the boosted-tree model on near and far sunward cloud cover used elsewhere in this project, as a baseline. Added two ablations of `ocn`: `sun_pc` (placebo loss without the split) and `ocn_nopc` (split without the loss). Added a control with simulated labels (`synthetic.py`). Batch size is 256 and the learning rate 0.002. H1 to H4 are unchanged.
2. **Seen before training.** While checking the pipeline we looked at raw 2021 sector correlations for four stations. Boulder sunsets behaved differently, plausibly because mountains cover part of its western horizon. The exclusion rule was not changed.
3. **28 December 2026, after looking at 2023 and before any 2024 label was read.** Development results, three seeds, mean AUC on swapped events:
   - `ocn` did not beat `sun` (difference -0.001). `sun` did not beat the direction-blind `orbit` (-0.001).
   - We tried averaging each scene with its mirror image, because a light path has no handedness. `sun_m` gained 0.001, `orbit_m` nothing, and `ocn_m` lost 0.005. These variants are dropped.
   - H3 stays as registered. We expect it to fail and will report it.
   - The known-truth control showed that the difference-in-differences recovers the label's direction only when the probe is equivariant. With a north-up probe, turning the weather also moves the west, so a west-only label looks like a sun effect. H2 uses `sun`, which is equivariant. North-up models are judged by the swap itself.
   - Added a remedy check: `north`, `sun` and `orbit` trained on an equal-sized mix of both events.
   - Station-held-out runs cover `corridor`, `local`, `orbit`, `ray`, `north`, `north_aug`, `sun` and `ocn` to limit compute.
   - The first development pass used one seed and 200 resamples.
