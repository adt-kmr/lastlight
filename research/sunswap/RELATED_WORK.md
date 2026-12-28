# What has been done before

Searched on 28 December 2026. This was a targeted search across a few dozen results, not a systematic review. "We found no example" means only that. Repeat the search before submission. Entries are in [references.bib](references.bib).

## Predicting sunsets

- **Pierson (Stanford)** measured sunset interest from posting activity in ten US cities, released the city-day labels this project uses, and tested the SunsetWx forecast against them. The labels measure posting, not sky quality.
- **Patents** (for example US 10,459,119) describe scoring sunset vibrancy from forecast cloud density, cloud height and the direction of sunlight. They give no validated accuracy.
- **This repository** trained boosted trees on Stanford labels, tested camera colour and replayed satellite scans. Clouds towards the sun helped on the Stanford labels, yet in the satellite study the reversed-direction control did as well or better. That contradiction motivated this work.
- **Twilight optics** is well studied with radiative transfer, including ozone, aerosols and volcanic sunsets. We found no machine-learning benchmark tied to it.

We found no peer-reviewed learned model of sunset quality validated on independent ratings.

## Solar irradiance

- **SPIN** and **Omnivision** (Paletta et al.) warp sky and satellite images to polar coordinates, so rotation becomes a shift. They use the symmetry to improve forecasts. They do not ask whether a model uses the sun's direction for the right reason, and they do not test across the swap.
- **Satellite retrieval** work corrects for parallax and for cloud shadows displaced along the sun's azimuth. Our slant-path baseline is the same geometry reduced to a few parameters.

## Symmetry in machine learning

- **Equivariant networks** (Cohen and Welling), **learned canonicalization** (Kaba et al.) and **approximate equivariance** (Wang et al., Finzi et al., Manolache et al.) build in or relax symmetry.
- **Kaba and Ravanbakhsh** and **Lawrence et al. (2025)** study tasks that need symmetry to be broken. Here the sun breaks it.
- **Chiu, Sharp and Bloem-Reddy** give finite-sample tests of conditional symmetry. **Lawrence et al. (2026)** measure how far a dataset departs from symmetry, and show the bias can be tied to labels. This is the closest work. Both diagnose a dataset under a chosen group. We use an event in nature that moves one source of asymmetry (the sun) and leaves the other (the weather) in place, which separates two causes that such measures combine.

## Shortcuts and distribution shift

- **Geirhos et al.** define shortcut learning. **WILDS** and **DomainBed** show that in-distribution scores can mislead. **Group DRO** and **IRM** need environments in which the shortcut varies. Our training stations do not supply that, since the sun sets in the west at all of them, and group DRO fails here for that reason.
- **Negative controls** (Lipsitch et al.) come from epidemiology. The anti-solar direction is a negative-control exposure. The swap removes the bias this control has by itself.

## What we think is new

1. The sunrise-sunset swap as a natural experiment for testing whether a learned model uses a direction-specific mechanism.
2. A swap difference-in-differences that separates the sun's direction from the prevailing weather side, checked against known truth.
3. A public-data benchmark with a physical label, 19,706 events and a shift that ordinary validation cannot reveal.

The network parts are not new. Do not claim them as a contribution.
