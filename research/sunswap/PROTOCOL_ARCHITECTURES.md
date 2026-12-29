# Protocol 2: larger and pretrained models

Registered on 29 December 2026, after the [first study](RESEARCH.md) opened 2024 and before any 2025 radiation label was downloaded. Amendments go at the end.

## Why

The first study used one small network family. Two objections follow. A larger or pretrained model might not take the shortcut. And the north-up network received the sun's azimuth as four numbers near the output, which may be too weak a hint to be fair.

## Data

Same seven stations, labels, cloud fields and exclusion rule. Train on 2021–2022 and develop on 2023, as before. **Test on 2025**, which nothing in this project has used. 2024 is not used to choose anything here.

## Backbones

| Name | Start | Input |
|---|---|---|
| `resnet18` | ImageNet | image |
| `resnet18_scratch` | random | image |
| `convnext_tiny` | ImageNet-12k, then 1k | image |
| `dinov2_small` | DINOv2, self-supervised | image |
| `polar_vit` | random | transformer on the polar grid |

Images are 126 pixels across a 384 km disc, with low, middle and high cloud as the three channels. The disc is masked, so rotation reveals nothing through the corners. We test no pretrained weather model, because the public ones need many variables that this benchmark does not include.

## Three ways to give the sun's direction

- `north`: north up, sun azimuth joined to the pooled features.
- `map`: north up, plus an extra input channel holding the cosine of the angle between each location and the sun. Direction is available at every pixel from the first layer.
- `sun`: the field is turned so the sun is always at the top.

## Tuning

One learning rate per backbone and frame, from two values, by 2023 log loss on sunsets with a sunset-trained model and one seed. This copies ordinary practice, which never sees the swap. Early stopping also uses the training event only. Then everything is frozen. Three seeds, both training directions.

## Tests

"Swap loss" is AUC when trained on the same event minus AUC when trained on the other event, on the same test events, averaged over sunrises and sunsets.

- **A1, replication.** For the original networks, with weights already fitted, `north` has a larger swap loss than `sun` on 2025.
- **A2.** For each backbone, `north` has a larger swap loss than `sun`. Five tests.
- **A3.** For each backbone, `map` has a larger swap loss than `sun`. Five tests.
- **A4.** After the swap, the 10-parameter `ray` formula differs from the `sun` version of each backbone. Five two-sided tests.

Paired resamples of whole calendar weeks, 2,000 draws, Holm correction within each family. All outcomes are reported.

What would count against the first study: A1 failing, or A2 failing for the pretrained backbones.

## Freeze

29 December 2026, after tuning on 2023 and before any 2025 label was read by a model or evaluator. Log loss on 2023 sunsets, sunset-trained, one seed, at the better of two learning rates:

| Backbone | `north` | `map` | `sun` |
|---|---:|---:|---:|
| `resnet18` | .422 (1e-4) | **.398** (1e-4) | .420 (1e-4) |
| `resnet18_scratch` | **.396** (1e-3) | .408 (1e-3) | .430 (1e-3) |
| `convnext_tiny` | .407 (1e-4) | **.378** (1e-4) | .403 (2e-5) |
| `dinov2_small` | .432 (2e-5) | **.395** (2e-5) | .416 (2e-5) |
| `polar_vit` | .413 (1e-3) | **.391** (3e-4) | .438 (3e-4) |

Ordinary validation prefers a north-up version (`north` or `map`) for every backbone. No swapped-event score was looked at for these models. Up to 15 epochs, patience 4, batch 64, AdamW with weight decay 0.05, cosine decay, no augmentation.
