# Solution

[Results](RESEARCH.md) · [Protocol](PROTOCOL.md)

## The recipe

To find out whether a model uses a direction for the right reason:

1. **Find an event that moves the cause and leaves the shortcut.** Here the sun moves from west to east and the prevailing weather does not.
2. **Train on one event, test on both.** Compare on the same test events with a model trained on that event, so difficulty cancels.
3. **Draw the tuning curve.** Score the model for every assumed sun direction. The peak should stay at zero in both events.
4. **Audit the labels with an equivariant probe.** Average the true-minus-opposite gap over the two events for the sun's effect. Half their difference is the prevailing-side effect.
5. **Prove the audit on simulated labels first.** Ours failed with a north-up probe, and we would not have known otherwise.

If a model fails, the remedies that worked were training on both events, reading the field relative to the sun, or using the physics directly.

## Models

Clouds are a ring of 36 directions and 24 distances. The shared encoder uses convolutions that wrap around the ring, so turning the weather only shifts its output.

- **North-up** flattens the ring with north fixed and receives the sun's azimuth as an input.
- **Sun-frame** reads the ring at the sun's azimuth, plus a direction-free summary.
- **OCN** splits the sun-frame score into a direction-free part and a part that averages to zero over all directions, and adds a loss rewarding the true direction over the other 35. It did not help.
- **Slant-path** takes each cloud layer where a line to a 4 degree sun crosses that layer's height. It fits three heights, three widths, three weights and an offset.

## Files

| File | Job |
|---|---|
| `geometry.py`, `check_geometry.py` | Sun position, map projection and an independent check of both |
| `fetch.py` | Resumable download of public data |
| `data.py` | Labels, exclusions and splits |
| `models.py`, `train.py` | Models and fitting |
| `evaluate.py` | Registered tests. The only registered path to 2024 labels |
| `explore.py` | Follow-ups, and a second calculation of the headline scores |
| `synthetic.py` | Known-truth control |
| `stanford.py` | Transfer to sunset-posting labels |
| `arch.py`, `arch_evaluate.py`, `arch_explore.py` | [Larger and pretrained models](ARCHITECTURES.md) on 2025 |
| `figures.py` | Figures from `results/` |

## Reproduce

Run from the repository root with Python 3.12. The download is a few gigabytes and took roughly an hour. The 411 final fits took about an hour on a laptop RTX 4070. Data and fitted models stay in the ignored `local-data/`. Install the PyTorch build that matches your GPU.

```powershell
python -m venv local-data/sunswap-env
$py = ".\local-data\sunswap-env\Scripts\python.exe"
& $py -m pip install -r research/sunswap/requirements.txt
& $py -B -m unittest research.sunswap.test_sunswap
& $py -B -m research.sunswap.check_geometry
& $py -B -m research.sunswap.fetch radiation
& $py -B -m research.sunswap.fetch clouds --limit 32
& $py -B -m research.sunswap.data
& $py -B -m research.sunswap.train
& $py -B -m research.sunswap.synthetic
& $py -B -m research.sunswap.train --test
& $py -B -m research.sunswap.train --test --events 2 --models north sun orbit
& $py -B -m research.sunswap.train --test --held --models corridor local orbit ray north north_aug sun ocn
& $py -B -m research.sunswap.evaluate --stage final --mixed north sun orbit
& $py -B -m research.sunswap.evaluate --stage final --held --models corridor local orbit ray north north_aug sun ocn
& $py -B -m research.sunswap.explore
```

`stanford.py` also needs the labels and GFS grids from the [Phase 1 guide](../phase-1-weather/README.md). GPU arithmetic can change the last digits. `figures.py` reads the committed `results/`, so copy new result files there to redraw. After a crash, repeat any fetch or train command and it skips finished work. If you change a model, delete its files under `local-data/sunswap/runs/` first.

Sources: [NOAA SURFRAD](https://gml.noaa.gov/grad/surfrad/), [HRRR Zarr archive, University of Utah](https://registry.opendata.aws/noaa-hrrr-pds/), [NCAR GFS archive](https://doi.org/10.5065/D65D8PWK), [Stanford labels](https://cs.stanford.edu/~emmap1/sunset_paper.pdf).
