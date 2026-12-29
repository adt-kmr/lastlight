"""Draw paper figures from the committed result files. Computes nothing new."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .geometry import AZIMUTHS

HERE = Path(__file__).parent
FIG, OUT = HERE / "figures", HERE / "results"
BLUE, ORANGE, AQUA, INK, MUTED = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
LABEL = {"local": "Local clouds", "orbit": "Direction-blind", "ray": "Slant-path formula",
         "corridor": "Corridor trees", "north": "North-up", "north_dro": "North-up + DRO",
         "north_aug": "North-up + rotation", "sun": "Sun-frame", "sun_pc": "Sun + placebo loss",
         "ocn_nopc": "Orbit split", "ocn": "Orbit split + placebo (OCN)"}
plt.rcParams.update({"pdf.fonttype": 42, "font.family": "sans-serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#bbbbbb", "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.titlesize": 9.5, "axes.titlelocation": "left", "savefig.bbox": "tight"})


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=200)
    fig.savefig(FIG / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def swap(result, name):
    """Group by test event, so each pair of points is scored on the same events."""
    names = [n for n in LABEL if n in result["models"]]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True, sharex=True)
    for ax, same, other, title in ((axes[0], "rise", "set", "Tested on sunrises"), (axes[1], "set", "rise", "Tested on sunsets")):
        for i, n in enumerate(names[::-1]):
            v = result["models"][n]
            a, b = v[same]["matched_auc"], v[other]["swapped_auc"]
            ax.plot([a, b], [i, i], color="#d0d0d0", lw=2, zorder=1)
            ax.scatter(a, i, s=42, color=BLUE, edgecolor="white", zorder=2,
                       label="Trained on the same event" if i == 0 else None)
            ax.scatter(b, i, s=42, color=ORANGE, marker="D", edgecolor="white", zorder=3,
                       label="Trained on the other event" if i == 0 else None)
        ax.set_title(title)
        ax.set_xlabel("AUC, mean over stations")
        ax.grid(axis="x", color="#eeeeee")
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(names)), [LABEL[n] for n in names[::-1]], color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.6, -0.12))
    save(fig, name)


def tuning(result, name):
    shift = (np.arange(AZIMUTHS) + AZIMUTHS // 2) % AZIMUTHS
    x = (np.arange(AZIMUTHS) - AZIMUTHS // 2) * 10
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    for ax, n in zip(axes, ("north", "sun", "ocn")):
        for key, color, style, label in (("11", BLUE, "-", "Tested on sunsets"), ("10", ORANGE, "--", "Tested on sunrises")):
            ax.plot(x, np.array(result["profiles"][n][key])[shift], color=color, ls=style, lw=2, label=label)
        ax.axvline(0, color="#bbbbbb", lw=1)
        ax.set_title(LABEL[n])
        ax.set_xticks([-180, -90, 0, 90, 180])
        ax.grid(axis="y", color="#eeeeee")
    axes[0].set_ylabel("AUC")
    axes[1].set_xlabel("Turn between the weather and the true sun direction, degrees")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.2))
    save(fig, name)


def control(result, name):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4), sharey=True)
    for ax, m in zip(axes, ("sun", "north")):
        for j, (stat, color, label) in enumerate((("naive_gap", ORANGE, "Sunset-only placebo gap"),
                                                  ("direction", BLUE, "Swap estimate, sun"),
                                                  ("bias", AQUA, "Swap estimate, west"))):
            v = np.array([result[f"{k}/{m}"][stat] for k in ("light", "west", "both")])
            ax.bar(np.arange(3) + (j - 1) * 0.26, v[:, 0], 0.23, yerr=v[:, 1], color=color, label=label,
                   error_kw={"ecolor": MUTED, "lw": 1})
        ax.axhline(0, color="#999999", lw=1)
        ax.set_xticks(range(3), ["Light path", "West side", "Both"], color=INK)
        ax.set_title(LABEL[m])
    axes[0].set_ylabel("AUC difference")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.14))
    fig.supxlabel("What the simulated labels depend on", fontsize=9, color=MUTED, y=-0.04)
    save(fig, name)


BACKBONE = {"resnet18": "ResNet-18", "resnet18_scratch": "ResNet-18, scratch", "convnext_tiny": "ConvNeXt-T",
            "dinov2_small": "DINOv2-S", "polar_vit": "Polar transformer"}


def architectures(result, name):
    """AUC on each event for every backbone and way of giving the sun's direction."""
    frames = (("north", "North-up"), ("map", "North-up + sun map"), ("sun", "Sun-frame"))
    rows = [(f"{b}/{f}", f"{BACKBONE[b]}: {t}") for b in BACKBONE for f, t in frames] + [("ray", "Slant-path formula")]
    y = [-(i + i // 3 * 0.6) for i in range(len(rows))]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 5.0), sharey=True, sharex=True)
    for ax, event, title in ((axes[0], "rise", "Tested on sunrises"), (axes[1], "set", "Tested on sunsets")):
        a, b = (np.array([result["models"][n][k][event] for n, _ in rows]) for k in ("same", "other"))
        ax.hlines(y, a, b, color="#d0d0d0", lw=2, zorder=1)
        ax.scatter(a, y, s=42, color=BLUE, edgecolor="white", zorder=2, label="Trained on the same event")
        ax.scatter(b, y, s=42, color=ORANGE, marker="D", edgecolor="white", zorder=3, label="Trained on the other event")
        ax.set_title(title)
        ax.set_xlabel("AUC, mean over stations, 2025")
        ax.grid(axis="x", color="#eeeeee")
        ax.set_axisbelow(True)
    axes[0].set_yticks(y, [t for _, t in rows], color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.6, -0.07))
    save(fig, name)


if __name__ == "__main__":
    architectures(json.loads((OUT / "results-architectures.json").read_text()), "architectures")
    for kind in ("all", "held"):
        result = json.loads((OUT / f"results-final-{kind}.json").read_text())
        swap(result, f"swap-{kind}")
        tuning(result, f"tuning-{kind}")
    control(json.loads((OUT / "results-synthetic.json").read_text()), "known-truth")
