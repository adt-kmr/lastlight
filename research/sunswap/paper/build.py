"""Write the paper's tables from the result files, then check every decimal in main.tex against them."""

import json
import re
import zipfile
from pathlib import Path

HERE = Path(__file__).parent
R = {k: json.loads((HERE.parent / "results" / f"results-{k}.json").read_text()) for k in (
    "final-all", "final-held", "synthetic", "stanford", "explore", "architectures", "architectures-explore")}
SMALL = {"local": "Local", "orbit": "Direction-blind", "ray": "Slant-path", "corridor": "Corridor trees", "north": "North-up",
         "north_dro": "North-up, group DRO", "north_aug": "North-up, rotation", "sun": "Sun-frame", "sun_pc": "Sun-frame, placebo loss",
         "ocn_nopc": "OCN without placebo loss", "ocn": "OCN"}
BACK = {"resnet18": "ResNet-18, pretrained", "resnet18_scratch": "ResNet-18, scratch", "convnext_tiny": "ConvNeXt-T, pretrained",
        "dinov2_small": "DINOv2-S, pretrained", "polar_vit": "Polar transformer, scratch"}
FRAME = {"north": "north-up", "map": "sun map", "sun": "sun-frame"}
SITES = {"bon": "Bondville", "tbl": "Boulder", "dra": "Desert Rock", "fpk": "Fort Peck", "gwn": "Goodwin Creek", "psu": "Penn State", "sxf": "Sioux Falls"}
STAGES = {"final-all": "the seven stations", "final-held": "stations left out of training"}


def n(v, sign=False):
    text = f"{abs(v):.3f}"
    return text if float(text) == 0 else ("$-$" if v < 0 else "$+$" if sign else "") + text


def ci(t):
    return f"{n(t['value'], True)} [{n(t['low'])}, {n(t['high'])}]"


def p(v):
    return "$<$0.001" if v < 0.001 else f"{v:.3f}"


def table(label, caption, columns, head, rows, wide=False, place="t"):
    star = "*" if wide else ""
    body = "\n".join(r if r.startswith("\\") else r + r" \\" for r in rows)
    return (f"\\begin{{table{star}}}[{place}]\n\\caption{{{caption}}}\n\\label{{tab:{label}}}\n\\vskip 0.1in\n\\begin{{center}}\n\\begin{{small}}\n"
            f"\\begin{{tabular}}{{{columns}}}\n\\toprule\n{head} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n"
            f"\\end{{small}}\n\\end{{center}}\n\\vskip -0.1in\n\\end{{table{star}}}\n")


def first(stage, name):
    """Sunrises trained on sunrises, on sunsets; sunsets trained on sunsets, on sunrises; swap loss."""
    v = R[stage]["models"][name]
    a = [v["rise"]["matched_auc"], v["set"]["swapped_auc"], v["set"]["matched_auc"], v["rise"]["swapped_auc"]]
    return [*a, (a[0] - a[1] + a[2] - a[3]) / 2]


def second(name):
    v = R["architectures"]["models"][name]
    return [v["same"]["rise"], v["other"]["rise"], v["same"]["set"], v["other"]["set"], v["swap_loss"]]


def line(label, v):
    return " & ".join([label, *(n(q) for q in v[:4]), n(v[4], True)])


def holm(ps):
    order, worst, out = sorted(range(len(ps)), key=ps.__getitem__), 0, [0] * len(ps)
    for i, k in enumerate(order):
        worst = max(worst, min(1, ps[k] * (len(ps) - i)))
        out[k] = worst
    return out


def tables():
    out = {}
    s, every, held = R["synthetic"], R["final-all"]["tests"], R["final-held"]["tests"]
    rows = []
    for m, probe in (("sun", "Sun-frame"), ("north", "North-up")):
        for k, name in (("light", "sun"), ("west", "west"), ("both", "both")):
            v = s[f"{k}/{m}"]
            rows.append(f"{probe} & {name} & " + " & ".join(n(v[q][0]) for q in ("naive_gap", "direction", "bias")))
        rows.append("\\midrule")
    out["control"] = table("control", "Known-truth control, mean AUC difference over five seeds. ``Check'' is the usual sunset-only "
                           "comparison of the true and opposite directions. The last two columns are the swap estimates.",
                           "llccc", "Probe & Labels use & Check & Sun & West", rows[:-1])
    keys = [k for h in ("H1", "H2", "H3") for k in every if k.startswith(h)]
    h4 = R["stanford"]["models"]["sun"]["sunward_minus_antisolar"]
    ps = holm([every[keys[0]]["p"], every[keys[1]]["p"], held[keys[2]]["p"], h4["p"]])
    names = ("North-up vs.\\ sun-frame", "Sun effect, labels", "OCN vs.\\ sun-frame", "Sun effect, posts")
    values = (every[keys[0]], every[keys[1]], held[keys[2]], h4)
    out["registered"] = table("registered", "Registered tests of the first study. Differences in AUC with 95\\% intervals and one-sided, Holm-corrected $p$. H1 compares swap losses. H3 compares AUC after the swap at unseen stations. H4 uses sunset-posting labels.",
                              "@{}l@{\\hspace{3pt}}l@{\\hspace{4pt}}l@{\\hspace{4pt}}l@{}", " & Test & Difference & $p$",
                              [f"H{i + 1} & {a} & {ci(v)} & {p(q)}" for i, (a, v, q) in enumerate(zip(names, values, ps))]
                              )
    t = R["architectures"]["tests"]
    out["backbones"] = table("backbones", "Registered tests of the second study, on 2025. ``Sun'' is the sun-frame version. The first two comparisons are differences in swap loss, one-sided. The third is "
                             "a difference in mean AUC after the swap, two-sided. $p$ is Holm-corrected within each comparison.", "@{}l@{\\hspace{6pt}}l@{\\hspace{4pt}}c@{\\hspace{8pt}}l@{\\hspace{4pt}}c@{\\hspace{8pt}}l@{\\hspace{4pt}}c@{}",
                             "Backbone & North-up $-$ sun & $p$ & Sun map $-$ sun & $p$ & Slant-path $-$ sun & $p$",
                             [f"{BACK[b]} & " + " & ".join(f"{ci(t[a][b])} & {p(t[a][b]['holm'])}" for a in ("A2", "A3", "A4")) for b in BACK], True)
    head = "Model & Rise$\\rightarrow$rise & Set$\\rightarrow$rise & Set$\\rightarrow$set & Rise$\\rightarrow$set & Swap loss"
    note = " Arrows run from the training event to the test event."
    parts = []
    for stage, where in STAGES.items():
        parts.append(table(stage, f"AUC on 2024 at {where}.{note}", "lccccc", head,
                           [line(SMALL[m], first(stage, m)) for m in SMALL if m in R[stage]["models"]], place="h"))
    rows = [line(SMALL[m], second(m)) for m in ("local", "orbit", "ray", "corridor", "north", "north_dro", "north_aug", "sun", "ocn")]
    for b in BACK:
        rows += ["\\midrule", *(line(f"{BACK[b]}: {FRAME[f]}", second(f"{b}/{f}")) for f in FRAME)]
    parts.append(table("year2025", f"AUC on 2025.{note} The first block uses the small models of the first study. Their weights are unchanged, "
                       "except that the trees are refitted on the same training data.", "lccccc", head, rows, place="h"))
    st = R["explore"]["stations"]
    out["stations"] = (table("stations", "Swap loss at each station on 2024.", "lccc", "Station & North-up & Sun-frame & Slant-path",
                       [f"{SITES[k]} & " + " & ".join(n(st[k][m]) for m in ("north", "sun", "ray")) for k in SITES]))
    rates = R["architectures"]["rates"]
    out["validation"] = (table("validation", "Lowest log loss on 2023 sunsets over two learning rates, sunset-trained, one seed. This is what ordinary model selection would see.",
                       "@{}lccc@{}", "Backbone & North-up & Sun map & Sun-frame",
                       [f"{BACK[b]} & " + " & ".join((lambda v, best: f"\\textbf{{{v:.3f}}}" if best else f"{v:.3f}")(
                           min(rates[b][f].values()), min(rates[b][f].values()) == min(min(q.values()) for q in rates[b].values())) for f in FRAME) for b in BACK]))
    out["appendix"] = "\n".join(parts)
    for k, v in out.items():
        (HERE / "tables" / f"{k}.tex").write_text(v, encoding="utf8", newline="\n")


def archive():
    """A flat, anonymous copy of the source for Overleaf or arXiv, in the ignored local-data folder."""
    target = HERE.parents[2] / "local-data" / "sunswap" / "paper"
    target.mkdir(parents=True, exist_ok=True)
    text = (HERE / "main.tex").read_text(encoding="utf8").replace("../figures/", "./").replace("../references", "references")
    with zipfile.ZipFile(target / "paper-source.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("main.tex", text)
        for f in [*HERE.glob("*.sty"), *HERE.glob("*.bst"), HERE.parent / "references.bib"]:
            z.write(f, f.name)
        for f in (HERE / "tables").glob("*.tex"):
            z.write(f, f"tables/{f.name}")
        for name in re.findall(r"\\includegraphics\[[^]]*\]\{([^}]+)\}", text):
            z.write(HERE.parent / "figures" / f"{name}.pdf", f"{name}.pdf")


def pool(v):
    if isinstance(v, dict):
        return set().union(*map(pool, v.values())) if v else set()
    if isinstance(v, list):
        return set().union(*map(pool, v)) if v else set()
    return {abs(v)} if isinstance(v, (int, float)) and not isinstance(v, bool) else set()


SETTINGS = {"0.002", "0.02", "0.05", "0.06", "0.5", "0.60", "0.03", "0.001"}  # Hyperparameters, p < 0.001 and rounded bounds.


def check():
    text = (HERE / "main.tex").read_text(encoding="utf8").split("\\begin{abstract}")[1]
    text = re.sub(r"(?s)\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}|width=[\d.]+|(?<!\\)%.*", "", text)
    values = pool(R)
    shown = {f"{v:.{k}f}" for v in values for k in (2, 3)}
    found = re.findall(r"(?<![\d.])\d*\.\d+", text)
    missing = sorted({v for v in found if v not in shown and v not in SETTINGS})
    assert not missing, f"numbers not in any result file: {missing}"
    a, m = R["final-all"], R["architectures"]["models"]
    small, x = {k: first("final-all", k) for k in SMALL}, R["architectures-explore"]
    claims = {
        "north-up has the best matched mean among the networks": max((k for k in SMALL if k not in ("ray", "corridor")), key=lambda k: small[k][0] + small[k][2]) == "north",
        "its swapped sunrise score is the lowest": min(small, key=lambda k: small[k][1]) == "north",
        "0.866, 0.794, 0.831, 0.843, 0.844": [round(v, 3) for v in (*small["north"][:2], small["local"][1], *small["sun"][:2])] == [.866, .794, .831, .843, .844],
        "true orientation is its worst at sunrise": min(a["profiles"]["north"]["10"]) == a["profiles"]["north"]["10"][0],
        "best near 190 degrees": a["profiles"]["north"]["10"].index(max(a["profiles"]["north"]["10"])) == 19,
        "equivariant models peak within 30 degrees": all(min(k, 36 - k) <= 3 for q in ("sun", "ocn") for e in ("10", "11") for v in [a["profiles"][q][e]] for k in [v.index(max(v))]),
        "loses at every station": min(v["north"] for v in R["explore"]["stations"].values()) > 0,
        "backbone north-up losses span 0.042 to 0.060": sorted(round(m[f"{b}/north"]["swap_loss"], 3) for b in BACK)[::4] == [.042, .060],
        "four of five turn 180 to 210": sum(v.index(max(v)) in (6, 7) for b in BACK for v in [m[f"{b}/north"]["profile"]["10"]]) == 4,
        "validation prefers a north-up input": all(min(min(v["north"].values()), min(v["map"].values())) < min(v["sun"].values()) for v in R["architectures"]["rates"].values()),
        "sun-frame loses least in each backbone": all(m[f"{b}/sun"]["swap_loss"] < min(m[f"{b}/{f}"]["swap_loss"] for f in ("north", "map")) for b in BACK),
        "scratch ResNet with a sun map is the best after the swap": max(x["after_swap_mean"], key=lambda k: x["after_swap_mean"][k][0]) == "resnet18_scratch/map",
        "posting AUCs below 0.60 at the true azimuth": max(v["profile"][0] for v in R["stanford"]["models"].values()) < 0.60,
        "event counts": (R["stanford"]["events"], a["events"], sum(R["architectures"]["events"].values())) == (1791, 4822, 4924),
    }
    for k, v in claims.items():
        print("ok  " if v is True else "FAIL" if v is False else "see ", k, "" if isinstance(v, bool) else v)
    assert False not in claims.values()
    keys = set(re.findall(r"@\w+\{([^,]+),", (HERE.parent / "references.bib").read_text(encoding="utf8")))
    cited = {k.strip() for g in re.findall(r"\\cite\w*(?:\[[^]]*\])?\{([^}]+)\}", text) for k in g.split(",")}
    assert cited <= keys, cited - keys
    print(f"{len(found)} decimals traced, {len(cited)} citations resolved. Not cited: {sorted(keys - cited)}")


if __name__ == "__main__":
    tables()
    check()
    archive()
