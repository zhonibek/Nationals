"""Numbers and figures of the simpler paper (tmlr/listen.tex) that the merged paper did not have.

    python paper/build_listen.py [--runs runs]

Reads the raw records of the reading check, the silence check and, once they have ended, of the remedies, the sudoku study and the
published networks. Never a hand-copied number: what a predeclared rule covers is recomputed here and compared with the recorded
verdict, and a difference stops the script. Writes paper/tmlr/generated/listen-numbers.tex and paper/figures/fig9-reading.* and
fig10-silence.*. The numbers of the earlier checks come from build_merged.py.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from build import COLOR, GRID, HERE, INK, MUTED, fmt, ms, save, style, tex_cell
from build_merged import equal

SETS = ("read-in", "read-long")
LOOKED = {9_520_001, 9_520_003, 9_520_007, 9_520_009, 9_520_011, 9_520_013}
LOOKED_SILENCE = LOOKED | {9_550_002, 9_550_005, 9_550_006, 9_530_004, 9_530_005, 9_560_000, 9_560_004}
KINDS = {"layernorm": ("LayerNorm per cell", COLOR["leaky-layernorm"], "o"), "territory": ("LayerNorm per 32 cells", "#1baf7a", "^"),
         "astro": ("astrocyte per 32 cells", COLOR["leaky-astro"], "s"), "onecell": ("astrocyte per cell", "#6250d6", "X")}
MIN_LOSS = 0.1


def mean_of(entry, part, key, treatment=None) -> float:
    return st.fmean(entry[part][s][key][treatment] if treatment else entry[part][s][key] for s in SETS)


def score(e, treatment) -> float:
    return mean_of(e, "reading", "scores", treatment)


def loudness(e) -> float:
    return mean_of(e, "reading", "loudness")


def rank_correlation(a, b) -> float:
    ranks = lambda v: np.array([(np.sum(np.asarray(v) < x) + np.sum(np.asarray(v) <= x) - 1) / 2 for x in v])
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def pooled(high, low) -> float:
    (a, s), (b, t) = ms(high), ms(low)
    return (a - b) / math.hypot(s, t)


def small_p(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"= {p:.3f}" if p < 0.1 else f"= {p:.2f}"


# --------------------------------------------------------------------------------------------------------- numbers

def reading_numbers(E, verdict) -> dict:
    groups = {name: [e for e in E if e["group"] == name] for name in {e["group"] for e in E}}
    fresh = [e for e in groups["layernorm"] if e["seed"] not in LOOKED]
    lose = [e for e in fresh if score(e, "blank") - score(e, "used") >= MIN_LOSS]
    share = {t: [(score(e, t) - score(e, "used")) / (score(e, "blank") - score(e, "used")) for e in lose] for t in ("bottom", "upper", "loud", "shaken", "loud2", "loud8")}
    for t, values in share.items():
        equal(ms(values)[0], verdict["restored"][t]["mean"], f"reading check, {t}")
    used = [score(e, "used") for e in fresh]
    equal(rank_correlation([loudness(e) for e in fresh], used), verdict["warning"]["loudness"]["r"], "reading check, sign")
    equal(rank_correlation([score(e, "blank") for e in fresh], used), verdict["warning"]["usualScore"]["r"], "reading check, usual score")
    other = groups["layernorm-mi300x"]
    equal(rank_correlation([loudness(e) for e in other], [score(e, "used") for e in other]), verdict["secondPlatform"]["loudness"]["r"], "reading check, second platform")
    order = sorted(fresh, key=loudness)
    thirds = [order[k:k + len(order) // 3] for k in range(0, len(order), len(order) // 3)]
    out = {"hear_n_all": str(len(E)), "hear_n": str(len(fresh)), "hear_lose": str(len(lose)), "hear_verdict": verdict["verdict"].replace("-", " ")}
    word = lambda t: t.replace("2", "_two").replace("8", "_eight")  # no digits in the name of a TeX macro
    out |= {f"hear_{word(t)}": fmt(v) for t, v in share.items()} | {f"hear_{word(t)}_mean": f"{ms(v)[0]:.2f}" for t, v in share.items()}
    out |= {"hear_half_bottom": str(sum(v > 0.5 for v in share["bottom"])), "hear_half_loud": str(sum(v > 0.5 for v in share["loud"])),
            "hear_rho": f"{verdict['warning']['loudness']['r']:.2f}", "hear_rho_p": small_p(verdict["warning"]["loudness"]["p"]),
            "hear_rho_usual": f"{verdict['warning']['usualScore']['r']:.2f}", "hear_rho_usual_p": small_p(verdict["warning"]["usualScore"]["p"]),
            "hear_rho_mi": f"{verdict['secondPlatform']['loudness']['r']:.2f}", "hear_rho_mi_p": small_p(verdict["secondPlatform"]["loudness"]["p"]),
            "hear_rho_all": f"{rank_correlation([loudness(e) for e in E], [score(e, 'used') for e in E]):.2f}"}
    for name, third in zip(("quiet", "middle", "loudest"), thirds):
        out |= {f"hear_third_{name}": f"{st.fmean(score(e, 'used') for e in third):.2f}", f"hear_third_{name}_blank": f"{st.fmean(score(e, 'blank') for e in third):.2f}",
                f"hear_third_{name}_from": f"{loudness(third[0]):.2f}", f"hear_third_{name}_to": f"{loudness(third[-1]):.2f}"}
    names = {"layernorm": "ln", "territory": "terr", "astro": "astro", "onecell": "one"}
    for group, name in names.items():
        g = groups[group]
        out |= {f"loud_{name}": fmt(loudness(e) for e in g), f"loud_{name}_mean": f"{ms([loudness(e) for e in g])[0]:.2f}", f"hear_after_{name}": f"{ms([score(e, 'used') for e in g])[0]:.2f}",
                f"hear_louder_{name}": f"{ms([score(e, 'loud') for e in g])[0]:.2f}", f"hear_blank_{name}": f"{ms([score(e, 'blank') for e in g])[0]:.2f}"}
    for key, high, low, recorded in (("terr", "territory", "layernorm", "territory over cell"), ("astro", "astro", "onecell", "astrocyte over one cell")):
        r = pooled([loudness(e) for e in groups[high]], [loudness(e) for e in groups[low]])
        equal(r, verdict["pool"][recorded]["difference"] / verdict["pool"][recorded]["pooledSe"], f"reading check, {recorded}")
        out[f"loud_{key}_ratio"] = f"{r:.1f}"
    return out


def silence_numbers(E, verdict, R) -> dict:
    value = lambda e, key: st.fmean(e["silence"][s][key] for s in SETS)
    fresh = {g: [e for e in E if e["group"] == g and e["seed"] not in LOOKED_SILENCE] for g in KINDS}
    names, out = {"layernorm": "ln", "territory": "terr", "astro": "astro", "onecell": "one"}, {}
    for (high, low), key in ((("territory", "layernorm"), "territory over cell"), (("astro", "onecell"), "astrocyte over one cell")):
        equal(ms([value(e, "quiet") for e in fresh[high]])[0], verdict["quiet"][key]["higher"]["mean"], "silence check, quiet")
        equal(ms([value(e, "quiet") for e in fresh[low]])[0], verdict["quiet"][key]["lower"]["mean"], "silence check, quiet")
        out[f"quiet_{names[high]}_ratio"] = f"{pooled([value(e, 'quiet') for e in fresh[high]], [value(e, 'quiet') for e in fresh[low]]):.1f}"
        out[f"wall_{names[high]}_ratio"] = f"{verdict['wallAdds'][key]['ratio']:.2f}"
    for group, name in names.items():
        g = fresh[group]
        out |= {f"silence_n_{name}": str(len(g)), f"quiet_{name}": fmt(value(e, "quiet") for e in g), f"quiet_{name}_mean": f"{ms([value(e, 'quiet') for e in g])[0]:.2f}",
                f"wall_{name}": f"{ms([value(e, 'wallAdds') for e in g])[0]:.2f}", f"drive_{name}": f"{ms([value(e, 'drive') for e in g])[0]:.2f}",
                f"quarter_{name}": f"{ms([value(e, 'belowQuarter') for e in g])[0]:.2f}"}
    equal(rank_correlation([value(e, "quiet") for e in fresh["layernorm"]], [value(e, "loudness") for e in fresh["layernorm"]]), verdict["within"]["r"], "silence check, within")
    used = {(e["study"], e["run"]): score(e, "used") for e in R}
    out |= {"silence_verdict": verdict["verdict"], "silence_rho": f"{verdict['within']['r']:.2f}", "silence_rho_p": small_p(verdict["within"]["p"]),
            "silence_rho_mi": f"{verdict['secondPlatform']['r']:.2f}", "silence_rho_mi_p": small_p(verdict["secondPlatform"]["p"]),
            "silence_rho_after": f"{rank_correlation([value(e, 'quiet') for e in fresh['layernorm']], [used[e['study'], e['run']] for e in fresh['layernorm']]):.2f}"}
    return out


# --------------------------------------------------------------------------------------------------------- figures

def reading_figure(E):
    """(a) what brings the lost mazes back, one dot per network; (b) loudness before the change and the score after it, every kind of network."""
    fresh = [e for e in E if e["group"] == "layernorm" and e["seed"] not in LOOKED]
    lose = [e for e in fresh if score(e, "blank") - score(e, "used") >= MIN_LOSS]
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.2, 3.1), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.2})
    columns = (("bottom", "clear the 2\nbottom layers"), ("upper", "clear the 4\nupper layers"), ("loud", "new maze,\n4 times louder"), ("shaken", "a third maze,\n4 times louder"))
    left.axhline(0, color=GRID, linewidth=1.2, zorder=1)
    left.axhline(1, color=GRID, linewidth=1.2, zorder=1)
    for x, (treatment, _) in enumerate(columns):
        values = sorted((score(e, treatment) - score(e, "used")) / (score(e, "blank") - score(e, "used")) for e in lose)
        rows: dict = {}  # dots of nearly the same height share a row, as wide as it needs to be but not wider than the column
        for v in values:
            rows.setdefault(round(v / 0.04), []).append(v)
        for row in rows.values():
            step = min(0.05, 0.62 / len(row))
            left.scatter([x + step * (i - (len(row) - 1) / 2) for i in range(len(row))], row, s=15, color=COLOR["leaky-layernorm"], edgecolors="white", linewidths=0.4, zorder=3)
        m, s = ms(values)
        left.errorbar(x + 0.42, m, yerr=s, color=INK, marker="_", markersize=9, markeredgewidth=1.8, linewidth=1.1, zorder=4)
    left.set_xticks(range(4), [name for _, name in columns])
    left.set(xlim=(-0.5, 3.7), ylim=(-0.32, 1.2))
    left.set_yticks([0, 0.5, 1], ["0\nnothing", "0.5", "1\nall"])
    left.set_ylabel("share of the loss that comes back", fontsize=8)
    left.set_title(f"(a) What brings the next maze back ({len(lose)} networks)", fontsize=8.5, color=INK, loc="left")
    for group, (name, colour, marker) in KINDS.items():
        g = [e for e in E if e["group"] == group]
        right.scatter([loudness(e) for e in g], [score(e, "used") for e in g], s=20 if marker != "X" else 26, marker=marker, color=colour, edgecolors="white", linewidths=0.5, zorder=3, label=f"{name} ({len(g)})")
    right.set(xlim=(0, 1.0), ylim=(-0.03, 1.04), xticks=[0, 0.25, 0.5, 0.75, 1.0], yticks=[0, 0.25, 0.5, 0.75, 1.0])
    right.set_xlabel("loudness of the input, before any change", fontsize=8)
    right.set_ylabel("solved after a new maze", fontsize=8)
    right.set_title("(b) Loudness tells who will fail", fontsize=8.5, color=INK, loc="left")
    right.legend(fontsize=6.8, frameon=False, loc="center right", bbox_to_anchor=(1.01, 0.42), handletextpad=0.2, borderaxespad=0.2, labelspacing=0.35)
    for ax in (left, right):
        style(ax)
        ax.tick_params(labelsize=7.5)
    left.grid(False)
    save(fig, "fig9-reading")


def silence_figure(example):
    """The layer that receives the maze: how active is every cell, in one network of each kind."""
    maze, path = np.array(example["maze"][0]), np.array(example["path"])
    fig, axes = plt.subplots(1, 5, figsize=(9.2, 2.25), gridspec_kw={"wspace": 0.12})
    axes[0].imshow(np.where(maze > 0, np.where(path > 0, 0.62, 1.0), 0.08), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axes[0].set_title("the maze\n(path in grey)", fontsize=8, color=INK)
    for ax, (kind, (name, *_)) in zip(axes[1:], KINDS.items()):
        network = example["networks"][kind]
        layer = np.array(network["activity"])[0]
        image = ax.imshow(layer / np.quantile(layer, 0.99), cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(name.replace(" per ", "\nper "), fontsize=8, color=INK)
        ax.set_xlabel(f"loudness {network['loudness']:.2f}", fontsize=7.5, color=MUTED)
    for ax in axes:
        ax.set(xticks=[], yticks=[])
        for side in ax.spines.values():
            side.set_color(GRID)
    bar = fig.colorbar(image, ax=axes, shrink=0.78, pad=0.012, ticks=[0, 0.5, 1])
    bar.ax.set_yticklabels(["silent", "", "loudest"], fontsize=7)
    bar.outline.set_visible(False)
    save(fig, "fig10-silence")


def records(folder: Path) -> list:
    out = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*/models/*/run-*.json"))]
    if not out or any(e["status"] != "evaluated" for e in out):
        raise SystemExit(f"{folder}: records are missing or not evaluated")
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=HERE.parent / "runs")
    runs = parser.parse_args(argv).runs
    read = lambda path: json.loads(Path(path).read_text(encoding="utf-8"))
    R = records(runs / "reading" / "out")
    values = reading_numbers(R, read(runs / "reading/out/reading-layernorm-results/reading.json"))
    values |= silence_numbers(read(runs / "silence/out/silence/measures.json")["entries"], read(runs / "silence/out/silence/silence.json"), R)
    # one number that the merged paper gives only with its standard error
    K = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((runs / "cause/out/cause-reference-results/models").glob("*/run-*.json"))]
    values["cause_own_ref_mean"] = f"{st.fmean(st.fmean(e['sets'][s]['averaged']['14'][4 * e['ticks'] - 1] for s in ('same-in', 'same-long')) for e in K if e['variant'] == 'leaky-layernorm' and e['cells'] == 5):.2f}"
    reading_figure(R)
    silence_figure(read(HERE / "data" / "silence-example.json"))
    macros = [rf"\newcommand{{\num{''.join(p.capitalize() for p in key.split('_'))}}}{{{tex_cell(v)}}}" for key, v in values.items()]
    (HERE / "tmlr" / "generated" / "listen-numbers.tex").write_text("% generated by paper/build_listen.py from the run records; do not edit\n" + "\n".join(macros) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(values, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
