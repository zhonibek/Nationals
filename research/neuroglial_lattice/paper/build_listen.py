"""Numbers and figures of the simpler paper (tmlr/listen.tex) that the merged paper did not have.

    python paper/build_listen.py [--runs runs]

Reads the raw records of the reading check, the silence check and, once they have ended, of the remedies, the sudoku studies, the
published networks, the self-check, the exchange, the further training, the asking elsewhere, the noise starts and the borrowed architecture. Never a hand-copied number: what a predeclared rule covers is recomputed here and compared with the recorded
verdict, and a difference stops the script. Writes paper/tmlr/generated/listen-numbers.tex and paper/figures/fig9-reading.* and
fig10-silence.*, and fig11 to fig15 with their tables once those checks have ended. The numbers of the earlier
checks come from build_merged.py.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from build import COLOR, GRID, HERE, INK, MUTED, clear, correlation_p, fmt, markdown_table_to_tex, ms, paired_rank_test, rank_test, save, style, tex_cell
from build_merged import after, equal, own

SETS = ("read-in", "read-long")
LOOKED = {9_520_001, 9_520_003, 9_520_007, 9_520_009, 9_520_011, 9_520_013}
LOOKED_SILENCE = LOOKED | {9_550_002, 9_550_005, 9_550_006, 9_530_004, 9_530_005, 9_560_000, 9_560_004}
KINDS = {"layernorm": ("LayerNorm per cell", COLOR["leaky-layernorm"], "o"), "territory": ("LayerNorm per 32 cells", "#1baf7a", "^"),
         "astro": ("astrocyte per 32 cells", COLOR["leaky-astro"], "s"), "onecell": ("astrocyte per cell", "#6250d6", "X")}
REMEDIES = {"loud": ("remedy-loud", "input\n4 times\nas large", "#eda100", "s"), "split": ("remedy-split", "input\nnormalized\napart", "#6250d6", "D"),
            "used": ("remedy-used", "trained\nfrom used\nstates", "#a3195b", "P")}
FLOOR = ("leaky-layernorm-floor", "constant\nin Layer-\nNorm", "#5d7a00", "v")  # LayerNorm per cell that lets a cell stay quiet
MIN_LOSS = 0.1


def mean_of(entry, part, key, treatment=None) -> float:
    return st.fmean(entry[part][s][key][treatment] if treatment else entry[part][s][key] for s in SETS)


def score(e, treatment) -> float:
    return mean_of(e, "reading", "scores", treatment)


def loudness(e) -> float:
    return mean_of(e, "reading", "loudness")


def span(v, digits=2) -> str:
    return f"{min(v):.{digits}f} to {max(v):.{digits}f}"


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
    walls = lambda group: [mean_of(e, "reading", "readIn") for e in group]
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
    out |= {"hear_walls_lose": fmt(walls(lose)), "hear_walls_lose_mean": f"{ms(walls(lose))[0]:.2f}", "hear_walls_keep": fmt(walls([e for e in fresh if e not in lose])), "hear_walls_keep_mean": f"{ms(walls([e for e in fresh if e not in lose]))[0]:.2f}"}
    clear(paired_rank_test(score(e, "bottom") - score(e, "upper") for e in lose), "bottom layers against upper ones")
    clear(paired_rank_test(score(e, "loud") - score(e, "shaken") for e in lose), "a louder new maze against a louder third one")
    clear(correlation_p([loudness(e) for e in fresh], used), "loudness and the next problem")
    # descriptive: mazes of training length and longer ones apart; the same correlation among the good networks and in two other groups; how well loudness separates
    out |= {f"hear_{name}_{t}": f"{st.fmean(e['reading'][s]['scores'][key] for e in fresh):.2f}" for name, s in (("in", "read-in"), ("long", "read-long")) for t, key in (("blank", "blank"), ("used", "used"))}
    good = [e for e in fresh if score(e, "blank") >= 0.9]
    for name, g in (("good", good), ("prog", groups["progressive"]), ("terr", groups["territory"])):
        a, b = [loudness(e) for e in g], [score(e, "used") for e in g]
        out |= {f"hear_rho_{name}": f"{rank_correlation(a, b):.2f}", f"hear_rho_{name}_n": str(len(g)), f"hear_rho_{name}_p": small_p(correlation_p(a, b))}
    keep = [loudness(e) for e in fresh if e not in lose]
    out["hear_pairs"] = f"{st.fmean((a > loudness(e)) + 0.5 * (a == loudness(e)) for a in keep for e in lose):.2f}"
    rest = [e for e in groups["territory"] if score(e, "blank") - score(e, "used") >= MIN_LOSS]
    back = lambda t: f"{st.fmean((score(e, t) - score(e, 'used')) / (score(e, 'blank') - score(e, 'used')) for e in rest):.2f}"
    out |= {"hear_terr_lose": str(len(rest)), "hear_terr_lose_loud": f"{st.fmean(loudness(e) for e in rest):.2f}", "hear_terr_keep_loud": f"{st.fmean(loudness(e) for e in groups['territory'] if e not in rest):.2f}",
            "hear_terr_bottom": back("bottom"), "hear_terr_louder": back("loud")}
    before = json.loads((HERE / "data" / "walls-before.json").read_text(encoding="utf-8"))["networks"]
    out |= {"hear_walls_before": f"{st.fmean(n['beforeTheChange'] for n in before):.2f}", "hear_walls_before_n": str(len(before))}
    names = {"layernorm": "ln", "territory": "terr", "astro": "astro", "onecell": "one"}
    for group, name in names.items():
        g = groups[group]
        out |= {f"loud_{name}": fmt(loudness(e) for e in g), f"loud_{name}_mean": f"{ms([loudness(e) for e in g])[0]:.2f}", f"hear_after_{name}": f"{ms([score(e, 'used') for e in g])[0]:.2f}",
                f"hear_louder_{name}": f"{ms([score(e, 'loud') for e in g])[0]:.2f}", f"hear_blank_{name}": f"{ms([score(e, 'blank') for e in g])[0]:.2f}"}
    for key, high, low, recorded in (("terr", "territory", "layernorm", "territory over cell"), ("astro", "astro", "onecell", "astrocyte over one cell")):
        r = pooled([loudness(e) for e in groups[high]], [loudness(e) for e in groups[low]])
        equal(r, verdict["pool"][recorded]["difference"] / verdict["pool"][recorded]["pooledSe"], f"reading check, {recorded}")
        clear(rank_test([loudness(e) for e in groups[high]], [loudness(e) for e in groups[low]]), f"loudness, {recorded}")
        out[f"loud_{key}_ratio"] = f"{r:.1f}"
    return out


def silence_numbers(E, verdict, R) -> dict:
    value = lambda e, key: st.fmean(e["silence"][s][key] for s in SETS)
    fresh = {g: [e for e in E if e["group"] == g and e["seed"] not in LOOKED_SILENCE] for g in KINDS}
    names, out = {"layernorm": "ln", "territory": "terr", "astro": "astro", "onecell": "one"}, {}
    for (high, low), key in ((("territory", "layernorm"), "territory over cell"), (("astro", "onecell"), "astrocyte over one cell")):
        equal(ms([value(e, "quiet") for e in fresh[high]])[0], verdict["quiet"][key]["higher"]["mean"], "silence check, quiet")
        equal(ms([value(e, "quiet") for e in fresh[low]])[0], verdict["quiet"][key]["lower"]["mean"], "silence check, quiet")
        clear(rank_test([value(e, "quiet") for e in fresh[high]], [value(e, "quiet") for e in fresh[low]]), f"quiet cells, {key}")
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
    right.set_title("(b) Loudness and the next maze", fontsize=8.5, color=INK, loc="left")
    right.legend(fontsize=6.8, frameon=False, loc="center right", bbox_to_anchor=(1.01, 0.42), handletextpad=0.2, borderaxespad=0.2, labelspacing=0.35)
    for ax in (left, right):
        style(ax)
        ax.tick_params(labelsize=7.5)
    left.grid(False)
    save(fig, "fig9-reading")


def example_figure(folder: Path):
    """One maze and the next one: what a network of median score answers from a blank state, after the change, and after a louder change."""
    record, mazes = json.loads((folder / "record.json").read_text(encoding="utf-8")), np.load(folder / "mazes.npz")
    verdict = {(n["study"], n["run"]): n for n in json.loads((folder / "answers.json").read_text(encoding="utf-8"))["networks"]}

    def median_network(group):
        able = [n for n in record["networks"] if n["group"] == group and n["seed"] not in LOOKED and verdict[n["study"], n["run"]]["blank"]["score"] >= 0.9]
        able.sort(key=lambda n: verdict[n["study"], n["run"]]["used"]["score"])
        chosen = able[(len(able) - 1) // 2]
        with np.load(folder / chosen["answers"]) as z:
            return {t: np.unpackbits(z[f"read-in_{t}"], axis=1)[:, :size * size].reshape(-1, size, size).astype(bool) for t in ("blank", "used", "loud")}

    x, y = mazes["read-in_x"], mazes["read-in_y"].reshape(len(mazes["read-in_y"]), *mazes["read-in_x"].shape[-2:]) > 0
    size = x.shape[-1]
    cell, pool = median_network("layernorm"), median_network("territory")
    right = lambda answer, k: (answer[k - 1] == y[k]).all()  # answer k - 1 belongs to maze k
    pick = next(k for k in range(1, len(y)) if right(cell["blank"], k - 1) and right(cell["blank"], k) and not right(cell["used"], k) and k > 1)
    panels = (("the first maze,\nfrom a blank state", pick - 1, cell["blank"][pick - 2]), ("the next maze,\nfrom a blank state", pick, cell["blank"][pick - 1]),
              ("the next maze,\nafter the first one", pick, cell["used"][pick - 1]), ("the same, 4 times\nlouder for 16 ticks", pick, cell["loud"][pick - 1]),
              ("LayerNorm per 32 cells,\nafter the first one", pick, pool["used"][pick - 1]))
    fig, axes = plt.subplots(1, 5, figsize=(9.2, 2.35), gridspec_kw={"wspace": 0.1})
    shade = lambda c: np.array([int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    for ax, (title, k, answer) in zip(axes, panels):
        image = np.ones((size, size, 3))
        image[x[k, 0] == 0] = shade("#55544f")
        image[answer & y[k]] = shade(COLOR["leaky-layernorm"])
        image[answer & ~y[k]] = shade("#eda100")
        ax.imshow(image[:11, :11], interpolation="nearest")
        ends = (x[k, 1] > 0) | (x[k, 2] > 0)
        for mark, where, colour in (("x", y[k] & ~answer & ~ends, "#a3195b"), ("o", answer & ~y[k], INK)):
            rows, cols = np.nonzero(where[:11, :11])
            ax.scatter(cols, rows, marker=mark, s=16 if mark == "x" else 5, color=colour, linewidths=1.3 if mark == "x" else 0, zorder=3)
        for letter, channel in (("S", 1), ("G", 2)):
            r, c = np.argwhere(x[k, channel] > 0)[0]
            ax.text(c, r, letter, ha="center", va="center", fontsize=7.5, fontweight="bold", color="white" if answer[r, c] else "#a3195b", zorder=4)
        ax.set_title(title, fontsize=8, color=INK)
        ax.set(xticks=[], yticks=[])
        for side in ax.spines.values():
            side.set_color(GRID)
    handles = [plt.Line2D([], [], linestyle="", marker="s", markersize=6, color=COLOR["leaky-layernorm"], label="route, answered right"),
               plt.Line2D([], [], linestyle="", marker="x", markersize=5, markeredgewidth=1.4, color="#a3195b", label="route, missed"),
               plt.Line2D([], [], linestyle="", marker="s", markersize=6, color="#eda100", label="answered, not on the route")]
    fig.legend(handles=handles, fontsize=7.2, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.07), handletextpad=0.2, columnspacing=1.6)
    save(fig, "fig13-example")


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


# ----------------------------------------------------------------------------------- sudoku and the published networks

ARMS = {"cell": ("LayerNorm\nper cell", COLOR["leaky-layernorm"], "o"), "box": ("per box\n(9 cells)", "#a3195b", "D"), "grid": ("per board\n(81 cells)", "#1baf7a", "^"),
        "loud": ("per cell,\nloud input", "#eda100", "s"), "used": ("per cell,\nused starts", "#6250d6", "X")}
CHANGE_SETS = ("change-in", "change-long")
PUBLISHED = {"hrm-maze": "HRM, 27M", "trm-maze-1": "TRM 1, 7M", "trm-maze-2": "TRM 2, 7M", "trm-maze-3": "TRM 3, 7M", "hrm-sudoku": "HRM, 27M",
             "trm-sudoku-att-1": "TRM att. 1, 7M", "trm-sudoku-att-2": "TRM att. 2, 7M", "trm-sudoku-att-3": "TRM att. 3, 7M", "trm-sudoku-mlp-1": "TRM mlp 1, 5M",
             "trm-sudoku-mlp-2": "TRM mlp 2, 5M", "trm-sudoku-mlp-3": "TRM mlp 3, 5M", "trm-sudoku-mlp-4": "TRM mlp 4, 5M"}


def test_score(n, treatment) -> float:
    return st.fmean(n["tests"][s]["scores"][treatment] for s in CHANGE_SETS)


def test_value(n, key) -> float:
    return st.fmean(n["tests"][s][key] for s in CHANGE_SETS)


def sudoku_numbers(N, verdict) -> dict:
    arms = {a: [n for n in N if n["arm"] == a] for a in ARMS}
    out = {"sud_verdict": verdict["verdict"].replace("-", " "), "sud_n": str(len(N)), "sud_failure": verdict["failure"]["verdict"].replace("-", " "), "sud_loss": fmt(test_score(n, "blank") - test_score(n, "used") for n in arms["cell"] if test_score(n, "blank") >= 0.5),
           "sud_rho": f"{verdict['sign']['r']:.2f}", "sud_rho_p": small_p(verdict["sign"]["p"]), "sud_sign": verdict["sign"]["verdict"].replace("-", " "), "sud_sound": verdict["sound"]["verdict"].replace("-", " "),
           "sud_losing": str(verdict["sound"]["losing"]), "sud_rho_all": f"{rank_correlation([test_value(n, 'loudness') for n in N], [test_score(n, 'used') for n in N]):.2f}"}
    for t in ("loud", "shaken"):
        if verdict["sound"]["restored"][t]:
            out[f"sud_back_{t}"] = f"{verdict['sound']['restored'][t]['mean']:.3f} ± {verdict['sound']['restored'][t]['se']:.3f}"
    for a, g in arms.items():
        used = [test_score(n, "used") for n in g]
        equal(ms(used)[0], verdict["table"][a]["used"]["mean"], f"sudoku, {a}")
        out |= {f"sud_{a}_blank": fmt(test_score(n, "blank") for n in g), f"sud_{a}_used": fmt(used), f"sud_{a}_used_mean": f"{ms(used)[0]:.2f}", f"sud_{a}_blank_mean": f"{ms([test_score(n, 'blank') for n in g])[0]:.2f}",
                f"sud_{a}_loudness": fmt(test_value(n, "loudness") for n in g), f"sud_{a}_quiet": fmt(test_value(n, "quiet") for n in g), f"sud_{a}_keep": f"{verdict['table'][a]['keep']} of {len(g)}",
                f"sud_{a}_loud": fmt(test_score(n, "loud") for n in g), f"sud_{a}_shaken": fmt(test_score(n, "shaken") for n in g), f"sud_{a}_loss": fmt(test_score(n, "blank") - test_score(n, "used") for n in g),
                f"sud_{a}_hard_blank": f"{st.fmean(n['tests']['change-long']['scores']['blank'] for n in g):.2f}", f"sud_{a}_hard_used": f"{st.fmean(n['tests']['change-long']['scores']['used'] for n in g):.2f}",
                f"sud_{a}_loudness_mean": f"{ms([test_value(n, 'loudness') for n in g])[0]:.2f}", f"sud_{a}_old": f"{st.fmean(test_value(n, 'oldDigits') for n in g):.2f}", f"sud_{a}_givens": f"{verdict['table'][a]['new givens shown']['mean']:.2f}"}
        if a in verdict["arms"]:
            v = verdict["arms"][a]
            out |= {f"sud_{a}_verdict": v["verdict"].replace("-", " "), f"sud_{a}_price": v["price"]["verdict"].replace("-", " "), f"sud_{a}_ratio": f"{pooled(used, [test_score(n, 'used') for n in arms['cell']]):.1f}",
                    f"sud_{a}_p": small_p(v["keep"]["fisherP"]), f"sud_{a}_louder": v["loudness"]["verdict"].replace("-", " "), f"sud_{a}_silent": v["silence"]["verdict"].replace("-", " ")}
    return out


def sudoku_table(values: dict) -> str:
    rows = ["| Networks | From a blank state | After another puzzle | Loss | New board 4 times louder | A third puzzle louder | Loudness | Quiet cells | Keep | Verdict |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for a, (name, *_) in ARMS.items():
        name = {"cell": "LayerNorm per cell", "box": "per box, 9 cells", "grid": "per board, 81 cells", "loud": "per cell, board 4 times louder", "used": "per cell, trained from used states"}[a]
        rows.append(f"| {name} | " + " | ".join(values[f"sud_{a}_{k}"] for k in ("blank", "used", "loss", "loud", "shaken", "loudness", "quiet", "keep")) + f" | {values[f'sud_{a}_verdict'] if a != 'cell' else 'reference'} |")
    return "\n".join(rows)


def sudoku_figure(N):
    """(a) every network on the next puzzle, one column per arm; (b) loudness before the change and the score after it."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.2, 3.0), gridspec_kw={"width_ratios": [1.45, 1], "wspace": 0.2})
    for x, (arm, (name, colour, marker)) in enumerate(ARMS.items()):
        g = [n for n in N if n["arm"] == arm]
        rows: dict = {}
        for v in sorted(test_score(n, "used") for n in g):
            rows.setdefault(round(v / 0.035), []).append(v)
        for row in rows.values():
            step = min(0.075, 0.6 / len(row))
            left.scatter([x + step * (i - (len(row) - 1) / 2) for i in range(len(row))], row, s=17, marker=marker, color=colour, edgecolors="white", linewidths=0.4, zorder=3)
        for values, kind in (([test_score(n, "used") for n in g], dict(color=INK)), ([test_score(n, "blank") for n in g], dict(color=MUTED, alpha=0.55))):
            m, s = ms(values)
            left.errorbar(x + 0.42, m, yerr=s, marker="_", markersize=9, markeredgewidth=1.8, linewidth=1.1, zorder=4, **kind)
        right.scatter([test_value(n, "loudness") for n in g], [test_score(n, "used") for n in g], s=20, marker=marker, color=colour, edgecolors="white", linewidths=0.5, zorder=3, label=name.replace("\n", " "))
    left.set_xticks(range(len(ARMS)), [name for name, *_ in ARMS.values()])
    left.set(xlim=(-0.5, len(ARMS) - 0.35), ylabel="solved after another puzzle")
    left.set_title("(a) The next puzzle, each network (grey bar: from a blank state)", fontsize=8.5, color=INK, loc="left")
    right.set_xlabel("loudness of the board, before any change", fontsize=8)
    right.set_title("(b) Loudness and the next puzzle", fontsize=8.5, color=INK, loc="left")
    right.legend(fontsize=6.6, frameon=False, handletextpad=0.2, borderaxespad=0.2, labelspacing=0.3)
    for ax in (left, right):
        ax.set_ylim(-0.03, 1.04)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
        ax.yaxis.label.set_size(8)
        style(ax)
        ax.tick_params(labelsize=7.5)
    left.grid(False, axis="x")
    save(fig, "fig11-sudoku")


def remedy_groups(E) -> dict:
    ref = [e for e in E if e["variant"] == "leaky-layernorm" and e["cells"] == 5 and not e["study"].startswith(("cause-", "remedy-"))]
    return {"ref": ref, **{name: [e for e in E if e["study"].split("-r")[0] == study] for name, (study, *_) in REMEDIES.items()}}


def remedy_numbers(E, verdict, look) -> dict:
    """LayerNorm per cell with one change in training, against the 60 networks without a change; all were tested in one session."""
    groups, out = remedy_groups(E), {}
    if [len(g) for g in groups.values()] != [60, 20, 20, 20]:
        raise SystemExit("remedies: networks are missing")
    ref = groups["ref"]
    for name, g in groups.items():
        fit = [e for e in g if own(e) >= 0.5]
        for key, value in (("usual", own), ("after", after), ("loudness", loudness)):
            out |= {f"rem_{name}_{key}": fmt(value(e) for e in g), f"rem_{name}_{key}_mean": f"{ms([value(e) for e in g])[0]:.2f}"}
        out |= {f"rem_{name}_loss": fmt(own(e) - after(e) for e in fit) if len(fit) > 1 else "none", f"rem_{name}_able": str(len(fit)), f"rem_{name}_high": f"{sum(after(e) >= 0.9 for e in g)} of {len(g)}"}
        if name == "ref":
            continue
        v = verdict["arms"][name]
        for value, recorded in ((after, v["afterTheChange"]["arm"]), (own, v["usualTest"]["arm"]), (loudness, v["loudness"]["arm"])):
            equal(ms([value(e) for e in g])[0], recorded["mean"], f"remedies, {name}")
        sign = lambda x: f"{x:.1f}".replace("-", "−")
        out |= {f"rem_{name}_word": v["verdict"].replace("-", " "), f"rem_{name}_price": v["price"].replace("-", " "), f"rem_{name}_louder": v["loudness"]["verdict"].replace("-", " "),
                f"rem_{name}_ratio": sign(pooled([after(e) for e in g], [after(e) for e in ref])), f"rem_{name}_loudness_ratio": sign(pooled([loudness(e) for e in g], [loudness(e) for e in ref])),
                f"rem_{name}_p": small_p(v["afterTheChange"]["fisherP"])}
        losing = [e for e in g if score(e, "blank") - score(e, "used") > MIN_LOSS]  # as in the reading check; descriptive
        out[f"rem_{name}_losing"] = str(len(losing))
        if losing:
            back = lambda t: [(score(e, t) - score(e, "used")) / (score(e, "blank") - score(e, "used")) for e in losing]
            flat = lambda text: text.replace("-0.00", "0.00")
            out |= {f"rem_{name}_again": flat(fmt(back("loud"), 2)), f"rem_{name}_eight": flat(fmt(back("loud8"), 2)), f"rem_{name}_bottom": fmt(back("bottom"), 2), f"rem_{name}_losing_loud": short(st.fmean(map(loudness, losing))), f"rem_{name}_other_loud": short(st.fmean(loudness(e) for e in g if e not in losing))}
    out["rem_below"] = str(sum(after(e) < 0.9 for name in ("loud", "split") for e in groups[name]))
    # a look with separate code and 24 old mazes, after the verdict (descriptive); of the reference every third network
    seen = {name: [r for r in look if r["study"].split("-r")[0] == study] for name, (study, *_) in REMEDIES.items()} | {"ref": [r for r in look if not r["study"].startswith("remedy-")]}
    if sorted(map(len, seen.values())) != [20, 20, 20, 20]:
        raise SystemExit("the look at the remedies: networks are missing")
    for name, rows in seen.items():
        out |= {f"rem_look_{name}_memory": short(st.fmean(r["memory"]["32"] for r in rows)), f"rem_look_{name}_soon": short(st.fmean(r["memory"]["8"] for r in rows)), f"rem_look_{name}_half": short(st.fmean(r["half"] for r in rows))}
    return out


def remedy_table(values) -> str:
    names = {"ref": "LayerNorm per cell (60)", "loud": "Input 4 times as large (20)", "split": "Input normalized apart (20)", "used": "Trained from used states (20)"}
    rows = ["| Networks | Usual test | Next problem | At 0.9 or more on it | Loudness of the input | Price | Verdict |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for a, name in names.items():
        rows.append(f"| {name} | " + " | ".join(values[f"rem_{a}_{k}"] for k in ("usual", "after", "high", "loudness")) + (" | – | – |" if a == "ref" else f" | {values[f'rem_{a}_price']} | {values[f'rem_{a}_word']} |"))
    return "\n".join(rows)


def floor_numbers(E, verdict) -> dict:
    """LayerNorm per cell with a constant next to the variance, against the 60 networks without it; all were tested in one session."""
    arm, ref = [e for e in E if e["variant"].startswith(FLOOR[0])], [e for e in E if e["variant"] == "leaky-layernorm"]
    if (len(arm), len(ref)) != (20, 60):
        raise SystemExit("the floor: networks are missing")
    quiet, out, fit = (lambda e: mean_of(e, "silence", "quiet")), {}, [e for e in arm if own(e) >= 0.5]
    recorded = {"usual": verdict["score"]["usualTest"]["arm"], "after": verdict["score"]["afterTheChange"]["arm"], "loudness": verdict["loudness"]["arm"], "quiet": verdict["quiet"]["arm"]}
    for key, value in (("usual", own), ("after", after), ("loudness", loudness), ("quiet", quiet)):
        a, b = [value(e) for e in arm], [value(e) for e in ref]
        equal(ms(a)[0], recorded[key]["mean"], f"the floor, {key}")
        out |= {f"floor_{key}": fmt(a), f"floor_{key}_mean": f"{ms(a)[0]:.2f}", f"floor_ref_{key}": fmt(b), f"floor_{key}_ratio": f"{pooled(a, b):.1f}".replace("-", "−")}
    high = lambda g: f"{sum(after(e) >= 0.9 for e in g)} of {len(g)}"
    return out | {"floor_verdict": verdict["verdict"].replace("-", " "), "floor_word": verdict["score"]["verdict"].replace("-", " "), "floor_price": verdict["price"].replace("-", " "), "floor_constant": str(verdict["constant"]),
                  "floor_loss": fmt(own(e) - after(e) for e in fit), "floor_able": str(len(fit)), "floor_high": high(arm), "floor_ref_high": high(ref), "floor_p": small_p(verdict["score"]["afterTheChange"]["fisherP"])}


def floor_pilot_numbers(folder: Path) -> dict:
    """The pilots with a constant c in LayerNorm, two networks each. The rule asks for one network that holds the task and a mean share of quiet cells above 0.5.
    The size of the drive (standard deviation over the channels of a cell, median over cells) was measured after the verdicts."""
    out, read = {}, lambda path: json.loads(path.read_text(encoding="utf-8"))
    for c, name in ((1, "one"), (2, "two"), (4, "four")):
        if not (folder / f"pilot-{c}.json").exists():
            continue
        p = read(folder / f"pilot-{c}.json")
        quiet = st.fmean(n["quiet"] for n in p["networks"])
        word = "does-not-hold" if not any(n["passes"] for n in p["networks"]) else "goes-on" if quiet > 0.5 else "too-busy"
        if word != p["verdict"] or len(p["networks"]) != 2:
            raise SystemExit(f"the pilot with c = {c}: {word} here, {p['verdict']} in the record")
        out |= {f"floorpilot_{name}_quiet": f"{quiet:.2f}", f"floorpilot_{name}_word": word.replace("-", " "), f"floorpilot_{name}_late": " and ".join(f"{v:.2f}" for v in sorted(n["inAndLongAt4T"] for n in p["networks"]))}
    sizes = [r for q in sorted((folder / "look").glob("drive_size*.json")) for r in read(q)]
    arm = [(r["sigma_5_25_50_75_95"][2], int(r["variant"].removeprefix(FLOOR[0]) or 1)) for r in sizes if r["variant"].startswith(FLOOR[0])]  # (median drive, c)
    usual = [r["sigma_5_25_50_75_95"][2] for r in sizes if r["variant"] == "leaky-layernorm"]
    grown = [v for v, _ in arm if v > 2 * max(usual)]
    taken = max(1 - v / math.hypot(v, c) for v, c in arm if v in grown)  # by how much c lowers the output of a cell of median drive
    return out | {"floorpilot_networks": str(len(arm)), "floorpilot_grown": str(len(grown)), "floorpilot_grown_least": f"{min(grown):.1f}", "floorpilot_grown_taken": f"{taken:.2f}", "floorpilot_usual_range": span(usual, 1), "floorpilot_usual_networks": str(len(usual))}


def notice_numbers(folder: Path) -> dict:
    """The pause between two mazes and the input that is loud where it changes, recounted from the raw records and compared with the recorded verdicts."""
    read = lambda part, name: json.loads((folder / part / name).read_text(encoding="utf-8"))
    part_of = lambda solved: solved.count("1") / len(solved)
    score = lambda e, k: st.fmean(part_of(s["solved"][k]) for s in e["sets"].values())
    with_se = lambda v: told({"n": len(v), "mean": ms(v)[0], "se": ms(v)[1]})
    group = lambda E, name: [e for e in E if e["group"] == name]
    fresh = lambda E: [e for e in group(E, "layernorm") if e["seed"] not in LOOKED]
    level = lambda E, k: short(st.fmean(score(e, k) for e in E))

    def back(E, treated, used, blank) -> list:
        """Share of the loss that comes back, over the networks that lose at least 0.1."""
        return [(treated(e) - used(e)) / (blank(e) - used(e)) for e in E if blank(e) - used(e) >= 0.1]

    def verdict(v, above, below) -> str:
        return above if ms(v)[0] - 2 * ms(v)[1] > 0.5 else below if ms(v)[0] + 2 * ms(v)[1] < 0.5 else "unclear"

    def same(ours, recorded, what):
        if ours != recorded:
            raise SystemExit(f"{what}: {ours} here, {recorded} in the recorded verdict")

    of = lambda k: (lambda e: score(e, k))
    E, V = read("pause", "measures.json")["entries"], read("pause", "verdict.json")
    after = {k: back(fresh(E), of(f"pause-{k}"), of("used"), of("blank")) for k in ("16", "32", "64", "128")}
    lose = [e for e in fresh(E) if score(e, "blank") - score(e, "used") >= 0.1]
    alone = [(score(e, "blank") - score(e, "empty")) / (score(e, "blank") - score(e, "used")) for e in lose]
    for k, v in after.items():
        equal(ms(v)[0], V["restored"][k]["mean"], f"the pause of {k} ticks")
    equal(ms(alone)[0], V["alone"]["mean"], "the empty field alone")
    same((verdict(after["128"], "forgets", "does-not-forget"), verdict(alone, "any-activity", "the-old-maze")), (V["verdict"], V["way"]), "the pause")
    forgot = [b for e, b in zip(lose, after["128"]) if st.fmean(s["trace"]["128"] for s in e["sets"].values()) < 0.01]
    stuck, L = [b for b in forgot if b < 0.5], group(E, "layernorm")
    out = {"pause_networks": str(len(E)), "pause_losing": str(len(lose)), "pause_back": with_se(after["128"]), "pause_alone": with_se(alone), "pause_alone_mean": short(ms(alone)[0]),
           "pause_sixteen": short(ms(after["16"])[0]), "pause_thirtytwo": short(ms(after["32"])[0]), "pause_sixtyfour": short(ms(after["64"])[0]),
           "pause_blank": level(L, "blank"), "pause_used": level(L, "used"), "pause_after": level(L, "pause-128"), "pause_empty": level(L, "empty"),
           "pause_forgot": str(len(forgot)), "pause_forgot_free": str(len(forgot) - len(stuck)), "pause_forgot_stuck": str(len(stuck)), "pause_forgot_most": short(max(stuck))}
    E, V = read("change", "measures.json")["entries"], read("change", "verdict.json")
    late = lambda kind: (lambda e: st.fmean(score(e, f"{kind}-{place}") for place in range(3, 9)))
    moved = lambda k: (lambda e: part_of(e["moved"]["solved"][k]))
    shares = {k: back(fresh(E), of(k), of("plain-2"), of("blank")) for k in ("adapting-2", "wrong", "loud")}
    shares |= {"row": back(fresh(E), late("adapting"), late("plain"), of("blank")), "small": back(fresh(E), moved("adapting-2"), moved("plain-2"), moved("blank"))}
    for k, v in shares.items():
        equal(ms(v)[0], V["restored"][k]["mean"], f"the loud change, {k}")
    same((verdict(shares["adapting-2"], "above", "does-not-notice"), verdict(shares["row"], "lasts", "fades"), verdict(shares["small"], "small-too", "not-small"), 0),
         (V["verdict"], V["row"], V["small"], len(V["harmed"])), "the loud change")
    L = group(E, "layernorm")
    last = [(score(e, "adapting-8") - score(e, "plain-8")) / (score(e, "blank") - score(e, "plain-2")) for e in fresh(E) if score(e, "blank") - score(e, "plain-2") >= 0.1]
    return out | {"notice_networks": str(len(E)), "notice_harmed": "none" if not V["harmed"] else str(len(V["harmed"])), "notice_back": with_se(shares["adapting-2"]), "notice_wrong": with_se(shares["wrong"]), "notice_loud": with_se(shares["loud"]),
                  "notice_row": with_se(shares["row"]), "notice_small": with_se(shares["small"]), "notice_second": short(ms(shares["adapting-2"])[0]), "notice_eighth": short(ms(last)[0]),
                  "notice_used": level(L, "plain-2"), "notice_after": level(L, "adapting-2"), "notice_worst": short(max(score(e, "plain-2") - score(e, "adapting-2") for e in E))}


def remedy_figure(E, TERRITORY, WITH_FLOOR=()):
    """(a) every network on the next problem, one column per way of training; (b) loudness of the input against that score."""
    groups = remedy_groups(E)
    label, colour, marker = KINDS["layernorm"]
    columns = [("LayerNorm\nper cell\n", colour, marker, groups["ref"]), *((text, c, m, groups[name]) for name, (_, text, c, m) in REMEDIES.items()), *([(*FLOOR[1:], WITH_FLOOR)] if WITH_FLOOR else []), ("LayerNorm\nper 32\ncells", *KINDS["territory"][1:], TERRITORY)]
    single = len(columns) - 1  # all columns but the last normalize every cell on its own
    fig, (dots, plane) = plt.subplots(1, 2, figsize=(9.2, 2.9), gridspec_kw={"width_ratios": [1.6, 1], "wspace": 0.18})
    big = {"P": 30}  # a filled plus looks smaller than the other marks
    for x, (_, c, m, g) in enumerate(columns):
        column = []  # each dot goes to the free place nearest to the middle of its column
        for v in sorted(after(e) for e in g):
            side = next(d for k in range(200) for d in (0.055 * ((k + 1) // 2) * (1 if k % 2 else -1),) if all(abs(d - q) > 0.05 or abs(v - w) > 0.03 for q, w in column))
            column.append((side, v))
        dots.scatter([x + d for d, _ in column], [v for _, v in column], s=big.get(m, 17), marker=m, color=c, edgecolors="white", linewidths=0.5, zorder=3)
        mean, se = ms([after(e) for e in g])
        dots.errorbar(x + 0.45, mean, yerr=se, color=INK, marker="_", markersize=9, markeredgewidth=1.8, linewidth=1.1, zorder=4)
    dots.axvline(single - 0.28, color=GRID, linewidth=1)
    dots.set_xticks(range(len(columns)), [f"{name}\n({len(g)})" for name, _, _, g in columns])
    dots.set_xlim(-0.5, single + 0.65)
    dots.set_ylabel("solved after a new maze", fontsize=8)
    dots.set_title("(a) Each network, with mean and s.e.", fontsize=8.5, color=INK, loc="left")
    for _, c, m, g in columns[:single]:
        plane.scatter([loudness(e) for e in g], [after(e) for e in g], s=big.get(m, 17), marker=m, color=c, edgecolors="white", linewidths=0.5, zorder=3)
    plane.set_xlabel("loudness of the input, before any change", fontsize=8)
    plane.set_title(f"(b) The first {('four', 'five')[single - 4]} against loudness, marks as in (a)", fontsize=8.5, color=INK, loc="left")
    for ax in (dots, plane):
        ax.set_ylim(-0.03, 1.04)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
        style(ax)
        ax.tick_params(labelsize=7.5)
    dots.grid(False, axis="x")
    save(fig, "fig15-remedies")


def quiet_numbers(N, verdict) -> dict:
    """The sudoku networks with a board one quarter and one sixteenth as large."""
    out = {"soft_verdict": verdict["verdict"].replace("-", " "), "soft_rho": f"{verdict['sign']['r']:.2f}", "soft_rho_p": small_p(verdict["sign"]["p"]), "soft_sign": verdict["sign"]["verdict"].replace("-", " ")}
    for a, v in {**verdict["arms"], "cell": verdict["reference"]}.items():
        g = [n for n in N if n["arm"] == a]
        equal(ms([test_score(n, "used") for n in g])[0], v["scores"]["used"]["mean"], f"quiet board, {a}")
        out |= {f"soft_{a}_blank": fmt(test_score(n, "blank") for n in g), f"soft_{a}_used": fmt(test_score(n, "used") for n in g), f"soft_{a}_loss": fmt(test_score(n, "blank") - test_score(n, "used") for n in g if test_score(n, "blank") >= 0.5),
                f"soft_{a}_loud": fmt(test_score(n, "loud") for n in g), f"soft_{a}_shaken": fmt(test_score(n, "shaken") for n in g), f"soft_{a}_loudness": f"{ms([test_value(n, 'loudness') for n in g])[0]:.2f}",
                f"soft_{a}_old": f"{st.fmean(test_value(n, 'oldDigits') for n in g):.2f}", f"soft_{a}_able": str(v["able"]), f"soft_{a}_losing": str(v["losing"]), f"soft_{a}_word": v["verdict"].replace("-", " "), f"soft_{a}_sound": v["sound"].replace("-", " "),
                f"soft_{a}_quieter": v["loudness"]["verdict"].replace("-", " "), f"soft_{a}_adds": f"{ms([test_value(n, 'oneDigitAdds') for n in g])[0]:.2f}", f"soft_{a}_price": v["price"]["verdict"].replace("-", " "),
                f"soft_{a}_printed": f"{st.fmean(st.fmean(n['tests'][s]['shown']['used'] for s in n['tests']) for n in g):.2f}", f"soft_{a}_loudness_se": fmt(test_value(n, "loudness") for n in g),
                f"soft_{a}_blank_mean": f"{ms([test_score(n, 'blank') for n in g])[0]:.2f}", f"soft_{a}_used_mean": f"{ms([test_score(n, 'used') for n in g])[0]:.2f}"}
        size = {"quarter": 1 / 4, "sixteenth": 1 / 16}.get(a)
        if size:
            clear(rank_test([test_score(n, "used") for n in g], [test_score(n, "used") for n in N if n["arm"] == "cell"]), f"the next sudoku, {a}")
        if size:  # how far training turned the quiet board up again
            out[f"soft_{a}_up"] = f"{ms([test_value(n, 'oneDigitAdds') for n in g])[0] / (size * ms([test_value(n, 'oneDigitAdds') for n in N if n['arm'] == 'cell'])[0]):.1f}"
        left = [test_score(n, "used") / test_score(n, "blank") for n in g if test_score(n, "blank") >= 0.5]
        if len(set(left)) > 1:  # within one arm; the rule asks over both arms together
            out[f"soft_{a}_rho"] = f"{rank_correlation([test_value(n, 'loudness') for n in g if test_score(n, 'blank') >= 0.5], left):.2f}"
        if v["restored"]:
            out |= {f"soft_{a}_back_{t}": f"{s['mean']:.2f} ± {s['se']:.2f}" for t, s in v["restored"].items()}
    return out


def quiet_table(values: dict) -> str:
    names = {"cell": "As in the sudoku study", "quarter": "One quarter", "sixteenth": "One sixteenth"}
    rows = ["| Size of the board | Usual test | Next puzzle | With a louder board | Loudness | Old digits | New printed digits | Verdict |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    rows += [f"| {name} | " + " | ".join(values[f"soft_{a}_{k}"] for k in ("blank", "used", "loud", "loudness_se", "old", "printed", "word")) + " |" for a, name in names.items()]
    return "\n".join(rows)


def quiet_figure(N, STUDY):
    """The arms differ only in the size of the board. Loudness against (a) the share of the usual score that is left on the next puzzle, (b) the old digits that stay."""
    arms = (("sixteenth", "1/16", "#a3195b", "D"), ("quarter", "1/4", "#6250d6", "X"), ("cell", "usual size", COLOR["leaky-layernorm"], "o"), ("loud", "4 times", "#eda100", "s"))
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 2.5), gridspec_kw={"wspace": 0.22})
    panels = ((lambda n: test_score(n, "used") / test_score(n, "blank"), "share of the usual score\nleft on the next puzzle", "(a) What is left"),
              (lambda n: test_value(n, "oldDigits"), "cells that still show\nthe old digit", "(b) What stays of the last solution"))
    for ax, (value, label, title) in zip(axes, panels):
        for arm, name, colour, marker in arms:
            g = [n for n in (STUDY if arm == "loud" else N) if n["arm"] == arm and test_score(n, "blank") >= 0.5]
            x, y = [test_value(n, "loudness") for n in g], [value(n) for n in g]
            ax.scatter(x, y, s=20, marker=marker, color=colour, edgecolors="white", linewidths=0.5, zorder=3)
            low = st.fmean(y) < 0.5  # the name stands above low points and below high ones
            ax.annotate(name, (st.fmean(x), max(y) if low else min(y)), xytext=(0, 6 if low else -7), textcoords="offset points", ha="center", va="bottom" if low else "top", fontsize=7.5, color=INK)
        ax.set(ylim=(-0.05, 1.07), xlim=(0, 0.8), xlabel="loudness of the board, before any change", ylabel=label)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
        ax.set_title(title, fontsize=8.5, color=INK, loc="left")
        ax.xaxis.label.set_size(8)
        ax.yaxis.label.set_size(8)
        style(ax)
        ax.tick_params(labelsize=7.5)
    save(fig, "fig14-quiet")


def release_numbers(N, verdict) -> dict:
    """The sudoku networks with a board one sixteenth as large, when the next board enters 4, 16 or 64 times as large at first."""
    val = lambda n, c, k="solved": st.fmean(s[c][k] for s in n["tests"].values())
    losing = [n for n in N if val(n, "blank") - val(n, "used") >= MIN_LOSS]
    back = lambda c: [(val(n, c) - val(n, "used")) / (val(n, "blank") - val(n, "used")) for n in losing]
    out = {"release_verdict": verdict["verdict"].replace("-", " "), "release_why": (verdict.get("why") or "none").replace("-", " "), "release_losing": str(len(losing))}
    for c in ("four", "sixteen", "sixtyfour", "other"):
        equal(ms(back(c))[0], verdict["restored"][c]["mean"], f"letting go, {c}")
        m, s = ms(back(c))
        out[f"release_{c}"] = f"{m:.2f} ± {s:.2f}"
    for c in N[0]["tests"]["release-in"]:
        key = c.replace("_", "")  # sixteen_blank: the same loud board from a blank state
        out |= {f"release_{key}_solved": fmt(val(n, c) for n in N), f"release_{key}_old": f"{st.fmean(val(n, c, 'old') for n in N):.2f}", f"release_{key}_printed": f"{st.fmean(val(n, c, 'printed') for n in N):.2f}"}
    return out


def release_table(values: dict) -> str:
    names = {"used": "The new board at its trained size", "four": "The new board, 4 times", "sixteen": "The new board, 16 times", "sixtyfour": "The new board, 64 times", "other": "A third puzzle, 16 times", "blank": "From a blank state"}
    rows = ["| In the first 16 ticks | Solved | Comes back | Old digits | New printed digits |", "| --- | --- | --- | --- | --- |"]
    rows += [f"| {name} | {values[f'release_{c}_solved']} | {values.get(f'release_{c}', '–')} | {values[f'release_{c}_old']} | {values[f'release_{c}_printed']} |" for c, name in names.items()]
    return "\n".join(rows)


def larger_numbers(N, verdict, R) -> dict:
    """The 25 lattices trained on 7x7 mazes; LayerNorm among them against the 15 networks trained on 5x5 mazes on the same platform."""
    part = lambda n, key, t=None: st.fmean(s[key][t] if t else s[key] for s in n["reading"].values())
    names = {"none": "leaky-none", "ln": "leaky-layernorm", "astro": "leaky-astro", "nodiff": "leaky-astro-nodiff", "fast": "leaky-astro-fast"}
    groups = {**{k: [n for n in N if n["variant"] == v] for k, v in names.items()}, "small": [e for e in R if e.get("group") == "layernorm-mi300x"]}
    if [len(g) for g in groups.values()] != [5] * 5 + [15]:
        raise SystemExit("larger mazes: networks are missing")
    blank, used, loud = (lambda n: part(n, "scores", "blank")), (lambda n: part(n, "scores", "used")), (lambda n: part(n, "loudness"))
    lost = lambda n: blank(n) - used(n)
    out = {"big_verdict": verdict["verdict"].replace("-", " "), "big_sign": verdict["sign"]["verdict"].replace("-", " "), "big_rho": f"{verdict['sign']['r']:.2f}".replace("-", "−"), "big_rho_p": small_p(verdict["sign"]["p"]),
           "big_able": str(verdict["sign"]["able"])}
    for k, g in groups.items():
        out |= {f"big_{k}_blank": fmt(map(blank, g)), f"big_{k}_used": fmt(map(used, g)), f"big_{k}_loss": fmt(map(lost, g)), f"big_{k}_loudness": fmt(map(loud, g)), f"big_{k}_losing": str(sum(lost(n) >= MIN_LOSS for n in g)), f"big_{k}_loss_mean": f"{ms([lost(n) for n in g])[0]:.2f}"}
    able = [n for n in groups["fast"] if blank(n) >= 0.5]  # quiet and nevertheless not losing
    out |= {"big_fast_able": str(len(able)), "big_fast_able_loudness": span([loud(n) for n in able]), "big_fast_able_loss_max": f"{max(lost(n) for n in able):.2f}"}
    for key, value in (("loss", lost), ("loudness", loud)):
        gap = pooled([value(n) for n in groups["ln"]], [value(n) for n in groups["small"]])
        equal(gap, verdict[key]["difference"] / verdict[key]["pooledSe"], f"larger mazes, {key}")
        out[f"big_{key}_ratio"] = f"{gap:.1f}".replace("-", "−")
    return out


def larger_table(values: dict) -> str:
    names = {"none": "No regulator", "ln": "LayerNorm per cell", "astro": "Astrocyte per 32 cells", "nodiff": "Astrocyte without diffusion", "fast": r"Astrocyte with $\tau = 1$", "small": r"LayerNorm per cell, trained on $5\times5$ mazes (15)"}
    rows = ["| Lattices (5 each) | Usual test | Next problem | Loss | Lose 0.1 or more | Loudness of the input |", "| --- | --- | --- | --- | --- | --- |"]
    rows += [f"| {name} | " + " | ".join(values[f"big_{k}_{c}"] for c in ("blank", "used", "loss", "losing", "loudness")) + " |" for k, name in names.items()]
    return "\n".join(rows)


def published_numbers(verdict) -> dict:
    every = verdict["networks"]
    out = {"pub_verdict": verdict["verdict"].replace("-", " "), "pub_n": str(len(every)), "pub_counted": str(verdict["all"]["counted"]), "pub_losing": str(verdict["all"]["losing"]), "pub_keeping": str(verdict["all"]["keeping"]),
           "pub_sound": str(verdict["all"]["sound"]).replace("-", " "), "pub_behind": str(verdict["all"]["stillBehind"])}
    for task, short in (("maze", "maze"), ("sudoku", "sudoku")):
        g = [n for n in every.values() if n["task"] == task and n["verdict"] != "not-reproduced"]
        out |= {f"pub_{short}_counted": str(len(g)), f"pub_{short}_losing": str(sum(n["verdict"] == "loses" for n in g)), f"pub_{short}_word": verdict["byTask"][task]["word"]}
        for t in ("blank", "used", "loud", "shaken", "high", "low"):
            v = [n["scores"][t] for n in g]
            out |= {f"pub_{short}_{t}": f"{st.fmean(v):.2f}", f"pub_{short}_{t}_range": f"{min(v):.2f} to {max(v):.2f}"}
    for name, short in (("hrm-maze", "hrm_maze"), ("hrm-sudoku", "hrm_sudoku")):
        n = every[name]
        out |= {f"pub_{short}_{t}": f"{n['scores'][t]:.3f}" for t in ("blank", "used", "loud", "shaken", "high", "low")}
        back = lambda t: (n["scores"][t] - n["scores"]["used"]) / (n["scores"]["blank"] - n["scores"]["used"])
        out |= {f"pub_{short}_back_{t}": f"{back(t):.2f}" for t in ("loud", "shaken", "high", "low")}
    trm = [n for k, n in every.items() if k.startswith("trm-maze")]
    heard = lambda group: sorted(n["loudness"]["running"] for n in group)
    out |= {"pub_hrm_maze_loudness": f"{every['hrm-maze']['loudness']['running']:.2f}", "pub_trm_maze_loudness": f"{heard(trm)[0]:.2f} to {heard(trm)[-1]:.2f}",
            "pub_sudoku_loudness": " to ".join(f"{v:.2f}" for v in (heard(n for n in every.values() if n["task"] == "sudoku")[0], heard(n for n in every.values() if n["task"] == "sudoku")[-1]))}
    out |= {"pub_trm_maze_blank": f"{min(n['scores']['blank'] for n in trm):.2f} to {max(n['scores']['blank'] for n in trm):.2f}", "pub_trm_maze_used": f"{min(n['scores']['used'] for n in trm):.2f} to {max(n['scores']['used'] for n in trm):.2f}"}
    failing = [n for n in every.values() if n["task"] == "sudoku" and n["verdict"] == "loses"]
    back = {t: [(n["scores"][t] - n["scores"]["used"]) / (n["scores"]["blank"] - n["scores"]["used"]) for n in failing] for t in ("high", "loud")}
    part = sorted(v for v in back["high"] if v < 0.9)
    printed = sorted(n["shown"]["used"] for n in failing)
    out |= {"pub_sudoku_high_all": str(sum(v >= 0.9 for v in back["high"])), "pub_sudoku_high_part": f"{part[0]:.2f} to {part[-1]:.2f}", "pub_sudoku_not_heard": str(sum(n["sound"] == "not-heard" for n in failing)),
            "pub_sudoku_printed": f"{printed[0]:.2f} to {printed[-2]:.2f}", "pub_sudoku_printed_best": f"{printed[-1]:.2f}"}
    return out


def oldanswer_numbers(verdict) -> dict:
    """What the published sudoku solvers show 16 steps after the puzzle was exchanged."""
    every, course = verdict["networks"], lambda n, start, key: n["course"][start][key]["16"]
    held = [n for n in every.values() if n["verdict"] == "holds-on"]
    free = [n for n in every.values() if n["verdict"] != "holds-on"]
    span = lambda v, digits=2: f"{min(v):.{digits}f} to {max(v):.{digits}f}"
    if len(held) != verdict["holding"]:
        raise SystemExit("old answer: the count differs from the recorded verdict")
    return {"old_n": str(len(every)), "old_hold": str(len(held)), "old_verdict": verdict["verdict"].replace("-", " "), "old_share": span([course(n, "kept", "old") for n in held]),
            "old_new": span([course(n, "kept", "new") for n in held]), "old_printed": span([course(n, "kept", "printed") for n in held]), "old_free_share": span([course(n, "kept", "old") for n in free]),
            "old_scrambled_printed": span([course(n, "scrambled", "printed") for n in held]), "old_scrambled_back": span([n["scrambled"]["share"] for n in every.values()]),
            "old_any": str(sum(n["scrambled"]["verdict"] == "any-state-holds" for n in every.values()))}


def route_numbers(verdict) -> dict:
    """What the published maze HRM shows 16 steps after its maze was exchanged."""
    c = verdict["course"]
    return {"route_verdict": verdict["verdict"].replace("-", " "), "route_trace": verdict["trace"].replace("-", " "), "route_n": str(verdict["mazes"]), "route_new": f"{c['kept']['new']['16']:.2f}",
            "route_new_usual": f"{c['usual']['new']['16']:.2f}", "route_old": f"{c['kept']['old']['16']:.2f}", "route_walls": f"{c['kept']['walls']['16']:.3f}", "route_solved": f"{c['kept']['solved']['16']:.3f}"}


def answers_numbers(verdict, R) -> dict:
    """The wrong answers of our lattices, cell by cell: shares of the new route, of the old one and of other open cells marked as route."""
    out = {"cells_n": str(verdict["primary"]), "cells_old_word": verdict["verdict"]["old"].replace("-", " "), "cells_new_word": verdict["verdict"]["new"].replace("-", " ")}
    ends = lambda s, digits=2: f"{s['mean']:.{digits}f}"
    for t in ("blank", "used", "loud"):
        for k in ("old", "new", "other", "wrong"):
            s = verdict["summary"][t][k]
            out |= {f"cells_{t}_{k}": f"{s['mean']:.3f} ± {s['se']:.3f}" if k != "wrong" else f"{s['mean']:.1f}", f"cells_{t}_{k}_mean": ends(s, 2 if k != "wrong" else 1)}
    for g, short in (("layernorm", "ln"), ("territory", "terr"), ("astro", "astro"), ("onecell", "one")):
        for part in ("losing", "others"):
            s = verdict["groups"][g][part]
            if s:
                out |= {f"cells_{short}_{part}_{k}": ends(s["used"][k], 2 if k != "wrong" else 1) for k in ("old", "new", "other", "wrong")}
                out |= {f"cells_{short}_{part}_n": str(s["used"]["score"]["n"]), f"cells_{short}_{part}_loud_new": ends(s["loud"]["new"])}
    by = {(n["study"], n["run"]): n for n in verdict["networks"]}
    # the failing networks that neither clearing the bottom layers nor a louder maze frees, four or eight times as large
    failing = [e for e in R if e["group"] == "layernorm" and e["seed"] not in LOOKED and score(e, "blank") - score(e, "used") >= MIN_LOSS]
    back = lambda e, t: (score(e, t) - score(e, "used")) / (score(e, "blank") - score(e, "used"))
    rest = [e for e in failing if max(back(e, t) for t in ("bottom", "loud", "loud8")) <= 0.5]
    span = lambda v: f"{min(v):.2f} to {max(v):.2f}"
    out |= {"hear_half_eight": str(sum(back(e, "loud8") > 0.5 for e in failing)), "hear_half_any": str(len(failing) - len(rest)), "hear_rest": str(len(rest)),
            "hear_rest_walls": span([mean_of(e, "reading", "readIn") for e in rest]), "hear_rest_new": span([by[e["study"], e["run"]]["used"]["new"] for e in rest])}
    for e in R:  # the two checks ran the same networks on the same mazes
        equal(score(e, "used"), by[e["study"], e["run"]]["used"]["score"], f"cell by cell, {e['study']}/{e['run']}")
    fresh = sorted((e for e in R if e["group"] == "layernorm" and e["seed"] not in LOOKED), key=loudness)
    shown = lambda group, k: [by[e["study"], e["run"]]["used"][k] for e in group]
    for k in ("old", "new"):
        out[f"cells_rho_{k}"] = f"{rank_correlation([loudness(e) for e in fresh], shown(fresh, k)):.2f}"
        out |= {f"cells_{name}_{k}": f"{st.fmean(shown(third, k)):.2f}" for name, third in (("quiet", fresh[:len(fresh) // 3]), ("loudest", fresh[-(len(fresh) // 3):]))}
    return out


def hrm_answers_numbers(folder: Path) -> dict:
    """What is left of the old maze in the answers of the published maze HRM."""
    with np.load(folder / "answers.npz") as z:
        solutions, usual, kept, loud = z["solutions"], z["usual"], z["kept"], z["loud"]
    known, right = (usual == solutions).all(1), np.roll(solutions, -1, 0)
    ends, goal = (solutions == 3) | (solutions == 4), solutions == 4
    still = lambda answer: ((answer == 4) & goal).any(1)[known]
    solved = lambda answer: ((answer == right) | ends).all(1)[known]
    return {"goal_n": str(int(known.sum())), "goal_left": str(int(still(kept).sum())), "goal_left_loud": str(int(still(loud).sum())), "goal_ignored": f"{solved(kept).mean():.2f}",
            "goal_ignored_usual": f"{solved(np.roll(usual, -1, 0)).mean():.2f}", "goal_wrong_median": f"{np.median((kept != right).sum(1)[known]):.0f}", "goal_cells": str(solutions.shape[1])}


def stream_numbers(verdict) -> dict:
    """Eight mazes in a row without clearing the state."""
    p, pool = verdict["primary"], verdict["pool"]
    out = {"stream_verdict": verdict["verdict"].replace("-", " "), "stream_drift": f"{p['mean']:.3f} ± {p['se']:.3f}".replace("-", "−"), "stream_pool": pool["verdict"].replace("-", " "), "stream_ratio": f"{pool['ratio']:.1f}",
           "stream_cell_later": f"{pool['cell']['mean']:.3f} ± {pool['cell']['se']:.3f}", "stream_terr_later": f"{pool['territory']['mean']:.3f} ± {pool['territory']['se']:.3f}"}
    for g, short in (("fresh", "cell"), ("territory", "terr"), ("astro", "astro")):
        out |= {f"stream_{short}_{word}": f"{verdict['places'][g][k]['mean']:.2f}" for k, word in ((0, "first"), (1, "second"), (7, "eighth"))}
    return out


def louder_numbers(verdict) -> dict:
    """The published sudoku solvers and boards up to 16 times as large; the verdict covers the six that the first loud board had not freed."""
    first = {"trm-sudoku-att-1", "trm-sudoku-att-2"}
    six = {n: v for n, v in verdict["networks"].items() if n not in first}
    hold = [v for v in six.values() if v["verdict"] == "holds"]
    best = [max(p["share"] for p in v["treatments"].values() if p["usable"]) for v in hold]
    if len(six) != 6 or len(hold) != verdict["holds"] or sum(v["verdict"] == "freed" for v in six.values()) != verdict["freed"]:
        raise SystemExit("louder boards: the count differs from the recorded verdict")
    return {"louder_verdict": verdict["verdict"].replace("-", " "), "louder_n": str(len(six)), "louder_hold": str(verdict["holds"]), "louder_freed": str(verdict["freed"]), "louder_hold_best": f"{max(best):.2f}",
            "louder_hold_range": f"{min(best):.2f} to {max(best):.2f}"}


def contradiction_numbers(old: Path, hrm: Path) -> dict:
    """How often an answer of a published network contradicts its own input: after a missed change, and from the usual start."""
    missed, usual = {}, {}
    for path in sorted(old.glob("*/shown.npz")):
        with np.load(path) as z:
            miss = z["before"].astype(bool) & ~z["kept_solved_16"].astype(bool)
            missed[path.parent.name], usual[path.parent.name] = float((z["kept_printed_16"][miss] < 1).mean()), float((z["usual_printed_16"] < 1).mean())
    with np.load(hrm / "answers.npz") as z:
        boards, solutions, start, kept = z["boards"], z["solutions"], z["usual"], z["kept"]
    against = lambda a, board: (((a != board) & (board != 2)) | (np.isin(a, (1, 3, 4)) & (board == 2))).any(1)  # walls, start and goal must be those of the maze
    miss = (start == solutions).all(1) & ~(kept == np.roll(solutions, -1, 0)).all(1)
    values = sorted(missed.values())
    return {"self_sudoku_range": f"{values[0]:.2f} to {values[-1]:.2f}", "self_sudoku_all": str(sum(v == 1 for v in values)), "self_usual_max": f"{max([*usual.values(), float(against(start, boards).mean())]):.3f}",
            "self_hrm": f"{against(kept, np.roll(boards, -1, 0))[miss].mean():.3f}"}


def input_check_numbers(folder: Path, R) -> dict:
    """How many misses of our failing lattices contradict the maze itself: a wall is marked, or the start or the goal is not."""
    names = {(n["study"], n["run"]): n["answers"] for n in json.loads((folder / "record.json").read_text(encoding="utf-8"))["networks"]}
    shares = []
    with np.load(folder / "mazes.npz") as mazes:
        for e in R:
            if e["group"] != "layernorm" or e["seed"] in LOOKED or score(e, "blank") - score(e, "used") < MIN_LOSS:
                continue
            flagged = []
            with np.load(folder / names[e["study"], e["run"]]) as z:
                for s in SETS:
                    maze, route = np.roll(mazes[f"{s}_x"], -1, 0) > 0, np.roll(mazes[f"{s}_y"], -1, 0) > 0
                    answer = np.unpackbits(z[f"{s}_used"], axis=1)[:, :route[0].size].reshape(route.shape).astype(bool)
                    against = ((answer & ~maze[:, 0]) | ((maze[:, 1] | maze[:, 2]) & ~answer)).any((1, 2))
                    flagged.append(against[~(answer == route).all((1, 2))])
            shares.append(np.concatenate(flagged).mean())
    return {"self_lattice": f"{np.mean(shares):.2f}", "self_lattice_range": f"{min(shares):.2f} to {max(shares):.2f}"}


def published_table(verdict) -> str:
    """One row per network, the scores after 16 steps."""
    rows = ["| Network | Reported | From its usual start | After another puzzle | Board 4 times louder | A third puzzle louder | Answer state cleared | Other state cleared | Verdict |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for task, title in (("maze", "Mazes 30×30"), ("sudoku", "Sudoku")):
        for name, label in PUBLISHED.items():
            n = verdict["networks"].get(name)
            if n and n["task"] == task:
                rows.append(f"| {title}, {label} | {n['reported']:.3f} | " + " | ".join(f"{n['scores'][t]:.3f}" for t in ("blank", "used", "loud", "shaken", "high", "low")) + f" | {n['verdict'].replace('-', ' ')} |")
    return "\n".join(rows)


def published_figure(verdict, trained=None):
    """One line per published network: what it solves from its usual start and from the state another puzzle left. `trained`: {network: the latter once it was trained on from used states}."""
    names = [n for n in PUBLISHED if n in verdict["networks"]]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 2.6), gridspec_kw={"wspace": 0.34})
    marks = (("blank", "usual start", "o", "white", MUTED), ("used", "after another puzzle", "o", INK, INK), ("loud", "the same, louder board", "^", "#eda100", "white"), ("high", "the same, answer state cleared", "D", "#1baf7a", "white"))
    for ax, task, title in zip(axes, ("maze", "sudoku"), ("(a) 30×30 mazes", "(b) Extreme sudokus")):
        rows = [n for n in names if verdict["networks"][n]["task"] == task]
        for y, name in enumerate(reversed(rows)):
            s = verdict["networks"][name]["scores"]
            ax.plot([s["used"], s["blank"]], [y, y], color=GRID, linewidth=2.2, zorder=1)
            for k, (t, _, marker, face, edge) in enumerate(marks):
                ax.scatter(s[t], y, s=30, marker=marker, facecolors=face, edgecolors=edge, linewidths=0.9 if t == "blank" else 0.5, zorder=3 + k)
            if name in (trained or {}):
                ax.scatter(trained[name], y, s=44, marker="P", facecolors="#a3195b", edgecolors="white", linewidths=0.5, zorder=8)
        ax.set_yticks(range(len(rows)), [PUBLISHED[n] for n in reversed(rows)])
        ax.set(xlim=(-0.02, 1.02), ylim=(-0.6, len(rows) - 0.4))
        ax.set_xlabel("share of puzzles solved after 16 steps", fontsize=8)
        ax.set_title(title, fontsize=8.5, color=INK, loc="left")
        style(ax)
        ax.tick_params(labelsize=7.5)
        ax.grid(False, axis="y")
    if trained:
        marks = (*marks, ("asked", "the same, trained on from used states", "P", "#a3195b", "white"))
    handles = [plt.Line2D([], [], linestyle="", marker=m, markerfacecolor=f, markeredgecolor=e, markersize=5.5, label=label) for _, label, m, f, e in marks]
    fig.legend(handles=handles, fontsize=7.2, frameon=False, loc="upper center", ncol=len(marks), bbox_to_anchor=(0.5, 1.07), handletextpad=0.2, columnspacing=1.2)
    save(fig, "fig12-published")


# --------------------------------------------------------------------------------------- the exchange and the borrowed architecture

EXCHANGED = {"cell": "layernorm", "pool": "territory", "lone": "onecell", "gated": "astro"}  # the four kinds of networks, with their names in the macros
MAZE_SIZES = {"0.25": "quarter", "0.5": "half", "1": "full", "2": "double"}


def plain(word) -> str:
    return str(word).replace("-", " ")


def told(d, digits=3) -> str:
    """A described group of a verdict, written as fmt does."""
    return "none" if d is None or d["n"] < 2 else f"{d['mean']:.{digits}f} ± {d['se']:.{digits}f}".replace("-", "−")


def short(x, digits=2) -> str:
    return f"{x:.{digits}f}".replace("-", "−")


def share_numbers(name, s) -> dict:
    return {f"{name}_share": short(s["share"]), f"{name}_share_range": f"{short(s['low'])} to {short(s['high'])}", f"{name}_share_word": plain(s["verdict"])}


def exchange_numbers(D, parts) -> dict:
    """The exchange in trained networks. The means behind the three verdicts are recomputed from the single networks and compared with the recorded ones."""
    over = lambda e, get, board=None: st.fmean(get(s) for s in (e["boards"][board] if board else e["sets"]).values())
    of = lambda part, group: [e for e in parts[part] if e["group"] == group]
    out = {}
    for pair, name, kinds in (("layernorm", "norm", ("cell", "pool")), ("astrocyte", "astro", ("lone", "gated"))):
        v = D["cells"][pair]
        for kind in kinds:
            table = v["table"][EXCHANGED[kind]]
            for how in ("asIs", "own", "other"):
                loud, quiet = table[how]["loudness"], table[how]["quiet"]
                equal(st.fmean(over(e, lambda s: s[how]["loudness"]) for e in of("profiles", EXCHANGED[kind])), loud["mean"], f"exchange, {kind}, {how}")
                out |= {f"exch_{kind}_{how.lower()}": told(loud), f"exch_{kind}_{how.lower()}_mean": short(loud["mean"]), f"exch_{kind}_{how.lower()}_quiet": short(quiet["mean"])}
        out |= {f"exch_{name}_word": plain(v["verdict"]), f"exch_{name}_louder": told(v["louder"]), f"exch_{name}_quieter": told(v["quieter"]), **share_numbers(f"exch_{name}", v["share"])}
    L = D["loudness"]
    for kind in ("cell", "pool", "gated"):
        group = EXCHANGED[kind]
        for size, word in MAZE_SIZES.items():
            row = L["table"][group][size]
            for start in ("blank", "used"):
                equal(st.fmean(over(e, lambda s: s["scores"][f"{start}-{size}"]) for e in of("measure", group)), row[start]["mean"], f"exchange, {kind}, {word}, {start}")
                out |= {f"maze_{kind}_{word}_{start}": told(row[start]), f"maze_{kind}_{word}_{start}_mean": short(row[start]["mean"])}
            out |= {f"maze_{kind}_{word}_able": str(row["able"]), f"maze_{kind}_{word}_loss": told(row["loss"]), f"maze_{kind}_{word}_loss_mean": short(row["loss"]["mean"]) if row["loss"] else "none", f"kept_{kind}_{word}": short(row["used"]["mean"] / row["blank"]["mean"]) if row["blank"]["mean"] else "none"}
        out |= {f"maze_{kind}_loudness": told(L["loudness"][group]), f"maze_{kind}_loudness_mean": short(L["loudness"][group]["mean"]), f"maze_{kind}_loudness_half": short(L["loudness"][group]["mean"] / 2),
                f"maze_{kind}_loudness_double": short(L["loudness"][group]["mean"] * 2)}
    for kind in ("pool", "gated"):
        v = L[EXCHANGED[kind]]
        out |= {f"half_{kind}_word": plain(v["verdict"]), f"half_{kind}_able": str(v["able"]), f"half_{kind}_more": told(v["difference"]), f"half_{kind}_more_mean": short(v["difference"]["mean"]) if v["difference"] else "none"}
    if L["share"]:
        out |= {**share_numbers("half", L["share"]), "half_share_cells": str(L["share"]["networks"][0]), "half_share_pools": str(L["share"]["networks"][1])}
    B = D["size"]
    for name, row, group in (("small", "trained on 5x5", "layernorm-mi300x"), ("large", "trained on 7x7", "larger"), ("main", "trained on 5x5, T4", "layernorm")):
        for board, t in B["table"][row].items():
            key = f"size_{name}_{ {'5x5': 'five', '7x7': 'seven'}[board]}"
            equal(st.fmean(over(e, lambda s: s["scores"]["used-1"], board) for e in of("sizes", group)), t["used"]["mean"], f"exchange, {row}, {board}")
            out |= {f"{key}_{k}": told(t[k]) for k in ("blank", "used", "loss", "loudness")} | {f"{key}_loss_mean": short(t["loss"]["mean"]) if t["loss"] else "none", f"{key}_able": str(t["able"])}
    out |= {"size_word": plain(B["verdict"]), "size_both_able": str(B["able"][0])}
    if "training" in B:
        t, m, s = B["training"], B["maze"], B["sign"]
        out |= {"size_training_ratio": short(t["difference"] / t["pooledSe"], 1) if t["pooledSe"] else "none", "size_maze": told(m), "size_maze_mean": short(m["mean"]), "size_maze_ratio": short(m["mean"] / m["se"], 1) if m["se"] else "none",
                "size_sign_r": short(s["r"]), "size_sign_p": small_p(s["p"]), "size_sign_n": str(s["n"]), "size_sign_word": plain(s["verdict"])}
    return out


GAP = ("wall", "level", "shape", "weights", "fit")  # loudness is the first divided by the product of the others


def gap_numbers(networks, silence) -> dict:
    """The gap in loudness between LayerNorm per cell and per 32 cells, as a sum of logarithms: the share of every factor, with a 95% interval over the networks. Descriptive; the factors of each network come from loudness_gap.py."""
    of = lambda group, key: [n[key] for n in networks if n["group"] == group]
    for group in ("layernorm", "territory"):
        recorded = st.fmean(mean_of(e, "silence", "drive") for e in silence if e["group"] == group)
        if abs(st.fmean(of(group, "drive")) - recorded) > 1e-5 or any(abs(n["drive"] / math.prod(n[k] for k in GAP[1:]) - 1) > 1e-5 for n in networks):
            raise SystemExit("data/loudness-gap.json does not fit the records: run loudness_gap.py")
    logs = {g: {k: np.log(of(g, k)) * (1 if k == "wall" else -1) for k in GAP} for g in ("layernorm", "territory")}
    rng = np.random.default_rng(0)
    draw = {g: rng.integers(0, len(v["wall"]), (10_000, len(v["wall"]))) for g, v in logs.items()}
    part = {k: float(logs["territory"][k].mean() - logs["layernorm"][k].mean()) for k in GAP}
    drawn = {k: logs["territory"][k][draw["territory"]].mean(1) - logs["layernorm"][k][draw["layernorm"]].mean(1) for k in GAP}
    alone = {g: st.fmean(math.log(n["fit"]) + math.log(1 - (n["heard"] / n["drive"]) ** 2) / 2 for n in networks if n["group"] == g) for g in logs}  # without the input's own part of the drive, if the two are unrelated
    out = {"gap_fit_ratio": short(math.exp(part["fit"]), 1), "gap_fit_ratio_alone": short(math.exp(alone["layernorm"] - alone["territory"]), 1)}
    for k in GAP:
        low, high = np.quantile(drawn[k] / sum(drawn.values()), (0.025, 0.975))
        out |= {f"gap_{k}": short(part[k] / sum(part.values())), f"gap_{k}_range": f"{short(low)} to {short(high)}"}
    return out


def exchange_tables(v) -> dict:
    """{file: (label, caption, table)}"""
    kinds = {"cell": "LayerNorm per cell (60)", "pool": "LayerNorm per 32 cells (20)", "lone": "Astrocyte per cell (20)", "gated": "Astrocyte per 32 cells (35)"}
    cells = ["| Networks | As they are | Own activity | Exchanged activity | Quiet cells | Exchanged |", "| --- | --- | --- | --- | --- | --- |"]
    cells += [f"| {name} | " + " | ".join(v[f"exch_{k}_{x}"] for x in ("asis", "own", "other", "asis_quiet", "other_quiet")) + " |" for k, name in kinds.items()]
    mazes = ["| Networks | Size of the next maze | From a blank state | After another maze | Able networks | Their loss |", "| --- | --- | --- | --- | --- | --- |"]
    mazes += [f"| {kinds[k] if size == 'quarter' else ''} | { {'quarter': '1/4', 'half': '1/2', 'full': '1', 'double': '2'}[size]} | " + " | ".join(v[f"maze_{k}_{size}_{x}"] for x in ("blank", "used", "able", "loss")) + " |" for k in ("cell", "pool", "gated") for size in MAZE_SIZES.values()]
    rows = (("small_five", "5×5 (15)", "5×5"), ("small_seven", "", "7×7"), ("main_seven", "5×5, on T4s (60)", "7×7"), ("large_five", "7×7 (5)", "5×5"), ("large_seven", "", "7×7"))
    boards = ["| Trained on | Tested on | From a blank state | After another maze | Able networks | Their loss | Loudness |", "| --- | --- | --- | --- | --- | --- | --- |"]
    boards += [f"| {trained} | {tested} | " + " | ".join(v[f"size_{k}_{x}"] for x in ("blank", "used", "able", "loss", "loudness")) + " |" for k, trained, tested in rows if f"size_{k}_blank" in v]
    return {"exchange-cells": ("tab:exchange-cells", r"Exchanged activity. Every cell keeps its direction and its rank and gets the activity that the other kind of networks has at this rank; the weights stay. Loudness of the input, mean $\pm$ s.e.\ over networks, "
                               r"and in the last two columns the mean share of quiet cells before and after the exchange. Own activity: the control with the mean activity of the same kind.", "\n".join(cells)),
            "exchange-mazes": ("tab:exchange-mazes", r"A next maze of another size. Share of mazes solved, mean $\pm$ s.e.\ over networks, averaged read-out. Able networks solve at least half of the mazes of this size from a blank state; the loss is what the other maze before it costs them.", "\n".join(mazes)),
            "exchange-boards": ("tab:exchange-boards", r"Networks with LayerNorm per cell, trained on mazes of one size and tested on both. Able networks and their loss as in Table~\ref{tab:exchange-mazes}, with the maze at its usual size. The paths are equally long on both, 2 to 48 grid steps.", "\n".join(boards))}


def borrowed_numbers(D, networks) -> dict:
    """One LayerNorm in the recall network of Bansal et al., per cell or over the whole map."""
    value = lambda n, key: st.fmean(s["scores"][key] if key in s["scores"] else s[key] for s in n["sets"].values())
    out = {"bor_word": plain(D["verdict"])}
    if "table" not in D:
        return out
    for arm, t in D["table"].items():
        g = [n for n in networks if n["arm"] == arm]
        for key in ("blank", "used", "loud", "shaken", "loudness", "quiet"):
            equal(st.fmean(value(n, key) for n in g), t[key]["mean"], f"borrowed, {arm}, {key}")
            out |= {f"bor_{arm}_{key}": told(t[key]), f"bor_{arm}_{key}_mean": short(t[key]["mean"])}
        out |= {f"bor_{arm}_able": str(t["able"]), f"bor_{arm}_keep": str(t["keep"]), f"bor_{arm}_count": str(len(g)), f"bor_{arm}_loss": told(t["loss"])}
    ratio = lambda d: short(d["difference"] / d["pooledSe"], 1) if d and d["pooledSe"] else "none"
    sound, sign, counts = D["sound"], D["sign"], D["map"]["counts"]
    out |= {"bor_cell_word": plain(D["cell"]["verdict"]), "bor_map_word": plain(D["map"]["verdict"]), "bor_ratio": ratio(D["map"]["after"]), "bor_p": small_p(counts["fisherP"]) if counts else "none", "bor_loudness_ratio": ratio(D["loudness"]),
            "bor_sound_word": plain(sound["verdict"]), "bor_sound_able": str(sound["networks"]), "bor_sound_loud": told(sound["back"]["loud"]) if sound["back"] else "none", "bor_sound_shaken": told(sound["back"]["shaken"]) if sound["back"] else "none",
            "bor_sign_r": short(sign["r"]), "bor_sign_p": small_p(sign["p"]), "bor_sign_word": plain(sign["verdict"])}
    return out


def borrowed_table(v) -> str:
    rows = ["| Recall network with | Blank state | Another maze | Keep | Louder maze | Control | Loudness | Quiet cells |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for arm, name in (("cell", "LayerNorm per cell"), ("map", "LayerNorm over the map")):
        if f"bor_{arm}_blank" in v:
            rows.append(f"| {name} ({v[f'bor_{arm}_count']}) | " + " | ".join((v[f"bor_{arm}_blank"], v[f"bor_{arm}_used"], f"{v[f'bor_{arm}_keep']} of {v[f'bor_{arm}_count']}", v[f"bor_{arm}_loud"], v[f"bor_{arm}_shaken"], v[f"bor_{arm}_loudness"], v[f"bor_{arm}_quiet_mean"])) + " |")
    return "\n".join(rows)


def loop_numbers(D, folder: Path) -> dict:
    """The self-check: a loop around a running network clears the state when the answer keeps contradicting the input. The scores are recomputed from the outcomes of the single problems."""
    found, seen = {"lattices": [], "own": [], "published": []}, []
    for path in sorted(folder.rglob("record.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        with np.load(path.parent / "outcomes.npz") as z:
            found[record["kind"]] += [(n, {m: float(solved[k, :, 1:].mean()) for k, m in enumerate(record["modes"])}) for n, solved in zip(record["networks"], z["solved"])]
            if record["kind"] == "lattices":  # of the mazes that a losing network misses without the loop: where does the loop clear, and what comes of it?
                never, loop = record["modes"].index("never"), record["modes"].index("input")
                for (n, s), solved, clears in zip(found["lattices"], z["solved"], z["clears"]):
                    if n["seed"] not in LOOKED and s["told"] - s["never"] >= 0.1:
                        missed = ~solved[never, :, 1:]
                        seen.append((missed, clears[loop, :, 1:] > 0, solved[loop, :, 1:]))
    for n, s in found["published"]:
        for mode, v in s.items():
            equal(v, D["published"][n["network"]]["scores"][mode], f"self-check, {n['network']}, {mode}")
    out = {"loop_word": plain(D["question1"]), "loop_counted": str(D["counted"]), "loop_noticing": str(D["noticing"]), "loop_harmed": str(len({h.split(":")[0] for h in D["harmed"]})) if D["harmed"] else "none", "loop_networks": str(sum(map(len, found.values()))), "loop_reached": str(sum(r["counts"] for r in D["published"].values()))}
    good = [r for r in D["published"].values() if r["counts"] and r["loses"] and r["verdict"] == "notices"]
    rest = [r for r in D["published"].values() if r["counts"] and r["loses"] and r["verdict"] != "notices"]
    span = lambda v: f"{short(min(v))} to {short(max(v))}"
    out |= {f"loop_good_{m}": span([r["scores"][m] for r in good]) for m in ("never", "told", "input")} | {"loop_good_back": span([r["regained"] for r in good]), "loop_good_short": short(max(r["scores"]["told"] - r["scores"]["input"] for r in good))}
    if len(rest) == 1:
        out |= {"loop_rest_loss": short(rest[0]["scores"]["told"] - rest[0]["scores"]["never"]), "loop_rest_clearings": short(rest[0]["clearings"])}
    missed, cleared, solved = (np.concatenate([s[k].ravel() for s in seen]) for k in range(3))
    out |= {"loop_lattice_missed": short(missed.mean()), "loop_lattice_cleared": short(cleared[missed].mean()), "loop_lattice_then": short(solved[missed & cleared].mean()), "loop_lattice_else": short(solved[missed & ~cleared].mean())}
    groups = {"lattice": (D["lattices"], [s for n, s in found["lattices"] if n["seed"] not in LOOKED]), **{a: (D["own"][a], [s for n, s in found["own"] if n["arm"] == a]) for a in ("cell", "quarter", "sixteenth")}}
    for name, (v, scores) in groups.items():
        for mode, recorded in v["scores"].items():
            equal(st.fmean(s[mode] for s in scores), recorded["mean"], f"self-check, {name}, {mode}")
            out |= {f"loop_{name}_{mode}": told(recorded), f"loop_{name}_{mode}_mean": short(recorded["mean"])}
        back = v["regained"]
        out |= {f"loop_{name}_word": plain(v["verdict"]), f"loop_{name}_rules_word": plain(v["rules"]), f"loop_{name}_losing": str(v["losing"]), f"loop_{name}_count": str(v["networks"]), f"loop_{name}_back": told(back["input"], 2),
                f"loop_{name}_back_mean": short(back["input"]["mean"]) if back["input"] else "none", f"loop_{name}_back_rules": told(back["rules"], 2)}
    more = [s["rules"] - s["told"] for n, s in found["lattices"] if n["seed"] not in LOOKED]
    out["loop_lattice_more"] = f"{st.fmean(more):.3f} ± {st.stdev(more) / len(more) ** 0.5:.3f}"
    return out


def loop_tables(D, v) -> dict:
    """{file: (label, caption, table)}"""
    rows = ["| Network | Never cleared | Told | Loop | Regained (95% interval) | Verdict |", "| --- | --- | --- | --- | --- | --- |"]
    for task, title in (("maze", "Mazes 30×30"), ("sudoku", "Sudoku")):
        for name, label in PUBLISHED.items():
            n = D["published"].get(name)
            if n and n["task"] == task:
                back = f"{short(n['regained'])} ({short(n['interval']['low'])} to {short(n['interval']['high'])})" if n["loses"] else "–"
                rows.append(f"| {title}, {label} | " + " | ".join(f"{n['scores'][m]:.3f}" for m in ("never", "told", "input")) + f" | {back} | {plain(n['verdict']) if n['loses'] else 'loses little'}{'' if n['counts'] else ' (not counted)'} |")
    names = {"lattice": "Lattices, LayerNorm per cell", "cell": "Sudoku, usual board", "quarter": "Sudoku, one quarter", "sixteenth": "Sudoku, one sixteenth"}
    ours = ["| Networks | Lose | Never | Told | Loop | Rules | Regained | By rules | Verdict |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    ours += [f"| {label} | {v[f'loop_{k}_losing']} of {v[f'loop_{k}_count']} | " + " | ".join(v[f"loop_{k}_{x}"].replace("none", "–") for x in ("never", "told", "input", "rules", "back", "back_rules", "word")) + " |" for k, label in names.items()]
    return {"loop-published": ("tab:loop-published", r"The self-check on the published networks. Share of the problems 2 to 8 of a row that are solved when the problem changes at unknown times. \emph{Told} clears the state at every change, \emph{loop} when the answer has contradicted the input for a while. "
                               r"Regained: the part of what telling brings that the loop brings, too.", "\n".join(rows)),
            "loop-own": ("tab:loop-own", r"The self-check on our own networks, mean $\pm$ s.e.; regained shares over the networks that lose at least 0.1. The loop with the rules also asks whether the answer breaks the rules of the puzzle.", "\n".join(ours))}


# ------------------------------------------------------------------------------------------------------------------------- the hum

HUM_KINDS = {"cell": ("layernorm", "LayerNorm per cell (60)"), "pool": ("territory", "LayerNorm per 32 cells (20)"), "astro": ("astro", "Original astrocytes (35)")}
HUM_LIMIT = 0.54


def hum_mean(e, *path) -> float:
    def get(s):
        for key in path:
            s = s[key]
        return s
    return st.fmean(get(s) for s in e["sets"].values())


def hum_score(e, play) -> float:
    return st.fmean(s["solved"][play].count("1") / len(s["solved"][play]) for s in e["sets"].values())


def hum_back(e, play) -> float:
    return (hum_score(e, play) - hum_score(e, "used")) / (hum_score(e, "blank") - hum_score(e, "used"))


def hum_networks(entries) -> list:
    """The networks of the primary question: not in the look, a loss of at least 0.1, and clearing gives back more than half of it."""
    fresh = [e for e in entries if e["group"] == "layernorm" and e["seed"] not in LOOKED]
    lose = [e for e in fresh if hum_score(e, "blank") - hum_score(e, "used") >= MIN_LOSS]
    return [e for e in lose if hum_back(e, "cleared") > 0.5]


def hum_numbers(D, entries, pause) -> dict:
    """The hum. The means of the verdict are recomputed from the answers to the single mazes."""
    freed = hum_networks(entries)
    equal(len(freed), D["freed"], "hum, networks")
    back = {k: [hum_back(e, k) for e in freed] for k in ("cleared", "hum", "traces", "dimmed")}
    for k, v in back.items():
        equal(st.fmean(v), D["restored"][k]["mean"], f"hum, {k}")
    part = [hum_mean(e, "parts", "hum") for e in freed]
    equal(rank_correlation(part, back["hum"]), D["kinds"]["r"], "hum, rank correlation")
    order = sorted(range(len(freed)), key=lambda i: part[i])
    third = [order[i * len(order) // 3:(i + 1) * len(order) // 3] for i in range(3)]
    fresh = [e for e in entries if e["group"] == "layernorm" and e["seed"] not in LOOKED]
    ratio = lambda k: short(st.fmean(hum_mean(e, "loudness", k) / hum_mean(e, "loudness", "asIs") for e in fresh))
    out = {"hum_word": plain(D["verdict"]), "hum_losing": str(D["losing"]), "hum_freed": str(D["freed"]), "hum_alone": told(D["restored"]["hum"], 2), "hum_traces": told(D["restored"]["traces"], 2), "hum_cleared": told(D["restored"]["cleared"], 2),
           "hum_dimmed": told(D["restored"]["dimmed"], 2), "hum_kinds": short(D["kinds"]["r"]), "hum_kinds_p": small_p(D["kinds"]["p"]), "hum_right": str(D["limit"]["right"]), "hum_few": str(sum(v < 0.2 for v in back["hum"])), "hum_most": str(sum(v > 0.8 for v in back["hum"])),
           "hum_gap": short(D["gap"]["share"]), "hum_gap_range": f"{short(D['gap']['low'])} to {short(D['gap']['high'])}", "hum_louder": ratio("withoutHum"), "hum_swapped": ratio("exchanged"),
           "hum_loudness_r": short(D["loudnessAndHumAlone"]["r"]), "hum_loudness_p": f"= {D['loudnessAndHumAlone']['p']:.2f}"}
    for name, k in zip(("weak", "middle", "strong"), third):
        out |= {f"hum_{name}_part": short(st.fmean(part[i] for i in k)), f"hum_{name}_back": short(st.fmean(back["hum"][i] for i in k))}
    for name, (group, _) in HUM_KINDS.items():
        g = [e for e in entries if e["group"] == group]
        for key, path in (("part", ("parts", "hum")), ("differs", ("parts", "differs")), ("input", ("parts", "input")), ("loudness", ("loudness", "asIs")), ("without", ("loudness", "withoutHum")), ("swapped", ("loudness", "exchanged"))):
            equal(st.fmean(hum_mean(e, *path) for e in g), D["table"][group][path[0]][path[1]]["mean"], f"hum, {name}, {key}")
            out |= {f"hum_{name}_{key}": told(D["table"][group][path[0]][path[1]]), f"hum_{name}_{key}_mean": short(D["table"][group][path[0]][path[1]]["mean"])}
    before = {(e["study"], e["run"]): e for e in pause}  # the same networks in the check of the pause, where an empty field took the place of the first maze
    cost = lambda e: (hum_score(e, "blank") - hum_score(e, "empty")) / (hum_score(e, "blank") - hum_score(e, "used"))
    loses = lambda e: hum_score(e, "blank") - hum_score(e, "used") >= MIN_LOSS
    costs = [cost(before[e["study"], e["run"]]) for e in fresh if loses(before[e["study"], e["run"]])]
    pairs = [(hum_back(e, "hum"), cost(before[e["study"], e["run"]])) for e in freed if loses(before[e["study"], e["run"]])]
    return out | {"hum_empty_all": str(sum(c >= 0.9 for c in costs)), "hum_empty_none": str(sum(c < 1 / 3 for c in costs)), "hum_empty_count": str(len(costs)), "hum_empty_r": short(rank_correlation([a for a, _ in pairs], [-b for _, b in pairs])), "hum_empty_pairs": str(len(pairs))}


def hum_table(v) -> str:
    rows = ["| Networks | Hum | What differs | Input | Loudness | Without the hum | Directions exchanged |", "| --- | --- | --- | --- | --- | --- | --- |"]
    return "\n".join(rows + [f"| {label} | " + " | ".join(v[f"hum_{k}_{x}"] for x in ("part", "differs", "input", "loudness", "without", "swapped")) + " |" for k, (_, label) in HUM_KINDS.items()])


def hum_figure(entries):
    """(a) what comes back with one part of the activity alone, one dot per network; (b) the size of the hum and what comes back with the hum alone."""
    freed = hum_networks(entries)
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.2, 2.9), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.2})
    columns = (("cleared", "nothing\n(cleared)"), ("hum", "only\nthe hum"), ("traces", "only\nthe traces"), ("dimmed", "both, but\nsmaller"))
    for y in (0, 1):
        left.axhline(y, color=GRID, linewidth=1.2, zorder=1)
    for x, (play, _) in enumerate(columns):
        values, rows = sorted(hum_back(e, play) for e in freed), {}
        for v in values:
            rows.setdefault(round(v / 0.04), []).append(v)
        for row in rows.values():
            step = min(0.05, 0.62 / len(row))
            left.scatter([x + step * (i - (len(row) - 1) / 2) for i in range(len(row))], row, s=15, color=COLOR["leaky-layernorm"], edgecolors="white", linewidths=0.4, zorder=3)
        m, s = ms(values)
        left.errorbar(x + 0.42, m, yerr=s, color=INK, marker="_", markersize=9, markeredgewidth=1.8, linewidth=1.1, zorder=4)
    left.set_xticks(range(4), [name for _, name in columns])
    left.set(xlim=(-0.5, 3.7), ylim=(-0.25, 1.2))
    left.set_yticks([0, 0.5, 1], ["0\nnothing", "0.5", "1\nall"])
    left.set_ylabel("share of the loss that comes back", fontsize=8)
    left.set_title(f"(a) What stays in the two bottom layers ({len(freed)} networks)", fontsize=8.5, color=INK, loc="left")
    right.axvline(HUM_LIMIT, color=INK, linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
    right.text(HUM_LIMIT + 0.008, 1.13, "limit fixed before the run", fontsize=6.8, color=INK, va="center")
    right.scatter([hum_mean(e, "parts", "hum") for e in freed], [hum_back(e, "hum") for e in freed], s=20, color=COLOR["leaky-layernorm"], edgecolors="white", linewidths=0.5, zorder=3)
    right.set(xlim=(0.15, 0.9), ylim=(-0.25, 1.2), xticks=[0.2, 0.4, 0.6, 0.8], yticks=[0, 0.5, 1])
    right.set_xlabel("hum, share of the drive before the change", fontsize=8)
    right.set_ylabel("comes back with the hum alone", fontsize=8)
    right.set_title("(b) A strong hum is enough", fontsize=8.5, color=INK, loc="left")
    for ax in (left, right):
        style(ax)
        ax.tick_params(labelsize=7.5)
    left.grid(False)
    save(fig, "fig16-hum")


# ------------------------------------------------------------------------------------------------------------------------ the rhythm

PULSE_MODES = {"never": "as usual", "told": "cleared at every change", "pulse": "rhythm", "steady": "always 1.875 times as large"}
PULSE_BOTH = {"leaky-astro-t2-244", "leaky-astro-pd", "leaky-astro-fast"}  # the kinds of astrocyte networks of which some swing and some have settled


def pulse_score(e, mode, place=None) -> float:
    grid = np.array([int(c) for c in e["row"][mode]], float).reshape(-1, 8)
    return float((grid[:, 1:] if place is None else grid[:, place]).mean())


def pulse_lost(networks, size: str) -> list:
    value = lambda e, key: st.fmean(s["scores"][key] for s in e["sets"].values())
    return [1 - value(e, f"used-{size}") / value(e, f"blank-{size}") for e in networks if value(e, f"blank-{size}") >= 0.25]


def pulse_numbers(D, row, swing) -> dict:
    """The check "A rhythm". Every mean of its verdict is recomputed from the answers to the single mazes."""
    A, B = D["row"], D["swing"]
    fresh = [e for e in row if e["group"] == "layernorm" and e["seed"] not in LOOKED]
    lose = [e for e in fresh if pulse_score(e, "told") - pulse_score(e, "never") >= MIN_LOSS]
    keep = [e for e in fresh if e not in lose]
    back = {m: [(pulse_score(e, m) - pulse_score(e, "never")) / (pulse_score(e, "told") - pulse_score(e, "never")) for e in lose] for m in ("pulse", "steady")}
    for m, v in back.items():
        equal(st.fmean(v), A["regained"][m]["mean"], f"rhythm, {m}")
    first = {m: st.fmean(pulse_score(e, m, 0) for e in fresh) for m in PULSE_MODES}
    equal(first["never"] - first["pulse"], A["price"]["difference"]["mean"], "rhythm, price")
    out = {"pulse_word": plain(A["verdict"]), "pulse_rhythm_word": plain(A["rhythm"]), "pulse_price_word": plain(A["price"]["verdict"]), "pulse_losing": str(A["losing"]), "pulse_back": told(A["regained"]["pulse"], 2), "pulse_steady": told(A["regained"]["steady"], 2),
           "pulse_more": told(A["more"], 2), "pulse_price": told(A["price"]["difference"]), "pulse_harmed": str(len(A["harmed"])) if A["harmed"] else "none", "pulse_first": short(first["never"]), "pulse_first_pulsed": short(first["pulse"]),
           "pulse_freed": str(sum(v > 0.5 for v in back["pulse"])), "pulse_all": str(sum(v > 0.9 for v in back["pulse"]))}
    for name, g in (("fresh", fresh), ("lose", lose), ("keep", keep), ("pool", [e for e in row if e["group"] == "territory"])):
        if len(g) < 2:
            continue
        for m in PULSE_MODES:
            v = [pulse_score(e, m) for e in g]
            out |= {f"pulse_{name}_{m}": f"{st.fmean(v):.3f} ± {st.stdev(v) / len(v) ** 0.5:.3f}", f"pulse_{name}_{m}_mean": short(st.fmean(v))}
        out[f"pulse_{name}_count"] = str(len(g))
    calm = [e for e in swing if e["group"] in PULSE_BOTH and e["sets"]["pulse-in"]["swing"] < 0.1]
    kinds = {"settled": calm, "swinging": [e for e in swing if e["group"] in PULSE_BOTH and e not in calm], "original": [e for e in swing if e["group"] == "astro"], "pool": [e for e in swing if e["group"] == "territory"]}
    out |= {"swing_word": plain(B["verdict"]), "swing_ratio": short(B["difference"] / B["pooledSe"], 1) if B.get("pooledSe") else "none"}
    for name, g in kinds.items():
        out[f"swing_{name}_count"] = str(len(g))
        for size, word in (("1", "full"), ("0.5", "half")):
            v = pulse_lost(g, size)
            recorded = B["table"][size][{"original": "astro", "pool": "territory"}.get(name, name)]
            if v:
                equal(st.fmean(v), recorded["lost"]["mean"], f"swing, {name}, {word}")
            out |= {f"swing_{name}_{word}": told(recorded["lost"], 2), f"swing_{name}_{word}_able": str(recorded["able"]), f"swing_{name}_{word}_blank": told(recorded["blank"]), f"swing_{name}_{word}_used": told(recorded["used"])}
    # descriptive, after the verdict: the settled networks also have the quieter input
    value = lambda e, key: st.fmean(s["scores"][key] for s in e["sets"].values())
    able = {k: [e for e in g if value(e, "blank-0.5") >= 0.25] for k, g in kinds.items()}
    loud, lost = (lambda e: st.fmean(s["loudness"] for s in e["sets"].values())), (lambda e: 1 - value(e, "used-0.5") / value(e, "blank-0.5"))
    for name, g in able.items():
        out[f"swing_{name}_loudness"] = short(st.fmean(map(loud, g)))
        quiet = [lost(e) for e in g if loud(e) < 0.5]
        out |= {f"swing_{name}_quiet": short(st.fmean(quiet)) if quiet else "none", f"swing_{name}_quiet_count": str(len(quiet))}
    g = able["settled"] + able["swinging"]
    y, x = np.array([lost(e) for e in g]), np.array([[1.0, e["sets"]["pulse-in"]["swing"] >= 0.1, loud(e)] for e in g], float)
    line, rng = (lambda i: np.linalg.lstsq(x[i], y[i], rcond=None)[0]), np.random.default_rng(0)
    many = np.array([line(rng.integers(0, len(g), len(g))) for _ in range(10_000)])
    for k, name in ((1, "swing_line_swing"), (2, "swing_line_loudness")):
        low, high = np.quantile(many[:, k], (0.025, 0.975))
        out |= {name: short(line(np.arange(len(g)))[k]), f"{name}_range": f"{short(low)} to {short(high)}"}
    return out | {"swing_rank_loudness": short(rank_correlation([loud(e) for e in g], y)), "swing_rank_swing": short(rank_correlation([e["sets"]["pulse-in"]["swing"] for e in g], y)), "swing_tested": str(len(g))}


def pulse_tables(v) -> dict:
    """{file: (label, caption, table)}"""
    groups = {"lose": "LayerNorm per cell, lose at least 0.1", "keep": "LayerNorm per cell, the others", "pool": "LayerNorm per 32 cells"}
    rows = ["| Networks | As usual | Cleared at every change | Rhythm | Always larger |", "| --- | --- | --- | --- | --- |"]
    rows += [f"| {label} ({v[f'pulse_{k}_count']}) | " + " | ".join(v[f"pulse_{k}_{m}"] for m in PULSE_MODES) + " |" for k, label in groups.items() if f"pulse_{k}_count" in v]
    kinds = {"settled": "Settled", "swinging": "Swing", "original": "Original astrocytes, all swing", "pool": "LayerNorm per 32 cells"}
    quiet = ["| Networks | Next maze | From a blank state | After another maze | Can be tested | Lost share |", "| --- | --- | --- | --- | --- | --- |"]
    quiet += [f"| {f'{label} ({v[f'swing_{k}_count']})' if word == 'full' else ''} | {size} | " + " | ".join(v[f"swing_{k}_{word}{x}"] for x in ("_blank", "_used", "_able", "")) + " |" for k, label in kinds.items() for word, size in (("full", "full size"), ("half", "half"))]
    return {"pulse-row": ("tab:pulse-row", r"A rhythm. Share of the mazes 2 to 8 of a row that are solved when they change at unknown times, mean $\pm$ s.e.\ over networks. Rhythm: the maze enters 8 times as large in 4 of every 32 ticks, always. Always larger: 1.875 times all the time, the same input on average.", "\n".join(rows)),
            "pulse-swing": ("tab:pulse-swing", r"Astrocyte networks of three other kinds (tuned, damped, and one that follows activity at once), split by whether their activity swings before the change. Lost share: the part of the score from a blank state that another maze before it costs, over the networks that solve at least a quarter of these mazes from a blank state.", "\n".join(quiet))}


# ---------------------------------------------------------------------------------------------------------------- the held regulator

HELD_LOOKED = LOOKED | {9_530_001, 9_530_004, 9_530_005, 9_530_006, 9_530_007, 9_530_010, 9_550_002, 9_550_005, 9_550_006}
HELD_KINDS = {"astro": ("astro", "Original astrocytes"), "far": ("astro-mi300x", "The same, other platform"), "pool": ("territory", "LayerNorm per 32 cells")}


def held_numbers(D, pool, cell) -> dict:
    """The check "A held regulator". Every mean of its verdict is recomputed from the scores of the single networks."""
    A, C = D["pool"], D["cell"]
    value = lambda e, key: st.fmean(s["scores"][key] for s in e["sets"].values())
    mean = lambda e, key: st.fmean(s[key] for s in e["sets"].values())
    word = lambda d: told(d["lost"], 2) if d.get("lost") else "none"
    out = {"held_word": plain(A["verdict"]), "held_lost": word(A), "held_able": str(A["able"]), "held_calm": str(A["calmed"]), "held_calm_word": plain(A["swing"]["verdict"]), "held_calm_lost": word(A["swing"]),
           "held_far_word": plain(A["platform"]["verdict"]), "held_far_lost": word(A["platform"]), "held_far_able": str(A["platform"]["lost"]["n"]) if A["platform"].get("lost") else "0", "held_control": told(A["control"], 2),
           "held_contrast_word": plain(A["contrast"]["verdict"]), "held_pool_lost": told(A["contrast"]["territory"], 2) if A["contrast"].get("territory") else "none", "held_pool_able": str(A["contrast"]["territory"]["n"]) if A["contrast"].get("territory") else "0",
           "held_ratio": short(A["contrast"]["difference"] / A["contrast"]["pooledSe"], 1) if A["contrast"].get("pooledSe") else "none",
           "held_cell_word": plain(C["verdict"]), "held_cell_broken": str(C["broken"]), "held_cell_count": str(C["networks"]), "held_cell_grown": str(C["grown"]), "held_cell_before": short(C["before"]["mean"]), "held_cell_stays": short(C["stays"]["mean"])}
    good = [e for e in cell if e["seed"] not in LOOKED and st.fmean(s["before"] for s in e["sets"].values()) >= 0.5]
    changes = [math.inf if s["heldSwing"] is None else s["heldSwing"] for e in good for s in e["sets"].values()]
    out |= {"held_cell_least": str(int(10 ** min(changes))), "held_cell_endless": str(sum(any(s["heldSwing"] is None for s in e["sets"].values()) for e in good))}  # energy over the last 32 held ticks
    for name, (group, _) in HELD_KINDS.items():
        g = [e for e in pool if e["group"] == group and e["seed"] not in HELD_LOOKED]
        t = A["table"][group]
        equal(st.fmean(mean(e, "swing") for e in g), t["swing"]["mean"], f"held, {name}, swing")
        out |= {f"held_{name}_count": str(len(g)), f"held_{name}_before": short(t["before"]["mean"]), f"held_{name}_stays": short(t["stays"]["mean"]), f"held_{name}_swing": short(t["swing"]["mean"], 1), f"held_{name}_still": short(t["heldSwing"]["mean"], 1) if t["heldSwing"] else "none"}
        for way, prefix in (("free", ""), ("kept", "held-")):
            for size, label in (("1", "full"), ("0.5", "half")):
                able = [e for e in g if value(e, f"{prefix}blank-{size}") >= 0.25]
                lost = [1 - value(e, f"{prefix}used-{size}") / value(e, f"{prefix}blank-{size}") for e in able]
                recorded = t[f"{prefix}{size}"]
                if len(lost) > 1:
                    equal(st.fmean(lost), recorded["lost"]["mean"], f"held, {name}, {way}, {label}")
                out |= {f"held_{name}_{way}_{label}": told(recorded["lost"], 2), f"held_{name}_{way}_{label}_able": str(len(able)), f"held_{name}_{way}_{label}_blank": told(recorded["blank"]), f"held_{name}_{way}_{label}_used": told(recorded["used"])}
    return out


def held_value(e, key) -> float:
    return st.fmean(s["scores"][key] for s in e["sets"].values())


def held_shares(e, size="0.5") -> tuple:
    """(lost share at work, lost share with the regulator held)"""
    return tuple(1 - held_value(e, f"{way}used-{size}") / held_value(e, f"{way}blank-{size}") for way in ("", "held-"))


def held_both(pool, group) -> list:
    """The networks that solve at least a quarter of the half-size mazes from a blank state both ways."""
    return [e for e in pool if e["group"] == group and e["seed"] not in HELD_LOOKED and min(held_value(e, "blank-0.5"), held_value(e, "held-blank-0.5")) >= 0.25]


def flips(d) -> float:
    """Exact two-sided sign-flip test of a paired difference."""
    d = np.asarray(d, float)
    signs = ((np.arange(2 ** len(d))[:, None] >> np.arange(len(d))) & 1) * 2 - 1
    return float(np.mean(np.abs(signs @ d) >= abs(d.sum()) - 1e-12))


def held_pairs(pool, quiet) -> dict:
    """Descriptive, after the verdict: the same networks with the regulator at work and held, and how loud the quiet maze is after the change."""
    out, gaps = {}, {}
    for name, (group, _) in HELD_KINDS.items():
        g = held_both(pool, group)
        v = np.array([held_shares(e) for e in g])
        gaps[name] = v
        out |= {f"held_pair_{name}_count": str(len(g)), f"held_pair_{name}_work": fmt(v[:, 0], 2), f"held_pair_{name}_held": fmt(v[:, 1], 2), f"held_pair_{name}_less": str(int((v[:, 0] > v[:, 1]).sum()))}
    out["held_pair_pool_p"] = small_p(flips(gaps["pool"][:, 0] - gaps["pool"][:, 1]))
    a, b, rng = gaps["pool"], gaps["astro"], np.random.default_rng(1)
    share = lambda x, y: 1 - (x[:, 1].mean() - y[:, 1].mean()) / (x[:, 0].mean() - y[:, 0].mean())
    low, high = np.quantile([share(a[rng.integers(0, len(a), len(a))], b[rng.integers(0, len(b), len(b))]) for _ in range(10_000)], (0.025, 0.975))
    out |= {"held_gap": short(share(a, b)), "held_gap_range": f"{short(low)} to {short(high)}"}
    every = [e for e in pool if e["group"] == "territory" and e["seed"] not in HELD_LOOKED]
    more = [held_value(e, "held-blank-0.5") - held_value(e, "blank-0.5") for e in every]
    out |= {"held_blank_work": short(st.fmean(held_value(e, "blank-0.5") for e in every)), "held_blank_held": short(st.fmean(held_value(e, "held-blank-0.5") for e in every)), "held_blank_p": small_p(flips(more))}
    for name in ("astro", "pool"):
        q = [e for e in quiet if e["group"] == HELD_KINDS[name][0] and e["seed"] not in HELD_LOOKED]
        out |= {f"held_quiet_{name}_count": str(len(q)), f"held_quiet_{name}_usual": short(st.fmean(e["usual"] for e in q)), f"held_quiet_{name}_louder": str(sum(e["held"] > e["work"] for e in q))}
        for way in ("work", "held"):
            out |= {f"held_quiet_{name}_{way}": short(st.fmean(e[way] for e in q)), f"held_quiet_{name}_{way}_part": short(st.fmean(e[way] / e["usual"] for e in q)),
                    f"held_size_{name}_{way}": short(st.fmean(e[f"{way}Level"] / e["level"] for e in q))}
    # one line with the loudness after the change: is it still something else to be held (LayerNorm per 32 cells, both ways), or to be an astrocyte (both kinds at work)?
    after_change = {(e["study"], e["run"]): e for e in quiet}
    point = lambda e, k: (held_shares(e)[k], after_change[e["study"], e["run"]][("work", "held")[k]])
    able = lambda e, k: held_value(e, ("", "held-")[k] + "blank-0.5") >= 0.25
    every = [e for e in pool if e["group"] in ("territory", "astro") and e["seed"] not in HELD_LOOKED]
    lines = {"held_line_held": [[(*point(e, k), k) for k in (0, 1) if able(e, k)] for e in every if e["group"] == "territory"],
             "held_line_kind": [[(*point(e, 0), e["group"] == "astro")] for e in every if able(e, 0)]}
    for name, networks in lines.items():
        networks = [n for n in networks if n]
        fit = lambda which: np.linalg.lstsq(np.array([[1.0, r[1], r[2]] for k in which for r in networks[k]]), np.array([r[0] for k in which for r in networks[k]]), rcond=None)[0][2]
        low, high = np.quantile([fit(rng.integers(0, len(networks), len(networks))) for _ in range(10_000)], (0.025, 0.975))  # whole networks are drawn
        out |= {name: short(fit(range(len(networks)))), f"{name}_range": f"{short(low)} to {short(high)}"}
    return out


def held_figure(pool, quiet):
    """The same networks with the regulator at work and held: (a) the lost share on a quiet maze; (b) how loud this maze is after the change, against the usual loudness."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.4, 2.6), gridspec_kw={"wspace": 0.34})
    rng = np.random.default_rng(2)
    for place, name in enumerate(("territory", "astro")):
        _, colour, marker = KINDS[name]
        shares = [held_shares(e) for e in held_both(pool, name)]
        q = [e for e in quiet if e["group"] == name and e["seed"] not in HELD_LOOKED]
        for ax, pairs in ((left, shares), (right, [(e["work"] / e["usual"], e["held"] / e["usual"]) for e in q])):
            for a, b in pairs:
                shift = rng.uniform(-0.05, 0.05)
                ax.plot([2.4 * place + shift, 2.4 * place + 1 + shift], [a, b], color=colour, linewidth=0.7, alpha=0.45, zorder=2)
                ax.scatter([2.4 * place + shift, 2.4 * place + 1 + shift], [a, b], s=13, color=colour, marker=marker, edgecolors="white", linewidths=0.4, zorder=3)
            for k in (0, 1):
                ax.plot([2.4 * place + k - 0.2, 2.4 * place + k + 0.2], [st.fmean(v[k] for v in pairs)] * 2, color=INK, linewidth=1.6, zorder=4)
        for ax in (left, right):
            ax.text(2.4 * place + 0.5, 1.02, {"territory": "LayerNorm", "astro": "astrocytes"}[name], transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7.8, color=INK)
    left.set_ylabel("lost share on the quiet maze", fontsize=8)
    right.set_ylabel("loudness of the quiet maze,\nshare of the usual one", fontsize=8)
    right.axhline(0.5, color=INK, linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
    for ax, title in ((left, "(a) What another maze before it costs"), (right, "(b) How loud it is after the change")):
        style(ax)
        ax.set(xlim=(-0.5, 3.9), xticks=[0, 1, 2.4, 3.4])
        ax.set_xticklabels(["at work", "held"] * 2, fontsize=7.5)
        ax.tick_params(labelsize=7.5)
        ax.set_title(title, fontsize=8.5, color=INK, loc="left", pad=16)
    save(fig, "fig17-held")


def held_table(v) -> str:
    rows = ["| Networks | Regulator | Swing | Next maze | From a blank state | After another maze | Can be tested | Lost share |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for k, (_, label) in HELD_KINDS.items():
        for way, name, swing in (("free", "at work", "swing"), ("kept", "held", "still")):
            for size in ("full", "half"):
                rows.append(f"| {f'{label} ({v[f'held_{k}_count']})' if way == 'free' and size == 'full' else ''} | {name if size == 'full' else ''} | {v[f'held_{k}_{swing}'] if size == 'full' else ''} | {'full size' if size == 'full' else 'half'} | "
                            + " | ".join(v[f"held_{k}_{way}_{size}{x}"] for x in ("_blank", "_used", "_able", "")) + " |")
    return "\n".join(rows)


# ------------------------------------------------------------------------------------------------------ before and after training

BORN = {"layernorm": "LayerNorm per cell", "layernorm-mi300x": "The same, other platform", "progressive": "The same, progressive loss", "onecell": "Astrocyte per cell", "territory": "LayerNorm per 32 cells", "astro": "Astrocyte per 32 cells", "astro-mi300x": "The same, other platform"}
BORN_POOLS = ("territory", "astro", "astro-mi300x")
BORN_NAME = {"layernorm": "per_cell", "layernorm-mi300x": "far_cell", "progressive": "prog", "onecell": "one", "territory": "terr", "astro": "astro", "astro-mi300x": "far_astro"}  # letters only: they become names of LaTeX macros


def born_growth(e, key) -> float:
    return e["after"][key] / e["before"][key]


def born_mean(E, key) -> float:
    return math.exp(st.fmean(math.log(born_growth(e, key)) for e in E))  # geometric mean over the networks


def born_numbers(D, reading) -> dict:
    """Descriptive: every network before training, with the initial weights of its seed, and after it."""
    if {g: len(v) for g, v in D.items()} != {"layernorm": 60, "layernorm-mi300x": 15, "progressive": 20, "onecell": 20, "territory": 20, "astro": 35, "astro-mi300x": 15}:
        raise SystemExit("before and after training: networks are missing")
    every, after_change = [e for E in D.values() for e in E], {(e["study"], e["run"]): score(e, "used") for e in reading}
    used = [after_change[e["study"], e["run"]] for e in D["layernorm"]]
    means = lambda key: [born_mean(E, key) for E in D.values()]
    out = {"born_count": str(len(every)), "born_before": span([st.fmean(e["before"]["loudness"] for e in E) for E in D.values()]), "born_rho_before": short(rank_correlation([e["before"]["loudness"] for e in D["layernorm"]], used)),
           "born_rho_after": short(rank_correlation([e["after"]["loudness"] for e in D["layernorm"]], used)), "born_weights": span(means("weights"), 1), "born_wall": span(means("wall"), 1), "born_own_cell": short(born_mean(D["layernorm"], "own"), 1),
           "born_own_pool": span([born_mean(D[g], "own") for g in BORN_POOLS], 1), "born_grew": str(sum(born_growth(e, "own") > 1 for e in every)), "born_more": str(sum(born_growth(e, "own") > born_growth(e, "wall") for e in every)),
           "born_activity_cell": short(born_mean(D["layernorm"], "activity")), "born_activity_pool": span([born_mean(D[g], "activity") for g in BORN_POOLS]), "born_together_cell": short(born_mean(D["layernorm"], "together")), "born_together_pool": span([born_mean(D[g], "together") for g in BORN_POOLS])}
    for g, E in D.items():
        n = BORN_NAME[g]
        out |= {f"born_{n}_{when}": short(st.fmean(e[when]["loudness"] for e in E)) for when in ("before", "after")} | {f"born_{n}_x_{k}": short(born_mean(E, k)) for k in ("own", "weights", "activity", "together", "wall")}
    return out


def born_table(v, D) -> str:
    rows = ["| Networks | Loudness before | after | Own signal | Recurrent weights | Activity | Adding up | One wall |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    return "\n".join(rows + [f"| {label} ({len(D[g])}) | {v[f'born_{BORN_NAME[g]}_before']} | {v[f'born_{BORN_NAME[g]}_after']} | " + " | ".join(f"$\\times$ {v[f'born_{BORN_NAME[g]}_x_{k}']}" for k in ("own", "weights", "activity", "together", "wall")) + " |" for g, label in BORN.items()])


# ----------------------------------------------------------------------------------------------------------------- the whole way

WAY_LOOKED = {"layernorm": LOOKED, "territory": {9_550_002, 9_550_005, 9_550_006}, "layernorm-mi300x": {9_300_000, 9_300_003, 9_300_006, 9_300_009}, "larger": set()}
WAY_UNFREED = (9_520_015, 9_520_041, 9_520_045, 9_520_057)
WAY_KINDS = {"cell": ("layernorm", "LayerNorm per cell"), "far": ("layernorm-mi300x", "The same, other platform"), "pool": ("territory", "LayerNorm per 32 cells"), "big": ("larger", "LayerNorm per cell, trained on $7\\times7$")}


def way_score(e, play) -> float:
    return st.fmean(s["scores"][play] for s in e["sets"].values())


def way_loses(e) -> bool:
    return way_score(e, "blank") - way_score(e, "used") >= MIN_LOSS


def way_back(e, play) -> float:
    return (way_score(e, play) - way_score(e, "used")) / (way_score(e, "blank") - way_score(e, "used"))


def way_layers(e, key) -> list:
    return [st.fmean(s[key][z] for s in e["sets"].values()) for z in range(6)]


def way_numbers(D, entries) -> dict:
    """The check "The whole way". Every mean of its verdict is recomputed from the scores of the single networks."""
    fresh = {k: [e for e in entries if e["group"] == g and e["seed"] not in WAY_LOOKED[g]] for k, (g, _) in WAY_KINDS.items()}
    if len(fresh["cell"]) != 54:
        raise SystemExit("the whole way: the primary population is not that of the rule")
    lose = [e for e in fresh["cell"] if way_loses(e)]
    stuck = [e for e in lose if way_back(e, "maze") < 0.5]
    for values, recorded, what in (([way_back(e, "way") for e in stuck], D["back"], "stuck"), ([way_back(e, "way") for e in lose], D["whole"]["back"], "all"), ([way_back(e, "third") for e in lose], D["control"]["back"], "control")):
        equal(st.fmean(values), recorded["mean"], f"the whole way, {what}")
    named = {e["seed"]: e for e in fresh["cell"]}
    four = [way_back(named[s], "way") for s in WAY_UNFREED]
    rest = [e for e in lose if way_back(e, "way") <= 0.5]
    kept = [e for e in fresh["cell"] if not way_loses(e) and way_score(e, "blank") >= 0.5]
    out = {"way_word": plain(D["verdict"]), "way_all_word": plain(D["whole"]["verdict"]), "way_third_word": plain(D["control"]["verdict"]), "way_quieter_word": plain(D["quieter"]["verdict"]),
           "way_losing": str(len(lose)), "way_stuck_count": str(len(stuck)), "way_stuck": told(D["back"], 2), "way_stuck_freed": str(sum(way_back(e, "way") > 0.5 for e in stuck)), "way_all": told(D["whole"]["back"], 2), "way_all_freed": str(len(lose) - len(rest)),
           "way_third": told(D["control"]["back"], 2), "way_maze": fmt([way_back(e, "maze") for e in lose], 2), "way_maze_freed": str(sum(way_back(e, "maze") > 0.5 for e in lose)), "way_between": fmt([way_back(e, "between") for e in lose], 2),
           "way_four": str(sum(v > 0.5 for v in four)), "way_four_count": str(len(four)), "way_four_range": span(four), "way_rest": str(len(rest)), "way_rest_range": span([way_back(e, "way") for e in rest]),
           "way_price": fmt(way_score(e, "blank") - way_score(e, "way") for e in kept), "way_quieter": told(D["quieter"]["more"]), "way_quieter_count": str(D["quieter"]["networks"])}
    layers = lambda g, key: [st.fmean(way_layers(e, key)[z] for e in g) for z in range(6)]
    news, memory = layers(lose, "news"), layers(lose, "memory")
    out |= {"way_news_entrance": short(news[0]), "way_news_up": f"{short(min(news[1:]))} to {short(max(news[1:]))}", "way_memory_entrance": short(memory[0]), "way_memory_up": f"{short(min(memory[1:]))} to {short(max(memory[1:]))}"}
    up = lambda e: math.exp(st.fmean(math.log(v) for v in way_layers(e, "news")[1:]))  # geometric mean over the layers above the entrance
    out |= {"way_up_big": fmt(map(up, fresh["big"]), 2), "way_up_far": fmt(map(up, fresh["far"]), 2), "way_top_big": short(st.fmean(st.fmean(way_layers(e, "news")[4:]) for e in fresh["big"])), "way_top_far": short(st.fmean(st.fmean(way_layers(e, "news")[4:]) for e in fresh["far"]))}
    for k, g in fresh.items():
        bad = [e for e in g if way_loses(e)]
        out |= {f"way_{k}_count": str(len(g)), f"way_{k}_losing": str(len(bad)), f"way_{k}_loudness": short(st.fmean(st.fmean(s["loudness"] for s in e["sets"].values()) for e in g))}
        for play in ("blank", "used", "maze", "way", "third", "between"):
            out[f"way_{k}_{play}"] = fmt(way_score(e, play) for e in g)
        out |= {f"way_{k}_freed_{play}": str(sum(way_back(e, play) > 0.5 for e in bad)) for play in ("maze", "way")}
        out[f"way_{k}_back"] = fmt([way_back(e, "way") for e in bad], 2) if len(bad) > 1 else "none"
    return out


def way_table(v) -> str:
    rows = ["| Networks | From a blank state | Nothing done | Louder maze | Louder way | Third maze, louder way | Lose | Freed: maze, way |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    rows += [f"| {label} ({v[f'way_{k}_count']}) | " + " | ".join(v[f"way_{k}_{play}"] for play in ("blank", "used", "maze", "way", "third")) + f" | {v[f'way_{k}_losing']} | {v[f'way_{k}_freed_maze']}, {v[f'way_{k}_freed_way']} |" for k, (_, label) in WAY_KINDS.items()]
    return "\n".join(rows)


def way_figure(entries):
    """(a) every losing network with a louder maze, a louder way, and a third maze on it; (b) what a change of the maze adds to the drive of every layer from below, against what the layer remembers."""
    fresh = [e for e in entries if e["group"] == "layernorm" and e["seed"] not in LOOKED]
    lose = [e for e in fresh if way_loses(e)]
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.8, 2.7), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.3})
    rng, plays, special = np.random.default_rng(4), ("maze", "way", "third"), "#a3195b"
    for v in (0, 1):
        left.axhline(v, color=GRID, linewidth=1.2, zorder=1)
    for e in sorted(lose, key=lambda e: e["seed"] in WAY_UNFREED):
        four = e["seed"] in WAY_UNFREED
        x, y = [k + rng.uniform(-0.09, 0.09) for k in range(3)], [way_back(e, play) for play in plays]
        left.plot(x[:2], y[:2], color=special if four else COLOR["leaky-layernorm"], linewidth=1.1 if four else 0.6, alpha=0.9 if four else 0.35, zorder=4 if four else 2)
        left.scatter(x, y, s=22 if four else 12, marker="D" if four else "o", color=special if four else COLOR["leaky-layernorm"], edgecolors="white", linewidths=0.4, zorder=5 if four else 3, label="the four that\nnothing had freed" if e["seed"] == WAY_UNFREED[0] else None)
    for k, play in enumerate(plays):
        left.plot([k + 0.16, k + 0.4], [st.fmean(way_back(e, play) for e in lose)] * 2, color=INK, linewidth=1.8, zorder=6)
    left.set_xticks(range(3), ["louder maze", "louder on\nits whole way", "a third maze\non this way"], fontsize=7.5)
    left.set(xlim=(-0.4, 2.6), ylim=(-0.32, 1.3))
    left.set_yticks([0, 0.5, 1], ["0\nnothing", "0.5", "1\nall"])
    left.set_ylabel("share of the loss that comes back", fontsize=8)
    left.legend(fontsize=6.8, frameon=False, loc="upper right", bbox_to_anchor=(1.03, 0.98), handletextpad=0.2)
    left.set_title(f"(a) What brings the maze back ({len(lose)} networks)", fontsize=8.5, color=INK, loc="left")
    for key, label, colour, marker, line in (("news", "news of the maze, from below", COLOR["leaky-layernorm"], "o", "-"), ("memory", "the layer's own memory\nof the last maze", MUTED, "s", (0, (4, 2)))):
        v = np.array([way_layers(e, key) for e in lose])
        right.errorbar(range(1, 7), v.mean(0), yerr=v.std(0, ddof=1) / len(v) ** 0.5, color=colour, marker=marker, markersize=4.5, linewidth=1.6, linestyle=line, capsize=0, label=label)
    right.set(xlim=(0.6, 6.4), ylim=(0, 0.8), xticks=range(1, 7), yticks=[0, 0.2, 0.4, 0.6, 0.8])
    right.set_xticklabels(["1\nmaze in", "2", "3", "4", "5", "6\nanswer"], fontsize=7.5)
    right.set_xlabel("layer", fontsize=8)
    right.set_ylabel("share of the drive", fontsize=8)
    right.legend(fontsize=6.8, frameon=False, loc="lower right", handletextpad=0.5)
    right.set_title("(b) The way up", fontsize=8.5, color=INK, loc="left")
    for ax in (left, right):
        style(ax)
        ax.tick_params(labelsize=7.5)
    left.grid(False)
    save(fig, "fig18-way")


# --------------------------------------------------------------------------------------------------- a held regulator on sudoku

BOARD_ARMS = {"grid": "LayerNorm per board of 81 cells", "box": "LayerNorm per box of 9 cells"}


def board_numbers(D, entries) -> dict:
    mean = lambda e, key: st.fmean(s["scores"][key] if key in s["scores"] else s[key] for s in e["sets"].values())
    lost = lambda e, way: 1 - mean(e, f"{way}used-0.5") / mean(e, f"{way}blank-0.5")
    out = {"board_word": plain(D["verdict"]), "board_box_word": plain(D["box"]["verdict"]), "board_cell_word": plain(D["cell"]["verdict"]), "board_cell_broken": str(D["cell"]["broken"]), "board_cell_count": str(D["cell"]["networks"])}
    for arm, verdict in (("grid", D), ("box", D["box"])):
        every = [e for e in entries if e["arm"] == arm]
        g = [e for e in every if min(mean(e, "blank-0.5"), mean(e, "held-blank-0.5")) >= 0.25 and mean(e, "stays") >= mean(e, "before") / 2]
        for way, key in (("", "work"), ("held-", "held")):
            equal(st.fmean(lost(e, way) for e in g), verdict[key]["mean"], f"sudoku held, {arm}, {key}")
            out |= {f"board_{arm}_{key}": fmt([lost(e, way) for e in g], 2), f"board_{arm}_{key}_blank": fmt(mean(e, f"{way}blank-0.5") for e in every), f"board_{arm}_{key}_used": fmt(mean(e, f"{way}used-0.5") for e in every)}
        out |= {f"board_{arm}_count": str(len(g)), f"board_{arm}_less": told(verdict["harm"], 2), f"board_{arm}_more_held": str(sum(lost(e, "held-") > lost(e, "") for e in g)), f"board_{arm}_before": short(st.fmean(mean(e, "before") for e in every)), f"board_{arm}_stays": short(st.fmean(mean(e, "stays") for e in every))}
    return out


def board_table(v) -> str:
    rows = ["| Networks (20 each) | LayerNorm | From a blank state | After another puzzle | Can be tested both ways | Lost share |", "| --- | --- | --- | --- | --- | --- |"]
    for arm, label in BOARD_ARMS.items():
        rows += [f"| {label if key == 'work' else ''} | {name} | {v[f'board_{arm}_{key}_blank']} | {v[f'board_{arm}_{key}_used']} | {v[f'board_{arm}_count']} | {v[f'board_{arm}_{key}']} |" for key, name in (("work", "at work"), ("held", "held"))]
    return "\n".join(rows)


# -------------------------------------------------------------------------------------------------------------- listening time

LISTEN_TICKS = (1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28)
LISTEN_KINDS = {"cell": ("layernorm", "LayerNorm per cell"), "farcell": ("layernorm-mi300x", "The same, other platform"), "prog": ("progressive", "The same, progressive loss"), "one": ("onecell", "Astrocyte per cell"), "pool": ("territory", "LayerNorm per 32 cells"),
                "astro": ("astro", "Astrocyte per 32 cells"), "farastro": ("astro-mi300x", "The same, other platform"), "tuned": ("leaky-astro-t2-244", "The same, tuned"), "damped": ("leaky-astro-pd", "The same, damped"), "fast": ("leaky-astro-fast", "The same, fast")}
LISTEN_BOARDS = {"boardfull": ("cell", "Sudoku, usual board"), "boardquarter": ("quarter", "Sudoku, a quarter of it"), "boardsixteenth": ("sixteenth", "Sudoku, a sixteenth")}
MEMORY = 12  # ticks: a network that needs its maze for no longer answers from memory


def listen_time(e) -> float:
    """Ticks of the input after which half of what is solved with the whole input is solved, on a straight line between the measured ticks."""
    half, k0, v0 = e["listen"]["whole"] / 2, 0, 0.0
    for k, v in zip(LISTEN_TICKS, e["listen"]["dull"]):
        if v >= half:
            return k0 + (k - k0) * max(half - v0, 0.0) / max(v - v0, 1e-9)
        k0, v0 = k, v
    return 30.0


def listen_score(e, key) -> float:
    return st.fmean(s["scores"][key] for s in e["sets"].values())


def listen_lost(e, size) -> float:
    return 1 - listen_score(e, f"used-{size}") / listen_score(e, f"blank-{size}")


def listen_loud(e) -> float:
    return st.fmean(s["loudness"] for s in e["sets"].values())


def listen_open(entries, size) -> list:
    """The networks that solve at least a quarter of these mazes from a blank state."""
    return [e for e in entries if listen_score(e, f"blank-{size}") >= 0.25]


def beside(a, b, *others) -> float:
    """Rank correlation of a and b beside other columns."""
    ranks = lambda v: np.array([(np.sum(np.asarray(v) < x) + np.sum(np.asarray(v) <= x) - 1) / 2 for x in v])
    z = np.column_stack([np.ones(len(a)), *map(ranks, others)])
    left = lambda v: ranks(v) - z @ np.linalg.lstsq(z, ranks(v), rcond=None)[0]
    return float(np.corrcoef(left(a), left(b))[0, 1])


def listen_numbers(D, entries, boards) -> dict:
    """The check "Listening time". Every mean of its verdict is recomputed from the scores of the single networks."""
    G = {k: [e for e in entries if e["group"] == g] for k, (g, _) in LISTEN_KINDS.items()} | {k: [e for e in boards if e["arm"] == a] for k, (a, _) in LISTEN_BOARDS.items()}
    out = {"listen_word": plain(D["verdict"]), "listen_swing_word": plain(D["swing"]["verdict"]), "listen_lead_word": plain(D["lead"]["verdict"]), "listen_board_word": plain(D["sudoku"]["verdict"]), "listen_rho": short(D["r"]), "listen_p": f"{D['p']:.4f}", "listen_count": str(D["networks"])}
    for k, g in G.items():
        recorded = D["table"][{**{x: y for x, (y, _) in LISTEN_KINDS.items()}, **{x: f"sudoku-{y}" for x, (y, _) in LISTEN_BOARDS.items()}}[k]]
        times = [listen_time(e) for e in g]
        if min(e["listen"]["whole"] for e in g) < 0.5:
            raise SystemExit(f"listening time, {k}: a network that does not solve the task")
        equal(st.fmean(times), recorded["listening"]["mean"], f"listening time, {k}")
        out |= {f"listen_{k}_count": str(len(g)), f"listen_{k}": fmt(times, 1), f"listen_{k}_mean": short(st.fmean(times), 1), f"listen_{k}_median": short(st.median(times), 1), f"listen_{k}_memory": str(sum(v <= MEMORY for v in times))}
        for size, word in (("1", "full"), ("0.5", "half")):
            if f"blank-{size}" not in next(iter(g[0]["sets"].values()))["scores"]:
                continue
            able = listen_open(g, size)
            if able:
                equal(st.fmean(listen_lost(e, size) for e in able), recorded[size]["lost"]["mean"], f"listening time, {k}, lost at {size}")
            out |= {f"listen_{k}_{word}": fmt([listen_lost(e, size) for e in able], 2).replace("-0.00", "0.00") if len(able) > 1 else "none", f"listen_{k}_{word}_able": str(len(able)), f"listen_{k}_{word}_rho": short(rank_correlation([listen_time(e) for e in able], [listen_lost(e, size) for e in able])) if len(able) > 3 and st.pstdev(listen_lost(e, size) for e in able) else "none"}
    groups = [("1", G["farcell"]), ("1", G["prog"]), ("0.5", G["tuned"] + G["damped"] + G["fast"]), ("0.5", G["farastro"])]
    found = [(len(g), rank_correlation([listen_time(e) for e in g], [listen_lost(e, size) for e in g])) for size, g in ((size, listen_open(g, size)) for size, g in groups)]
    equal(sum(n * r for n, r in found) / sum(n for n, _ in found), D["r"], "listening time, the primary question")
    out |= {"listen_boardsixteenth_one": short(st.fmean(e["listen"]["dull"][0] for e in G["boardsixteenth"])), "listen_boardsixteenth_whole": short(st.fmean(e["listen"]["whole"] for e in G["boardsixteenth"]))}
    out["listen_rho_range"] = f"{short(min(r for _, r in found))} to {short(max(r for _, r in found))}"
    # memory or no memory: what the two parts of the 60 networks do with the next maze
    few, many = [e for e in G["cell"] if listen_time(e) <= MEMORY], [e for e in G["cell"] if listen_time(e) > MEMORY]
    out |= {"listen_cell_memory_next": short(st.fmean(listen_score(e, "used-1") for e in few)), "listen_cell_others_next": short(st.fmean(listen_score(e, "used-1") for e in many))}
    # question 2, also among the tuned ones only and without the networks that answer from memory
    others = G["tuned"] + G["damped"] + G["fast"]
    calm = lambda e: e["sets"]["listen-in"]["swing"] < 0.1
    a, b = [listen_time(e) for e in others if not calm(e)], [listen_time(e) for e in others if calm(e)]
    equal(st.fmean(a), D["swing"]["swinging"]["mean"], "listening time, swinging")
    equal(st.fmean(b), D["swing"]["settled"]["mean"], "listening time, settled")
    out |= {"listen_swinging": fmt(a, 1), "listen_swinging_count": str(len(a)), "listen_settled": fmt(b, 1), "listen_settled_count": str(len(b)), "listen_settled_long": short(st.fmean(v for v in b if v > MEMORY), 1), "listen_settled_long_count": str(sum(v > MEMORY for v in b)),
            "listen_swinging_long": short(st.fmean(v for v in a if v > MEMORY), 1), "listen_swinging_tuned": short(st.fmean(listen_time(e) for e in G["tuned"] if not calm(e)), 1), "listen_settled_tuned": short(st.fmean(listen_time(e) for e in G["tuned"] if calm(e)), 1)}
    # question 3, also without the networks that answer from memory, and with the loudness in place of the listening time
    both = listen_open(G["astro"] + G["pool"], "0.5")
    kind = lambda E: [float(e["group"] == "astro") for e in E]
    lost = lambda E: [listen_lost(e, "0.5") for e in E]
    fit = lambda E, *columns: float(np.linalg.lstsq(np.column_stack([np.ones(len(E)), kind(E), *columns]), np.array(lost(E)), rcond=None)[0][1])
    equal(fit(both), D["lead"]["kindAlone"][0], "listening time, the lead")
    equal(fit(both, [listen_time(e) for e in both]), D["lead"]["kindWithTime"][0], "listening time, the lead with the time")
    late = [e for e in both if listen_time(e) > MEMORY]
    line = lambda v: f"{short(v[0])} [{short(v[1])}, {short(v[2])}]"
    out |= {"listen_lead": short(-D["lead"]["kindAlone"][0]), "listen_lead_range": f"{short(-D['lead']['kindAlone'][2])} to {short(-D['lead']['kindAlone'][1])}", "listen_lead_left": short(abs(D["lead"]["kindWithTime"][0])), "listen_lead_left_range": f"{short(D['lead']['kindWithTime'][1])} to {short(D['lead']['kindWithTime'][2])}",
            "listen_lead_count": str(len(both)), "listen_lead_late": short(-fit(late)), "listen_lead_late_left": short(abs(fit(late, [listen_time(e) for e in late]))), "listen_lead_loud": short(-fit(both, [listen_loud(e) for e in both])), "listen_lead_line": line(D["lead"]["kindAlone"])}
    # beside the loudness
    for k, (size, g) in {"cell": ("1", G["cell"]), "prog": ("1", G["prog"]), "others": ("0.5", others), "pool": ("0.5", G["pool"])}.items():
        g = listen_open(g, size)
        time, loud, cost = [listen_time(e) for e in g], [listen_loud(e) for e in g], [listen_lost(e, size) for e in g]
        out |= {f"listen_beside_{k}": short(beside(time, cost, loud)), f"listen_loud_{k}": short(rank_correlation(time, loud))}
    return out


def listen_table(v) -> str:
    rows = ["| Networks | Ticks needed | Median | From memory | Lost share, full size | half size |", "| --- | --- | --- | --- | --- | --- |"]
    return "\n".join(rows + [f"| {label} ({v[f'listen_{k}_count']}) | {v[f'listen_{k}']} | {v[f'listen_{k}_median']} | {v[f'listen_{k}_memory']} | {v[f'listen_{k}_full']} | {v.get(f'listen_{k}_half', '')} |" for k, (_, label) in {**LISTEN_KINDS, **LISTEN_BOARDS}.items()])


def listen_figure(entries):
    """(a) the listening time of every network of the four kinds; (b) the listening time against what a quiet next maze costs, for the two kinds that share a regulator among 32 cells."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.8, 2.7), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.3})
    rng = np.random.default_rng(5)
    left.axhspan(0, MEMORY, color=GRID, alpha=0.45, linewidth=0, zorder=0)
    left.text(3.46, MEMORY - 0.5, "answers from memory", fontsize=7, color=MUTED, ha="right", va="top")
    for k, (g, (label, colour, marker)) in enumerate(KINDS.items()):
        times = [listen_time(e) for e in entries if e["group"] == g]
        left.scatter(k + rng.uniform(-0.17, 0.17, len(times)), times, s=13, color=colour, marker=marker, edgecolors="white", linewidths=0.4, zorder=3)
        left.plot([k - 0.3, k + 0.3], [st.fmean(times)] * 2, color=INK, linewidth=1.8, zorder=4)
    left.set_xticks(range(len(KINDS)), [label.replace(" per ", "\nper ").replace("32 cells", "32") for label, _, _ in KINDS.values()], fontsize=7.5)
    left.set(xlim=(-0.5, 3.5), ylim=(0, 32), yticks=[0, 8, 16, 24, 32])
    left.set_ylabel("ticks of the maze needed", fontsize=8)
    left.set_title("(a) How long a network needs its maze", fontsize=8.5, color=INK, loc="left")
    for g in ("territory", "astro"):
        label, colour, marker = KINDS[g]
        able = listen_open([e for e in entries if e["group"] == g], "0.5")
        right.scatter([listen_time(e) for e in able], [listen_lost(e, "0.5") for e in able], s=20, color=colour, marker=marker, edgecolors="white", linewidths=0.4, zorder=3, label=label)
    right.set(xlim=(0, 26), ylim=(-0.06, 1.06), xticks=[0, 8, 16, 24], yticks=[0, 0.5, 1])
    right.set_xlabel("ticks of the maze needed", fontsize=8)
    right.set_ylabel("lost share on a quiet next maze", fontsize=8)
    right.legend(fontsize=6.8, frameon=False, loc="lower left", handletextpad=0.2)
    right.set_title("(b) The lead of the astrocytes", fontsize=8.5, color=INK, loc="left")
    for ax in (left, right):
        style(ax)
        ax.tick_params(labelsize=7.5)
    left.grid(False)
    save(fig, "fig19-listen")


# ------------------------------------------------------------------------------------------------------------ further training

FURTHER_ARMS = {"on": ("as before", COLOR["leaky-layernorm"], "o"), "asked": ("half of the batches from used states", "#a3195b", "P"), "small": ("own signal made small first", "#5d7a00", "v")}


def further_numbers(D, entries, trained) -> dict:
    """The check "Further training". `trained`: the 60 networks with LayerNorm per cell of the check of the listening time, for what loudness and listening time would say."""
    entries = sorted(entries, key=lambda e: e["seed"])
    if len(entries) != 10 or any(a["status"] != "completed" for e in entries for a in e["arms"].values()):
        raise SystemExit("further training: networks are missing")
    back = lambda e, arm: (e["arms"][arm]["after"]["next"] - e["before"]["next"]) / (e["before"]["blank"] - e["before"]["next"])
    out = {"further_word": plain(D["verdict"]), "further_small_word": plain(D["small"]["verdict"]), "further_on_word": plain(D["control"]["verdict"]), "further_listens_word": plain(D["how"]["listening"]), "further_louder_word": plain(D["how"]["loudness"]), "further_count": str(len(entries))}
    for arm, recorded in (("asked", D["restored"]), ("small", D["small"]["restored"]), ("on", D["control"]["restored"])):
        values = [back(e, arm) for e in entries]
        equal(st.fmean(values), recorded["mean"], f"further training, {arm}")
        out |= {f"further_{arm}": fmt(values, 2), f"further_{arm}_mean": short(st.fmean(values)), f"further_{arm}_range": span(values).replace("-", "−")}
        for key, digits in (("blank", 2), ("next", 2), ("loudness", 2), ("listening", 1)):
            v = [e["arms"][arm]["after"][key] for e in entries]
            out |= {f"further_{arm}_{key}": fmt(v, digits), f"further_{arm}_{key}_mean": short(st.fmean(v), digits)}
        for step, name in (("0", "start"), ("250", "early"), ("500", "half")):
            out |= {f"further_{arm}_{name}": short(st.fmean(e["arms"][arm]["course"][step]["next"] for e in entries)), f"further_{arm}_{name}_loud": short(st.fmean(e["arms"][arm]["course"][step]["loudness"] for e in entries))}
    for key, digits in (("blank", 2), ("next", 2), ("loudness", 2), ("listening", 1)):
        v = [e["before"][key] for e in entries]
        out |= {f"further_before_{key}": fmt(v, digits), f"further_before_{key}_mean": short(st.fmean(v), digits)}
    out |= {"further_more": told(D["moreThanOn"], 2), "further_price": told(D["price"]["difference"]), "further_small_price": told(D["small"]["price"]["difference"]), "further_small_more": told(D["small"]["moreThanOn"], 2), "further_growth": short(st.fmean(e["growth"] for e in entries), 1),
            "further_asked_least": short(min(e["arms"]["asked"]["after"]["next"] for e in entries)), "further_asked_listening_range": span([e["arms"]["asked"]["after"]["listening"] for e in entries], 0), "further_small_fall": str(sum(e["arms"]["small"]["after"]["next"] < e["arms"]["small"]["course"]["250"]["next"] - 0.1 for e in entries))}
    # what the trained networks would say about these loudnesses and listening times
    x = np.array([[1, listen_loud(e), listen_time(e)] for e in trained])
    line = np.linalg.lstsq(x, np.array([listen_score(e, "used-1") for e in trained]), rcond=None)[0]
    for name, rows in (("asked", [e["arms"]["asked"]["after"] for e in entries]), ("small", [e["arms"]["small"]["after"] for e in entries])):
        out[f"further_{name}_line"] = short(st.fmean(min(1.0, max(0.0, float(line @ (1, r["loudness"], r["listening"])))) for r in rows))
    low, high = min(e["arms"]["asked"]["after"]["loudness"] for e in entries), max(e["arms"]["asked"]["after"]["loudness"] for e in entries)
    alike = [e for e in trained if low <= listen_loud(e) <= high and listen_time(e) >= 20]
    out |= {"further_alike_count": str(len(alike)), "further_alike_next": short(st.fmean(listen_score(e, "used-1") for e in alike)), "further_asked_loudness_range": f"{short(low)} to {short(high)}"}
    return out


def further_look_numbers(folder: Path) -> dict:
    """The look at the networks after their further training, with separate code and 24 old mazes (descriptive)."""
    first, loud, control = ({e["seed"]: e for e in json.loads((folder / f"look{k}.json").read_text(encoding="utf-8"))} for k in (1, 2, 3))
    if not len(first) == len(loud) == len(control) == 10:
        raise SystemExit("the look after further training: networks are missing")
    mean = lambda arm, value: st.fmean(value(e[arm]) for e in first.values())
    out = {}
    for arm in ("before", "asked", "small"):
        out |= {f"look_{arm}_chain": short(mean(arm, lambda r: st.fmean(r["chain"][1:]))), f"look_{arm}_fast": short(mean(arm, lambda r: st.fmean(r["fast"][1:]))), f"look_{arm}_alike": short(mean(arm, lambda r: r["alike"])),
                f"look_{arm}_memory": short(mean(arm, lambda r: r["memory"]["32"])), f"look_{arm}_soon": short(mean(arm, lambda r: r["memory"]["8"])), f"look_{arm}_half": short(mean(arm, lambda r: r["quiet"]["0.5"]["blank"]))}
    out |= {"look_on_memory": short(st.fmean(e["on"]["memory"]["32"] for e in control.values())), "look_on_soon": short(st.fmean(e["on"]["memory"]["8"] for e in control.values())), "look_on_half": short(st.fmean(e["on"]["quiet"]["0.5"]["blank"] for e in control.values())),
            "look_other": short(mean("before", lambda r: r["other"]))}
    missed = [e for e in loud.values() if e["scores"]["used"] < 0.25]  # loud and still failing
    span = lambda v: short(min(v)) if short(min(v)) == short(max(v)) else f"{short(min(v))} to {short(max(v))}"
    return out | {"look_loud_count": str(len(missed)), "look_loud_used": span([e["scores"]["used"] for e in missed]), "look_loud_maze": span([e["scores"]["maze"] for e in missed]), "look_loud_way": span([e["scores"]["way"] for e in missed]), "look_loud_loudness": span([e["loudness"] for e in missed])}


def further_table(v) -> str:
    rows = ["| After 1{,}000 further steps | From a blank state | After another maze | Loss that comes back | Ticks needed | Loudness |", "| --- | --- | --- | --- | --- | --- |"]
    rows.append(f"| Before them | {v['further_before_blank']} | {v['further_before_next']} | | {v['further_before_listening']} | {v['further_before_loudness']} |")
    return "\n".join(rows + [f"| {label} | {v[f'further_{arm}_blank']} | {v[f'further_{arm}_next']} | {v[f'further_{arm}']} | {v[f'further_{arm}_listening']} | {v[f'further_{arm}_loudness']} |" for arm, label in (("on", "As before"), ("asked", "Half of the batches from used states"), ("small", "Own signal made small, then as before"))])


def further_figure(entries, trained):
    """(a) the next maze in the course of further training, every network and the mean of each arm; (b) loudness against the next maze, before and after, over the 60 trained networks."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.8, 2.8), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.28})
    steps = (0, 250, 500, 1000)
    course = lambda e, arm: [e["arms"][arm]["course"][str(s)]["next"] for s in steps[:3]] + [e["arms"][arm]["after"]["next"]]
    for arm, (label, colour, marker) in FURTHER_ARMS.items():
        for e in entries:
            left.plot(steps, course(e, arm), color=colour, linewidth=0.6, alpha=0.35, zorder=2)
        left.plot(steps, np.mean([course(e, arm) for e in entries], 0), color=colour, linewidth=2, marker=marker, markersize=5.5, markeredgecolor="white", markeredgewidth=0.5, zorder=4, label=label)
    left.set(xlim=(-30, 1040), ylim=(-0.04, 1.3), xticks=steps, yticks=[0, 0.5, 1])
    left.set_xlabel("further training steps", fontsize=8)
    left.set_ylabel("next mazes solved", fontsize=8)
    left.legend(fontsize=6.8, frameon=False, loc="upper left", bbox_to_anchor=(-0.02, 1.02), handletextpad=0.5, labelspacing=0.25)
    left.set_title(f"(a) The course ({len(entries)} networks)", fontsize=8.5, color=INK, loc="left")
    right.scatter([listen_loud(e) for e in trained], [listen_score(e, "used-1") for e in trained], s=13, color=COLOR["leaky-layernorm"], alpha=0.45, linewidths=0, zorder=2, label=f"the {len(trained)} trained networks")
    right.scatter([e["before"]["loudness"] for e in entries], [e["before"]["next"] for e in entries], s=20, facecolors="white", edgecolors=COLOR["leaky-layernorm"], linewidths=1.2, zorder=4, label=f"the {len(entries)} before")
    for arm in ("asked", "small"):
        _, colour, marker = FURTHER_ARMS[arm]
        right.scatter([e["arms"][arm]["after"]["loudness"] for e in entries], [e["arms"][arm]["after"]["next"] for e in entries], s=30, color=colour, marker=marker, edgecolors="white", linewidths=0.5, zorder=5, label={"asked": "after used states", "small": "after a small start"}[arm])
    right.set(xlim=(0.15, 0.85), ylim=(-0.04, 1.3), xticks=[0.2, 0.4, 0.6, 0.8], yticks=[0, 0.5, 1])
    right.set_xlabel("loudness of the input", fontsize=8)
    right.legend(fontsize=6.8, frameon=False, loc="upper left", bbox_to_anchor=(-0.03, 1.02), ncol=2, handletextpad=0.2, columnspacing=0.8, labelspacing=0.25)
    right.set_title("(b) Loudness does not say it all", fontsize=8.5, color=INK, loc="left")
    for ax in (left, right):
        style(ax)
        ax.tick_params(labelsize=7.5)
    save(fig, "fig20-further")


# ------------------------------------------------------------------------------------------------------------ asking elsewhere

ASKED_BOARDS = {"quarter": "Ours, a quarter of the board (20)", "sixteenth": "Ours, a sixteenth (20)"}
ASKED_SOLVERS = {"hrm-sudoku": "hrm", "trm-sudoku-att-3": "att", "trm-sudoku-mlp-4": "mlp"}  # letters only: the names of the macros
ASKED_STATES = {"before": "", "on": r"\quad from blank states only", "asked": r"\quad half from used states"}


def asked_records(folder: Path) -> tuple:
    """The check "Asking elsewhere": (entries of our networks, {published network: {arm: (record, {"before", "after": {"blank", "next": which puzzles}})}})."""
    entries, runs = [], {}
    for path in sorted(folder.rglob("measures.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        if r["kind"] == "boards":
            entries += r["entries"]
            continue
        with np.load(path.parent / "solved.npz") as z:
            runs.setdefault(r["network"], {})[r["arm"]] = (r, {w: {k: z[f"{w}_{k}"].astype(bool) for k in ("blank", "next")} for w in ("before", "after")})
    if len(entries) != 40 or set(runs) != set(ASKED_SOLVERS) or any(set(r) != {"on", "asked"} for r in runs.values()):
        raise SystemExit("asking elsewhere: networks are missing")
    return sorted(entries, key=lambda e: (e["board"], e["seed"])), runs


def asked_state(e, state) -> dict:
    return e["before"] if state == "before" else e["arms"][state]["after"]


def asked_shares(runs, name, state) -> dict:
    """{"blank", "next"}: the shares of the 512 puzzles that a published network solves in this state."""
    solved = runs[name]["asked" if state == "before" else state][1]["before" if state == "before" else "after"]
    return {k: float(v.mean()) for k, v in solved.items()}


def asked_numbers(D, entries, runs, look) -> dict:
    out = {"asked_ours": str(len(entries)), "asked_count": str(len(entries) + len(runs)), "asked_pub_word": plain(D["published"]["verdict"])}
    for board in ASKED_BOARDS:
        group, r = [e for e in entries if e["board"] == board], D["boards"][board]
        back = {arm: [(e["arms"][arm]["after"]["next"] - e["before"]["next"]) / (e["before"]["blank"] - e["before"]["next"]) for e in group] for arm in ("on", "asked")}
        equal(st.fmean(back["asked"]), r["restored"]["mean"], f"asking elsewhere, {board}")
        equal(st.fmean(back["on"]), r["control"]["restored"]["mean"], f"asking elsewhere, {board}, control")
        out |= {f"asked_{board}": fmt(back["asked"], 2), f"asked_{board}_control": fmt(back["on"], 2), f"asked_{board}_mean": short(st.fmean(back["asked"])), f"asked_{board}_word": plain(r["verdict"]), f"asked_{board}_control_word": plain(r["control"]["verdict"]),
                f"asked_{board}_price": told(r["price"]["difference"]), f"asked_{board}_price_word": plain(r["price"]["verdict"]), f"asked_{board}_able": str(r["able"])}
        for state in ASKED_STATES:
            for key in ("blank", "next", "loudness", "oldDigits"):
                v = [asked_state(e, state)[key] for e in group]
                out |= {f"asked_{board}_{state}_{key.lower()}": fmt(v), f"asked_{board}_{state}_{key.lower()}_mean": short(st.fmean(v))}
        after, before = [asked_state(e, "asked")["next"] for e in group], [e["before"]["next"] for e in group]
        out |= {f"asked_{board}_best": short(max(after)), f"asked_{board}_least": short(min(after)), f"asked_{board}_none": str(sum(v < 0.005 for v in after)), f"asked_{board}_more": str(sum(a > b for a, b in zip(after, before)))}
    seconds, shares = [], {}
    for name, s in ASKED_SOLVERS.items():
        r, was, now = D["published"]["networks"][name], *(runs[name]["asked"][1][w] for w in ("before", "after"))
        shares[s] = {state: asked_shares(runs, name, state) for state in ASKED_STATES}
        b = shares[s]
        equal((b["asked"]["next"] - b["before"]["next"]) / (b["before"]["blank"] - b["before"]["next"]), r["restored"]["share"], f"asking elsewhere, {name}")
        if not all((runs[name]["on"][1]["before"][k] == was[k]).all() for k in was):
            raise SystemExit(f"asking elsewhere, {name}: the two arms measured another network before training")
        part = lambda i: f"{short(i['share'])} ({short(i['low'])} to {short(i['high'])})"
        even = now["blank"].astype(float) - now["next"]
        out |= {f"asked_{s}": part(r["restored"]), f"asked_{s}_share": short(r["restored"]["share"]), f"asked_{s}_control": part(r["control"]["restored"]), f"asked_{s}_control_word": plain(r["control"]["verdict"]), f"asked_{s}_word": plain(r["verdict"]), f"asked_{s}_price": told(r["price"]["difference"]), f"asked_{s}_price_word": plain(r["price"]["verdict"]),
                f"asked_{s}_even": f"{even.mean():.3f} ± {even.std(ddof=1) / len(even) ** 0.5:.3f}".replace("-", "−"), f"asked_{s}_early": short(runs[name]["asked"][0]["course"]["250"]["next"]), f"asked_{s}_half": short(runs[name]["asked"][0]["course"]["500"]["next"])}
        for state in ASKED_STATES:
            for key in ("blank", "next"):
                out |= {f"asked_{s}_{state}_{key}": f"{b[state][key]:.3f}", f"asked_{s}_{state}_{key}_mean": short(b[state][key])}
        seconds += [runs[name][arm][0]["seconds"] for arm in ("on", "asked")]
    jump = [r["asked"][0]["losses"][1] for r in runs.values()]  # after 50 steps
    out |= {"asked_pub_next_range": span([b["asked"]["next"] for b in shares.values()]), "asked_pub_on_most": short(max(b["on"]["next"] for b in shares.values())), "asked_pub_control_most": short(max(D["published"]["networks"][n]["control"]["restored"]["share"] for n in ASKED_SOLVERS)), "asked_pub_puzzles": str(len(even)), "asked_pub_before_most": short(max(b["before"]["next"] for b in shares.values())),
            "asked_minutes": f"{min(seconds) / 60:.0f} to {max(seconds) / 60:.0f}", "asked_pub_jump": span(jump, 1)}
    # the look with separate code and 128 other puzzles (descriptive)
    found = {(s, state): look["found"][f"{name} {state}"] for name, s in ASKED_SOLVERS.items() for state in ASKED_STATES}
    row = lambda r: st.fmean(r["row"][1:])
    for (s, state), r in found.items():
        out |= {f"asked_look_{s}_{state}_first": short(r["row"][0]), f"asked_look_{s}_{state}_row": short(row(r)), f"asked_look_{s}_{state}_cut": short(r["afterTwoSteps"]), f"asked_look_{s}_{state}_same": short(r["distance"]["sameAfterBlank"]),
                f"asked_look_{s}_{state}_kept": short(r["keptOnEmptyBoard"]["ofSolved"]), f"asked_look_{s}_{state}_loud": short(r["loudness"])}
    over = lambda value, *states: span([value(r) for (s, state), r in found.items() if state in states])
    out |= {"asked_look_puzzles": str(look["puzzles"]), "asked_look_row_range": over(row, "asked"), "asked_look_row_control": short(max(row(r) for (s, state), r in found.items() if state != "asked")), "asked_look_cut_range": over(lambda r: r["afterTwoSteps"], "asked"),
            "asked_look_same_range": over(lambda r: r["distance"]["sameAfterBlank"], "asked"), "asked_look_same_before": over(lambda r: r["distance"]["sameAfterBlank"], "before"), "asked_look_two_range": over(lambda r: r["distance"]["twoPuzzles"], *ASKED_STATES)}
    return out


def asked_table(v) -> str:
    rows = ["| Network and further training | From a blank state | After another puzzle | Loss that comes back | Verdict |", "| --- | --- | --- | --- | --- |"]
    names = {**ASKED_BOARDS, **{s: PUBLISHED[n] for n, s in ASKED_SOLVERS.items()}}
    for key, name in names.items():
        for state, label in ASKED_STATES.items():
            back, word = {"before": ("", ""), "on": (v[f"asked_{key}_control"], v[f"asked_{key}_control_word"]), "asked": (v[f"asked_{key}"], f"{v[f'asked_{key}_word']}; {v[f'asked_{key}_price_word']}")}[state]
            rows.append(f"| {label or name + ', before'} | {v[f'asked_{key}_{state}_blank']} | {v[f'asked_{key}_{state}_next']} | {back} | {word} |")
    return "\n".join(rows)


def asked_look_table(v, noise: bool) -> str:
    rows = ["| Network and further training | First | 2nd to 5th | After 2 steps | Distance | Answer kept | Loudness |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for name, s in ASKED_SOLVERS.items():
        rows += [f"| {label or PUBLISHED[name] + ', before'} | " + " | ".join(v[f"asked_look_{s}_{state}_{k}"] for k in ("first", "row", "cut", "same", "kept", "loud")) + " |" for state, label in ASKED_STATES.items()]
        if noise:
            rows.append(r"| \quad half from noise | " + " | ".join(v[f"noise_look_{s}_{k}"] for k in ("first", "row", "cut", "same", "kept", "loud")) + " |")
    return "\n".join(rows)


def asked_figure(entries, runs):
    """(a) the next puzzle in the course of further training, the three published networks; (b) every network in both tests, before and after it."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.8, 2.9), gridspec_kw={"width_ratios": [1.1, 1], "wspace": 0.28})
    colours = {"hrm-sudoku": ("#2a78d6", "o"), "trm-sudoku-att-3": ("#eb6834", "s"), "trm-sudoku-mlp-4": ("#1baf7a", "^")}
    steps = (0, 250, 500, 1000)
    for name, (colour, marker) in colours.items():
        for arm in ("on", "asked"):
            y = [asked_shares(runs, name, "before")["next"], *(runs[name][arm][0]["course"][str(s)]["next"] for s in steps[1:3]), asked_shares(runs, name, arm)["next"]]
            left.plot(steps, y, color=colour, linewidth=2 if arm == "asked" else 1.2, linestyle="-" if arm == "asked" else ":", marker=marker, markersize=5 if arm == "asked" else 3.5, markeredgecolor="white", markeredgewidth=0.5, zorder=4 if arm == "asked" else 3,
                      label=PUBLISHED[name] if arm == "asked" else None)
    left.plot([], [], color=MUTED, linewidth=1.2, linestyle=":", label="without used states")
    left.set(xlim=(-30, 1040), ylim=(-0.04, 1.3), xticks=steps, yticks=[0, 0.5, 1])
    left.set_xlabel("further training steps", fontsize=8)
    left.set_ylabel("next puzzles solved", fontsize=8)
    left.legend(fontsize=6.8, frameon=False, loc="upper left", bbox_to_anchor=(-0.02, 1.02), handletextpad=0.5, labelspacing=0.25, ncol=2, columnspacing=1.0)
    left.set_title("(a) Three published networks", fontsize=8.5, color=INK, loc="left")
    right.plot([0, 1], [0, 1], color=GRID, linewidth=1.4, zorder=1)
    groups = [(f"ours, {size} of the board", colour, marker, [e for e in entries if e["board"] == board]) for board, size, colour, marker in (("quarter", "1/4", "#6250d6", "X"), ("sixteenth", "1/16", "#a3195b", "D"))]
    pairs = [(label, colour, marker, [(asked_state(e, "before"), asked_state(e, "asked")) for e in group]) for label, colour, marker, group in groups]
    pairs.append(("published", INK, "o", [(asked_shares(runs, n, "before"), asked_shares(runs, n, "asked")) for n in ASKED_SOLVERS]))
    for label, colour, marker, group in pairs:
        for was, now in group:
            right.plot([was["blank"], now["blank"]], [was["next"], now["next"]], color=colour, linewidth=0.6, alpha=0.4, zorder=2)
        right.scatter([w["blank"] for w, _ in group], [w["next"] for w, _ in group], s=9, facecolors="white", edgecolors=colour, linewidths=0.7, zorder=3)
        right.scatter([n["blank"] for _, n in group], [n["next"] for _, n in group], s=26, marker=marker, color=colour, edgecolors="white", linewidths=0.4, zorder=4, label=label)
    right.set(xlim=(-0.03, 1.03), ylim=(-0.04, 1.3), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
    right.set_xlabel("solved from a blank state", fontsize=8)
    right.set_ylabel("solved after another puzzle", fontsize=8)
    right.legend(fontsize=6.8, frameon=False, loc="upper left", bbox_to_anchor=(-0.03, 1.02), ncol=2, handletextpad=0.1, columnspacing=0.7, labelspacing=0.25)
    right.set_title("(b) Before (small) and after", fontsize=8.5, color=INK, loc="left")
    for ax in (left, right):
        style(ax)
        ax.tick_params(labelsize=7.5)
    save(fig, "fig21-asked")


# ------------------------------------------------------------------------------------------------- noise in place of a used state

def noise_records(folder: Path) -> tuple:
    """The check "Noise in place of a used state": ({seed: entry of a lattice}, {published network: (record, {"before", "after": {"blank", "next", "noise": which puzzles}})})."""
    entries, runs = {}, {}
    for path in sorted(folder.rglob("measures.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        if r["kind"] == "lattices":
            entries |= {e["seed"]: e for e in r["entries"]}
            continue
        with np.load(path.parent / "solved.npz") as z:
            runs[r["network"]] = (r, {w: {k: z[f"{w}_{k}"].astype(float) for k in ("blank", "next", "noise")} for w in ("before", "after")})
    if len(entries) != 10 or set(runs) != set(ASKED_SOLVERS):
        raise SystemExit("noise in place of a used state: networks are missing")
    return entries, runs


def noise_numbers(D, entries, runs, more, theirs, look, mine) -> dict:
    """`more`: the ten lattices of the further training; `theirs`: the published networks of the asking elsewhere; `look`: the three published networks with separate code; `mine`: the same for the lattices, 24 old mazes."""
    L, old = D["lattices"], {e["seed"]: e for e in more}
    if set(entries) != set(old) or {e["seed"] for e in mine} != set(old):
        raise SystemExit("noise in place of a used state: other lattices than in the further training")
    seeds = sorted(entries)
    of = lambda w, k: [entries[s][w][k] for s in seeds]
    share = [(a - u) / (b - u) for a, u, b in zip(of("after", "next"), of("before", "next"), of("before", "blank"))]
    gap = [old[s]["arms"]["asked"]["after"]["next"] - entries[s]["after"]["next"] for s in seeds]
    price = [entries[s]["after"]["blank"] - old[s]["arms"]["on"]["after"]["blank"] for s in seeds]
    for ours, recorded, what in ((share, L["restored"], "restored"), (gap, L["enough"]["difference"], "asked minus noise"), (price, L["price"]["difference"], "price")):
        equal(st.fmean(ours), recorded["mean"], f"noise in place of a used state, {what}")
    word = lambda r: f"{plain(r['verdict'])}; {plain(r['enough']['verdict'])}"
    if {r["price"]["verdict"] for r in (L, *D["published"]["networks"].values())} != {"no-cost-shown"}:
        raise SystemExit("noise in place of a used state: the caption of its table says that no cost is shown")
    out = {"noise_count": str(len(entries) + len(runs)), "noise_lattice": fmt(share, 2), "noise_lattice_mean": short(st.fmean(share)), "noise_lattice_range": span(share), "noise_lattice_gap": fmt(gap, 2), "noise_lattice_price": told(L["price"]["difference"]), "noise_lattice_verdict": word(L),
           "noise_lattice_near": str(sum(g < 0.05 for g in gap)), "noise_lattice_least": short(min(of("after", "blank"))), "noise_lattice_early": short(st.fmean(e["course"]["250"]["next"] for e in entries.values())), "noise_lattice_half": short(st.fmean(e["course"]["500"]["next"] for e in entries.values())),
           "noise_lattice_listening": fmt(of("after", "listening"), 1), "noise_lattice_listening_mean": short(st.fmean(of("after", "listening")), 1), "noise_lattice_loudness_mean": short(st.fmean(of("after", "loudness")))}
    for w in ("before", "after"):
        for k in ("blank", "next", "noise"):
            out |= {f"noise_lattice_{w}_{k}": fmt(of(w, k), 2), f"noise_lattice_{w}_{k}_mean": short(st.fmean(of(w, k)))}
    for name, s in ASKED_SOLVERS.items():
        record, z = runs[name]
        r, was = D["published"]["networks"][name], theirs[name]["asked"][1]
        b = {w: {k: float(v.mean()) for k, v in z[w].items()} for w in z}
        equal((b["after"]["next"] - b["before"]["next"]) / (b["before"]["blank"] - b["before"]["next"]), r["restored"]["share"], f"noise in place of a used state, {name}")
        ahead = was["after"]["next"].astype(float) - z["after"]["next"]
        equal(float(ahead.mean()), r["enough"]["difference"]["mean"], f"noise in place of a used state, {name}, asked minus noise")
        out |= {f"noise_{s}": f"{short(r['restored']['share'])} ({short(r['restored']['low'])} to {short(r['restored']['high'])})", f"noise_{s}_share": short(r["restored"]["share"]), f"noise_{s}_gap": told(r["enough"]["difference"]), f"noise_{s}_price": told(r["price"]["difference"]), f"noise_{s}_verdict": word(r),
                f"noise_{s}_early": short(record["course"]["250"]["next"]), f"noise_{s}_half": short(record["course"]["500"]["next"])}
        for w in b:
            for k, v in b[w].items():
                out |= {f"noise_{s}_{w}_{k}": f"{v:.3f}", f"noise_{s}_{w}_{k}_mean": short(v)}
        q = look["found"][f"{name} noise"]
        out |= {f"noise_look_{s}_first": short(q["row"][0]), f"noise_look_{s}_row": short(st.fmean(q["row"][1:])), f"noise_look_{s}_cut": short(q["afterTwoSteps"]), f"noise_look_{s}_same": short(q["distance"]["sameAfterBlank"]), f"noise_look_{s}_kept": short(q["keptOnEmptyBoard"]["ofSolved"]), f"noise_look_{s}_loud": short(q["loudness"])}
    out["noise_lost_next"] = str(int(sum(runs[n][1]["after"]["next"].sum() for n in ASKED_SOLVERS if n != "trm-sudoku-mlp-4")))
    mean = lambda value: st.fmean(value(e) for e in mine)
    out |= {f"noise_old_{arm}": short(mean(lambda e: e[arm]["fromNoise"])) for arm in ("before", "on", "asked", "noise")}  # from a noise start, 24 old mazes
    return out | {"noise_old_chain": short(mean(lambda e: st.fmean(e["noise"]["chain"][1:]))), "noise_old_fast": short(mean(lambda e: st.fmean(e["noise"]["fast"][1:]))), "noise_old_alike": short(mean(lambda e: e["noise"]["alike"])), "noise_old_other": short(mean(lambda e: e["noise"]["other"])),
                  "noise_old_memory": short(mean(lambda e: e["noise"]["memory"]["32"])), "noise_old_half": short(mean(lambda e: e["noise"]["quiet"]["0.5"]["blank"]))}


def noise_table(v) -> str:
    rows = ["| Network and further training | Usual start | From noise | Next problem | Loss that comes back | Verdict |", "| --- | --- | --- | --- | --- | --- |"]
    used = {"lattice": ("further_asked_blank", "further_asked_next", "further_asked"), **{s: (f"asked_{s}_asked_blank", f"asked_{s}_asked_next", f"asked_{s}") for s in ASKED_SOLVERS.values()}}
    for s, name in {"lattice": "Our lattices (10)", **{s: PUBLISHED[n] for n, s in ASKED_SOLVERS.items()}}.items():
        rows.append(f"| {name}, before | {v[f'noise_{s}_before_blank']} | {v[f'noise_{s}_before_noise']} | {v[f'noise_{s}_before_next']} | | |")
        rows.append(f"| \\quad half from noise | {v[f'noise_{s}_after_blank']} | {v[f'noise_{s}_after_noise']} | {v[f'noise_{s}_after_next']} | {v[f'noise_{s}']} | {v[f'noise_{s}_verdict']} |")
        rows.append(f"| \\quad half from used states | {v[used[s][0]]} | | {v[used[s][1]]} | {v[used[s][2]]} | |")
    return "\n".join(rows)


def records(folder: Path) -> list:
    out = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*/models/*/run-*.json"))]
    if not out or any(e["status"] != "evaluated" for e in out):
        raise SystemExit(f"{folder}: records are missing or not evaluated")
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=HERE.parent / "runs")
    runs = parser.parse_args(argv).runs
    (HERE / "tmlr" / "generated").mkdir(parents=True, exist_ok=True)
    read = lambda path: json.loads(Path(path).read_text(encoding="utf-8"))
    R = records(runs / "reading" / "out")
    values = reading_numbers(R, read(runs / "reading/out/reading-layernorm-results/reading.json"))
    values |= silence_numbers(read(runs / "silence/out/silence/measures.json")["entries"], read(runs / "silence/out/silence/silence.json"), R)
    # one number that the merged paper gives only with its standard error
    K = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((runs / "cause/out/cause-reference-results/models").glob("*/run-*.json"))]
    values["cause_own_ref_mean"] = f"{st.fmean(st.fmean(e['sets'][s]['averaged']['14'][4 * e['ticks'] - 1] for s in ('same-in', 'same-long')) for e in K if e['variant'] == 'leaky-layernorm' and e['cells'] == 5):.2f}"
    reading_figure(R)
    silence_figure(read(HERE / "data" / "silence-example.json"))
    decided = sorted((runs / "remedies/out").glob("*/remedies.json"))
    if decided:
        E = records(runs / "remedies" / "out")
        values |= remedy_numbers(E, read(decided[0]), read(runs / "remedies/look/look.json"))
        F, floor = [], sorted((runs / "floor/out").glob("*/floor.json"))
        if floor:
            F = records(runs / "floor" / "out")
            values |= floor_numbers(F, read(floor[0]))
        remedy_figure(E, [json.loads(p.read_text(encoding="utf-8")) for p in sorted((runs / "cause/out/cause-arms-results/models/cause-territory").glob("run-*.json"))], [e for e in F if e["variant"].startswith(FLOOR[0])])
        caption = (r"The remedies. Mean $\pm$ s.e.\ over the networks, averaged read-out. All networks were tested in one session. The verdict compares each way of training with LayerNorm per cell by the rule of Appendix~\ref{sec:rules}; "
                   r"the price compares the usual test.")
        (HERE / "tmlr" / "generated" / "remedies.tex").write_text(markdown_table_to_tex(remedy_table(values), "tab:remedies", caption), encoding="utf-8", newline="\n")
    if (runs / "sudoku/study/results/sudoku.json").exists():
        N = read(runs / "sudoku/study/results/results.json")["networks"]
        values |= sudoku_numbers(N, read(runs / "sudoku/study/results/sudoku.json"))
        sudoku_figure(N)
        caption = (r"The sudoku study. Share of puzzles solved, mean $\pm$ s.e.\ over 20 networks per arm. A network keeps its score if it solves at least nine tenths of its usual share after another puzzle. A louder board: four times as "
                   r"large for 16 ticks at the change. The verdict compares each arm with LayerNorm per cell by the rule of Appendix~\ref{sec:rules}.")
        (HERE / "tmlr" / "generated" / "sudoku.tex").write_text(markdown_table_to_tex(sudoku_table(values), "tab:sudoku", caption), encoding="utf-8", newline="\n")
    if (runs / "quiet/results/quiet.json").exists():
        Q = read(runs / "quiet/results/results.json")["networks"]
        values |= quiet_numbers(Q, read(runs / "quiet/results/quiet.json"))
        quiet_figure(Q, N)
        caption = (r"Sudoku networks with a quieter board, 20 per arm, mean $\pm$ s.e. Old digits: share of the cells in which the two solutions differ that still show the old digit after the change. New printed digits: share of the digits printed in the new puzzle that are shown; "
                   r"chance is 0.11. A louder board: four times as large for 16 ticks at the change. The verdict is that of the rule (Appendix~\ref{sec:rules}); old and printed digits are descriptive.")
        (HERE / "tmlr" / "generated" / "quiet.tex").write_text(markdown_table_to_tex(quiet_table(values), "tab:quiet", caption), encoding="utf-8", newline="\n")
    if (runs / "release/results/release.json").exists():
        values |= release_numbers(read(runs / "release/results/results.json")["networks"], read(runs / "release/results/release.json"))
        caption = (r"Does the last answer let go? The 20 sudoku networks with a board one sixteenth as large, 512 fresh puzzles, mean $\pm$ s.e. The first 16 ticks after the change differ, then the new board enters at its trained size. Old digits: share of the cells in which the two solutions "
                   r"differ that show the digit of the first puzzle. The rule asks for the share of the loss that comes back with 16 times, against that with the third puzzle; the rest is descriptive.")
        (HERE / "tmlr" / "generated" / "release.tex").write_text(markdown_table_to_tex(release_table(values), "tab:release", caption, stretch=False), encoding="utf-8", newline="\n")
    if (runs / "larger/results/larger.json").exists():
        values |= larger_numbers(read(runs / "larger/results/measures.json")["networks"], read(runs / "larger/results/larger.json"), R)
        caption = (r"Lattices trained on $7\times7$ mazes, 512 fresh mazes. Mean $\pm$ s.e.\ over networks. The rule compares the five with LayerNorm with the 15 of the last row, which were trained on the same platform; "
                   r"their numbers are those of the reading check, on $5\times5$ mazes. The rest is descriptive.")
        (HERE / "tmlr" / "generated" / "larger.tex").write_text(markdown_table_to_tex(larger_table(values), "tab:seven", caption), encoding="utf-8", newline="\n")
    if (runs / "published/out/published.json").exists():
        P = read(runs / "published/out/published.json")
        values |= published_numbers(P)
        done = (runs / "asked/out/verdict.json").exists()
        ours, theirs = asked_records(runs / "asked/out") if done else ([], {})
        published_figure(P, {n: asked_shares(theirs, n, "asked")["next"] for n in theirs})
        caption = (r"The published networks after 16 supervised steps: share of puzzles solved in full. Every network saw the same puzzles in all columns, 256 mazes or 1{,}024 sudokus. The verdict is that of the rule "
                   r"(Appendix~\ref{sec:rules}); the last two columns of scores are descriptive.")
        (HERE / "tmlr" / "generated" / "published.tex").write_text(markdown_table_to_tex(published_table(P), "tab:published", caption), encoding="utf-8", newline="\n")
        if done:
            values |= asked_numbers(read(runs / "asked/out/verdict.json"), ours, theirs, read(runs / "asked/look/look.json"))
            asked_figure(ours, theirs)
            noise = (runs / "noise/out/verdict.json").exists()
            if noise:
                mine = [e for k in ("first", "second") for e in read(runs / f"noise/look/lattices/{k}.json")]
                values |= noise_numbers(read(runs / "noise/out/verdict.json"), *noise_records(runs / "noise/out"), [e for q in sorted((runs / "further/out").rglob("measures.json")) for e in read(q)["entries"]], theirs, read(runs / "noise/look/out/look.json"), mine)
            caption = (r"Asking elsewhere: 1{,}000 more steps, with and without used states, for networks that miss the next sudoku. Share of 512 fresh puzzles solved; the two arms draw the same puzzles in the same order. Our networks: mean $\pm$ s.e.\ over 20 networks for each size of the board. Published networks: "
                       r"one trained copy per arm, with 95\% intervals over the puzzles for the loss that comes back. A verdict on the used states has two parts: do they repair, and do they cost puzzles from a blank state?")
            (HERE / "tmlr" / "generated" / "asked.tex").write_text(markdown_table_to_tex(asked_table(values), "tab:asked", caption), encoding="utf-8", newline="\n")
            caption = (r"A look at the three published networks with separate code and 128 other puzzles (descriptive). Share solved: of the first puzzle, from the usual start; of the second to the fifth in a row, 16 steps each; of a puzzle that replaces another one after only 2 steps. Distance: how far the state is, 16 steps after a change, "
                       r"from the one that the same puzzle gives from the usual start, over its size. Answer kept: solved puzzles whose solution still stands after 16 steps with an empty board. Loudness: what a digit adds to the state that receives the board, over the whole input of this state.")
            (HERE / "tmlr" / "generated" / "asked-look.tex").write_text(markdown_table_to_tex(asked_look_table(values, noise), "tab:asked-look", caption), encoding="utf-8", newline="\n")
    if (runs / "oldanswer/out/oldanswer.json").exists():
        values |= oldanswer_numbers(read(runs / "oldanswer/out/oldanswer.json"))
    if (runs / "louder/out/louder.json").exists():
        values |= louder_numbers(read(runs / "louder/out/louder.json"))
    if (runs / "newroute/out/hrm-maze/newroute.json").exists():
        values |= route_numbers(read(runs / "newroute/out/hrm-maze/newroute.json"))
    if (runs / "stream/out/stream/stream.json").exists():
        values |= stream_numbers(read(runs / "stream/out/stream/stream.json"))
    if (runs / "answers/out/lattices/answers.json").exists():
        values |= answers_numbers(read(runs / "answers/out/lattices/answers.json"), R) | hrm_answers_numbers(runs / "answers/out/hrm")
        example_figure(runs / "answers/out/lattices")
        values |= contradiction_numbers(runs / "oldanswer/out", runs / "answers/out/hrm") | input_check_numbers(runs / "answers/out/lattices", R)
    if (runs / "floor/pilot-4.json").exists():  # the last of the three pilots
        values |= floor_pilot_numbers(runs / "floor")
    if (runs / "notice/out/change/verdict.json").exists():
        values |= notice_numbers(runs / "notice/out")
    if (runs / "selfcheck/out/selfcheck.json").exists():
        verdict = read(runs / "selfcheck/out/selfcheck.json")
        values |= loop_numbers(verdict, runs / "selfcheck/out")
        for name, (label, caption, table) in loop_tables(verdict, values).items():
            (HERE / "tmlr" / "generated" / f"{name}.tex").write_text(markdown_table_to_tex(table, label, caption), encoding="utf-8", newline="\n")
    if (runs / "exchange/out/exchange.json").exists():
        parts = {"measure": [], "profiles": [], "sizes": []}
        for found in map(read, sorted((runs / "exchange/out").rglob("measures.json"))):
            parts[found["part"]] += found["entries"]
        values |= exchange_numbers(read(runs / "exchange/out/exchange.json"), parts)
        values |= gap_numbers(read(HERE / "data" / "loudness-gap.json")["networks"], read(runs / "silence/out/silence/measures.json")["entries"])
        for name, (label, caption, table) in exchange_tables(values).items():
            (HERE / "tmlr" / "generated" / f"{name}.tex").write_text(markdown_table_to_tex(table, label, caption), encoding="utf-8", newline="\n")
    if (runs / "hum/out/verdict.json").exists():
        H = [e for q in sorted((runs / "hum/out").rglob("measures.json")) for e in read(q)["entries"]]
        values |= hum_numbers(read(runs / "hum/out/verdict.json"), H, read(runs / "notice/out/pause/measures.json")["entries"])
        hum_figure(H)
        caption = (r"What the cells of the bottom layer hear, in the last 14 ticks before the change, mean $\pm$ s.e.\ over networks. The first three columns are shares of the mean square of the drive: the part of the recurrent signal that is the same in all cells and mazes, the part that differs, "
                   r"and the input. They need not sum to 1, because they may go together. Then the loudness of the input, as it is, without the hum, and with the directions exchanged between the cells of a layer.")
        (HERE / "tmlr" / "generated" / "hum.tex").write_text(markdown_table_to_tex(hum_table(values), "tab:hum", caption), encoding="utf-8", newline="\n")
    if (runs / "pulse/out/verdict.json").exists():
        parts = {"row": [], "swing": []}
        for found in map(read, sorted((runs / "pulse/out").rglob("measures.json"))):
            parts[found["part"]] += found["entries"]
        values |= pulse_numbers(read(runs / "pulse/out/verdict.json"), parts["row"], parts["swing"])
        for name, (label, caption, table) in pulse_tables(values).items():
            (HERE / "tmlr" / "generated" / f"{name}.tex").write_text(markdown_table_to_tex(table, label, caption), encoding="utf-8", newline="\n")
    if (runs / "held/out/verdict.json").exists():
        parts = {"pool": [], "cell": []}
        for found in map(read, sorted((runs / "held/out").rglob("measures.json"))):
            parts[found["part"]] += found["entries"]
        values |= held_numbers(read(runs / "held/out/verdict.json"), parts["pool"], parts["cell"])
        quiet = [e for found in sorted((runs / "held/after").glob("quiet-*-of-*.json")) for e in read(found)]
        values |= held_pairs(parts["pool"], quiet)
        held_figure(parts["pool"], quiet)
        caption = (r"The regulator held at one value for all mazes, without the networks of the looks. Swing: decades of energy over the last 32 ticks before the change. Lost share: the part of the score from a blank state that another maze before it costs, "
                   r"over the networks that solve at least a quarter of these mazes from a blank state. With the regulator held, the blank state is run with the same held values.")
        (HERE / "tmlr" / "generated" / "held.tex").write_text(markdown_table_to_tex(held_table(values), "tab:held", caption), encoding="utf-8", newline="\n")
    born = {g: read(runs / f"born/out/{g}.json") for g in BORN}
    values |= born_numbers(born, R)
    caption = (r"Every lattice before training, with the initial weights of its seed, and after it. Loudness as in Equation~\ref{eq:loudness}. The other columns say how many times as large something has become (geometric mean over the networks): the network's own signal at the bottom cells, its recurrent weights, the activity of the two bottom layers, "
               r"what the contributions of the 27 neighbours gain by adding up, and what one opened wall adds. Eight mazes, the last 14 of $4T$ ticks (descriptive).")
    (HERE / "tmlr" / "generated" / "born.tex").write_text(markdown_table_to_tex(born_table(values, born), "tab:born", caption), encoding="utf-8", newline="\n")
    if (runs / "way/out/verdict.json").exists():
        entries = [e for found in sorted((runs / "way/out").rglob("measures.json")) for e in read(found)["entries"]]
        values |= way_numbers(read(runs / "way/out/verdict.json"), entries)
        way_figure(entries)
        caption = (r"The whole way. Share of the next mazes that are solved, mean $\pm$ s.e.\ over networks, without the networks of the looks (but the five trained on $7\times7$ mazes were in one). Louder maze: the new maze enters four times as large for 16 ticks. Louder way: every signal from below does, "
                   r"the maze and that of each layer to the next. Lose: networks that lose at least 0.1. Freed: more than half of the loss comes back.")
        (HERE / "tmlr" / "generated" / "way.tex").write_text(markdown_table_to_tex(way_table(values), "tab:way", caption), encoding="utf-8", newline="\n")
    if (runs / "boards/out/verdict.json").exists():
        values |= board_numbers(read(runs / "boards/out/verdict.json"), [e for found in sorted((runs / "boards/out").rglob("measures.json")) for e in read(found)["entries"]])
        caption = (r"A held regulator on sudoku: the next board at half its size. Share of puzzles solved, mean $\pm$ s.e.\ over all 20 networks. Lost share: over the networks that solve at least a quarter of these puzzles from a blank state both ways and keep at least half of the first puzzles while LayerNorm is held.")
        (HERE / "tmlr" / "generated" / "boards.tex").write_text(markdown_table_to_tex(board_table(values), "tab:boards", caption), encoding="utf-8", newline="\n")
    if (runs / "listening/out/verdict.json").exists():
        parts = {q.parent.name: read(q)["entries"] for q in sorted((runs / "listening/out").rglob("measures.json"))}
        lattices = parts["seen"] + parts["new"]
        values |= listen_numbers(read(runs / "listening/out/verdict.json"), lattices, parts["boards"])
        listen_figure(lattices)
        caption = (r"For how long does a network need its input? The input is taken away after $k$ ticks and a dull one, the mean over all mazes or boards, takes its place; the answer is read at tick 32. Ticks needed: the number after which half of what the whole input gives is solved, mean $\pm$ s.e. and median over the networks. "
                   r"From memory: networks that need 12 ticks at most. Lost share: the part of the score from a blank state that another problem before it costs, over the networks that solve at least a quarter of these problems from a blank state. The three lower astrocyte rows are three other settings of the same regulator.")
        (HERE / "tmlr" / "generated" / "listening.tex").write_text(markdown_table_to_tex(listen_table(values), "tab:listening", caption), encoding="utf-8", newline="\n")
        if (runs / "further/out/verdict.json").exists():
            trained, more = [e for e in lattices if e["group"] == "layernorm"], [e for q in sorted((runs / "further/out").rglob("measures.json")) for e in read(q)["entries"]]
            values |= further_numbers(read(runs / "further/out/verdict.json"), more, trained)
            values |= further_look_numbers(runs / "further/look")
            further_figure(more, trained)
            caption = (r"Further training: ten networks with LayerNorm per cell that miss the next maze, 1{,}000 more steps. Mean $\pm$ s.e.\ over the networks, 512 fresh mazes. The three arms see the same mazes in the same order. Loss that comes back: the part of the difference between the first two columns, before the further training, that is gone after it.")
            (HERE / "tmlr" / "generated" / "further.tex").write_text(markdown_table_to_tex(further_table(values), "tab:further", caption), encoding="utf-8", newline="\n")
            if (runs / "noise/out/verdict.json").exists():
                caption = (r"Noise in place of a used state: the same 1{,}000 steps, with half of the starts from noise as large as a used state. Share of 512 fresh problems solved from the usual start, from fresh noise and as the next problem, after another one. Our lattices: mean $\pm$ s.e.\ over ten networks. Published networks: one trained copy, with a 95\% interval over the puzzles for the loss that comes back. "
                           r"The rows on used states are those of Tables~\ref{tab:further} and~\ref{tab:asked}; from noise these networks were not tested on these problems. A verdict says whether noise repairs and whether it is enough beside used states. No cost is shown in any of the four.")
                (HERE / "tmlr" / "generated" / "noise.tex").write_text(markdown_table_to_tex(noise_table(values), "tab:noise", caption), encoding="utf-8", newline="\n")
    if (runs / "borrowed/out/borrowed.json").exists():
        values |= borrowed_numbers(read(runs / "borrowed/out/borrowed.json"), [n for q in sorted((runs / "borrowed/out").rglob("measures.json")) for n in read(q)["networks"]])
        caption = (r"The recall network of \citet{bansal2022endtoend} with one LayerNorm of the drive of its recurrent step, trained with its authors' recipe. Share of mazes solved from a blank state and after another maze, mean $\pm$ s.e.\ over networks. A network keeps its score if its share after another maze is at least "
                   r"nine tenths of that from a blank state. A louder maze: the new one is four times as large for the first 16 ticks. The control shows a third maze, just as large, for these ticks.")
        (HERE / "tmlr" / "generated" / "borrowed.tex").write_text(markdown_table_to_tex(borrowed_table(values), "tab:borrowed", caption), encoding="utf-8", newline="\n")
    paper = HERE / "tmlr" / "listen.tex"  # not in the supplement
    if paper.exists():
        table = paper.read_text(encoding="utf-8").split(r"\endhead")[1].split(r"\end{longtable}")[0]
        values["checks"] = str(table.count(r"\\[2pt]") + 1)
    macros = [rf"\newcommand{{\num{''.join(p.capitalize() for p in key.split('_'))}}}{{{tex_cell(v)}}}" for key, v in values.items()]
    (HERE / "tmlr" / "generated" / "listen-numbers.tex").write_text("% generated by paper/build_listen.py from the run records; do not edit\n" + "\n".join(macros) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(values, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
