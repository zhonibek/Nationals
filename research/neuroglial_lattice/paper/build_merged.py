"""Numbers, tables and figures of the merged paper's Sections 6 and 7, from the raw records of the finished checks.

    python paper/build_merged.py [--runs runs]

Reads runs/swap/out, runs/change/out, runs/swap-wide/out and, once they have ended, runs/cause/out (the study of the cause) and
runs/onecell/out and runs/early/out (the reverse and the early change), one JSON file per network, never a hand-copied number. Writes paper/tmlr/generated/merged-numbers.tex and swapall.tex, and
paper/figures/fig7-blankstart.* and fig8-cause.*. Every number that
a predeclared rule covers is recomputed here and compared with the verdict recorded when the check ended; a difference stops
the script. Needs numpy and matplotlib; build.py makes everything else.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from build import COLOR, GRID, HERE, INK, MUTED, clear, fmt, fmt_p, markdown_table_to_tex, ms, rank_test, save, spread, style, tex_cell

LN, ASTRO, TUNED, DAMPED = "leaky-layernorm", "leaky-astro", "leaky-astro-t2-244", "leaky-astro-pd"
SPLITS = ("same-in", "same-long")
GOOD, ABLE = 0.9, 0.5
# The 12 networks of the exploratory look that came before the rules (nglattice.swap.SEEN_SEEDS).
SEEN = {9_530_000 + k for k in (1, 4, 5, 6, 7, 10)} | {9_520_000 + k for k in (1, 3, 7, 9, 11, 13)}
SIZES = ("goal-0", "goal-2", "goal-4", "goal-8", "goal-16")


# ------------------------------------------------------------------------------------------------------------ data

def load(folder: Path) -> tuple[list, dict]:
    """Every record of a check, and the verdict file written when it ended."""
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*/models/*/run-*.json"))]
    if not records or any(e["status"] != "evaluated" for e in records):
        raise SystemExit(f"{folder}: records are missing or not evaluated")
    verdict, = [p for p in folder.glob("*/*.json") if p.name not in ("manifest.json", "packet.json")]
    return records, json.loads(verdict.read_text(encoding="utf-8"))


def own(e, how="averaged") -> float:
    """The usual test: exact-match over in and long at 4T, started from zero."""
    t = 4 * e["ticks"] - 1
    return st.fmean((e["sets"][s]["averaged"]["14"] if how == "averaged" else e["sets"][s]["single"])[t] for s in SPLITS)


def after(e, how="averaged") -> float:
    """The same on the new mazes, 4T ticks after every maze was replaced and the state kept."""
    return st.fmean(e["swap"][s][how][4 * e["ticks"] - 1] for s in SPLITS)


def old_answer(e) -> float:
    return st.fmean(e["swap"][s]["oldAnswer"][4 * e["ticks"] - 1] for s in SPLITS)


def extrapolation(e, how) -> float:
    """The paper's extrapolation: in at 4T, long at 2T and 4T."""
    f = lambda s, t: (e["sets"][s]["averaged"]["14"] if how == "averaged" else e["sets"][s]["single"])[t * e["ticks"] - 1]
    return st.fmean((f("same-in", 4), f("same-long", 2), f("same-long", 4)))


def loss(e) -> float:
    return own(e) - after(e)


def settled(e) -> bool:
    trace = e["sets"]["same-in"]["energyPerTick"][: 4 * e["ticks"]]
    tail = trace[-(len(trace) // 4):]
    return math.log10(max(tail) / min(tail)) < 0.1


def solved(e, change) -> float:
    return float(np.mean(np.array(e["sets"]["5x5"]["first"][change]) > 0))


def pick(entries, variant, cells=5, study="", seen=True) -> list:
    return [e for e in entries if e["variant"] == variant and e["cells"] == cells and e["study"].startswith(study)
            and (seen or e["seed"] not in SEEN)]


def ratio(a, b) -> float:
    """(mean b - mean a) in pooled standard errors."""
    (ma, sa), (mb, sb) = ms(a), ms(b)
    return (mb - ma) / math.hypot(sa, sb)


def fisher(a, n, b, m) -> float:
    k, p = a + b, lambda i: math.comb(n, i) * math.comb(m, a + b - i) / math.comb(n + m, a + b)
    return sum(p(i) for i in range(max(0, k - m), min(n, k) + 1) if p(i) <= p(a) * (1 + 1e-9))


def equal(ours, recorded, what):
    if abs(ours - recorded) > 1e-9:
        raise SystemExit(f"{what}: {ours} here, {recorded} in the recorded verdict")


# --------------------------------------------------------------------------------------------------------- numbers

def swap_numbers(S, verdict) -> dict:
    ln, astro = pick(S, LN), pick(S, ASTRO, study="astro-rhythm")
    new_ln, new_astro = (pick(x, x[0]["variant"], seen=False) for x in (ln, astro))
    tuned, earlier = pick(S, TUNED), pick(S, ASTRO, study="platform-t4")
    a, b = [after(e) for e in new_ln], [after(e) for e in new_astro]
    first = verdict["primary"]
    for arm, values in ((LN, a), (ASTRO, b)):
        equal(ms(values)[0], first["arms"][arm]["mean"], "swap check, mean")
        equal(sum(v >= GOOD for v in values), first["atLeast09"][arm], "swap check, count")
    equal(ratio(a, b), first["ratio"], "swap check, ratio")
    clear(rank_test(a, b), "swap check")
    p = fisher(first["atLeast09"][ASTRO], len(b), first["atLeast09"][LN], len(a))
    equal(p, first["fisherP"], "swap check, p")
    good = [e for e in ln if own(e) >= GOOD]
    able = lambda arm: [e for e in arm if own(e) >= ABLE]
    osc = [e for e in able(astro + earlier + tuned) if not settled(e)]
    still = [e for e in able(astro + earlier + tuned) if settled(e)]
    rhythm = verdict["rhythmQuestion"]
    equal(ms([loss(e) for e in still])[0], rhythm["loss"]["settled"]["mean"], "swap check, settled")
    equal(len(osc), rhythm["loss"]["oscillating"]["n"], "swap check, oscillating")
    lost = lambda arm: f"{sum(loss(e) > 0.1 for e in able(arm))} of {len(able(arm))}"
    seven = {v: pick(S, v, cells=7) for v in (LN, ASTRO, "leaky-none")}
    peak = verdict["peakQuestion"]["gain"]
    big = verdict["larger"]
    out = {
        "swap_n_all": str(len(S)), "swap_n_ln": str(len(new_ln)), "swap_n_astro": str(len(new_astro)),
        "swap_ln": fmt(a), "swap_astro": fmt(b), "swap_ln_mean": f"{ms(a)[0]:.3f}", "swap_astro_mean": f"{ms(b)[0]:.3f}",
        "swap_ratio": f"{first['ratio']:.1f}", "swap_p": f"{p:.3f}",
        "swap_count_ln": f"{first['atLeast09'][LN]} of {len(a)}", "swap_count_astro": f"{first['atLeast09'][ASTRO]} of {len(b)}",
        "swap_own_ln": f"{ms([own(e) for e in new_ln])[0]:.3f}", "swap_own_astro": f"{ms([own(e) for e in new_astro])[0]:.3f}",
        "swap_all_ln": fmt(after(e) for e in ln), "swap_all_astro": fmt(after(e) for e in astro),
        "swap_good_n": str(len(good)), "swap_good_of": str(len(ln)), "swap_good_stay": str(sum(after(e) >= GOOD for e in good)),
        "swap_good_below": str(sum(after(e) < ABLE for e in good)),
        "swap_r_ln": f"{np.corrcoef([own(e) for e in ln], [after(e) for e in ln])[0, 1]:.2f}",
        "swap_r_astro": f"{np.corrcoef([own(e) for e in astro], [after(e) for e in astro])[0, 1]:.2f}",
        "swap_old_ln": f"{100 * st.fmean(old_answer(e) for e in ln):.1f}%",
        "swap_lose_ln": lost(ln), "swap_lose_tuned": lost(tuned), "swap_lose_original": lost(astro + earlier),
        "swap_loss_ln": fmt(loss(e) for e in able(ln)),
        "swap_settled_n": str(len(still)), "swap_settled_loss": fmt(loss(e) for e in still),
        "swap_settled_small": str(sum(loss(e) <= 0.1 for e in still)), "swap_settled_worst": f"{max(loss(e) for e in still):.2f}",
        "swap_osc_n": str(len(osc)), "swap_osc_loss": fmt(loss(e) for e in osc),
        "swap_rhythm_ratio": f"{rhythm['settledMinusOscillating'] / rhythm['pooledSe']:.1f}",
        "swap_big_ln": f"{big['arms'][LN]['mean']:.3f}", "swap_big_astro": f"{big['arms'][ASTRO]['mean']:.3f}",
        "swap_big_ratio": f"{big['ratio']:.1f}",
        "swap_peak_tuned": f"{peak['tuned']['mean']:.2f}", "swap_peak_original": f"{peak['original']['mean']:.2f}",
        "swap_single_ln": f"{ms([after(e, 'single') for e in ln])[0]:.2f}",
        "swap_single_astro": f"{ms([after(e, 'single') for e in astro])[0]:.2f}",
        "swap_tuned_own": f"{ms([own(e) for e in tuned])[0]:.3f}", "swap_tuned_after": f"{ms([after(e) for e in tuned])[0]:.3f}",
        "swap_earlier_after": f"{ms([after(e) for e in earlier])[0]:.3f}",
        "swap_seven_ln": fmt(loss(e) for e in seven[LN]), "swap_seven_none": fmt(loss(e) for e in seven["leaky-none"]),
        "swap_seven_astro": f"{ms([loss(e) for e in seven[ASTRO]])[0]:.3f}",
    }
    for key, t in (("t", 1), ("twot", 2), ("fourt", 4), ("eightt", 8)):  # long mazes, ticks after the change
        for name, arm in (("ln", ln), ("astro", astro)):
            out[f"swap_course_{key}_{name}"] = f"{st.fmean(e['swap']['same-long']['averaged'][t * 32 - 1] for e in arm):.2f}"
    for how, key in (("single", "single"), ("averaged", "averaged")):
        out[f"three_{key}_ln"], out[f"three_{key}_astro"] = (fmt(extrapolation(e, how) for e in arm) for arm in (ln, astro))
        out[f"three_{key}_ratio"] = f"{ratio([extrapolation(e, how) for e in astro], [extrapolation(e, how) for e in ln]):.1f}"
    out["three_new_ln"], out["three_new_astro"] = fmt(after(e) for e in ln), fmt(after(e) for e in astro)
    return out


def course_numbers(S) -> dict:
    """Long mazes, networks not looked at before: the tick at which the mean curve reaches half of its last value."""
    def half(curves):
        y = np.array([[0.0 if v is None else v for v in c] for c in curves]).mean(0)
        return str(int(np.argmax(y >= y[127] / 2)) + 1)

    out = {}
    for name, arm in (("ln", pick(S, LN, seen=False)), ("astro", pick(S, ASTRO, study="astro-rhythm", seen=False))):
        out[f"half_blank_{name}"] = half([e["sets"]["same-long"]["averaged"]["14"] for e in arm])
        out[f"half_after_{name}"] = half([e["swap"]["same-long"]["averaged"] for e in arm])
    return out


def strength_numbers(runs: Path) -> dict:
    """The learned strength kappa of the original astrocytes trained on T4s; 0.5 would remove the scale completely."""
    records = [json.loads(p.read_text(encoding="utf-8")) for folder in ("rhythm/fits", "rhythm-fits", "platform-t4")  # the second one in the supplement
               for p in sorted((runs / folder).glob("*/models/*/run-*/run.json"))]
    kappa = [r["astro"]["kappa"] for r in records if r["variant"] == ASTRO]
    return {"kappa_n": str(len(kappa)), "kappa_mean": f"{st.fmean(kappa):.2f}", "kappa_min": f"{min(kappa):.2f}", "kappa_max": f"{max(kappa):.2f}"}


def wide_numbers(W, verdict, S) -> dict:
    primary = ("pilot", "damping")
    ln, astro = ([e for e in pick(W, v) if e["study"] in primary] for v in (LN, ASTRO))
    a, b, first = [after(e) for e in ln], [after(e) for e in astro], verdict["primary"]
    equal(ms(a)[0], first["arms"][LN]["mean"], "wider swap check, mean")
    equal(ratio(a, b), first["ratio"], "wider swap check, ratio")
    clear(rank_test(a, b), "wider swap check")
    good = [e for e in ln if own(e) >= GOOD]
    earlier_good = [e for e in pick(S, LN) if own(e) >= GOOD]
    groups = {"progressive": pick(W, LN, study="progressive"), "net": [e for e in W if e["variant"] == "dt-recall-w128"],
              "nodiff": [e for e in W if e["variant"] == "leaky-astro-nodiff"],
              "fast": [e for e in W if e["variant"] == "leaky-astro-fast"], "damped": pick(W, DAMPED, study="damping"),
              "gated": [e for e in W if e["variant"] == "gru-none"]}
    out = {
        "wsw_n_all": str(len(W)), "wsw_n": str(len(ln)), "wsw_ln": fmt(a), "wsw_astro": fmt(b), "wsw_ln_mean": f"{ms(a)[0]:.3f}",
        "wsw_astro_mean": f"{ms(b)[0]:.3f}", "wsw_ratio": f"{first['ratio']:.1f}",
        "wsw_count_ln": f"{sum(v >= GOOD for v in a)} of {len(a)}", "wsw_count_astro": f"{sum(v >= GOOD for v in b)} of {len(b)}",
        "wsw_own_ln": f"{ms([own(e) for e in ln])[0]:.3f}", "wsw_own_astro": f"{ms([own(e) for e in astro])[0]:.3f}",
        "wsw_own_ratio": f"{ratio([own(e) for e in ln], [own(e) for e in astro]):.1f}",
        "wsw_single_ln": f"{ms([own(e, 'single') for e in ln])[0]:.3f}", "wsw_single_astro": f"{ms([own(e, 'single') for e in astro])[0]:.3f}",
        "wsw_good_n": str(len(good)), "wsw_good_stay": str(sum(after(e) >= GOOD for e in good)),
        "both_all_n": str(len(ln) + len(pick(S, LN))),
        "both_good_n": str(len(good) + len(earlier_good)),
        "both_good_stay": str(sum(after(e) >= GOOD for e in good + earlier_good)),
    }
    for name, arm in groups.items():
        able = [e for e in arm if own(e) >= ABLE]
        m, s = ms([loss(e) for e in able])
        out |= {f"wsw_{name}_n": str(len(arm)), f"wsw_{name}_able": str(len(able)), f"wsw_{name}_loss": fmt(loss(e) for e in able),
                f"wsw_{name}_upper": f"{m + 2 * s:.3f}", f"wsw_{name}_keep": str(sum(loss(e) <= 0.1 for e in able))}
    out |= {"wsw_net_own": fmt(map(own, groups["net"])), "wsw_net_after": fmt(map(after, groups["net"]))}
    for name, key in (("progressive", "progressive loss"), ("net", "deep thinking"), ("nodiff", "no diffusion"), ("damped", "damped"),
                      ("fast", "fast")):
        recorded = verdict["groups"][key]
        equal(ms([loss(e) for e in groups[name] if own(e) >= ABLE])[0], recorded["loss"]["mean"], f"wider swap check, {key}")
        out[f"wsw_{name}_verdict"] = recorded["verdict"]
    pair = lambda e: f"{own(e):.2f} to {after(e):.2f}"
    worst = lambda name: max((e for e in groups[name] if own(e) >= ABLE), key=loss)
    out |= {f"wsw_{name}_worst": pair(worst(name)) for name in ("net", "nodiff", "fast")}
    failing = sorted((e for e in groups["progressive"] if loss(e) > 0.1), key=after)
    out["wsw_progressive_failing"] = " and ".join(pair(e) for e in failing)
    gated = [e for e in groups["gated"] if own(e) >= ABLE]
    out["wsw_gated_after"] = f"{max(after(e) for e in gated):.2f}"
    out["wsw_gated_old"] = " and ".join(f"{100 * old_answer(e):.0f}%" for e in sorted(gated, key=old_answer, reverse=True) if e["cells"] == 7)
    return out


def change_numbers(C, verdict) -> dict:
    ln, astro = (pick(C, v, study=s, seen=False) for v, s in ((LN, ""), (ASTRO, "astro-rhythm")))
    safe, first = verdict["safety"], verdict["primary"]
    equal(st.fmean(kept(e) for e in astro), safe["arms"][ASTRO]["mean"], "change check, kept by the astrocyte")
    equal(st.fmean(kept(e) for e in ln), safe["arms"][LN]["mean"], "change check, kept by LayerNorm")
    pm = lambda r, d: f"{r['mean']:.{d}f} ± {r['se']:.{d}f}"
    sooner = verdict["soonerQuestion"]
    out = {
        "chg_verdict": verdict["verdict"], "chg_ratio": pm(first["onOverZero9x9"], 2), "chg_flat": pm(first["small13over5"], 1),
        "chg_zero_flat": pm(first["zero13over5"], 1), "chg_door": pm(verdict["doorQuestion"]["onOverZero9x9"], 2),
        "chg_tuned": pm(verdict["replication"]["tuned"]["onOverZero9x9"], 2),
        "chg_earlier": pm(verdict["replication"]["known"]["onOverZero9x9"], 2),
        "chg_safe_ln": f"{safe['arms'][LN]['mean']:.3f}", "chg_safe_astro": f"{safe['arms'][ASTRO]['mean']:.3f}",
        "chg_safe_ratio": f"{safe['ratio']:.1f}", "chg_safe_p": f"{safe['fisherP']:.3f}",
        "chg_safe_count_ln": f"{safe['atLeast09'][LN]} of {len(ln)}", "chg_safe_count_astro": f"{safe['atLeast09'][ASTRO]} of {len(astro)}",
    }
    for size, name in (("5x5", "five"), ("9x9", "nine"), ("13x13", "thirteen")):
        r = sooner[size]
        d = 1 if size == "5x5" else 0
        out[f"chg_sooner_{name}_ln"], out[f"chg_sooner_{name}_astro"] = (f"{r[k]['mean']:.{d}f}" for k in ("layernorm", "astrocyte"))
    for v, name in zip((*SIZES, "other"), ("none", "two", "four", "eight", "sixteen", "other")):
        for arm, key in ((ln, "ln"), (astro, "astro")):
            out[f"size_{name}_{key}"] = f"{st.fmean(solved(e, v) for e in arm):.2f}"
    return out


ARMS = {"progressive": "cause-progressive", "territory": "cause-territory"}


def cause_arms(K) -> tuple[list, dict]:
    """The 60 LayerNorm networks as evaluated again in the study's own session, and its two arms."""
    arms = {name: [e for e in K if e["study"].split("-r")[0] == study] for name, study in ARMS.items()}
    return [e for e in K if not e["study"].startswith("cause-")], arms


def cause_numbers(K, verdict, S) -> dict:
    ref, arms = cause_arms(K)
    astro = pick(S, ASTRO, study="astro-rhythm")
    able = lambda arm: [e for e in arm if own(e) >= ABLE]
    out = {"cause_n": str(len(arms["territory"])), "cause_n_ref": str(len(ref)), "cause_ref": fmt(after(e) for e in ref),
           "cause_own_ref": fmt(own(e) for e in ref), "cause_count_ref": f"{sum(after(e) >= GOOD for e in ref)} of {len(ref)}",
           "cause_ref_mean": f"{ms([after(e) for e in ref])[0]:.3f}", "cause_ref_short": f"{ms([after(e) for e in ref])[0]:.2f}", "cause_loss_ref": fmt(loss(e) for e in able(ref)),
           "cause_astro_own": fmt(own(e) for e in astro), "cause_astro_after": fmt(after(e) for e in astro),
           "cause_astro_count": f"{sum(after(e) >= GOOD for e in astro)} of {len(astro)}", "cause_astro_loss": fmt(loss(e) for e in able(astro)),
           "cause_astro_able": str(len(able(astro))), "cause_astro_own_single": f"{ms([own(e, 'single') for e in astro])[0]:.3f}",
           "cause_astro_after_single": f"{ms([after(e, 'single') for e in astro])[0]:.3f}"}
    if len(astro) != len(arms["territory"]) or any(loss(e) > 0.1 for e in able(astro)) or any(not settled(e) for e in arms["territory"]):
        raise SystemExit("study of the cause: a sentence of Section 7 does not hold any more")
    for name, arm in arms.items():
        recorded = verdict["arms"][name]
        a, b, solving = [after(e) for e in ref], [after(e) for e in arm], able(arm)
        worst = max(solving, key=loss)
        p = fisher(sum(v >= GOOD for v in b), len(b), sum(v >= GOOD for v in a), len(a))
        equal(ratio(a, b), recorded["afterTheChange"]["ratio"], f"study of the cause, {name}, ratio")
        if name == "territory":
            clear(rank_test(a, b), "32 cells per normalization against one")
        equal(p, recorded["afterTheChange"]["fisherP"], f"study of the cause, {name}, p")
        equal(ratio([own(e) for e in ref], [own(e) for e in arm]), recorded["usualTest"]["ratio"], f"study of the cause, {name}, price")
        m, s = ms([loss(e) for e in solving])
        out |= {f"cause_{name}_verdict": recorded["verdict"].replace("-", " "), f"cause_{name}_price": recorded["price"].replace("-", " "),
                f"cause_{name}_after": fmt(b), f"cause_{name}_own": fmt(own(e) for e in arm), f"cause_{name}_ratio": f"{ratio(a, b):.1f}",
                f"cause_{name}_p": fmt_p(p), f"cause_{name}_count": f"{sum(v >= GOOD for v in b)} of {len(b)}",
                f"cause_{name}_own_ratio": f"{ratio([own(e) for e in ref], [own(e) for e in arm]):.1f}",
                f"cause_{name}_under": f"{sum(v < GOOD for v in b)} of {len(b)}", f"cause_{name}_able": str(len(solving)), f"cause_{name}_loss": fmt(loss(e) for e in solving), f"cause_{name}_upper": f"{m + 2 * s:.3f}",
                f"cause_{name}_after_mean": f"{ms(b)[0]:.3f}", f"cause_{name}_after_short": f"{ms(b)[0]:.2f}", f"cause_{name}_losers": str(sum(loss(e) > 0.1 for e in solving)),
                f"cause_{name}_worst": f"{own(worst):.2f} to {after(worst):.2f}",
                f"cause_{name}_own_single": f"{ms([own(e, 'single') for e in arm])[0]:.3f}",
                f"cause_{name}_after_single": f"{ms([after(e, 'single') for e in arm])[0]:.3f}",
                f"cause_{name}_below": str(sum(v < ABLE for v in b)),
                f"cause_{name}_old": f"{100 * st.fmean(old_answer(e) for e in arm):.1f}%"}
    return out


def onecell_numbers(O, verdict) -> dict:
    """The reverse change: 20 astrocytes that see one cell against the 35 original ones, evaluated again in its own session."""
    arm = [e for e in O if e["study"].split("-r")[0] == "onecell"]
    ref = [e for e in O if e["study"].split("-r")[0] != "onecell"]
    able = {"ref": [e for e in ref if own(e) >= ABLE], "arm": [e for e in arm if own(e) >= ABLE]}
    a, b = [after(e) for e in ref], [after(e) for e in arm]
    p = fisher(sum(v >= GOOD for v in b), len(b), sum(v >= GOOD for v in a), len(a))
    usual = ratio([own(e) for e in ref], [own(e) for e in arm])
    lost = {name: ms([loss(e) for e in group]) for name, group in able.items()}
    equal(ratio(a, b), verdict["afterTheChange"]["ratio"], "reverse change, ratio")
    equal(p, verdict["afterTheChange"]["fisherP"], "reverse change, p")
    equal(usual, verdict["usualTest"]["ratio"], "reverse change, price")
    for name, key in (("ref", "reference"), ("arm", "arm")):
        equal(lost[name][0], verdict["kept"][key]["loss"]["mean"], f"reverse change, loss of the {key}")
    pooled = math.hypot(lost["ref"][1], lost["arm"][1])
    out = {"one_verdict": verdict["verdict"].replace("-", " "), "one_price": verdict["price"].replace("-", " "), "one_ratio": f"{ratio(a, b):.1f}".replace("-", "−"),
           "one_p": fmt_p(p), "one_own_ratio": f"{usual:.1f}".replace("-", "−"), "one_loss_ratio": f"{(lost['arm'][0] - lost['ref'][0]) / pooled:.1f}"}
    for name, group in (("ref", ref), ("arm", arm)):
        worst = max(able[name], key=loss)
        out |= {f"one_{name}_n": str(len(group)), f"one_{name}_own": fmt(own(e) for e in group), f"one_{name}_after": fmt(after(e) for e in group),
                f"one_{name}_count": f"{sum(after(e) >= GOOD for e in group)} of {len(group)}", f"one_{name}_loss": fmt(loss(e) for e in able[name]),
                f"one_{name}_upper": f"{lost[name][0] + 2 * lost[name][1]:.3f}", f"one_{name}_able": str(len(able[name])),
                f"one_{name}_losers": str(sum(loss(e) > 0.1 for e in able[name])), f"one_{name}_worst": f"{own(worst):.2f} to {after(worst):.2f}",
                f"one_{name}_below": str(sum(after(e) < ABLE for e in group)), f"one_{name}_settled": str(sum(settled(e) for e in group)),
                f"one_{name}_own_single": f"{ms([own(e, 'single') for e in group])[0]:.3f}",
                f"one_{name}_after_single": f"{ms([after(e, 'single') for e in group])[0]:.3f}",
                f"one_{name}_old": f"{100 * st.fmean(old_answer(e) for e in group):.1f}%"}
        course = lambda how, t: st.fmean((e["sets"]["same-in"]["averaged"]["14"] if how else e["sets"]["same-in"]["single"])[t - 1] for e in group)
        out |= {f"one_{name}_in_{word}": f"{course(how, t):.3f}" for word, how, t in (("t", 0, 32), ("two", 0, 64), ("four", 0, 128), ("four_avg", 1, 128))}
    # the sentences of Section 7 that carry no number of their own
    first = lambda e: [e["swap"][s]["single"][:128] for s in SPLITS]
    silent = [e for e in arm if max(map(max, first(e))) < 0.01]
    rigid = [e for e in able["arm"] if after(e) < 0.01]
    if any(e["sets"]["same-in"]["single"][31] < GOOD for e in arm) or len(rigid) != 2 or min(map(old_answer, rigid)) < 0.6 or any(map(settled, ref)):
        raise SystemExit("reverse change: a sentence of Section 7 does not hold any more")
    out |= {"one_arm_silent": str(len(silent)), "one_rigid_own": " and ".join(f"{own(e):.2f}" for e in rigid),
            "one_rigid_old": " and ".join(f"{old_answer(e):.2f}" for e in rigid),
            "one_other_loss": " and ".join(f"{loss(e):.2f}" for e in able["arm"] if e not in rigid)}
    return out


EARLY_SETS = ("early-in", "early-long")


def early_solved(e, before, within=128) -> float:
    """Share of new mazes answered at some tick after the change, the change coming after `before` ticks on the older maze."""
    return st.fmean(st.fmean(0 < t <= within for t in e["early"][s][str(before)]["first"]) for s in EARLY_SETS)


def early_numbers(L, verdict) -> dict:
    """The early change: every maze replaced at T instead of 4T; solved if the new answer shows at any of the next 4T ticks."""
    kind = lambda e: ("arm" if e["variant"] == "leaky-astro-onecell" else "ref" if e["variant"] == ASTRO else "ln" if e["variant"] == LN else "terr")
    groups = {name: [e for e in L if kind(e) == name] for name in ("arm", "ref", "ln", "terr")}
    if [len(g) for g in groups.values()] != [20, 35, 60, 20]:
        raise SystemExit("early change: unexpected networks")
    new, blank = {n: [early_solved(e, 32) for e in g] for n, g in groups.items()}, {n: [early_solved(e, 0) for e in g] for n, g in groups.items()}
    lost = {n: [b - a for a, b in zip(new[n], blank[n]) if b >= ABLE] for n in groups}
    count = lambda n: sum(v >= GOOD for v in new[n])
    pairs = {"arm": ("ref", verdict["primary"]["after"]), "ln": ("ref", verdict["control"]["after"]), "terr": ("ln", verdict["territory"]["after"])}
    out = {"early_verdict": verdict["verdict"].replace("-", " "), "early_primary": verdict["primary"]["verdict"].replace("-", " "),
           "early_control": verdict["control"]["verdict"].replace("-", " "), "early_territory": verdict["territory"]["verdict"].replace("-", " "),
           "early_repeated": f"{verdict['repeated']['identical']} of {verdict['repeated']['networks']}"}
    for name, (base, recorded) in pairs.items():
        p = fisher(count(name), len(new[name]), count(base), len(new[base]))
        equal(ratio(new[base], new[name]), recorded["ratio"], f"early change, {name}, ratio")
        clear(rank_test(new[base], new[name]), f"early change, {name}")
        equal(p, recorded["fisherP"], f"early change, {name}, p")
        out |= {f"early_{name}_ratio": f"{ratio(new[base], new[name]):.1f}".replace("-", "−"), f"early_{name}_p": fmt_p(p),
                f"early_{name}_blank_ratio": f"{ratio(blank[base], blank[name]):.1f}".replace("-", "−")}
    for name, side in (("arm", verdict["primary"]["loss"]["arm"]), ("ref", verdict["primary"]["loss"]["reference"]), ("ln", verdict["control"]["loss"]["arm"])):
        if side is not None:
            equal(ms(lost[name])[0], side["mean"], f"early change, loss of {name}")
    for name, group in groups.items():
        at = lambda key, t: st.fmean(st.fmean(e["early"][s]["32"][key][t - 1] for s in EARLY_SETS) for e in group)
        m, s = ms(lost[name]) if len(lost[name]) > 1 else (math.nan, math.nan)
        out |= {f"early_{name}_n": str(len(group)), f"early_{name}_new": fmt(new[name]), f"early_{name}_blank": fmt(blank[name]),
                f"early_{name}_new_mean": f"{ms(new[name])[0]:.3f}", f"early_{name}_count": f"{count(name)} of {len(group)}",
                f"early_{name}_able": str(len(lost[name])), f"early_{name}_loss": f"{m:.3f} ± {s:.3f}", f"early_{name}_upper": f"{m + 2 * s:.3f}",
                f"early_{name}_losers": str(sum(v > 0.1 for v in lost[name])), f"early_{name}_silent": str(sum(v < 0.01 for v in new[name])),
                f"early_{name}_knew": f"{st.fmean(st.fmean(st.fmean(e['early'][s]['32']['knew']) for s in EARLY_SETS) for e in group):.3f}",
                f"early_{name}_old_end": f"{at('old', 128):.3f}", f"early_{name}_new_end": f"{at('new', 128):.3f}"}
        out |= {f"early_{name}_at_{word}": f"{ms([early_solved(e, b) for e in group])[0]:.3f}"
                for word, b in (("eight", 8), ("sixteen", 16), ("two", 64), ("four", 128))}
        # the maze is replaced after 8 ticks: how often is the first maze's answer shown later on, all networks at one tick and each at its own best
        course = [[st.fmean(e["early"][s]["8"]["old"][t] for s in EARLY_SETS) for t in range(128)] for e in group]
        mean = [st.fmean(c[t] for c in course) for t in range(128)]
        out |= {f"early_{name}_first_knew": f"{st.fmean(st.fmean(st.fmean(e['early'][s]['8']['knew']) for s in EARLY_SETS) for e in group):.3f}",
                f"early_{name}_first_peak": f"{max(mean):.3f}", f"early_{name}_first_tick": str(mean.index(max(mean)) + 1),
                f"early_{name}_first_count": f"{sum(max(c) >= ABLE for c in course)} of {len(group)}"}
    # the sentences of Section 7 that carry no number of their own
    rest = [v for v in new["arm"] if v >= 0.01]
    if len(lost["arm"]) != 20 or len(rest) != 2 or min(rest) < GOOD or verdict["repeated"] != {"networks": 135, "identical": 135}:
        raise SystemExit("early change: a sentence of Section 7 does not hold any more")
    return out


def kept(e) -> float:
    """As nglattice.change.kept: one minus the drop in 5x5 problems solved when the goal moved by 4 cells instead of a start from zero."""
    return 1.0 - (solved(e, "zero") - solved(e, "goal-4"))


# ---------------------------------------------------------------------------------------------------------- tables

def table_all(S, W) -> str:
    """Every trained network of the project, grouped, in the usual test and after a new maze."""
    P = ("pilot", "damping")
    groups = [("T4, 5×5", "LayerNorm", pick(S, LN)), ("T4, 5×5", "original astrocyte, fresh seeds", pick(S, ASTRO, study="astro-rhythm")),
              ("T4, 5×5", "original astrocyte, earlier seeds", pick(S, ASTRO, study="platform-t4")), ("T4, 5×5", "tuned astrocyte", pick(S, TUNED)),
              ("MI300X, 5×5", "LayerNorm", [e for e in pick(W, LN) if e["study"] in P]),
              ("MI300X, 5×5", "original astrocyte", [e for e in pick(W, ASTRO) if e["study"] in P]),
              ("MI300X, 5×5", "damped astrocyte", pick(W, DAMPED, study="damping")),
              ("MI300X, 5×5", "astrocyte, no diffusion", pick(W, "leaky-astro-nodiff")), ("MI300X, 5×5", "astrocyte, τ = 1", pick(W, "leaky-astro-fast")),
              ("MI300X, 5×5", "no regulator", pick(W, "leaky-none")), ("MI300X, 5×5", "ConvGRU", pick(W, "gru-none")),
              ("MI300X, 5×5", "LayerNorm, progressive loss", pick(W, LN, study="progressive")),
              ("MI300X, 5×5", "original astrocyte, progressive loss", pick(W, ASTRO, study="progressive")),
              ("MI300X, 5×5", "damped astrocyte, progressive loss", pick(W, DAMPED, study="progressive")),
              ("T4, 5×5", "Deep Thinking recall, width 128", [e for e in W if e["variant"] == "dt-recall-w128"]),
              ("T4, 5×5", "Deep Thinking recall, width 20", [e for e in W if e["variant"] == "dt-recall-w20"]),
              ("MI300X, 7×7", "LayerNorm", pick(S, LN, cells=7)), ("MI300X, 7×7", "original astrocyte", pick(S, ASTRO, cells=7)),
              ("MI300X, 7×7", "no regulator", pick(S, "leaky-none", cells=7)), ("MI300X, 7×7", "astrocyte, no diffusion", pick(W, "leaky-astro-nodiff", cells=7)),
              ("MI300X, 7×7", "astrocyte, τ = 1", pick(W, "leaky-astro-fast", cells=7)), ("MI300X, 7×7", "ConvGRU", pick(W, "gru-none", cells=7))]
    if sum(len(g) for *_, g in groups) != len(S) + len(W):
        raise SystemExit("the table does not hold every network exactly once")
    rows = ["| Trained on | Networks | Number | Usual test | After a new maze | ≥ 0.9, usual | ≥ 0.9, after |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for where, name, arm in groups:
        rows.append(f"| {where} | {name} | {len(arm)} | {fmt(own(e) for e in arm)} | {fmt(after(e) for e in arm)} | "
                    f"{sum(own(e) >= GOOD for e in arm)} | {sum(after(e) >= GOOD for e in arm)} |")
    return "\n".join(rows)


# ---------------------------------------------------------------------------------------------------------- figure

def figure(S, C):
    """(a) the course around the change; (b) every network in both tests; (c) how much of the answer changes."""
    ln, astro = pick(S, LN), pick(S, ASTRO, study="astro-rhythm")
    arms = (("LayerNorm", COLOR[LN], "o", ln), ("astrocyte", COLOR[ASTRO], "s", astro))
    fig, (course, dots, size) = plt.subplots(1, 3, figsize=(9.2, 2.85), gridspec_kw={"width_ratios": [1.35, 1, 1.15], "wspace": 0.34})
    for name, colour, _, arm in arms:
        arm = [e for e in arm if e["seed"] not in SEEN]
        for xs, curves in ((np.arange(1, 129) - 128, [e["sets"]["same-long"]["averaged"]["14"] for e in arm]),
                           (np.arange(1, 257), [e["swap"]["same-long"]["averaged"] for e in arm])):
            y = np.array([[np.nan if v is None else v for v in c] for c in curves], float)
            keep = ~np.isnan(y).any(0)
            m, s = y[:, keep].mean(0), y[:, keep].std(0, ddof=1) / math.sqrt(len(arm))
            course.fill_between(xs[keep], m - s, m + s, color=colour, alpha=0.16, linewidth=0)
            course.plot(xs[keep], m, color=colour, linewidth=1.8, solid_capstyle="round")
        course.text(252, 0.60 if name == "astrocyte" else 0.17, f"{name} ({len(arm)})", fontsize=7.5, color=INK, va="center", ha="right")
    course.axvline(0, color=MUTED, linewidth=0.9, linestyle=":")
    course.text(6, 1.03, "a new maze arrives,\nthe state is kept", fontsize=6.8, color=MUTED, va="top")
    course.set(xlim=(-128, 256), xticks=[-128, -64, 0, 64, 128, 192, 256])
    course.set_xlabel("ticks before and after the change", fontsize=8)
    course.set_ylabel("long mazes solved", fontsize=8)
    course.set_title("(a) The maze is replaced mid-run", fontsize=8.5, color=INK, loc="left")

    dots.plot([0, 1], [0, 1], color=GRID, linewidth=1.2, zorder=1)
    for name, colour, marker, arm in arms:
        for looked, face in ((False, colour), (True, "white")):
            some = [e for e in arm if (e["seed"] in SEEN) == looked]
            dots.scatter([own(e) for e in some], [after(e) for e in some], s=17, marker=marker, facecolors=face, edgecolors=colour if looked else "white",
                         linewidths=0.9 if looked else 0.5, zorder=3, label=None if looked else name)
    dots.set(xlim=(-0.03, 1.04), xticks=[0, 0.25, 0.5, 0.75, 1.0], xticklabels=["0", "0.25", "0.5", "0.75", "1"])
    dots.set_xlabel("solved in the usual test", fontsize=8)
    dots.set_ylabel("solved after a new maze", fontsize=8)
    dots.set_title("(b) Each network", fontsize=8.5, color=INK, loc="left")
    dots.legend(fontsize=7, frameon=False, loc="upper left", handletextpad=0.2, borderaxespad=0.2)

    for name, colour, marker, _ in arms:
        arm = pick(C, LN if name == "LayerNorm" else ASTRO, study="" if name == "LayerNorm" else "astro-rhythm", seen=False)
        y = {v: [solved(e, v) for e in arm] for v in (*SIZES, "other")}
        size.plot(range(5), [st.fmean(y[v]) for v in SIZES], color=colour, linewidth=1.8, zorder=2)
        for x, v in [*enumerate(SIZES), (5.4, "other")]:
            m, s = ms(y[v])
            size.errorbar(x, m, yerr=s, color=colour, marker=marker, markersize=6, markeredgecolor="white", markeredgewidth=0.8, linewidth=1.1, zorder=3)
        size.text(2.15, st.fmean(y["goal-4"]) + (0.11 if name == "LayerNorm" else -0.11), name, fontsize=7.5, color=INK, va="center")
    size.axvline(4.7, color=GRID, linewidth=1)
    size.set_xticks([0, 1, 2, 3, 4, 5.4], ["0", "2", "4", "8", "16", "new\nmaze"])
    size.set_xlim(-0.4, 5.9)
    size.set_xlabel("cells of the answer that change", fontsize=8)
    size.set_ylabel("problems solved after it", fontsize=8)
    size.set_title("(c) Size of the change", fontsize=8.5, color=INK, loc="left")
    for ax in (course, dots, size):
        ax.set_ylim(-0.03, 1.04)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
        style(ax)
        ax.tick_params(labelsize=7.5)
    course.grid(False, axis="x")
    size.grid(False, axis="x")
    save(fig, "fig7-blankstart")


def cause_figure(K, S):
    """(a) every network after the change, one column per arm; (b) the course after the change."""
    ref, arms = cause_arms(K)
    columns = (("LayerNorm", COLOR[LN], "o", ref), ("progressive\nloss", "#a3195b", "D", arms["progressive"]),
               ("one per\nterritory", "#1baf7a", "^", arms["territory"]), ("astrocyte", COLOR[ASTRO], "s", pick(S, ASTRO, study="astro-rhythm")))
    fig, (dots, course) = plt.subplots(1, 2, figsize=(9.2, 3.0), gridspec_kw={"width_ratios": [1.3, 1], "wspace": 0.2})
    ends = []
    for x, (name, colour, marker, arm) in enumerate(columns):
        values = sorted(after(e) for e in arm)
        column = []  # each dot goes to the free place nearest to the middle of its column
        for v in values:
            side = next(d for k in range(200) for d in (0.055 * ((k + 1) // 2) * (1 if k % 2 else -1),)
                        if all(abs(d - q) > 0.05 or abs(v - w) > 0.03 for q, w in column))
            column.append((side, v))
        dots.scatter([x + d for d, _ in column], values, s=17, marker=marker, color=colour, edgecolors="white", linewidths=0.5, zorder=3)
        m, s = ms(values)
        dots.errorbar(x + 0.44, m, yerr=s, color=INK, marker="_", markersize=9, markeredgewidth=1.8, linewidth=1.1, zorder=4)
        curve = np.array([[np.nan if v is None else v for v in e["swap"]["same-long"]["averaged"]] for e in arm], float).mean(0)
        course.plot(np.arange(1, 257), curve, color=colour, linewidth=1.8, solid_capstyle="round")
        ends.append(curve[-1])
    dots.set_xticks(range(4), [f"{name}\n({len(arm)})" for name, _, _, arm in columns])
    dots.set_xlim(-0.5, 3.65)
    dots.set_ylabel("solved after a new maze", fontsize=8)
    dots.set_title("(a) Each network, with mean and s.e.", fontsize=8.5, color=INK, loc="left")
    for y, end, (name, *_) in zip(spread(ends, 0.075), ends, columns):
        course.annotate(name.replace("\n", " "), (256, end), (263, y), fontsize=7.5, color=INK, va="center", annotation_clip=False)
    course.set(xlim=(0, 256), xticks=[0, 64, 128, 192, 256])
    course.set_xlabel("ticks after the change", fontsize=8)
    course.set_title("(b) Course on long mazes", fontsize=8.5, color=INK, loc="left")
    for ax in (dots, course):
        ax.set_ylim(-0.03, 1.04)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
        style(ax)
        ax.tick_params(labelsize=7.5)
        ax.grid(False, axis="x")
    save(fig, "fig8-cause")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=HERE.parent / "runs")
    runs = parser.parse_args(argv).runs
    (S, swap), (C, change), (W, wide) = (load(runs / name / "out") for name in ("swap", "change", "swap-wide"))
    values = {**swap_numbers(S, swap), **wide_numbers(W, wide, S), **change_numbers(C, change),
              **course_numbers(S), **strength_numbers(runs), "networks_all": str(len(S) + len(W))}
    if list((runs / "cause" / "out").glob("*/cause.json")):
        K, cause = load(runs / "cause" / "out")
        values |= cause_numbers(K, cause, S)
        cause_figure(K, S)
    if list((runs / "onecell" / "out").glob("*/onecell.json")):
        values |= onecell_numbers(*load(runs / "onecell" / "out"))
    if list((runs / "early" / "out").glob("*/early.json")):
        values |= early_numbers(*load(runs / "early" / "out"))
    out = HERE / "tmlr" / "generated"
    out.mkdir(parents=True, exist_ok=True)
    macros = [rf"\newcommand{{\num{''.join(p.capitalize() for p in key.split('_'))}}}{{{tex_cell(v)}}}" for key, v in values.items()]
    (out / "merged-numbers.tex").write_text("% generated by paper/build_merged.py from the run records; do not edit\n" + "\n".join(macros) + "\n",
                                            encoding="utf-8", newline="\n")
    caption = (r"Every network trained before the study of Section~\ref{sec:cause}, in the usual test and after a new maze, averaged read-out: exact-match over the "
               r"\emph{in} and \emph{long} mazes at 4T, from zero and 4T ticks after every maze was replaced with the state kept. Mean "
               r"$\pm$ s.e.\ over networks; the last two columns count networks at 0.9 or more. Section~\ref{sec:blank} says which groups a "
               r"rule covers; the table itself is descriptive.")
    (out / "swapall.tex").write_text(markdown_table_to_tex(table_all(S, W), "tab:swapall", caption), encoding="utf-8", newline="\n")
    figure(S, C)
    print(json.dumps(values, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
