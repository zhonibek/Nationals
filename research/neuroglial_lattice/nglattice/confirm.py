"""Confirmation of the tuning verdict on 30 fresh seeds per arm. The rule below was fixed on 2026-12-13, before any run
of this study (README, "Confirmation at 30 seeds per arm"). Standard library only.

    python -m nglattice.confirm decide <folder of unpacked fit archives of both campaigns>   # writes confirmation.json
    python -m nglattice.confirm power                                                      # the power table of the README

The tuning study's stage B found LayerNorm ahead of the tuned astrocyte (t2-244) by 2.91 pooled s.e. on 15 seeds per
arm, but that verdict rested largely on five seeds that did poorly, and the earlier held-out verdict did not reach its
bar when the same seeds were retrained on T4s. This study repeats the stage B comparison with 30 fresh seeds per arm,
on a fresh held-out family, with the count of seeds that extrapolate as a second predeclared criterion.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

from .colab import load_fits
from .heldout import extrapolation
from .tuning import _gpus, describe, fisher_two_sided

SELECTED = "leaky-astro-t2-244"  # the tuning study's selection
REFERENCE = "leaky-layernorm"
FAMILY = "confirm-2026-12-13"
STUDIES = ("astro-confirm-a", "astro-confirm-b")
# A lost fit is replaced once by the next unused seed in 9,520,100-9,520,199 with the same variant (README rule, fixed
# 2026-12-13). Each replacement is its own one-run campaign, astro-confirm-r1, -r2, ... (added 2026-12-14 before any
# replacement ran).
REPLACEMENT_STUDY = re.compile(r"^astro-confirm-r\d+$")
REPLACEMENT_SEEDS = (9_520_100, 9_520_199)
# Blindness to one finished fit was broken on 2026-12-15: a text search printed excerpts of astro-confirm-r1's held-out
# report into an operator's tool output, after that fit had been trained and evaluated (README, after amendment 7).
# Amendment 10 (2026-12-16, before any result of this study was read) adds the verdict without such fits, descriptive
# only. The predeclared verdict above counts them, and DECISION_RULE is unchanged.
EXPOSED_STUDIES = ("astro-confirm-r1",)
SEEDS_PER_ARM = 30
MIN_SEEDS = 26
THRESHOLD = 0.9
ALPHA = 0.05
DECISION_RULE = (
    "Confirmation (predeclared 2026-12-13): leaky-astro-t2-244 against leaky-layernorm, 30 fresh seeds each "
    "(campaigns astro-confirm-a and astro-confirm-b, seeds 9,520,000-9,520,059, arms alternating), trained as the "
    "naive arms of the pilot (5x5 mazes, T = 32, 10,000 steps, no progressive loss) on NVIDIA T4s and evaluated on "
    "the fresh held-out family confirm-2026-12-13. Per model, held-out extrapolation = mean exact-match over "
    "same-in@4T, same-long@2T and same-long@4T. Means criterion: gap = mean(LayerNorm) - mean(astrocyte), pooled "
    "s.e. = sqrt(se1^2 + se2^2); 'layernorm' if gap > 2 pooled s.e., 'astrocyte' if gap < -2 pooled s.e., "
    "'neither' otherwise. Counts criterion: seeds with held-out extrapolation >= 0.9 in each arm, two-sided Fisher "
    "exact test; 'layernorm' if p < 0.05 and LayerNorm has more such seeds, 'astrocyte' if p < 0.05 and the "
    "astrocyte has more, 'neither' otherwise. Verdict: confirmed if both criteria say 'layernorm'; "
    "confirmed-on-means-only or confirmed-on-counts-only if exactly one does and the other says 'neither'; reversed "
    "if either says 'astrocyte'; not-confirmed if both say 'neither'; incomplete if either arm has fewer than 26 "
    "preserved seeds evaluated on confirm-2026-12-13 (then descriptive only). Descriptive whatever the verdict: the "
    "Mann-Whitney U with its normal-approximation p, the 45-seed pool with stage B, and each arm's mean per machine "
    "(the set of GPU UUIDs a fit's nvidia-smi listed)."
)


def _belongs(record) -> bool:
    study = record.get("study")
    if study in STUDIES:
        return True
    try:
        seed = int(record.get("seed"))
    except (TypeError, ValueError):
        return False
    return bool(study and REPLACEMENT_STUDY.match(study)) and REPLACEMENT_SEEDS[0] <= seed <= REPLACEMENT_SEEDS[1]


def _family(record) -> str | None:
    command = (record or {}).get("heldout", {}).get("command") or []
    return command[command.index("--sets") + 1] if "--sets" in command[:-1] else None


def criterion_means(gap: float, pooled: float) -> str:
    return "layernorm" if gap > 2 * pooled else "astrocyte" if gap < -2 * pooled else "neither"


def criterion_counts(ln: int, astro: int, p: float) -> str:
    if p < ALPHA and ln != astro:
        return "layernorm" if ln > astro else "astrocyte"
    return "neither"


def verdict(means: str, counts: str) -> str:
    if "astrocyte" in (means, counts):
        return "reversed"
    if means == counts == "layernorm":
        return "confirmed"
    if means == "layernorm":
        return "confirmed-on-means-only"
    if counts == "layernorm":
        return "confirmed-on-counts-only"
    return "not-confirmed"


def mann_whitney(a, b) -> dict:
    """U of a over b (ties count one half) and the two-sided normal-approximation p with a tie correction."""
    a, b = list(a), list(b)
    n1, n2 = len(a), len(b)
    u = sum(1.0 if x > y else 0.5 if x == y else 0.0 for x in a for y in b)
    pooled = sorted(a + b)
    ties = {}
    for v in pooled:
        ties[v] = ties.get(v, 0) + 1
    n = n1 + n2
    var = n1 * n2 / 12 * ((n + 1) - sum(t ** 3 - t for t in ties.values()) / (n * (n - 1)))
    z = (u - n1 * n2 / 2) / math.sqrt(var) if var > 0 else 0.0
    return {"U": u, "of": n1 * n2, "z": z, "p": math.erfc(abs(z) / math.sqrt(2))}


def decide(fits, earlier=None) -> dict:
    """fits: (fit record, run record or None, held-out entry or None) as colab.load_fits returns them.
    earlier (optional): the stage B fits, for the descriptive 45-seed pool. If any fit comes from EXPOSED_STUDIES, the
    result also carries "withoutExposed": the same rule applied without those fits (amendment 10, descriptive)."""
    fits = list(fits)
    result = _decide(fits, earlier)
    exposed = [f for f in fits if (f[0] or {}).get("study") in EXPOSED_STUDIES]
    if exposed:
        rest = _decide([f for f in fits if (f[0] or {}).get("study") not in EXPOSED_STUDIES])
        keep = ("arms", "verdict", "gap", "pooledSe", "ratio", "seedsAtLeast09", "fisherP", "means", "counts")
        result["withoutExposed"] = {
            "left out": [{"study": f[0].get("study"), "index": f[0].get("index"), "seed": f[0].get("seed")}
                         for f in exposed],
            **{k: rest[k] for k in keep if k in rest},
            "note": "descriptive (amendment 10): the predeclared verdict counts these fits"}
    return result


def _decide(fits, earlier=None) -> dict:
    values, jobs, skipped = {REFERENCE: [], SELECTED: []}, {}, []
    for record, run, held in fits:
        variant = (run or {}).get("variant") or (record or {}).get("variant")
        if variant not in values:
            raise ValueError(f"fit of {variant!r} does not belong to this study")
        if not _belongs(record or {}):
            raise ValueError(f"fit of study {(record or {}).get('study')!r} does not belong to this study")
        ok = (bool(run) and run.get("status") == "completed" and bool(held) and held.get("status") == "evaluated"
              and _family(record) == FAMILY)
        if not ok:
            skipped.append({"study": record.get("study"), "index": record.get("index"), "seed": record.get("seed")})
            continue
        value = extrapolation(held["result"])
        values[variant].append(value)
        machine = " ".join(_gpus(record)) or "unknown"
        jobs.setdefault(machine, {REFERENCE: [], SELECTED: []})[variant].append(value)
    arms = {name: describe(v) for name, v in values.items()}
    result = {"rule": DECISION_RULE, "arms": arms, "notCounted": skipped}
    if any(arms[name] is None or arms[name]["n"] < MIN_SEEDS for name in arms):
        result["verdict"] = "incomplete"
        return result
    ref, cand = arms[REFERENCE], arms[SELECTED]
    gap, pooled = ref["mean"] - cand["mean"], math.hypot(ref["se"], cand["se"])
    good = {name: sum(v >= THRESHOLD for v in values[name]) for name in values}
    p = fisher_two_sided(good[REFERENCE], ref["n"], good[SELECTED], cand["n"])
    means, counts = criterion_means(gap, pooled), criterion_counts(good[REFERENCE], good[SELECTED], p)
    result.update(gap=gap, pooledSe=pooled, ratio=gap / pooled if pooled else math.inf, seedsAtLeast09=good,
                  fisherP=p, means=means, counts=counts, verdict=verdict(means, counts),
                  mannWhitney=mann_whitney(values[REFERENCE], values[SELECTED]),
                  byMachine={m: {name: describe(v) for name, v in arms_.items()} for m, arms_ in sorted(jobs.items())})
    if earlier:
        old = {REFERENCE: [], SELECTED: []}
        for record, run, held in earlier:
            if run and run.get("variant") in old and run.get("status") == "completed" and held \
                    and held.get("status") == "evaluated":
                old[run["variant"]].append(extrapolation(held["result"]))
        pool = {name: values[name] + old[name] for name in values}
        pa = {name: describe(v) for name, v in pool.items()}
        pg, pp = pa[REFERENCE]["mean"] - pa[SELECTED]["mean"], math.hypot(pa[REFERENCE]["se"], pa[SELECTED]["se"])
        result["pooledWithStageB"] = {"arms": pa, "gap": pg, "pooledSe": pp, "ratio": pg / pp if pp else math.inf,
                                      "note": "descriptive; the two families of held-out mazes differ"}
    return result


def power(gap: float, sd_ln: float, sd_astro: float, n: int = SEEDS_PER_ARM) -> float:
    """P(gap estimate > 2 pooled s.e.) under a normal approximation with the s.e. taken as known."""
    se = math.sqrt(sd_ln ** 2 / n + sd_astro ** 2 / n)
    return 0.5 * math.erfc((2 - gap / se) / math.sqrt(2))


# Stage B (15 seeds per arm, tuning-2026-11-23): LayerNorm 0.887 +- 0.046, t2-244 0.571 +- 0.099 (s.e.)
STAGE_B_SD = {"ln": 0.046 * math.sqrt(15), "astro": 0.099 * math.sqrt(15)}
POWER_GAPS = {"stage B gap": 0.317, "MI300X held-out gap": 0.225, "T4 platform-check gap": 0.163, "half of stage B": 0.158}


def power_table() -> dict:
    return {name: {"gap": gap, **{f"n={n}": round(power(gap, STAGE_B_SD["ln"], STAGE_B_SD["astro"], n), 2)
                                  for n in (15, 30, 40)}} for name, gap in POWER_GAPS.items()}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("decide")
    p.add_argument("folder", type=Path)
    p.add_argument("--stage-b", type=Path, default=None, help="unpacked stage B fits, for the descriptive pool")
    sub.add_parser("power")
    args = parser.parse_args(argv)
    if args.command == "power":
        print(json.dumps(power_table(), indent=2))
        return 0
    result = decide(load_fits(args.folder), load_fits(args.stage_b) if args.stage_b else None)
    (args.folder / "confirmation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "rule"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
