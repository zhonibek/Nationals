"""Build the paper draft: figures, tables and numbers straight from the run records, then HTML and PDF.

    python paper/build.py --packet runs/colab-heldout/heldout-packet.zip \
        --heldout runs/colab-heldout/results/heldout-results-5x5.zip runs/colab-heldout/results/heldout-results-7x7.zip

Reads the run.json of every trained model from the held-out packet (the archives the campaigns wrote, verified
against their hashes) and the per-model held-out records, never a hand-copied number. Writes paper/figures/*.png|svg,
paper/data/*.csv and paper/build/paper.{md,html,pdf}. Placeholders in paper/draft.md look like {{name}}.
Needs numpy, matplotlib and markdown; the PDF step uses a local Edge or Chrome in headless mode.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import statistics as st
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
# Colour follows the entity (variant) in every figure; slots from the validated categorical palette.
COLOR = {"leaky-layernorm": "#2a78d6", "leaky-astro": "#eb6834", "leaky-astro-pd": "#1baf7a",
         "leaky-none": "#eda100", "leaky-astro-fast": "#e87ba4", "gru-none": "#008300",
         "leaky-astro-nodiff": "#6250d6",
         "leaky-astro-tuned": "#1baf7a"}  # never in one figure with the damped arm; blue, orange, aqua differ under CVD too
MARKER = {"leaky-layernorm": "o", "leaky-astro": "s", "leaky-astro-pd": "^", "leaky-none": "D",
          "leaky-astro-fast": "v", "gru-none": "P", "leaky-astro-nodiff": "X"}
LABEL = {"leaky-layernorm": "LayerNorm", "leaky-astro": "astrocyte (original)", "leaky-astro-pd": "astrocyte + damping",
         "leaky-none": "no regulator", "leaky-astro-fast": "astrocyte, τ = 1", "gru-none": "ConvGRU",
         "leaky-astro-nodiff": "astrocyte, no diffusion"}
SHORT = {"leaky-layernorm": "LayerNorm", "leaky-astro": "astrocyte\n(original)", "leaky-astro-pd": "astrocyte\n+ damping",
         "leaky-none": "no\nregulator"}
ORDER = ["leaky-layernorm", "leaky-astro", "leaky-astro-pd", "leaky-astro-nodiff", "leaky-astro-fast", "leaky-none",
         "gru-none"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
STUDY_DIR = {"pilot": "pilot", "h1-7x7": "h1-7x7", "damping": "damping", "progressive": "progressive"}


# ------------------------------------------------------------------------------------------------------------ data

def load_runs(packet: Path) -> list:
    """From the held-out packet zip, or from a directory of <study>/run-NN/run.json (the supplementary records)."""
    runs = []
    if Path(packet).is_dir():
        for path in sorted(Path(packet).glob("*/run-*/run.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            record["_study"], record["_run"] = path.parent.parent.name, path.parent.name
            runs.append(record)
        return runs
    with zipfile.ZipFile(packet) as bundle:
        for name in bundle.namelist():
            m = re.match(r"^models/([a-z0-9-]+)/(run-\d+)/run\.json$", name)
            if m:
                record = json.loads(bundle.read(name))
                record["_study"], record["_run"] = m.group(1), m.group(2)
                runs.append(record)
    return runs


def load_heldout(archives) -> list:
    entries = []
    for archive in archives:
        if Path(archive).is_dir():  # an unpacked held-out results directory
            entries += [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(archive).glob("models/*/run-*.json"))]
            continue
        with zipfile.ZipFile(archive) as bundle:
            for name in bundle.namelist():
                if re.match(r"^heldout-results-[57]x[57]/models/[a-z0-9-]+/run-\d+\.json$", name):
                    entries.append(json.loads(bundle.read(name)))
    return entries


def load_reference(folder: Path) -> list:
    """Unpacked Colab fit archives of the reference study: (run record, held-out entry) for every fit."""
    pairs = []
    for fit in sorted(Path(folder).glob("*/fit.json")):
        runs = list(fit.parent.glob("models/*/run-*/run.json"))
        held = list(fit.parent.glob("heldout/models/*/run-*.json"))
        if runs and held:
            pairs.append((json.loads(runs[0].read_text(encoding="utf-8")), json.loads(held[0].read_text(encoding="utf-8"))))
    return pairs


def dev_extrapolation(record) -> float:
    s = record["final"]["splits"]
    return st.fmean((s["in"]["exact"]["4T"], s["long"]["exact"]["2T"], s["long"]["exact"]["4T"]))


def heldout_extrapolation(entry) -> float:
    s = entry["result"]["sets"]
    return st.fmean((s["same-in"]["exact"]["4T"], s["same-long"]["exact"]["2T"], s["same-long"]["exact"]["4T"]))


def energy_range(per_tick, first=16) -> float:
    values = [1e12 if v is None else min(max(float(v), 1e-12), 1e12) for v in per_tick[first - 1:]]
    return math.log10(max(values) / min(values))


def ms(values):
    values = [float(v) for v in values]
    se = st.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 0.0
    return st.fmean(values), se


def fmt(values, digits=3):
    m, se = ms(values)
    return f"{m:.{digits}f} ± {se:.{digits}f}"


def permuted(statistic, order, permutations: int = 100_000) -> float:
    """Two-sided permutation p of a statistic of one permuted row of ranks; order gives a block of random rows."""
    seen, hits = abs(statistic(None)), 0
    rng = np.random.default_rng(0)
    for _ in range(0, permutations, 10_000):
        hits += int((np.abs(statistic(order(rng, 10_000))) >= seen - 1e-9).sum())
    return (hits + 1) / (permutations + 1)


def shared_ranks(v) -> np.ndarray:
    v = np.asarray(list(v), dtype=float)
    return np.array([(np.sum(v < x) + np.sum(v <= x) - 1) / 2 for x in v])


def shuffled(n: int):
    return lambda rng, k: np.argsort(rng.random((k, n)), axis=1)


def correlation_p(a, b) -> float:
    x, y = shared_ranks(a), shared_ranks(b)
    x, y = x - x.mean(), y - y.mean()
    return permuted(lambda o: (x @ y) if o is None else x[o] @ y, shuffled(len(x)))


def rank_test(a, b) -> float:
    """Do two groups of networks differ? The sum of the ranks of the first, permuted (Mann-Whitney)."""
    r = shared_ranks([*a, *b])
    r, k = r - r.mean(), len(a)
    return permuted(lambda o: r[:k].sum() if o is None else r[o][:, :k].sum(axis=1), shuffled(len(r)))


def paired_rank_test(differences) -> float:
    """Do two treatments of the same networks differ? The signed ranks, signs permuted (Wilcoxon)."""
    d = np.asarray(list(differences), dtype=float)
    r = shared_ranks(np.abs(d)) + 1
    return permuted(lambda s: (r * np.sign(d)).sum() if s is None else s @ r, lambda rng, k: rng.integers(0, 2, (k, len(d))) * 2 - 1)


def clear(p: float, what: str) -> None:
    """The limitations say that every comparison between groups of networks behind Table 1 has p < 0.001 in a rank test, too. If one has not, the build stops."""
    if p >= 0.001:
        raise SystemExit(f"rank test, {what}: p = {p:.4f}; the sentence on many checks in the limitations does not hold")


def pick(runs, study, variant):
    return sorted((r for r in runs if r["_study"] == study and r["variant"] == variant), key=lambda r: r["seed"])


# ---------------------------------------------------------------------------------------------------------- tables

def table_exact(runs, study) -> str:
    rows = ["| Variant | Seeds | Diverged | in@T | in@2T | in@4T | long@T | long@2T | long@4T |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for variant in ORDER:
        group = pick(runs, study, variant)
        if not group:
            continue
        cells = [fmt(r["final"]["splits"][split]["exact"][h] for r in group)
                 for split in ("in", "long") for h in ("T", "2T", "4T")]
        diverged = sum(bool(r["final"].get("diverged")) for r in group)
        rows.append(f"| {LABEL[variant]} | {len(group)} | {diverged} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def table_arms(runs, study) -> str:
    rows = ["| Arm | Seeds | in@T | Extrapolation | Seeds ≥ 0.9 | Seeds < 0.5 | Energy range (decades) |",
            "| --- | --- | --- | --- | --- | --- | --- |"]
    for variant in ("leaky-layernorm", "leaky-astro", "leaky-astro-pd"):
        group = pick(runs, study, variant)
        ex = [dev_extrapolation(r) for r in group]
        rows.append(f"| {LABEL[variant]} | {len(group)} | {fmt(r['final']['splits']['in']['exact']['T'] for r in group)}"
                    f" | {fmt(ex)} | {sum(e >= 0.9 for e in ex)} | {sum(e < 0.5 for e in ex)} | "
                    f"{fmt((energy_range(r['final']['splits']['in']['energyPerTick']) for r in group), 2)} |")
    return "\n".join(rows)


def table_heldout(entries) -> str:
    rows = ["| Training | Variant | Seeds | Held-out extrapolation | Larger @4T | Larger @8T | Larger diverged |",
            "| --- | --- | --- | --- | --- | --- | --- |"]
    groups = [("5×5, naive", ("pilot", "damping")), ("5×5, progressive loss", ("progressive",)), ("7×7", ("h1-7x7",))]
    for title, studies in groups:
        for variant in ORDER:
            group = [e for e in entries if e["study"] in studies and e["variant"] == variant]
            if not group:
                continue
            larger = lambda h: fmt(e["result"]["sets"]["larger"]["exact"][h] for e in group)
            rows.append(f"| {title} | {LABEL[variant]} | {len(group)} | {fmt(heldout_extrapolation(e) for e in group)} | "
                        f"{larger('4T')} | {larger('8T')} | "
                        f"{sum(e['result']['sets']['larger']['diverged'] for e in group)} |")
    return "\n".join(rows)


REFERENCE_LABEL = {"dt-recall-w128": "Deep Thinking recall, width 128", "dt-recall-w20": "Deep Thinking recall, width 20"}


def table_reference(runs, entries, reference) -> str:
    """The reference network beside the lattice arms trained with the same task, budget and progressive loss."""
    rows = ["| Network | Weights | Seeds | in@T | Extrapolation | Seeds ≥ 0.9 | Held-out extrapolation | Larger @4T | "
            "Larger @8T | Diverged |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    held = {(e["study"], e["run"]): e for e in entries}
    groups = [(f"Lattice, {LABEL[v]}", [(r, held[(r["_study"], r["_run"])]) for r in pick(runs, "progressive", v)])
              for v in ("leaky-layernorm", "leaky-astro", "leaky-astro-pd")]
    groups += [(REFERENCE_LABEL[v], sorted(((r, e) for r, e in reference if r["variant"] == v), key=lambda p: p[0]["seed"]))
               for v in REFERENCE_LABEL]
    for title, pairs in groups:
        if not pairs:
            continue
        ex = [dev_extrapolation(r) for r, _ in pairs]
        weights = sorted({r["parameters"] for r, _ in pairs})
        larger = lambda h: fmt(e["result"]["sets"]["larger"]["exact"][h] for _, e in pairs)
        diverged = sum(r["status"] == "diverged" or bool(r["final"].get("diverged")) or e["result"]["diverged"]
                       for r, e in pairs)
        rows.append(f"| {title} | {'–'.join(f'{w:,}' for w in weights)} | {len(pairs)} | "
                    f"{fmt(r['final']['splits']['in']['exact']['T'] for r, _ in pairs)} | {fmt(ex)} | "
                    f"{sum(x >= 0.9 for x in ex)} | {fmt(heldout_extrapolation(e) for _, e in pairs)} | "
                    f"{larger('4T')} | {larger('8T')} | {diverged} |")
    return "\n".join(rows)


def reference_numbers(runs, entries, reference) -> dict:
    """Numbers quoted in the text about the reference network and the lattice arms it is set beside."""
    held = {(e["study"], e["run"]): e for e in entries}
    out = {}
    for key, variant in (("wide", "dt-recall-w128"), ("narrow", "dt-recall-w20")):
        pairs = [(r, e) for r, e in reference if r["variant"] == variant]
        out[f"ref_{key}_n"] = str(len(pairs))
        out[f"ref_{key}_weights"] = f"{pairs[0][0]['parameters']:,}"
        out[f"ref_{key}_int"] = fmt(r["final"]["splits"]["in"]["exact"]["T"] for r, _ in pairs)
        out[f"ref_{key}_extrap"] = fmt(dev_extrapolation(r) for r, _ in pairs)
        out[f"ref_{key}_heldout"] = fmt(heldout_extrapolation(e) for _, e in pairs)
        out[f"ref_{key}_larger_eight"] = fmt(e["result"]["sets"]["larger"]["exact"]["8T"] for _, e in pairs)
    for key, variant in (("ln", "leaky-layernorm"), ("astro", "leaky-astro")):
        group = pick(runs, "progressive", variant)
        out[f"prog_{key}_extrap"] = fmt(dev_extrapolation(r) for r in group)
        out[f"prog_{key}_larger_eight"] = fmt(held[(r["_study"], r["_run"])]["result"]["sets"]["larger"]["exact"]["8T"]
                                              for r in group)
    return out


# ---------------------------------------------------------------------------------------------------- tuning study
# Stage A selects among the astrocyte settings on the development sets; stage B confirms the selected one against
# LayerNorm on a fresh held-out family. Both read unpacked fit archives (fit.json, models/, heldout/) and the
# selection.json / decision.json that `python -m nglattice.tuning` wrote into the same folders.
PUBLISHED_TUNING = "leaky-astro-t4-244"  # the astrocyte of every earlier study, under its tuning name


def load_tuning(folder: Path) -> list:
    """Every preserved, evaluated fit: {"index", "run", "held", "machine"}; machine = the GPU UUIDs of its job."""
    fits = []
    for path in sorted(Path(folder).glob("*/fit.json")):
        fit = json.loads(path.read_text(encoding="utf-8"))
        runs = list(path.parent.glob("models/*/run-*/run.json"))
        held = list(path.parent.glob("heldout/models/*/run-*.json"))
        if not (runs and held):
            continue
        machine = tuple(sorted(set(re.findall(r"GPU-[0-9a-f-]+", str(fit["identity"].get("nvidiaSmi", ""))))))
        fits.append({"index": int(re.search(r"run-(\d+)$", path.parent.name).group(1)),
                     "run": json.loads(runs[0].read_text(encoding="utf-8")),
                     "held": json.loads(held[0].read_text(encoding="utf-8")), "machine": machine})
    return fits


def tuning_label(variant: str) -> str:
    if variant == "leaky-layernorm":
        return "LayerNorm"
    tau, a, b, c = re.fullmatch(r"leaky-astro-t(\d+)-(\d)(\d)(\d)", variant).groups()
    return f"astrocyte, τ_min = {tau}, {a}×{b}×{c}"


def table_tuning(stage_a, stage_b, selected: str) -> str:
    rows = ["| Stage | Regulator | Seeds | in@T | Extrapolation | Held-out extrapolation | Seeds ≥ 0.9 | Larger @8T | "
            "Diverged |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for stage, fits in (("A", stage_a), ("B", stage_b)):
        variants = sorted({f["run"]["variant"] for f in fits})
        groups = {v: [f for f in fits if f["run"]["variant"] == v] for v in variants}
        # Stage A in the order of its selection criterion; stage B with LayerNorm first.
        key = (lambda v: -st.fmean(dev_extrapolation(f["run"]) for f in groups[v])) if stage == "A" else \
            (lambda v: v != "leaky-layernorm")
        for v in sorted(variants, key=key):
            group = groups[v]
            name = tuning_label(v) + (" (selected)" if v == selected else "") + \
                (" (original)" if v == PUBLISHED_TUNING else "")
            held = [heldout_extrapolation(f["held"]) for f in group]
            diverged = sum(bool(f["run"]["final"].get("diverged")) or bool(f["held"]["result"]["diverged"])
                           for f in group)
            rows.append(f"| {stage} | {name} | {len(group)} | "
                        f"{fmt(f['run']['final']['splits']['in']['exact']['T'] for f in group)} | "
                        f"{fmt(dev_extrapolation(f['run']) for f in group)} | {fmt(held)} | "
                        f"{sum(x >= 0.9 for x in held)} | "
                        f"{fmt(f['held']['result']['sets']['larger']['exact']['8T'] for f in group)} | {diverged} |")
    return "\n".join(rows)


def kruskal_wallis_p(groups, perms=100000, seed=20261126) -> float:
    """Permutation p of the Kruskal-Wallis H statistic (mid-ranks for ties)."""
    values = np.concatenate([np.asarray(g, float) for g in groups])
    sizes = np.cumsum([len(g) for g in groups])[:-1]

    def h(x):
        ranks = np.empty(x.size)
        ranks[x.argsort(kind="mergesort")] = np.arange(1, x.size + 1)
        for value in np.unique(x):
            tied = x == value
            ranks[tied] = ranks[tied].mean()
        n = x.size
        return 12 / (n * (n + 1)) * sum(r.size * r.mean() ** 2 for r in np.split(ranks, sizes)) - 3 * (n + 1)

    observed, rng = h(values), np.random.default_rng(seed)
    extreme = sum(h(rng.permutation(values)) >= observed - 1e-12 for _ in range(perms))
    return (extreme + 1) / (perms + 1)


def tuning_numbers(stage_a, stage_b, decision: dict) -> dict:
    """The predeclared stage B comparison (from decision.json, rechecked here) and the post-hoc look at jobs."""
    selected = decision["selected"]
    arm = lambda fits, v: [heldout_extrapolation(f["held"]) for f in fits if f["run"]["variant"] == v]
    ln, astro = arm(stage_b, "leaky-layernorm"), arm(stage_b, selected)
    (ml, sl), (ma, sa) = ms(ln), ms(astro)
    pooled = math.hypot(sl, sa)
    if abs((ml - ma) - decision["gap"]) > 1e-9 or abs(pooled - decision["pooledSe"]) > 1e-9:
        raise SystemExit("stage B records do not reproduce decision.json")
    out = {"tune_selected": tuning_label(selected), "tune_verdict": decision["verdict"],
           "tune_ln": f"{ml:.3f} ± {sl:.3f}", "tune_astro": f"{ma:.3f} ± {sa:.3f}", "tune_gap": f"{ml - ma:+.3f}",
           "tune_pooled": f"{pooled:.3f}", "tune_ratio": f"{(ml - ma) / pooled:.2f}",
           "tune_count_ln": f"{sum(x >= 0.9 for x in ln)} of {len(ln)}",
           "tune_count_astro": f"{sum(x >= 0.9 for x in astro)} of {len(astro)}",
           "tune_fisher_p": f"{decision['fisherP']:.3f}", "tune_fits": str(len(stage_a) + len(stage_b)),
           "tune_published_a": fmt(arm(stage_a, PUBLISHED_TUNING))}
    # Post hoc: stage B ran as jobs of ten fits, each on its own machine; group the fits by machine, in run order.
    machines = []
    for f in sorted(stage_b, key=lambda f: f["index"]):
        if f["machine"] not in machines:
            machines.append(f["machine"])
    by_job = lambda v: [[heldout_extrapolation(f["held"]) for f in stage_b if f["machine"] == m
                         and f["run"]["variant"] == v] for m in machines]
    jobs_ln, jobs_astro = by_job("leaky-layernorm"), by_job(selected)
    out.update(tune_jobs=str(len(machines)),
               tune_jobs_ln=", ".join(f"{st.fmean(g):.2f}" for g in jobs_ln),
               tune_jobs_astro=", ".join(f"{st.fmean(g):.2f}" for g in jobs_astro),
               tune_kw_ln=f"{kruskal_wallis_p(jobs_ln):.2f}", tune_kw_astro=f"{kruskal_wallis_p(jobs_astro):.3f}")
    early_ln, early_astro = sum(jobs_ln[:-1], []), sum(jobs_astro[:-1], [])
    (el, esl), (ea, esa) = ms(early_ln), ms(early_astro)
    out.update(tune_early_gap=f"{el - ea:+.3f}", tune_early_ratio=f"{(el - ea) / math.hypot(esl, esa):.1f}")
    return out


REPRO_GROUPS = {"B1": (0, 2, 4, 6, 8), "B3": (20, 22, 24, 26, 28)}  # as in nglattice.tuning, declared 2026-11-27


def repro_rows(stage_b, reruns) -> list:
    """(group, fit, seed, original, rerun) for every preserved rerun, in fit order."""
    original = {f["index"]: f for f in stage_b}
    rows = []
    for f in sorted(reruns, key=lambda f: f["index"]):
        o = original[f["index"]]
        if f["run"]["seed"] != o["run"]["seed"] or f["run"]["variant"] != o["run"]["variant"]:
            raise SystemExit(f"rerun {f['index']} is not the same configuration and seed as its original")
        group = next(g for g, indices in REPRO_GROUPS.items() if f["index"] in indices)
        rows.append((group, f["index"], f["run"]["seed"], heldout_extrapolation(o["held"]),
                     heldout_extrapolation(f["held"])))
    return rows


def table_repro(stage_b, reruns) -> str:
    lines = ["| Group | Fit | Seed | Stage B run | Rerun | Change |", "| --- | --- | --- | --- | --- | --- |"]
    for group, index, seed, before, after in repro_rows(stage_b, reruns):
        change = f"{after - before:+.3f}".replace("-", "−")  # a typographic minus; tex_cell turns it into $-$
        lines.append(f"| {group} | {index} | {seed:,} | {before:.3f} | {after:.3f} | {change} |")
    return "\n".join(lines)


def repro_numbers(stage_b, reruns, reproduction: dict) -> dict:
    """The predeclared reproduction check (from reproduction.json, rechecked here from the records)."""
    rows = repro_rows(stage_b, reruns)
    after = {g: [r[4] for r in rows if r[0] == g] for g in REPRO_GROUPS}
    before = {g: [r[3] for r in rows if r[0] == g] for g in REPRO_GROUPS}
    out = {"repro_reading": reproduction["reading"], "repro_preserved": f"{len(rows)} of "
           f"{sum(len(v) for v in REPRO_GROUPS.values())}",
           "repro_job_one": fmt(after["B1"]), "repro_job_three": fmt(after["B3"]),
           "repro_job_one_before": fmt(before["B1"]), "repro_job_three_before": fmt(before["B3"]),
           "repro_original_d": f"{st.fmean(before['B1']) - st.fmean(before['B3']):+.3f}"}
    if reproduction["reading"] != "incomplete":
        (m1, s1), (m3, s3) = ms(after["B1"]), ms(after["B3"])
        d, pooled = m1 - m3, math.hypot(s1, s3)
        if abs(d - reproduction["D"]) > 1e-9 or abs(pooled - reproduction["pooledSe"]) > 1e-9:
            raise SystemExit("rerun records do not reproduce reproduction.json")
        out.update(repro_d=f"{d:+.3f}", repro_pooled=f"{pooled:.3f}", repro_ratio=f"{d / pooled:.2f}")
    kept = [r for r in reproduction["rows"] if r["preserved"]]
    count = lambda key: f"{sum(bool(r[key]) for r in kept)} of {len(kept)}"
    steps = sorted(r["firstLossDifferenceStep"] for r in kept if r.get("firstLossDifferenceStep") is not None)
    out.update(repro_cross_nine=count("crosses09"), repro_cross_half=count("crosses05"),
               repro_dev_identical=count("developmentIdentical"), repro_checkpoint_identical=count("checkpointIdentical"),
               repro_loss_split=(f"{steps[0]:,}–{steps[-1]:,}" if steps[0] != steps[-1] else f"{steps[0]:,}")
               if steps else "never",
               repro_abs_change=f"{st.fmean(abs(r[4] - r[3]) for r in rows):.3f}")
    return out


PLATFORM_ARMS = (("astro", "leaky-astro", "astrocyte (original)"), ("ln", "leaky-layernorm", "LayerNorm"))


def platform_rows(entries, reruns, platform: dict) -> list:
    """(variant, original run, seed, MI300X, T4 or None, valid) per planned rerun, rebuilt from the records and checked
    against platform.json (written by `python -m nglattice.platform_check decide`)."""
    held = {(e["study"], e["run"]): e for e in entries}
    fits = {f["index"]: f for f in reruns}
    rows = []
    for row in platform["rows"]:
        study, run = row["original"].split("/")
        original = held[(study, run)]
        if (original["variant"], original["seed"]) != (row["variant"], row["seed"]):
            raise SystemExit(f"platform.json row {row['index']} does not match the held-out record of {study}/{run}")
        mi300x = heldout_extrapolation(original)
        fit = fits.get(row["index"])
        t4 = heldout_extrapolation(fit["held"]) if fit else None
        if fit and (fit["run"]["variant"], fit["run"]["seed"]) != (row["variant"], row["seed"]):
            raise SystemExit(f"rerun {row['index']} is not the planned variant and seed")
        if abs(mi300x - row["mi300x"]) > 1e-12 or (t4 is not None and abs(t4 - row["t4"]) > 1e-12):
            raise SystemExit("platform.json does not match the records")
        rows.append((row["variant"], row["original"], row["seed"], mi300x, t4, row["valid"]))
    return rows


def table_platform(entries, reruns, platform: dict) -> str:
    rows = platform_rows(entries, reruns, platform)
    lines = ["| Regulator | Pairs | MI300X | T4 | Difference | Abs. diff. | Seeds ≥ 0.9 |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for _, variant, label in PLATFORM_ARMS:
        valid = [r for r in rows if r[0] == variant and r[5]]
        d = [r[3] - r[4] for r in valid]
        m, se = ms(d)
        signed = f"{m:+.3f}".replace("-", "−") + f" ± {se:.3f}"
        lines.append(f"| {label} | {len(valid)} of {sum(r[0] == variant for r in rows)} | {fmt(r[3] for r in valid)} | "
                     f"{fmt(r[4] for r in valid)} | {signed} | {st.fmean(abs(x) for x in d):.3f} | "
                     f"{sum(r[3] >= 0.9 for r in valid)} / {sum(r[4] >= 0.9 for r in valid)} |")
    return "\n".join(lines)


def table_platform_seeds(entries, reruns, platform: dict) -> str:
    lines = ["| Regulator | Original run | Seed | MI300X | T4 rerun | Difference |", "| --- | --- | --- | --- | --- | --- |"]
    labels = {variant: label for _, variant, label in PLATFORM_ARMS}
    for variant, original, seed, mi300x, t4, valid in sorted(platform_rows(entries, reruns, platform),
                                                             key=lambda r: (r[0] != "leaky-astro", r[1])):
        rerun = "lost" if t4 is None else f"{t4:.3f}" + ("" if valid else " (excluded)")
        change = "" if t4 is None or not valid else f"{mi300x - t4:+.3f}".replace("-", "−")
        lines.append(f"| {labels[variant]} | {original} | {seed:,} | {mi300x:.3f} | {rerun} | {change} |")
    return "\n".join(lines)


def platform_numbers(entries, reruns, platform: dict) -> dict:
    """The predeclared platform check, rechecked here from the records."""
    rows = platform_rows(entries, reruns, platform)
    out, stats = {}, {}
    for key, variant, _ in PLATFORM_ARMS:
        valid = [r for r in rows if r[0] == variant and r[5]]
        d = [r[3] - r[4] for r in valid]
        m, se = ms(d)
        name = "astrocyte" if key == "astro" else "layernorm"
        recorded = platform["regulators"][name]["delta"]
        if abs(m - recorded["mean"]) > 1e-9 or abs(se - recorded["se"]) > 1e-9:
            raise SystemExit("the rerun records do not reproduce platform.json")
        stats[key] = (m, se, [r[4] for r in valid], [r[3] for r in valid])
        out.update({f"plat_{key}_pairs": f"{len(valid)} of {sum(r[0] == variant for r in rows)}",
                    f"plat_{key}_hi": f"{m + 2 * se:+.3f}",
                    f"plat_{key}_original": fmt(r[3] for r in valid), f"plat_{key}_rerun": fmt(r[4] for r in valid),
                    f"plat_{key}_delta": f"{m:+.3f}", f"plat_{key}_se": f"{se:.3f}",
                    f"plat_{key}_ratio": f"{m / se:.1f}" if se else "inf",
                    f"plat_{key}_abs": f"{st.fmean(abs(x) for x in d):.3f}",
                    f"plat_{key}_reading": platform["readings"][f"q1-{name}"],
                    f"plat_{key}_cross_nine": f"{sum((r[3] >= 0.9) != (r[4] >= 0.9) for r in valid)} of {len(valid)}",
                    f"plat_{key}_cross_half": f"{sum((r[3] >= 0.5) != (r[4] >= 0.5) for r in valid)} of {len(valid)}"})
    out["plat_inter_reading"] = platform["readings"]["q2"]
    out["plat_repl_reading"] = platform["readings"]["q3"]
    if "interaction" in platform:
        i, se = stats["astro"][0] - stats["ln"][0], math.hypot(stats["astro"][1], stats["ln"][1])
        (ml, sl), (ma, sa) = ms(stats["ln"][2]), ms(stats["astro"][2])
        gap, pooled = ml - ma, math.hypot(sl, sa)
        # Post hoc, descriptive: the chance that the T4 reruns pass the 2-s.e. bar if the MI300X gap of the same seeds
        # were the true one and the T4 pooled s.e. its sampling error (normal approximation).
        mi300x_gap = st.fmean(stats["ln"][3]) - st.fmean(stats["astro"][3])
        power = 0.5 * (1 + math.erf((mi300x_gap / pooled - 2) / math.sqrt(2))) if pooled else float("nan")
        out.update(plat_inter=f"{i:+.3f}", plat_inter_se=f"{se:.3f}",
                   plat_inter_ratio=f"{i / se:.1f}" if se else "inf",
                   plat_repl_gap=f"{gap:+.3f}", plat_repl_pooled=f"{pooled:.3f}", plat_repl_ratio=f"{gap / pooled:.2f}",
                   plat_repl_power=f"{power:.2f}")
    return out


CONFIRM_SELECTED = "leaky-astro-t2-244"  # as in nglattice.confirm, predeclared 2026-12-13
CONFIRM_FAMILY = "confirm-2026-12-13"
CONFIRM_PLANNED = 60
CONFIRM_EXPOSED = ("astro-confirm-r1",)  # as nglattice.confirm.EXPOSED_STUDIES (amendment 10, descriptive)


def load_confirm(folder: Path) -> list:
    """Unpacked fits of both confirmation campaigns. Fit numbers repeat across the two campaigns, so each fit keeps
    its study; a fit counts only if it completed and was evaluated on the confirmation family, as in nglattice.confirm."""
    fits = []
    for path in sorted(Path(folder).glob("*/fit.json")):
        fit = json.loads(path.read_text(encoding="utf-8"))
        runs = list(path.parent.glob("models/*/run-*/run.json"))
        held = list(path.parent.glob("heldout/models/*/run-*.json"))
        command = fit.get("heldout", {}).get("command") or []
        family = command[command.index("--sets") + 1] if "--sets" in command[:-1] else None
        machine = tuple(sorted(set(re.findall(r"GPU-[0-9a-f-]+", str(fit["identity"].get("nvidiaSmi", ""))))))
        entry = {"study": fit["study"], "index": fit["index"], "seed": fit["seed"], "variant": fit["variant"],
                 "machine": machine, "counted": False}
        if runs and held:
            entry.update(run=json.loads(runs[0].read_text(encoding="utf-8")),
                         held=json.loads(held[0].read_text(encoding="utf-8")))
            entry["counted"] = (entry["run"].get("status") == "completed" and entry["held"].get("status") == "evaluated"
                                and family == CONFIRM_FAMILY)
        fits.append(entry)
    return fits


def fmt_p(p: float) -> str:
    """With its relation, for the text's "$p \\numConf...P$": "= 0.012", "= 0.0004" or "< 0.0001"."""
    return f"= {p:.3f}" if p >= 0.001 else f"= {p:.4f}" if p >= 0.0001 else "< 0.0001"


def confirm_values(fits) -> dict:
    return {v: [heldout_extrapolation(f["held"]) for f in fits if f["counted"] and f["variant"] == v]
            for v in ("leaky-layernorm", CONFIRM_SELECTED)}


def table_confirm(fits, stage_b) -> str:
    rows = ["| Seeds from | Regulator | Seeds | in@T | Held-out extrapolation | Median | Seeds ≥ 0.9 | Seeds < 0.5 | "
            "Larger @8T |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    blocks = [("confirmation", [f for f in fits if f["counted"]])]
    if stage_b:
        blocks.append(("stage B and confirmation", [f for f in fits if f["counted"]]
                       + [dict(f, variant=f["run"]["variant"]) for f in stage_b]))
    for title, group in blocks:
        for v in ("leaky-layernorm", CONFIRM_SELECTED):
            arm = [f for f in group if f["variant"] == v]
            held = [heldout_extrapolation(f["held"]) for f in arm]
            rows.append(f"| {title} | {tuning_label(v)} | {len(arm)} | "
                        f"{fmt(f['run']['final']['splits']['in']['exact']['T'] for f in arm)} | {fmt(held)} | "
                        f"{st.median(held):.3f} | {sum(x >= 0.9 for x in held)} | {sum(x < 0.5 for x in held)} | "
                        f"{fmt(f['held']['result']['sets']['larger']['exact']['8T'] for f in arm)} |")
    return "\n".join(rows)


def confirm_numbers(fits, stage_b, confirmation: dict) -> dict:
    """The predeclared confirmation (from confirmation.json, written by `python -m nglattice.confirm decide`), rechecked
    here from the records."""
    values = confirm_values(fits)
    ln, astro = values["leaky-layernorm"], values[CONFIRM_SELECTED]
    out = {"conf_verdict": confirmation["verdict"], "conf_n_ln": str(len(ln)), "conf_n_astro": str(len(astro)),
           "conf_fits": f"{sum(f['counted'] for f in fits)} of {CONFIRM_PLANNED}",
           "conf_not_counted": str(sum(not f["counted"] for f in fits)),
           "conf_machines": str(len({f["machine"] for f in fits if f["counted"]}))}
    for name, arm in (("leaky-layernorm", ln), (CONFIRM_SELECTED, astro)):
        recorded = confirmation["arms"].get(name)
        if recorded is None or recorded["n"] != len(arm) or abs(recorded["mean"] - st.fmean(arm)) > 1e-9:
            raise SystemExit("the confirmation records do not reproduce confirmation.json")
    (ml, sl), (ma, sa) = ms(ln), ms(astro)
    out.update(conf_ln=f"{ml:.3f} ± {sl:.3f}", conf_astro=f"{ma:.3f} ± {sa:.3f}")
    if confirmation["verdict"] == "incomplete":
        return out
    gap, pooled = ml - ma, math.hypot(sl, sa)
    good = {"leaky-layernorm": sum(x >= 0.9 for x in ln), CONFIRM_SELECTED: sum(x >= 0.9 for x in astro)}
    if abs(gap - confirmation["gap"]) > 1e-9 or abs(pooled - confirmation["pooledSe"]) > 1e-9 \
            or good != confirmation["seedsAtLeast09"]:
        raise SystemExit("the confirmation records do not reproduce confirmation.json")
    means = "layernorm" if gap > 2 * pooled else "astrocyte" if gap < -2 * pooled else "neither"
    if means != confirmation["means"]:
        raise SystemExit("the means criterion does not match confirmation.json")
    mw = confirmation["mannWhitney"]
    out.update(conf_gap=f"{gap:+.3f}", conf_pooled=f"{pooled:.3f}", conf_ratio=f"{gap / pooled:.2f}",
               conf_count_ln=f"{good['leaky-layernorm']} of {len(ln)}",
               conf_count_astro=f"{good[CONFIRM_SELECTED]} of {len(astro)}",
               conf_low_ln=f"{sum(x < 0.5 for x in ln)} of {len(ln)}",
               conf_low_astro=f"{sum(x < 0.5 for x in astro)} of {len(astro)}",
               conf_count_ln_short=str(good["leaky-layernorm"]), conf_count_astro_short=str(good[CONFIRM_SELECTED]),
               conf_mid_ln=str(sum(0.5 <= x < 0.9 for x in ln)), conf_mid_astro=str(sum(0.5 <= x < 0.9 for x in astro)),
               conf_fisher_p=fmt_p(confirmation["fisherP"]),
               conf_means=confirmation["means"], conf_counts=confirmation["counts"],
               conf_mw_u=f"{mw['U']:g}", conf_mw_of=f"{mw['of']:g}", conf_mw_p=fmt_p(mw["p"]))
    without = confirmation.get("withoutExposed")
    if without:  # amendment 10: the same rule without the fit whose held-out report was seen (descriptive)
        rest = confirm_values([f for f in fits if f["study"] not in CONFIRM_EXPOSED])
        uln, uastro = rest["leaky-layernorm"], rest[CONFIRM_SELECTED]
        if [len(uln), len(uastro)] != [(without["arms"].get(v) or {}).get("n", 0)
                                       for v in ("leaky-layernorm", CONFIRM_SELECTED)]:
            raise SystemExit("the records without the exposed fit do not reproduce confirmation.json")
        out.update(conf_unexposed_verdict=without["verdict"], conf_unexposed_n_ln=str(len(uln)),
                   conf_unexposed_n_astro=str(len(uastro)))
        if without["verdict"] != "incomplete":
            (ul, usl), (ua, usa) = ms(uln), ms(uastro)
            ugap, upooled = ul - ua, math.hypot(usl, usa)
            if abs(ugap - without["gap"]) > 1e-9 or abs(upooled - without["pooledSe"]) > 1e-9:
                raise SystemExit("the records without the exposed fit do not reproduce confirmation.json")
            out.update(conf_unexposed_gap=f"{ugap:+.3f}", conf_unexposed_ratio=f"{ugap / upooled:.2f}")
    if stage_b:
        old = {v: [heldout_extrapolation(f["held"]) for f in stage_b if f["run"]["variant"] == v]
               for v in ("leaky-layernorm", CONFIRM_SELECTED)}
        (pl, psl), (pa, psa) = ms(ln + old["leaky-layernorm"]), ms(astro + old[CONFIRM_SELECTED])
        pg, pp = pl - pa, math.hypot(psl, psa)
        out.update(conf_pool_n=str(len(ln) + len(old["leaky-layernorm"])), conf_pool_gap=f"{pg:+.3f}",
                   conf_pool_ratio=f"{pg / pp:.2f}")
    return out


# --------------------------------------------------------------------------------------------------------- figures

def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.yaxis.label.set_color(INK)
    ax.xaxis.label.set_color(INK)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    out = HERE / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight", facecolor="#fcfcfb")
    fig.savefig(out / f"{name}.svg", bbox_inches="tight", facecolor="#fcfcfb")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def spread(values, gap):
    """Positions for end labels: same order as `values`, at least `gap` apart, as close to the values as possible."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    placed = [values[i] for i in order]
    for k in range(1, len(placed)):
        placed[k] = max(placed[k], placed[k - 1] + gap)
    shift = (sum(values) - sum(placed)) / len(placed)  # re-centre the group on the data
    placed = [p + shift for p in placed]
    for k in range(1, len(placed)):
        placed[k] = max(placed[k], placed[k - 1] + gap)
    out = [0.0] * len(values)
    for k, i in enumerate(order):
        out[i] = placed[k]
    return out


def end_labels(ax, x, ys, texts, gap, log=False):
    keys = [math.log10(y) for y in ys] if log else list(ys)
    for y, key, text in zip(ys, spread(keys, gap), texts):
        target = 10 ** key if log else key
        ax.annotate(text, (x, y), xytext=(x, target), textcoords="data", fontsize=7, color=INK, va="center",
                    annotation_clip=False)


def median_energy(group):
    curves = np.array([[1e12 if v is None else min(float(v), 1e12) for v in r["final"]["splits"]["in"]["energyPerTick"]]
                       for r in group])
    return np.median(curves, axis=0)


def figure_energy(runs):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    panels = [("pilot", ("leaky-none", "leaky-astro-fast", "leaky-astro", "leaky-layernorm"),
               "(a) Pilot, 5 seeds per variant"),
              ("damping", ("leaky-astro", "leaky-astro-pd", "leaky-layernorm"), "(b) Damping study, 10 seeds per arm")]
    for ax, (study, variants, title) in zip(axes, panels):
        ends = []
        for variant in variants:
            curve = median_energy(pick(runs, study, variant))
            ticks = np.arange(1, len(curve) + 1)
            ax.plot(ticks, curve, color=COLOR[variant], linewidth=1.6)
            ends.append(float(curve[-1]))
        end_labels(ax, 131, ends, [LABEL[v] for v in variants], gap=0.75, log=True)
        ax.axvline(32, color=MUTED, linewidth=0.8, linestyle=":")
        ax.text(33, 2e-2, "training\nread-out", fontsize=6.5, color=MUTED)
        ax.set_yscale("log")
        ax.set_ylim(1e-2, 2e12)
        ax.set_xlim(1, 128)
        ax.set_xlabel("tick")
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        style(ax)
    axes[0].set_ylabel("median activity energy (mean h²)")
    fig.subplots_adjust(wspace=0.45)
    save(fig, "fig1-energy")


def figure_seeds(entries):
    groups = [("5×5 naive", ("pilot", "damping"), ("leaky-layernorm", "leaky-astro", "leaky-astro-pd")),
              ("5×5 progressive loss", ("progressive",), ("leaky-layernorm", "leaky-astro", "leaky-astro-pd")),
              ("7×7", ("h1-7x7",), ("leaky-none", "leaky-layernorm", "leaky-astro"))]
    fig, ax = plt.subplots(figsize=(9, 3.3))
    rng = np.random.default_rng(0)
    x, ticks, labels = 0, [], []
    for title, studies, variants in groups:
        start = x
        for variant in variants:
            values = [heldout_extrapolation(e) for e in entries if e["study"] in studies and e["variant"] == variant]
            jitter = rng.uniform(-0.18, 0.18, len(values))
            ax.scatter(x + jitter, values, s=22, color=COLOR[variant], marker=MARKER[variant], edgecolors="#fcfcfb",
                       linewidths=0.6, zorder=3)
            m, se = ms(values)
            ax.plot([x - 0.3, x + 0.3], [m, m], color=INK, linewidth=1.4, zorder=4)
            ax.plot([x, x], [m - se, m + se], color=INK, linewidth=1.0, zorder=4)
            ticks.append(x)
            labels.append(f"{SHORT[variant]}\n(n={len(values)})")
            x += 1
        ax.text((start + x - 1) / 2, 1.09, title, ha="center", fontsize=8, color=INK)
        x += 0.7
    ax.set_xticks(ticks, labels, fontsize=6.5)
    ax.set_ylim(-0.05, 1.15)
    ax.set_ylabel("held-out extrapolation\n(per seed)")
    style(ax)
    ax.grid(False, axis="x")
    save(fig, "fig4-seeds")


def figure_confirm(fits, stage_b):
    """Held-out extrapolation per seed: stage B of the tuning study and the confirmation, same two arms."""
    colour = {"leaky-layernorm": COLOR["leaky-layernorm"], CONFIRM_SELECTED: COLOR["leaky-astro-tuned"]}
    marker = {"leaky-layernorm": "o", CONFIRM_SELECTED: "s"}
    blocks = [("stage B (tuning family)", [dict(f, variant=f["run"]["variant"]) for f in stage_b or []]),
              ("confirmation (fresh family)", [f for f in fits if f["counted"]])]
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    rng = np.random.default_rng(0)
    x, ticks, labels = 0, [], []
    for title, group in blocks:
        if not group:
            continue
        start = x
        for v in ("leaky-layernorm", CONFIRM_SELECTED):
            values = [heldout_extrapolation(f["held"]) for f in group if f["variant"] == v]
            ax.scatter(x + rng.uniform(-0.18, 0.18, len(values)), values, s=22, color=colour[v], marker=marker[v],
                       edgecolors="#fcfcfb", linewidths=0.6, zorder=3)
            m, se = ms(values)
            ax.plot([x - 0.3, x + 0.3], [m, m], color=INK, linewidth=1.4, zorder=4)
            ax.plot([x, x], [m - se, m + se], color=INK, linewidth=1.0, zorder=4)
            ticks.append(x)
            labels.append(f"{'LayerNorm' if v == 'leaky-layernorm' else 'astrocyte'}\n(n={len(values)})")
            x += 1
        ax.text((start + x - 1) / 2, 1.09, title, ha="center", fontsize=8, color=INK)
        x += 0.7
    ax.axhline(0.9, color=MUTED, linewidth=0.8, linestyle=":")
    ax.set_xticks(ticks, labels, fontsize=7)
    ax.set_ylim(-0.05, 1.15)
    ax.set_ylabel("held-out extrapolation\n(per seed)")
    style(ax)
    ax.grid(False, axis="x")
    save(fig, "fig5-confirm")


# The read-out check (README, "Read-out check"): per-model records written by `python -m nglattice.readout run` and
# readout.json written by `python -m nglattice.readout decide`; every number is recomputed here from the records.

READ_WINDOW, READ_T = 14, 32
READ_BLOCKS = [("confirmation", "astro-confirm", CONFIRM_SELECTED),
               ("stage B", "astro-tuning-b", CONFIRM_SELECTED),
               ("platform check", "platform-t4", "leaky-astro"),
               ("damping study", "damping", "leaky-astro"),
               ("damping study", "damping", "leaky-astro-pd")]
READ_LABEL = {"leaky-layernorm": "LayerNorm", CONFIRM_SELECTED: "tuned astrocyte", "leaky-astro": "original astrocyte",
              "leaky-astro-pd": "damped astrocyte"}


def load_readout(folder: Path) -> list:
    entries = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(folder).glob("models/*/run-*.json"))]
    if not entries or any(e["status"] != "evaluated" or e["ticks"] != READ_T for e in entries):
        raise SystemExit(f"{folder}: the read-out records are incomplete")
    return entries


def read_at(entry, split, tick, averaged: bool, window=READ_WINDOW) -> float:
    record = entry["sets"][split]
    return (record["averaged"][str(window)] if averaged else record["single"])[tick - 1]


def read_extrapolation(entry, averaged: bool, window=READ_WINDOW) -> float:
    return st.fmean((read_at(entry, "same-in", 4 * READ_T, averaged, window),
                     read_at(entry, "same-long", 2 * READ_T, averaged, window),
                     read_at(entry, "same-long", 4 * READ_T, averaged, window)))


def read_arm(entries, study, variant) -> list:
    return [e for e in entries if e["study"].startswith(study) and e["variant"] == variant]


def read_settled(entry) -> bool:
    trace = entry["sets"]["same-in"]["energyPerTick"]
    tail = trace[-(len(trace) // 4):]
    return math.log10(max(tail) / min(tail)) < 0.1  # as nglattice.readout.SETTLED


def read_period(entry) -> float:
    """Dominant period of the log activity energy after tick 48 (post hoc, for the text)."""
    trace = np.log(np.array(entry["sets"]["same-in"]["energyPerTick"][48:]))
    spectrum = np.abs(np.fft.rfft((trace - trace.mean()) * np.hanning(len(trace)), 4096))
    frequency = np.fft.rfftfreq(4096)
    allowed = (frequency > 1 / 40) & (frequency < 1 / 3)
    return float(1 / frequency[allowed][spectrum[allowed].argmax()])


def table_readout(entries) -> str:
    rows = ["| Models | Regulator | Seeds | Single tick | Averaged | ≥ 0.9, single | ≥ 0.9, averaged | "
            "9×9 @4T, single | 9×9 @4T, averaged |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    seen = set()
    for title, study, candidate in READ_BLOCKS:
        for v in ("leaky-layernorm", candidate):
            if (study, v) in seen:
                continue
            seen.add((study, v))
            arm = read_arm(entries, study, v)
            single, averaged = ([read_extrapolation(e, how) for e in arm] for how in (False, True))
            rows.append(f"| {title} | {READ_LABEL[v]} | {len(arm)} | {fmt(single)} | {fmt(averaged)} | "
                        f"{sum(x >= 0.9 for x in single)} | {sum(x >= 0.9 for x in averaged)} | "
                        f"{fmt(read_at(e, 'larger', 4 * READ_T, False) for e in arm)} | "
                        f"{fmt(read_at(e, 'larger', 4 * READ_T, True) for e in arm)} |")
    return "\n".join(rows)


def readout_numbers(entries, recorded: dict) -> dict:
    ln, astro = (read_arm(entries, "astro-confirm", v) for v in ("leaky-layernorm", CONFIRM_SELECTED))
    out = {}

    def gap(a, b, averaged, window=READ_WINDOW):
        (ma, sa), (mb, sb) = (ms([read_extrapolation(e, averaged, window) for e in arm]) for arm in (a, b))
        return ma, sa, mb, sb, ma - mb, math.hypot(sa, sb)

    for name, averaged in (("single", False), ("avg", True)):
        ma, sa, mb, sb, g, pooled = gap(ln, astro, averaged)
        r = recorded["averaged" if averaged else "single"]
        good = [sum(read_extrapolation(e, averaged) >= 0.9 for e in arm) for arm in (ln, astro)]
        if abs(g - r["gap"]) > 1e-9 or abs(pooled - r["pooledSe"]) > 1e-9 or good != list(r["atLeast09"].values()):
            raise SystemExit("the read-out records do not reproduce readout.json")
        out.update({f"read_{name}_ln": f"{ma:.3f} ± {sa:.3f}", f"read_{name}_astro": f"{mb:.3f} ± {sb:.3f}",
                    f"read_{name}_gap": f"{g:+.3f}", f"read_{name}_ratio": f"{g / pooled:.2f}",
                    f"read_{name}_count_ln": str(good[0]), f"read_{name}_count_astro": str(good[1]),
                    f"read_{name}_fisher_p": fmt_p(r["fisherP"])})
    if (recorded["gapVerdict"], recorded["recoveryVerdict"]) != ("gap-not-shown", "recovers"):
        raise SystemExit("the text of the paper was written for gap-not-shown and recovers")
    out["read_closed"] = f"{100 * recorded['shareOfGapClosed']:.0f}%"
    for w, word in ((7, "seven"), (21, "twenty_one"), (28, "twenty_eight")):
        *_, g, pooled = gap(ln, astro, True, w)
        out[f"read_window_{word}"] = f"{g / pooled:.2f}"
    out["read_confident"] = f"{recorded['report']['readouts']['most confident of 14']['ratio']:.2f}"
    for name, key in (("all", "all"), ("unseen", "unseen"), ("ln", "layernorm")):
        g = recorded["gain"][key]
        out[f"read_gain_{name}"] = f"{g['mean']:.3f} ± {g['se']:.3f}"
    out["read_unseen_n"] = str(recorded["gain"]["unseen"]["n"])
    for state, group in (("osc", [e for e in astro if not read_settled(e)]), ("settled", [e for e in astro if read_settled(e)])):
        out.update({f"read_{state}_n": str(len(group)), f"read_{state}_single": f"{ms([read_extrapolation(e, False) for e in group])[0]:.3f}",
                    f"read_{state}_avg": f"{ms([read_extrapolation(e, True) for e in group])[0]:.3f}"})
    *_, g, pooled = gap(read_arm(entries, "astro-tuning-b", "leaky-layernorm"),
                        read_arm(entries, "astro-tuning-b", CONFIRM_SELECTED), True)
    out.update(read_stageb_gap=f"{g:+.3f}", read_stageb_ratio=f"{g / pooled:.2f}")
    *_, g1, _ = gap(read_arm(entries, "astro-tuning-b", "leaky-layernorm"),
                    read_arm(entries, "astro-tuning-b", CONFIRM_SELECTED), False)
    out.update(read_stageb_single_gap=f"{g1:+.3f}", read_stageb_closed=f"{100 * (1 - g / g1):.0f}%")
    tuned_b = read_arm(entries, "astro-tuning-b", CONFIRM_SELECTED)
    for state, group in (("osc", [e for e in tuned_b if not read_settled(e)]), ("settled", [e for e in tuned_b if read_settled(e)])):
        avg = [read_extrapolation(e, True) for e in group]
        out.update({f"read_stageb_{state}_n": str(len(group)), f"read_stageb_{state}_avg": f"{ms(avg)[0]:.3f}",
                    f"read_stageb_{state}_single": f"{ms([read_extrapolation(e, False) for e in group])[0]:.3f}",
                    f"read_stageb_{state}_count": str(sum(x >= 0.9 for x in avg))})
    # post hoc: both studies of the tuned astrocyte pooled
    both = [read_arm(entries, "astro-confirm", v) + read_arm(entries, "astro-tuning-b", v)
            for v in ("leaky-layernorm", CONFIRM_SELECTED)]
    ma, _, mb, _, g, pooled = gap(*both, True)
    out.update(read_pool_ln=f"{ma:.3f}", read_pool_astro=f"{mb:.3f}", read_pool_ratio=f"{g / pooled:.2f}",
               read_pool_count_ln=str(sum(read_extrapolation(e, True) >= 0.9 for e in both[0])),
               read_pool_count_astro=str(sum(read_extrapolation(e, True) >= 0.9 for e in both[1])))
    # the original astrocyte setting ("published" in the log): descriptive against its own LayerNorm arm, post hoc against every LayerNorm model from T4s
    pub, own = (read_arm(entries, "platform-t4", v) for v in ("leaky-astro", "leaky-layernorm"))
    every = own + both[0]
    for name, ref in (("own", own), ("every", every)):
        ma, sa, mb, sb, g, pooled = gap(ref, pub, True)
        out.update({f"read_pub_{name}_ln": f"{ma:.3f} ± {sa:.3f}", f"read_pub_{name}_ratio": f"{-g / pooled:.2f}",
                    f"read_pub_{name}_count": f"{sum(read_extrapolation(e, True) >= 0.9 for e in ref)} of {len(ref)}",
                    f"read_pub_{name}_larger": f"{ms([read_at(e, 'larger', 4 * READ_T, True) for e in ref])[0]:.3f}"})
    values = [read_extrapolation(e, True) for e in pub]
    m, se = ms(values)
    out.update(read_pub_astro=f"{m:.3f} ± {se:.3f}", read_pub_min=f"{min(values):.3f}",
               read_pub_single=f"{ms([read_extrapolation(e, False) for e in pub])[0]:.3f}",
               read_pub_count=f"{sum(x >= 0.9 for x in values)} of {len(values)}",
               read_pub_larger=f"{ms([read_at(e, 'larger', 4 * READ_T, True) for e in pub])[0]:.3f}",
               read_pub_settled=str(sum(read_settled(e) for e in pub)))
    out.update({f"read_pub_count_{word}": str(sum(read_extrapolation(e, True, w) >= 0.9 for e in pub))
                for w, word in ((7, "seven"), (21, "twenty_one"), (28, "twenty_eight"))})
    single = [read_extrapolation(e, False) for e in pub]
    out.update(read_pub_single_min=f"{min(single):.2f}", read_pub_single_max=f"{max(single):.2f}",
               read_pub_own_p=fmt_p(recorded["replication"]["published astrocyte, T4"]["readouts"]["averaged 14"]["fisherP"]))
    mi = read_arm(entries, "damping", "leaky-astro")
    out.update(read_mi_count=f"{sum(read_extrapolation(e, True) >= 0.9 for e in mi)} of {len(mi)}",
               read_mi_astro=f"{ms([read_extrapolation(e, True) for e in mi])[0]:.3f}")
    for name, arm in (("ln", ln), ("astro", astro), ("pub", pub)):
        out.update({f"read_flips_{name}": f"{st.fmean(e['sets']['same-long']['flipsPerMazeAfterT'] for e in arm):.1f}",
                    f"read_some_{name}": f"{st.fmean(e['sets']['same-long']['solvedAtSomeTickFromT'] for e in arm):.3f}"})
    periods = sorted(p for e in astro + pub if not read_settled(e) for p in [read_period(e)])
    out.update(read_period_median=f"{st.median(periods):.0f}", read_period_min=f"{periods[0]:.0f}",
               read_period_max=f"{periods[-1]:.0f}")
    damped = read_arm(entries, "damping", "leaky-astro-pd")
    out["read_damped_settled"] = f"{sum(map(read_settled, damped))} of {len(damped)}"
    out.update({f"read_damped_{n}": f"{ms([read_extrapolation(e, a) for e in damped])[0]:.3f}"
                for n, a in (("single", False), ("avg", True))})
    return out


def tick_numbers(entries) -> dict:
    """Post hoc: does the choice of the tick explain the gap? The declared read-out ticks moved k = 0..13 ticks earlier."""
    def at(e, k):
        return st.fmean((read_at(e, "same-in", 4 * READ_T - k, False), read_at(e, "same-long", 2 * READ_T - k, False),
                         read_at(e, "same-long", 4 * READ_T - k, False)))

    def gap(a, b):
        (ma, sa), (mb, sb) = ms(a), ms(b)
        return ma - mb, (ma - mb) / math.hypot(sa, sb)

    out, shifts = {}, range(READ_WINDOW)
    for name, study, candidate in (("conf", "astro-confirm", CONFIRM_SELECTED), ("stageb", "astro-tuning-b", CONFIRM_SELECTED),
                                   ("pub", "platform-t4", "leaky-astro")):
        ref, astro = (read_arm(entries, study, v) for v in ("leaky-layernorm", candidate))
        by_tick = [gap([at(e, k) for e in ref], [at(e, k) for e in astro]) for k in shifts]
        gaps, ratios = zip(*by_tick)
        mean_accuracy = gap(*([st.fmean(at(e, k) for k in shifts) for e in arm] for arm in (ref, astro)))
        spans = [st.median(max(at(e, k) for k in shifts) - min(at(e, k) for k in shifts) for e in arm) for arm in (ref, astro)]
        best = st.fmean(max(at(e, k) for k in shifts) for e in astro)  # each model's own best shift, chosen with the answers known
        out.update({f"tick_{name}_gap_min": f"{min(gaps):.2f}", f"tick_{name}_gap_max": f"{max(gaps):.2f}",
                    f"tick_{name}_ratio_min": f"{min(ratios):.1f}", f"tick_{name}_ratio_max": f"{max(ratios):.1f}",
                    f"tick_{name}_over": str(sum(r > 2 for r in ratios)), f"tick_{name}_under": str(sum(r <= 2 for r in ratios)),
                    f"tick_{name}_accuracy_gap": f"{mean_accuracy[0]:+.3f}", f"tick_{name}_accuracy_ratio": f"{mean_accuracy[1]:.2f}",
                    f"tick_{name}_span_ln": f"{spans[0]:.3f}", f"tick_{name}_span_astro": f"{spans[1]:.2f}",
                    f"tick_{name}_best": f"{best:.3f}",
                    f"tick_{name}_averaged": f"{st.fmean(read_extrapolation(e, True) for e in astro):.3f}"})
    rng = np.random.default_rng(20261224)
    ref, astro = (np.array([read_extrapolation(e, True) for e in read_arm(entries, "astro-confirm", v)])
                  for v in ("leaky-layernorm", CONFIRM_SELECTED))
    draws = [arm[rng.integers(0, len(arm), (100_000, len(arm)))].mean(1) for arm in (ref, astro)]
    low, high = np.percentile(draws[0] - draws[1], [2.5, 97.5])
    out.update(read_boot_low=f"{low:.3f}", read_boot_high=f"{high:.3f}")
    return out


# The rhythm study (README, "Rhythm study"): records written by `python -m nglattice.rhythm run`, rhythm.json by `decide`.

def rhythm_arms(entries) -> tuple:
    """(LayerNorm, astrocyte) models that the rule counts; the study names are those of nglattice.rhythm.belongs."""
    return ([e for e in entries if e["variant"] == "leaky-layernorm"],
            [e for e in entries if e["variant"] == "leaky-astro" and e["study"].startswith("astro-rhythm")])


def table_rhythm(entries) -> str:
    ref, astro = rhythm_arms(entries)
    rows = ["| Models | Regulator | Seeds | Single tick | Averaged | ≥ 0.9, single | ≥ 0.9, averaged | "
            "9×9 @4T, single | 9×9 @4T, averaged |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    groups = [("fresh seeds", "original astrocyte", astro), ("all three studies", "LayerNorm", ref)]
    groups += [(title, "LayerNorm", [e for e in ref if e["study"].startswith(study)]) for title, study in
               (("of these, confirmation", "astro-confirm"), ("of these, stage B", "astro-tuning-b"), ("of these, platform check", "platform-t4"))]
    for title, label, arm in groups:
        single, averaged = ([read_extrapolation(e, how) for e in arm] for how in (False, True))
        rows.append(f"| {title} | {label} | {len(arm)} | {fmt(single)} | {fmt(averaged)} | {sum(x >= 0.9 for x in single)} | "
                    f"{sum(x >= 0.9 for x in averaged)} | {fmt(read_at(e, 'larger', 4 * READ_T, False) for e in arm)} | "
                    f"{fmt(read_at(e, 'larger', 4 * READ_T, True) for e in arm)} |")
    return "\n".join(rows)


def rhythm_numbers(entries, recorded: dict) -> dict:
    ref, astro = rhythm_arms(entries)
    out = {"rhy_n_astro": str(recorded["evaluated"]["leaky-astro"])}
    if recorded["verdict"] == "incomplete":
        return out

    def gap(a, b):
        (ma, sa), (mb, sb) = ms(a), ms(b)
        return mb - ma, math.hypot(sa, sb)

    values = [[read_extrapolation(e, True) for e in arm] for arm in (ref, astro)]
    big = [[read_at(e, "larger", 4 * READ_T, True) for e in arm] for arm in (ref, astro)]
    good = [sum(x >= 0.9 for x in arm) for arm in values]
    for (g, pooled), r in ((gap(*values), recorded["primary"]), (gap(*big), recorded["larger"])):
        if abs(g - r["astrocyteMinusLayernorm"]) > 1e-9 or abs(pooled - r["pooledSe"]) > 1e-9:
            raise SystemExit("the rhythm records do not reproduce rhythm.json")
    if good != [recorded["primary"]["atLeast09"][v] for v in ("leaky-layernorm", "leaky-astro")]:
        raise SystemExit("the rhythm records do not reproduce the counts of rhythm.json")
    (g, pooled), (h, big_pooled) = gap(*values), gap(*big)
    for name, k in (("ln", 0), ("astro", 1)):
        m, se = ms(values[k])
        out.update({f"rhy_{name}": f"{m:.3f} ± {se:.3f}", f"rhy_{name}_mean": f"{m:.3f}",
                    f"rhy_count_{name}": f"{good[k]} of {len(values[k])}", f"rhy_big_{name}": f"{ms(big[k])[0]:.3f}",
                    f"rhy_single_{name}": f"{ms([read_extrapolation(e, False) for e in (ref, astro)[k]])[0]:.3f}"})
    ratios = []
    for k in range(READ_WINDOW):
        at = [[st.fmean((read_at(e, "same-in", 4 * READ_T - k, False), read_at(e, "same-long", 2 * READ_T - k, False),
                         read_at(e, "same-long", 4 * READ_T - k, False))) for e in arm] for arm in (ref, astro)]
        d, s = gap(*at)
        ratios.append(d / s)
    settled = sum(map(read_settled, astro))
    minus = lambda x: x.replace("-", "−")  # a typographic minus; tex_cell turns it into $-$
    out.update(rhy_gap=minus(f"{g:+.3f}"), rhy_ratio=minus(f"{g / pooled:.2f}"), rhy_p=fmt_p(recorded["primary"]["fisherP"]),
               rhy_big_ratio=minus(f"{h / big_pooled:.2f}"), rhy_tick_worse=str(sum(r < -2 for r in ratios)),
               rhy_tick_better=str(sum(r > 2 for r in ratios)), rhy_settled=str(settled) if settled else "None")
    # After the verdict, descriptive: the weakest fresh seed, its period, and both criteria without it.
    weakest = min(range(len(astro)), key=lambda k: values[1][k])
    rest = [v for k, v in enumerate(values[1]) if k != weakest]
    periods = sorted(read_period(e) for k, e in enumerate(astro) if k != weakest)
    g, pooled = gap(values[0], rest)
    # How much of the time each answer can be read: long mazes, last 60 ticks, share of ticks that solve half of them.
    share = [st.fmean(x >= 0.5 for x in e["sets"]["same-long"]["single"][-60:]) for e in astro]
    cycle = [astro[weakest]["sets"][k]["averaged"]["21"][q * READ_T - 1] for k, q in (("same-in", 4), ("same-long", 2), ("same-long", 4))]
    out.update(rhy_weak_cycle=f"{st.fmean(cycle):.3f}", rhy_weak_share=f"{100 * share[weakest]:.0f}%",
               rhy_rest_share=f"{100 * st.median(v for k, v in enumerate(share) if k != weakest):.0f}%")
    out.update(rhy_weak=f"{values[1][weakest]:.3f}", rhy_weak_period=f"{read_period(astro[weakest]):.0f}",
               rhy_period_min=f"{periods[0]:.0f}", rhy_period_max=f"{periods[-1]:.0f}", rhy_rest=f"{ms(rest)[0]:.3f} ± {ms(rest)[1]:.3f}",
               rhy_rest_ratio=minus(f"{g / pooled:.2f}"), rhy_rest_count=f"{sum(x >= 0.9 for x in rest)} of {len(rest)}")
    return out


# The wider read-out check (README): records written by `python -m nglattice.readout_wide run`, wide.json by `decide`.

WIDE_BLOCKS = [("pilot, 5×5", "pilot"), ("progressive loss, 5×5", "progressive"), ("replication, 7×7", "h1-7x7"),
               ("reference, 5×5", "dt-recall")]


def load_wide(folder: Path) -> list:
    entries = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(folder).glob("models/*/run-*.json"))]
    return [e for e in entries if e["status"] == "evaluated"]


def wide_extrapolation(entry, averaged: bool) -> float:
    t = entry["ticks"]  # 32 or 64
    return st.fmean((read_at(entry, "same-in", 4 * t, averaged), read_at(entry, "same-long", 2 * t, averaged),
                     read_at(entry, "same-long", 4 * t, averaged)))


def wide_settled(entry) -> bool:
    trace = entry["sets"]["same-in"]["energyPerTick"]
    tail = trace[-(len(trace) // 4):]
    return all(v is not None and v > 0 for v in tail) and math.log10(max(tail) / min(tail)) < 0.1


def table_wide(entries) -> str:
    rows = ["| Models | Network | Seeds | Oscillating | Single tick | Averaged | Gain |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for title, study in WIDE_BLOCKS:
        group = [e for e in entries if e["study"].startswith(study)]
        for v in [*ORDER, *REFERENCE_LABEL]:
            arm = [e for e in group if e["variant"] == v]
            if arm:
                single, averaged = ([wide_extrapolation(e, how) for e in arm] for how in (False, True))
                rows.append(f"| {title} | {LABEL.get(v) or REFERENCE_LABEL[v]} | {len(arm)} | {sum(not wide_settled(e) for e in arm)} | "
                            f"{fmt(single)} | {fmt(averaged)} | {fmt(b - a for a, b in zip(single, averaged))} |")
    return "\n".join(rows)


def wide_numbers(entries, recorded: dict) -> dict:
    lattices = [e for e in entries if not e["study"].startswith("dt-recall")]
    groups = {"osc": ([e for e in lattices if not wide_settled(e)], recorded["rhythm"].get("gain", {}).get("oscillating")),
              "settled": ([e for e in lattices if wide_settled(e)], recorded["rhythm"].get("gain", {}).get("settled")),
              "seven": ([e for e in lattices if e["study"] == "h1-7x7" and e["variant"] == "leaky-astro"], recorded["sevenBySeven"]["gain"]),
              "net": ([e for e in entries if e["variant"] == "dt-recall-w128"], recorded["deepThinking"]["gain"])}
    out = {}
    for name, (group, known) in groups.items():
        single, averaged = ([wide_extrapolation(e, how) for e in group] for how in (False, True))
        gain = [b - a for a, b in zip(single, averaged)]
        if known and (known["n"] != len(gain) or abs(known["mean"] - ms(gain)[0]) > 1e-9 or abs(known["se"] - ms(gain)[1]) > 1e-9):
            raise SystemExit(f"the records do not reproduce wide.json: {name}")
        out[f"wide_{name}_n"] = str(len(group))
        for key, values in (("single", single), ("averaged", averaged), ("gain", gain)):
            out[f"wide_{name}_{key}"] = fmt(values) if values else "not read"
    return out


def figure_readout(entries):
    """(a) Exact-match on long mazes against the read-out tick; (b) extrapolation per model, single tick and averaged."""
    arms = [("astro-confirm", "leaky-layernorm", "LayerNorm (30)", COLOR["leaky-layernorm"]),
            ("astro-confirm", CONFIRM_SELECTED, "tuned astrocyte (30)", COLOR["leaky-astro-tuned"]),
            ("platform-t4", "leaky-astro", "original astrocyte (15)", COLOR["leaky-astro"])]
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.5, 1]}, layout="constrained")
    ticks = range(1, 4 * READ_T + 1)
    for study, v, label, colour in arms:
        arm = read_arm(entries, study, v)
        for averaged in (False, True):
            xs = [t for t in ticks if not averaged or t >= READ_WINDOW]
            left.plot(xs, [st.fmean(read_at(e, "same-long", t, averaged) for e in arm) for t in xs], color=colour,
                      linewidth=2.0 if averaged else 0.9, alpha=1.0 if averaged else 0.75,
                      linestyle="-" if averaged else (0, (4, 1.5)), label=label if averaged else None)
    left.axvline(READ_T, color=MUTED, linewidth=0.8, linestyle=":")
    left.text(READ_T + 1.5, 0.03, "T", fontsize=8, color=MUTED)
    left.set_xticks([32, 64, 96, 128])
    left.set_xlim(0, 129)
    left.set_ylim(-0.02, 1.04)
    left.set_xlabel("read-out tick", fontsize=8)
    left.set_ylabel("exact-match, long mazes", fontsize=8)
    left.set_title("(a) solid: averaged over 14 ticks; dashed: single tick", fontsize=8, color=INK, loc="left")
    left.legend(fontsize=7, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.06))
    rng = np.random.default_rng(0)
    for k, (study, v, label, colour) in enumerate(arms):
        for e in read_arm(entries, study, v):
            jitter = rng.uniform(-0.05, 0.05)
            xs = [1.6 * k + jitter, 1.6 * k + 0.8 + jitter]
            ys = [read_extrapolation(e, False), read_extrapolation(e, True)]
            right.plot(xs, ys, color=colour, linewidth=0.7, alpha=0.45, zorder=2)
            right.scatter(xs, ys, s=11, color=colour, edgecolors="white", linewidths=0.4, zorder=3)
    right.axhline(0.9, color=MUTED, linewidth=0.8, linestyle=":")
    right.set_xticks([1.6 * k + d for k in range(3) for d in (0, 0.8)], ["single", "aver."] * 3, fontsize=7)
    for k, name in enumerate(("LayerNorm", "tuned", "original")):
        right.text(1.6 * k + 0.4, -0.27, name, ha="center", fontsize=7.5, color=INK, clip_on=False)
    right.set_ylim(-0.04, 1.04)
    right.set_ylabel("extrapolation per model", fontsize=8)
    right.set_title("(b)", fontsize=8, color=INK, loc="left")
    for ax in (left, right):
        style(ax)
    right.grid(False, axis="x")
    save(fig, "fig6-readout")


def figure_larger(entries):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    factors = ("T", "2T", "4T", "8T")
    panels = [("(a) Trained on 5×5, tested on 9×9", [
        (("pilot", "damping"), "leaky-layernorm", "-", ""), (("pilot", "damping"), "leaky-astro", "-", ""),
        (("damping",), "leaky-astro-pd", "-", ""), (("progressive",), "leaky-layernorm", "--", ", progressive")]),
        ("(b) Trained on 7×7, tested on 13×13", [
            (("h1-7x7",), "leaky-none", "-", ""), (("h1-7x7",), "leaky-layernorm", "-", ""),
            (("h1-7x7",), "leaky-astro", "-", ""), (("h1-7x7",), "leaky-astro-nodiff", "-", "")])]
    for ax, (title, series) in zip(axes, panels):
        ends, texts = [], []
        for studies, variant, dash, suffix in series:
            group = [e for e in entries if e["study"] in studies and e["variant"] == variant]
            stats = [ms(e["result"]["sets"]["larger"]["exact"][f] for e in group) for f in factors]
            means = [m for m, _ in stats]
            ses = [s for _, s in stats]
            xs = np.arange(len(factors))
            ax.errorbar(xs, means, yerr=ses, color=COLOR[variant], linestyle=dash, linewidth=1.6,
                        marker=MARKER[variant], markersize=5, capsize=2, elinewidth=0.8)
            ends.append(means[-1])
            texts.append(f"{LABEL[variant]}{suffix} (n={len(group)})")
        end_labels(ax, len(factors) - 1 + 0.15, ends, texts, gap=0.045)
        ax.set_xticks(range(len(factors)), ["T", "2T", "4T", "8T"])
        ax.set_xlabel("ticks at read-out (T = training ticks)")
        ax.set_ylim(0, 1)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        style(ax)
    axes[0].set_ylabel("exact-match, larger mazes")
    fig.subplots_adjust(wspace=0.75)
    save(fig, "fig3-larger")


def figure_damping(runs):
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for variant in ("leaky-layernorm", "leaky-astro", "leaky-astro-pd"):
        group = pick(runs, "damping", variant)
        xs = [energy_range(r["final"]["splits"]["in"]["energyPerTick"]) for r in group]
        ys = [dev_extrapolation(r) for r in group]
        ax.scatter(xs, ys, s=30, color=COLOR[variant], marker=MARKER[variant], edgecolors="#fcfcfb", linewidths=0.6,
                   label=LABEL[variant], zorder=3)
    ax.set_xlabel("energy range, ticks 16–128 (decades)")
    ax.set_ylabel("extrapolation (per seed)")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    style(ax)
    save(fig, "fig2-damping")


# -------------------------------------------------------------------------------------------------------- numbers

def numbers(runs, entries) -> dict:
    out = {}
    ln = [heldout_extrapolation(e) for e in entries if e["study"] in ("pilot", "damping") and e["variant"] == "leaky-layernorm"]
    ast = [heldout_extrapolation(e) for e in entries if e["study"] in ("pilot", "damping") and e["variant"] == "leaky-astro"]
    (ml, sl), (ma, sa) = ms(ln), ms(ast)
    pooled = math.hypot(sl, sa)
    out.update(heldout_ln=f"{ml:.3f} ± {sl:.3f}", heldout_astro=f"{ma:.3f} ± {sa:.3f}",
               heldout_gap=f"{ml - ma:+.3f}", heldout_pooled=f"{pooled:.3f}", heldout_ratio=f"{(ml - ma) / pooled:.2f}")
    devs = {(r["_study"], r["_run"]): dev_extrapolation(r) for r in runs}
    diffs = [heldout_extrapolation(e) - devs[(e["study"], e["run"])] for e in entries]
    out.update(dev_heldout_mean=f"{st.fmean(diffs):+.4f}", dev_heldout_max=f"{max(abs(d) for d in diffs):.3f}",
               models=str(len(entries)))
    slow = [e for e in entries if e["variant"] in ("leaky-astro", "leaky-astro-nodiff", "leaky-astro-pd")]
    out.update(slow_models=str(len(slow)), slow_diverged=str(sum(e["result"]["sets"]["larger"]["diverged"] for e in slow)))
    return out


def robustness(entries) -> dict:
    """Post-hoc checks of the confirmatory comparison that do not assume normality (fixed random seed)."""
    pick_arm = lambda v: np.array([heldout_extrapolation(e) for e in entries
                                   if e["study"] in ("pilot", "damping") and e["variant"] == v])
    ln, ast = pick_arm("leaky-layernorm"), pick_arm("leaky-astro")
    rng = np.random.default_rng(20261120)
    boot = np.array([rng.choice(ln, ln.size).mean() - rng.choice(ast, ast.size).mean() for _ in range(20000)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    pooled, observed = np.concatenate([ln, ast]), ln.mean() - ast.mean()
    ranks = np.empty(pooled.size)
    ranks[pooled.argsort(kind="mergesort")] = np.arange(1, pooled.size + 1)
    for value in np.unique(pooled):  # mid-ranks for tied values
        tied = pooled == value
        ranks[tied] = ranks[tied].mean()
    def u_stat(r):
        return r[: ln.size].sum() - ln.size * (ln.size + 1) / 2
    u_obs = u_stat(ranks)
    extreme_mean = extreme_u = 0
    perms = 100000
    for _ in range(perms):
        order = rng.permutation(pooled.size)
        if abs(pooled[order][: ln.size].mean() - pooled[order][ln.size:].mean()) >= abs(observed) - 1e-12:
            extreme_mean += 1
        if abs(u_stat(ranks[order]) - ln.size * ast.size / 2) >= abs(u_obs - ln.size * ast.size / 2) - 1e-9:
            extreme_u += 1
    a, b = int((ln >= 0.9).sum()), int((ast >= 0.9).sum())
    n1, n2 = ln.size, ast.size
    k, n = a + b, n1 + n2
    prob = lambda x: math.comb(n1, x) * math.comb(n2, k - x) / math.comb(n, k)
    p_obs = prob(a)
    fisher = sum(prob(x) for x in range(max(0, k - n2), min(k, n1) + 1) if prob(x) <= p_obs + 1e-12)
    return {"boot_lo": f"{lo:+.3f}", "boot_hi": f"{hi:+.3f}", "perm_p": f"{(extreme_mean + 1) / (perms + 1):.4f}",
            "mw_u": f"{u_obs:.0f}", "mw_p": f"{(extreme_u + 1) / (perms + 1):.4f}", "count_ln": f"{a} of {n1}",
            "count_astro": f"{b} of {n2}", "fisher_p": f"{fisher:.4f}"}


def write_data(runs, entries):
    out = HERE / "data"
    out.mkdir(exist_ok=True)
    with (out / "per-model.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["study", "run", "variant", "seed", "devExtrapolation", "devEnergyRange", "heldoutExtrapolation",
                         "larger@T", "larger@2T", "larger@4T", "larger@8T", "largerDiverged"])
        held = {(e["study"], e["run"]): e for e in entries}
        for r in sorted(runs, key=lambda r: (r["_study"], r["_run"])):
            e = held[(r["_study"], r["_run"])]
            lg = e["result"]["sets"]["larger"]
            writer.writerow([r["_study"], r["_run"], r["variant"], r["seed"], round(dev_extrapolation(r), 6),
                             round(energy_range(r["final"]["splits"]["in"]["energyPerTick"]), 6),
                             round(heldout_extrapolation(e), 6)] + [lg["exact"][h] for h in ("T", "2T", "4T", "8T")]
                            + [lg["diverged"]])


# ----------------------------------------------------------------------------------------------------------- build

def render(draft: Path, values: dict) -> str:
    text = draft.read_text(encoding="utf-8")
    missing = sorted(set(re.findall(r"\{\{(\w+)\}\}", text)) - set(values))
    if missing:
        raise SystemExit(f"draft placeholders without a value: {missing}")
    return re.sub(r"\{\{(\w+)\}\}", lambda m: values[m.group(1)], text)


HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{title}</title><style>
@page {{ size: A4; margin: 20mm 18mm; }}
body {{ font-family: "Times New Roman", Georgia, serif; font-size: 10.5pt; line-height: 1.38; color: #0b0b0b;
       background: #fff; max-width: 175mm; margin: 0 auto; }}
h1 {{ font-size: 16pt; text-align: center; margin: 0 0 4mm; }} h2 {{ font-size: 12pt; margin: 6mm 0 2mm; }}
h3 {{ font-size: 10.5pt; margin: 4mm 0 1mm; }} p {{ text-align: justify; margin: 0 0 2.4mm; }}
table {{ border-collapse: collapse; margin: 2mm auto 4mm; font-size: 8pt; }}
th, td {{ border-top: 0.5pt solid #999; border-bottom: 0.5pt solid #999; padding: 1mm 1.6mm; text-align: center; }}
th {{ border-top: 1pt solid #000; }} img {{ display: block; max-width: 100%; margin: 2mm auto 1mm; }}
em.caption, p.caption {{ font-size: 8.5pt; }} code {{ font-size: 8.5pt; }} .center {{ text-align: center; }}
blockquote {{ margin: 0 8mm; font-size: 9.5pt; color: #333; }}
table, img {{ break-inside: avoid; }} p.caption {{ break-after: avoid; }} h2, h3 {{ break-after: avoid; }}
.keep {{ break-inside: avoid; page-break-inside: avoid; margin: 0 0 3mm; }} figure.keep {{ margin: 2mm 0 3mm; }}
img {{ width: 100%; }} img[src*="fig2"] {{ width: 52%; }}
</style></head><body>{body}</body></html>"""


def build_pdf(html: Path, pdf: Path) -> bool:
    for browser in (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
                    r"C:\Program Files\Google\Chrome\Application\chrome.exe"):
        if Path(browser).exists():
            profile = tempfile.mkdtemp(prefix="paper-pdf-")  # a profile inside the printed folder makes Edge fail
            if pdf.exists():
                pdf.unlink()
            subprocess.run([browser, "--headless=new", "--disable-gpu", f"--user-data-dir={profile}",
                            "--no-pdf-header-footer", f"--print-to-pdf={pdf}", html.resolve().as_uri()],
                           check=False, capture_output=True, timeout=120)
            # The launcher may return before the headless browser has written the file: wait for a stable size.
            last, deadline = -1, time.monotonic() + 90
            while time.monotonic() < deadline:
                size = pdf.stat().st_size if pdf.exists() else -1
                if size > 0 and size == last:
                    break
                last = size
                time.sleep(1.5)
            shutil.rmtree(profile, ignore_errors=True)
            return pdf.exists() and pdf.stat().st_size > 0
    return False


def tex_cell(text: str) -> str:
    out = str(text).replace("τ_min", r"$\tau_{\min}$").replace("±", r"$\pm$").replace("×", r"$\times$")
    out = out.replace("≥", r"$\geq$")
    out = out.replace("τ = 1", r"$\tau = 1$").replace("−", "$-$").replace("%", r"\%")
    return out


def markdown_table_to_tex(table: str, label: str, caption: str, stretch: bool = True) -> str:
    """stretch: scale the table to the line width (wide tables); False keeps a narrow table at its natural size."""
    rows = [r.strip().strip("|").split("|") for r in table.strip().splitlines()]
    header, body = rows[0], rows[2:]
    cols = "l" + "c" * (len(header) - 1)
    lines = [r"\begin{table}[t]", r"\centering", r"\small", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\resizebox{\linewidth}{!}{%" if stretch else "{%", rf"\begin{{tabular}}{{{cols}}}", r"\toprule",
             " & ".join(rf"\textbf{{{tex_cell(h.strip())}}}" for h in header) + r" \\", r"\midrule"]
    lines += [" & ".join(tex_cell(c.strip()) for c in row) + r" \\" for row in body]
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    return "\n".join(lines) + "\n"


NARROW_TABLES = {"table_repro", "table_platform", "table_platform_seeds"}


CAPTIONS = {
    "table_pilot": ("tab:pilot", "Pilot, $5\\times5$ mazes, development sets. Exact-match accuracy, mean $\\pm$ s.e. over "
                    "5 seeds; ``Diverged'' counts runs whose activity energy exceeded $10^6$ at evaluation."),
    "table_7x7": ("tab:7x7", "Replication, $7\\times7$ mazes, development sets, mean $\\pm$ s.e. over 5 seeds."),
    "table_damping": ("tab:damping", "Damping study, $5\\times5$ mazes, development sets, 10 seeds per arm. Energy range "
                      "is $\\log_{10}$ of max/min activity energy over ticks 16--128."),
    "table_progressive": ("tab:progressive", "Progressive-loss add-on, $5\\times5$ mazes, development sets, 5 seeds per arm."),
    "table_heldout": ("tab:heldout", "Held-out evaluation. Extrapolation on reserved-seed mazes of the training size; "
                      "exact-match on larger mazes ($9\\times9$ for $5\\times5$ models, $13\\times13$ for $7\\times7$ "
                      "models) at 4T and 8T; runs whose activity diverged on the larger mazes."),
    "table_reference": ("tab:reference", r"Reference network: the Deep Thinking recall architecture of "
                        r"\citet{bansal2022endtoend} trained on our task with the same budget and progressive loss as the "
                        r"lattice arms of the add-on ($5\times5$ mazes, $T=32$, 10{,}000 steps, $\alpha=0.01$), with the "
                        r"optimizer of their code. Development and held-out sets as in Tables~\ref{tab:progressive} and "
                        r"\ref{tab:heldout}; mean $\pm$ s.e. over seeds; ``Diverged'' counts runs whose training or "
                        r"evaluation diverged."),
    "table_tuning": ("tab:tuning", r"Tuning study, $5\times5$ mazes, naive training, NVIDIA T4. Stage A (2 seeds per "
                     r"setting) selects on development extrapolation; its held-out columns use the sets of "
                     r"Table~\ref{tab:heldout}. Stage B (15 fresh seeds per arm) is evaluated on a fresh held-out "
                     r"family generated for this study. Mean $\pm$ s.e. over seeds; ``Seeds $\geq$ 0.9'' counts held-out "
                     r"extrapolation; ``Diverged'' counts runs that diverged in training or on the larger mazes."),
    "table_repro": ("tab:repro", r"Reproduction check: the selected astrocyte's stage B seeds from the first and the "
                    r"third job (B1, B3) trained again together on one new machine from the unchanged code and "
                    r"configuration. Held-out extrapolation on the fresh family of Table~\ref{tab:tuning}, for the stage B "
                    r"run and the rerun of each seed."),
    "table_platform": ("tab:platform", r"Platform check: the naive models of the held-out comparison "
                       r"(Table~\ref{tab:heldout}) retrained on NVIDIA T4s with their MI300X seeds, data and initial "
                       r"weights. Held-out extrapolation on the sets of Table~\ref{tab:heldout}, mean $\pm$ s.e. over the "
                       r"valid pairs; the difference is MI300X minus T4, with the paired s.e. ``Abs.\ diff.'' is the "
                       r"mean over seeds of the absolute difference, and the last column counts the seeds at or above "
                       r"0.9 on the MI300X and on the T4."),
    "table_confirm": ("tab:confirm", r"Confirmation at 30 seeds per arm: the tuned astrocyte ($\tau_{\min} = 2$, "
                      r"$2\times4\times4$) against LayerNorm, trained as in stage B on NVIDIA T4s with fresh seeds and "
                      r"evaluated on a fresh held-out family. Mean $\pm$ s.e. over the preserved seeds; ``Seeds $\geq$ 0.9'' "
                      r"and ``Seeds $<$ 0.5'' count held-out extrapolation. The last two rows pool these seeds with the 15 "
                      r"per arm of stage B (Table~\ref{tab:tuning}); the two held-out families differ, so the pool is "
                      r"descriptive."),
    "table_rhythm": ("tab:rhythm", r"The rhythm check: the original astrocyte on fresh seeds against the 60 LayerNorm models "
                     r"trained on T4s for three earlier studies, all on another fresh family of mazes. Columns as in "
                     r"Table~\ref{tab:readout}. The rule covers the averaged columns of the first two rows; the rest is "
                     r"descriptive."),
    "table_wide": ("tab:wide", r"Wider read-out check: every trained model of the project that had not been read averaged before, on "
                   r"fresh mazes. Extrapolation at the single tick and averaged over the 14 ticks up to it, and the mean gain per "
                   r"model; mean $\pm$ s.e. over seeds. ``Oscillating'' counts the models whose energy varies by 0.1 decades or more "
                   r"over the last quarter of the ticks. The rule covers the oscillating against the settled lattices, the "
                   r"original astrocyte on $7\times7$ mazes and the reference network of width 128; the rest is descriptive."),
    "table_readout": ("tab:readout", r"The same models read in two ways, on the fresh mazes of the read-out check. "
                      r"Extrapolation read at the single tick and from the output probability "
                      r"averaged over the 14 ticks up to that tick; exact-match on $9\times9$ mazes at 4T. Mean $\pm$ s.e. "
                      r"over seeds. The rule covers the first two rows; the others are descriptive. The "
                      r"confirmation, stage B and the platform check trained on NVIDIA T4s, the damping study on an MI300X."),
    "table_platform_seeds": ("tab:platform-seeds", r"Platform check per seed: held-out extrapolation of each MI300X "
                             r"model and of its T4 rerun (same seed, data and initial weights)."),
}


def write_latex(values: dict):
    out = HERE / "tmlr" / "generated"
    out.mkdir(parents=True, exist_ok=True)
    for key, (label, caption) in CAPTIONS.items():
        if key not in values:  # e.g. the reference table when --reference is not given
            continue
        tex = markdown_table_to_tex(values[key], label, caption, stretch=key not in NARROW_TABLES)
        (out / f"{key.removeprefix('table_')}.tex").write_text(tex, encoding="utf-8", newline="\n")
    macros = []
    for key, value in values.items():
        if key.startswith("table_"):
            continue
        name = "num" + "".join(part.capitalize() for part in key.split("_"))
        macros.append(rf"\newcommand{{\{name}}}{{{tex_cell(value)}}}")
    (out / "numbers.tex").write_text("% generated by paper/build.py from the run records; do not edit\n"
                                     + "\n".join(macros) + "\n", encoding="utf-8", newline="\n")


def main(argv=None) -> int:
    import markdown

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--heldout", type=Path, nargs="+", required=True)
    parser.add_argument("--reference", type=Path, default=None,
                        help="folder of unpacked Colab fit archives of the Deep Thinking reference study")
    parser.add_argument("--tuning-a", type=Path, default=None,
                        help="folder of unpacked stage A fit archives of the tuning study, with selection.json")
    parser.add_argument("--tuning-b", type=Path, default=None,
                        help="folder of unpacked stage B fit archives of the tuning study, with decision.json")
    parser.add_argument("--tuning-repro", type=Path, default=None,
                        help="folder of unpacked reruns of the reproduction check, with reproduction.json")
    parser.add_argument("--platform", type=Path, default=None,
                        help="folder of unpacked reruns of the platform check, with platform.json")
    parser.add_argument("--confirm", type=Path, default=None,
                        help="folder of unpacked fits of the confirmation at 30 seeds per arm, with confirmation.json")
    parser.add_argument("--readout", type=Path, nargs="+", default=None,
                        help="result folders of the read-out check (main part first, with readout.json)")
    parser.add_argument("--rhythm", type=Path, default=None, help="result folder of the rhythm study, with rhythm.json")
    parser.add_argument("--wide", type=Path, default=None, help="result folder of the wider read-out check, with wide.json")
    parser.add_argument("--no-pdf", action="store_true")
    args = parser.parse_args(argv)
    runs = load_runs(args.packet)
    entries = load_heldout(args.heldout)
    if len(runs) != 105 or len(entries) != 105:
        raise SystemExit(f"expected 105 runs and 105 held-out records, got {len(runs)} and {len(entries)}")
    figure_energy(runs)
    figure_seeds(entries)
    figure_larger(entries)
    figure_damping(runs)
    write_data(runs, entries)
    values = numbers(runs, entries)
    values.update(robustness(entries))
    values.update(table_pilot=table_exact(runs, "pilot"), table_7x7=table_exact(runs, "h1-7x7"),
                  table_damping=table_arms(runs, "damping"), table_progressive=table_arms(runs, "progressive"),
                  table_heldout=table_heldout(entries))
    if args.reference:
        reference = load_reference(args.reference)
        values["table_reference"] = table_reference(runs, entries, reference)
        values.update(reference_numbers(runs, entries, reference))
    if args.tuning_a and args.tuning_b:
        stage_a, stage_b = load_tuning(args.tuning_a), load_tuning(args.tuning_b)
        selection = json.loads((args.tuning_a / "selection.json").read_text(encoding="utf-8"))
        decision = json.loads((args.tuning_b / "decision.json").read_text(encoding="utf-8"))
        if decision["selected"] != selection["selected"]:
            raise SystemExit("stage B did not test the configuration stage A selected")
        values["table_tuning"] = table_tuning(stage_a, stage_b, selection["selected"])
        values.update(tuning_numbers(stage_a, stage_b, decision))
        if args.tuning_repro:
            reruns = load_tuning(args.tuning_repro)
            reproduction = json.loads((args.tuning_repro / "reproduction.json").read_text(encoding="utf-8"))
            if reproduction["selected"] != selection["selected"]:
                raise SystemExit("the reproduction check did not rerun the selected configuration")
            values["table_repro"] = table_repro(stage_b, reruns)
            values.update(repro_numbers(stage_b, reruns, reproduction))
    if args.platform:
        reruns = load_tuning(args.platform)
        platform = json.loads((args.platform / "platform.json").read_text(encoding="utf-8"))
        values["table_platform"] = table_platform(entries, reruns, platform)
        values["table_platform_seeds"] = table_platform_seeds(entries, reruns, platform)
        values.update(platform_numbers(entries, reruns, platform))
    if args.confirm:
        fits = load_confirm(args.confirm)
        confirmation = json.loads((args.confirm / "confirmation.json").read_text(encoding="utf-8"))
        stage_b = load_tuning(args.tuning_b) if args.tuning_b else None
        figure_confirm(fits, stage_b)
        values["table_confirm"] = table_confirm(fits, stage_b)
        values.update(confirm_numbers(fits, stage_b, confirmation))
    if args.readout:
        entries_by_tick = [e for folder in args.readout for e in load_readout(folder)]
        recorded = json.loads((args.readout[0] / "readout.json").read_text(encoding="utf-8"))
        figure_readout(entries_by_tick)
        values["table_readout"] = table_readout(entries_by_tick)
        values.update(readout_numbers(entries_by_tick, recorded))
        values.update(tick_numbers(entries_by_tick))
    if args.rhythm:
        recorded = json.loads((args.rhythm / "rhythm.json").read_text(encoding="utf-8"))
        entries_rhythm = load_readout(args.rhythm)
        values.update(rhythm_numbers(entries_rhythm, recorded))
        if recorded["verdict"] != "incomplete":
            values["table_rhythm"] = table_rhythm(entries_rhythm)
    if args.wide:
        entries_wide = load_wide(args.wide)
        values["table_wide"] = table_wide(entries_wide)
        values.update(wide_numbers(entries_wide, json.loads((args.wide / "wide.json").read_text(encoding="utf-8"))))
    write_latex(values)
    if not (HERE / "draft.md").exists():  # the supplement carries the LaTeX inputs only, not the superseded draft
        print(json.dumps({k: v for k, v in values.items() if not k.startswith("table_")}, indent=1))
        print("tables, numbers and figures written; no draft.md, so no HTML or PDF draft")
        return 0
    out = HERE / "build"
    out.mkdir(exist_ok=True)
    text = render(HERE / "draft.md", values)
    (out / "paper.md").write_text(text, encoding="utf-8")
    body = markdown.markdown(text.replace("](figures/", "](../figures/"), extensions=["tables"])
    # Keep every figure with its caption and every table with the caption above it on one page.
    body = re.sub(r"<p>(<img [^>]*>)</p>\s*(<p class=\"caption\">.*?</p>)", r'<figure class="keep">\1\2</figure>', body,
                  flags=re.S)
    body = re.sub(r"(<p class=\"caption\">(?:(?!</p>).)*Table(?:(?!</p>).)*</p>)\s*(<table>.*?</table>)",
                  r'<div class="keep">\1\2</div>', body, flags=re.S)
    title = re.search(r"^# (.+)$", text, re.M).group(1)
    html = out / "paper.html"
    html.write_text(HTML.format(title=title, body=body), encoding="utf-8")
    print(json.dumps({k: v for k, v in values.items() if not k.startswith("table_")}, indent=1))
    if not args.no_pdf:
        print("pdf:", build_pdf(html, out / "paper.pdf"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
