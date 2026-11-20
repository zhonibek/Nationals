# Paper outline (draft 0, 2026-11-18)

Superseded by `draft.md` (draft 1, 2026-11-20): the text, numbers and figures there are generated from the run records by `build.py`; this outline is kept as the planning record.

Working title: **Slow astrocyte-like homeostasis does not replace normalization
in a 3D recurrent lattice: four preregistered experiments**

Type: negative result with preregistered decision rules. Target: a workshop
that takes careful negative results (to be checked for 2027 dates), then
arXiv. Every number below comes from the run records under
`runs/droplet-2026-11-13` and `runs/colab-heldout`; nothing is quoted from
memory.

## Claim, in one paragraph

A recurrent lattice whose cells talk to all 26 neighbours in three dimensions
needs something to keep its activity bounded when it is run for longer than it
was trained. We replaced per-cell LayerNorm with slow, territorial,
astrocyte-like gain control and tested it on a maze-path task built to reward
"thinking longer". Under a rule fixed before any run, the astrocytes kept the
lattice stable but did not extrapolate better than LayerNorm; a replication on
larger mazes, a test of the obvious mechanism (the slow loop oscillates, so we
damped it) and training with the progressive loss of Bansal et al. (2022) did
not change that. A held-out evaluation of all 105 trained models on
reserved-seed mazes, fixed before it ran, confirmed the main comparison
(LayerNorm − astrocyte = +0.225, 2.75 pooled s.e., 15 seeds per arm); on
larger mazes no regulator extrapolates well, astrocytes never diverge, and
on the 7×7 task the unregulated lattice is best.

## Contributions

1. A 3D lattice with glia-like territorial homeostasis living in the same grid
   (model and code).
2. Four experiments with rules fixed before their runs: pilot (H1), 7×7
   replication, damping study (mechanism), held-out evaluation; one descriptive
   add-on (progressive loss).
3. A mechanism check: damping removed the oscillation (2.44 → 0.48 decades of
   energy range) without improving extrapolation.
4. Two cautions for the field: the instability a regulator is meant to fix
   disappeared on the larger task, and seed outcomes are bimodal, so means with
   standard errors over 5–10 seeds summarize them poorly.

## Sections

1. **Introduction.** Glia in machine learning (from the review); recurrent
   "thinking longer" models and their failure when iterated past training
   (Schwarzschild et al. 2021; Bansal et al. 2022); the question; summary of
   the four results; what a negative result here does and does not mean.
2. **Related work.** Astrocyte models in ANNs (see review document: PNAS 2023,
   RMAAT, AGMP, arXiv 2511.03993); normalization in recurrent and looped
   networks; Deep Thinking and overthinking; homeostasis and delayed negative
   feedback (Harnack et al. 2015); 3D/lattice recurrent networks (fGRU, Grid
   LSTM, NeuCube); divisive normalization (Butkus et al. 2026).
3. **Model.** Lattice, leaky and GRU cells, the three regulators, astrocyte
   equations, parameter counts (astro 28,149; damped 28,150).
4. **Task and protocol.** Maze generator, splits, `T`, evaluation sets,
   training (10,000 / 12,000 steps, batch 64, AdamW 1e-3, clip 1.0), seeds,
   hardware (MI300X for training, T4 for the held-out evaluation).
5. **Preregistration.** The three rules verbatim with their commit hashes and
   times; the seed ledger; what was changed before launch and why (60 → 30
   concurrent runs after MIOpen failures; 7×7 replanned to 5 seeds).
6. **Results.**
   - 6.1 Pilot (Table 1): no-go. Astrocytes 0.675 / 0.588 vs LayerNorm 0.924 /
     0.842 on in@4T / long@4T; unregulated 4 of 5 diverged.
   - 6.2 7×7 replication (Table 2): no-go; nothing diverged, including the
     unregulated lattice, which matched LayerNorm.
   - 6.3 Damping study (Table 3, Fig. 2): `mechanism-not-supported`.
   - 6.4 Progressive loss (Table 4): every arm improves, order unchanged.
   - 6.5 Held-out and larger mazes (Table 5, Fig. 3): `confirmed`, +0.225
     (2.75 pooled s.e.); held-out equals development within 0.03 per model;
     size extrapolation weak for all (best 0.654 at 8T on 9×9, LayerNorm +
     progressive loss); 0 of 50 slow-astrocyte models diverge.
7. **Analysis.** Energy traces (Fig. 1: oscillation period ~14 ticks); the
   linearized control view (period and damping ratio) and why it did not
   predict accuracy; bimodal seeds (Fig. 4: per-seed strip plot); learned τ
   in the damped arm (post hoc, one sample).
8. **Limitations.** One task family; 5–15 seeds per arm (power: ~0.32
   detectable gain); development evaluation sets reused across the first
   three experiments (addressed by 6.5 for the trained models only); the
   astrocyte is one design among many; no tuning of α for the progressive
   loss.
9. **Conclusion.** What would have to change for glia-like regulation to earn
   its place: a task where normalization is unavailable or harmful, or
   regulation of plasticity rather than activity (H3).

## Figures and tables to build

| Item | Source | Status |
| --- | --- | --- |
| Fig. 1 energy per tick, pilot medians | `pilot/report/energy.svg` (fixed) | exists |
| Fig. 2 energy per tick, damping arms | `damping/report/energy.svg` | exists, check |
| Fig. 3 larger-maze accuracy vs ticks | held-out results | to build |
| Fig. 4 per-seed extrapolation strip plot, all studies | run records | to build |
| Tables 1–4 | READMEs (recomputed independently) | exist |
| Table 5 held-out | README, `runs/colab-heldout/results/merged` | exists |

## Open items before submission

- Choose the venue and check its format and dates.
- Decide whether to add seeds for the primary comparison (needs compute).
- Re-read every cited paper that is currently "abstract only" or "from
  search results" before citing it as anything more.
- Preserve the archives in the approved private Drive folder (pending: no
  Drive connector in this session).
