# Author's guide to the paper: what was done and how to defend it

*For preparing the TMLR submission. Paper: "When the Answer Oscillates: A Single Read-out Tick Overstates the Gap between Astrocyte-like Gain Control and LayerNorm in a Recurrent Lattice" (`paper/tmlr/main.pdf`). Every number below comes from the paper's tables, which are built from the run records.*

## 1. The point in one paragraph

We built a three-dimensional recurrent lattice: stacked layers of cells, each cell receiving signals from its 26 neighbours at every tick. Run longer than in training, its activity can grow without bound; the usual remedy is normalization (LayerNorm). We asked whether astrocyte-like regulation can replace it: one slow unit per territory of cells. **Read at a single tick, the answer is no:** in every predeclared comparison the astrocyte is not better than LayerNorm, and in the largest check (30 fresh seeds per arm) it is clearly worse, 0.536 against 0.891, a gap of 5.83 s.e. where the bar is 2. **But the astrocyte's answer oscillates with its activity:** it is right at some ticks of the cycle and wrong at others. When we read the same 60 models from the output averaged over 14 ticks (about one cycle), the gap fell from 0.350 to 0.126, or 1.97 s.e., just under the bar; 22 and 20 of 30 seeds reach 0.9. The paper's conclusion: **the tuned astrocyte is worse at a fixed tick and was not shown to be worse once the answer is averaged over a cycle.** This does not prove that the two are equal. The lesson for others: a recurrent network that does not settle should not be scored at one step.

*How to read 5.1–5.9 below.* They describe the experiments read at single ticks. Their numbers and verdicts are right and have not changed; 5.10 explains what they were actually measuring.

## 2. Glossary

| Term | Meaning in the paper |
| --- | --- |
| Lattice | Network state: 6 layers of H×W cells, 32 numbers per cell. One 3×3×3 convolution links each cell to its 26 neighbours |
| Tick | One update of all cells. Input enters the bottom layer every tick; the answer is read from the top |
| T | Ticks used in training: 32 for 5×5 mazes, 64 for 7×7. "4T" means four times longer |
| Regulator | What sets the gain g: none, LayerNorm or astrocytes |
| Astrocyte (in the model) | A slow state s per territory of 2×4×4 cells: tracks the mean activity energy and lowers g when it is above target; neighbouring territories are coupled by diffusion |
| τ (tau) | The astrocyte's time constant: larger means slower (τ ≥ 4 here) |
| Damping | A fast correction added to the slow astrocyte to remove its oscillation (in effect a derivative term) |
| Exact-match | A maze counts as solved only if **every** cell of the answer is right |
| in / long | Paths no longer than in training / longer, up to twice |
| Extrapolation | Mean exact-match over in@4T, long@2T and long@4T: the main measure of "thinking longer" |
| Seed | The random seed of one training run; different seeds are independent repeats |
| s.e., pooled s.e. | Standard error of a mean; for a difference of two means, √(se₁² + se₂²) |
| Naive training | Ordinary training without the progressive loss |
| Progressive loss | The method of Bansal et al. (2022): some ticks run without gradients so the network learns to continue from any point |
| Held-out sets | Fresh mazes from a seed range reserved in advance and never used before |
| Predeclared | The decision rule was written and committed **before** the experiment ran |

## 3. The model in plain words

At every tick a cell mixes, half and half, its previous activity with a new value: ReLU of its neighbours' signals plus the input, multiplied by the gain g. Without a regulator g = 1, and nothing stops the activity from growing.

- **LayerNorm** normalizes the 32 numbers of each cell at every tick to zero mean and unit spread: fast, per-cell normalization.
- **The astrocyte** computes the mean energy (mean squared activity) of its territory and updates its estimate slowly, with time constant τ. If the energy is above the target ρ, the gain g = exp(−κ(s₀ − log ρ)) goes down. Four more learned channels fine-tune g, and neighbouring territories exchange state by diffusion (a stand-in for calcium waves).

**Why the slow loop rings.** This is classical control: a lagged regulator acting on a plant that accumulates error. The loop is second order, with period ≈ 2π√(τ/(bκ)) and damping ratio 1/(2√(bκτ)): the slower the regulator, the weaker the damping. The damping term raises the damping ratio without moving the equilibrium. This is a sketch, not an exact model of the trained network, and the paper says so.

**A subtlety a reviewer may raise.** In Harnack et al. (2015) oscillations appear when homeostasis is **too fast**, and slowing it removes them. In our lattice the slow regulator oscillated, while the fast one (τ = 1) failed differently: activity grew. The paper states this difference.

## 4. The task

A perfect maze (exactly one path between any two rooms), a start and a goal: mark every cell on the shortest path. A path of length L needs about L ticks, so ticks are "time to think". A good network should do no worse when given more ticks or longer paths. The task comes from the "Deep Thinking" papers (Schwarzschild et al., 2021; Bansal et al., 2022), so it is an established benchmark, not one we made up.

## 5. The experiments in order

**5.1 Pilot** (5×5, 6 variants × 5 seeds). Rule: astrocytes pass if they diverge no more often than LayerNorm, are at most 0.02 below it at the training length, and beat it by more than one s.e. in at least one extrapolation cell.
Result: astrocytes prevented divergence (4 of 5 unregulated runs diverged) but extrapolated worse: in@4T 0.675 against 0.924, long@4T 0.588 against 0.842 (a gap of 1.07–1.24 s.e.). **Negative.**

**5.2 Replication on 7×7** (T = 64, 12,000 steps). Negative again: differences of −0.032, −0.096 and +0.007 (−1.13, −0.77 and +0.15 s.e.); the rule asked for a lead of more than 1 s.e. on at least one. Unexpectedly, **the unregulated lattice never diverged** and extrapolated as well as LayerNorm: the problem a regulator is meant to solve disappeared on this task. Why was not tested (maze size, T and training length all differ).

**5.3 Mechanism: damping** (10 seeds per arm). Hypothesis: astrocytes do worse because they oscillate (period about 14 ticks, energy swinging over two decades, and the training read-out sits near a peak). Rule P0–P3 written in advance.
Result: damping removed the oscillation (energy range 2.44 → 0.48 decades) but extrapolation **did not improve**: 0.664 → 0.525, against 0.881 for LayerNorm. **The mechanism was not supported.** Figure 3 shows why: smooth energy does not guarantee extrapolation.

**5.4 Progressive loss** (descriptive, 5 seeds each). Every arm improved (LayerNorm 0.976, astrocytes 0.788, damped 0.618); the order did not change.

**5.5 Held-out evaluation.** All 105 trained models re-evaluated, without retraining, on fresh mazes. Rule: LayerNorm above slow astrocytes by more than 2 s.e. (15 seeds each: 5 from the pilot, 10 from the damping study).
Result: **0.885 ± 0.063 against 0.660 ± 0.053, a difference of 0.225 = 2.75 s.e. — confirmed.** The held-out sets gave the same numbers as the development sets (+0.0004 on average, at most 0.029 per model). Retrained on NVIDIA T4s with the same seeds, the gap was 0.163 = 1.88 s.e.: the same direction, but below the bar (5.8). The tuned astrocyte was later tested on 30 fresh seeds (5.9).

**Robustness checks** (chosen after the result and labelled so in the paper): bootstrap interval for the difference +0.059 to +0.369; permutation test p = 0.0098; Mann–Whitney p = 0.0011; seeds with extrapolation ≥ 0.9: 12 of 15 for LayerNorm against 2 of 15 for astrocytes (Fisher p = 0.0007). The conclusion does not depend on how it is computed.

**Larger mazes.** Trained on 5×5, every model does poorly on 9×9 mazes: the best is 0.654 (LayerNorm with the progressive loss). None of the 50 slow-astrocyte models diverged; 5 of 5 unregulated and 4 of 5 τ = 1 pilot models did. On 7×7 → 13×13 the order of the 5×5 task is reversed: the unregulated lattice (0.804 at 4T, 0.812 at 8T) and the slow astrocyte (0.821 and 0.768) both score above LayerNorm (0.679 and 0.683). No rule covered this comparison, and with 5 seeds it is not resolved; the paper says so openly (Section 5.3).

**5.6 Reference: the Deep Thinking network on our mazes** (descriptive; Appendix D and Table 15). The recall network of Bansal et al. (2022) was trained on our task with the budget of experiment 5.4 and the optimizer of their code. At width 128 (783,432 weights, 4 preserved seeds) it extrapolates to 0.805 ± 0.026, 0.802 on the held-out sets and 0.236 on 9×9 mazes at 8T. That is below the lattice with LayerNorm (0.976 and 0.654) and about level with the slow astrocyte (0.788). At width 20, with as many weights as the lattice, it does not even learn the training mazes (in@T 0.13). Three of the 12 fits were lost with the free Colab runtime; they are recorded in the log, and their seeds are never reused.

**5.7 Tuning the astrocyte** (Section 5.4 and Table 5). This answers the expected objection that the astrocyte was never tuned. Every rule was written in the log (README, section "Astrocyte tuning study") before the first run.

- **Stage A: selection.** Six variants: τ_min ∈ {2, 4, 8} and a territory of 1×2×2 or 2×4×4, 2 seeds each, naive training on the T4. The criterion is the mean extrapolation on the development sets.
  - The selected variant is `t2-244` (τ_min = 2, territory 2×4×4): 0.414 ± 0.179, from seeds of 0.592 and 0.235.
  - Next come the published configuration `t4-244` (0.335) and `t4-122` (0.325); the worst is `t2-122` (0.023).
  - The selection is noisy: with 2 seeds the spread within a variant is as large as the differences between variants. That is why the choice was tested again.
- **Stage B: confirmation.** `t2-244` against LayerNorm, 15 fresh seeds each, evaluated on a family of held-out mazes not used before. All 30 fits were preserved.
- **The predeclared verdict: "gap remains".**
  - LayerNorm 0.887 ± 0.046, tuned astrocyte 0.571 ± 0.099.
  - A difference of 0.317, which is 2.91 pooled s.e. against a threshold of 2.
  - Seeds with extrapolation ≥ 0.9: 11 of 15 against 4 of 15 (Fisher p = 0.027).
  - Both arms learned the training mazes (in@T about 1.0), and no run diverged.
- **What changed in the paper, as fixed in advance.** The limitation "never tuned" became "tuned over τ_min and territory". Section 5.4 and Table 5 were added, and the title now counts five experiments.
- **An important caution, found after the verdict (it is in the paper).** Stage B ran as three Kaggle jobs of 10 fits, each on its own machine. The astrocyte's results clustered by job.
  - The astrocyte's job means were 0.90, 0.62 and 0.19 (Kruskal–Wallis test, p = 0.013), and LayerNorm's 0.84, 0.86 and 0.96 (p = 0.17). Both tests were chosen after the data were seen.
  - Without the third job the gap would be 0.09 (0.8 s.e.), that is, "not resolved".
  - The code, library versions, driver and GPU model were the same in every job. But cuDNN chooses its kernels anew in each run, so the arithmetic may have differed between machines. The stage B records alone cannot tell seed chance from a machine effect.
- **The reproduction check (Table 11).** Its rule was written in the log after the verdict but before any rerun (README, "Reproduction check"). The analysis code and the paper text for each reading were committed before the results were read.
  - The astrocyte's five seeds of job 1 and five seeds of job 3 were trained again together on one new Kaggle machine, with the same code and configuration.
  - The rule: if the difference D between the two groups exceeds 2 pooled s.e., the clustering "follows the seed"; otherwise it does not.
  - Result: **follows the seed**. Job-1 seeds 0.841 ± 0.087, job-3 seeds 0.118 ± 0.062. D = 0.722, or 6.76 s.e. (0.712 originally).
  - So the clustering came from which seeds fell in which job, not from the machines. The stage B verdict rests largely on five seeds that did poorly: seed variance of the astrocyte arm. That is why the check on 30 fresh seeds was needed (5.9).
  - Also reported: training is not bitwise repeatable. No rerun matched its original exactly, and a seed's value moved by 0.077 on average (at most 0.262, fit 20: 0.611 → 0.349). No seed crossed 0.9, and one crossed 0.5.
  - The reruns do not enter the verdict.
- **One question left open here.** On the T4 LayerNorm matched the MI300X (0.887 and 0.885), while the original astrocyte scored 0.331 in stage A (2 seeds) against 0.660 on the MI300X. The reproduction check compared machines with the same GPU and could not answer this. The platform check (5.8) did: it was chance across runs, not the platform.
- **How it ran.** Fit 0 ran on Colab and the other 41 on free T4s on Kaggle. Every archive was checked by hash and copied to Google Drive (58 files there, plus 13 for the reruns in a subfolder, all checked). Fit 0 was first recorded as lost; then its archive turned up on Drive. The rule for that case was written before the archive was opened.

**5.8 The platform check: the held-out comparison on the T4** (Section 5.3 and Tables 12 and 13). Every rule was written in the log (README, "Platform check") before the first of its runs.

- **Why.** The pilot, the replication, the damping study and the progressive add-on trained on an AMD MI300X; the tuning study, the reference network and the reproduction check on NVIDIA T4s. The original astrocyte setting scored 0.331 on the T4 (2 seeds) against 0.660 on the MI300X. Does the T4 lower the astrocyte, and more than LayerNorm?
- **The design: pairs.** The 30 naive models of the held-out comparison (15 astrocyte, 15 LayerNorm seeds) were each retrained once on Kaggle T4s with the same seed. The trainer draws the mazes and the initial weights on the CPU from the seed, so a pair differs only in the GPU, its kernels and the PyTorch build. All 30 pairs were valid: their first training step agreed to within 2·10⁻⁷ in the loss and 4·10⁻⁵ in the gradient norm.
- **The rules.** d = MI300X − T4 for each seed. Q1: a regulator is "T4-lower" if mean d > 2 paired s.e., "T4-higher" if below −2, otherwise "no difference". Q2: the astrocyte is "more affected" if its mean d exceeds LayerNorm's by more than 2 s.e. Q3: the held-out verdict "replicates" if, on the T4 reruns alone, LayerNorm beats the astrocyte by more than 2 pooled s.e.
- **Result.**
  - Q1: **no difference** for either. Astrocyte: MI300X 0.660, T4 0.710, d = −0.050 ± 0.078. LayerNorm: 0.885 and 0.873, d = +0.011 ± 0.078.
  - Q2: **not shown** (−0.062 ± 0.110).
  - Q3: **not replicated**. On the T4, LayerNorm − astrocyte = 0.163, or 1.88 pooled s.e. (2.75 on the MI300X with the same seeds).
- **What it means.**
  - The stage A value of 0.331 was chance across runs, not the platform: the 2-s.e. interval of the astrocyte's shift ends at +0.106, far short of the 0.33 that a platform effect would need. The old sentence on an "unexplained platform difference" left the paper. The limitation now gives the measured bound: −0.050 ± 0.078 (MI300X minus T4).
  - Means are stable, single runs are not. A seed's result changed by 0.27 (astrocyte) and 0.17 (LayerNorm) on average between platforms: 2–3.5 times the 0.077 between two T4 machines. 7 of 15 astrocyte seeds and 6 of 15 LayerNorm seeds crossed 0.9. Tiny arithmetic differences grow over 10,000 steps into different outcomes. This is a known property of training, and the paper cites it (Summers & Dinneen 2021; Zhuang et al. 2022; paragraph "Run-to-run variation" in Section 2).
  - The main verdict keeps its direction but loses its margin on the second platform. The paper says so in the abstract, the introduction, Section 5.3, the limitations and the conclusion.
  - The miss is weak evidence either way. If the MI300X gap were the true one, a comparison with the T4's standard error would pass the bar only about 72% of the time (normal approximation, computed after the result, and the paper labels it so).
- **How it ran.** Three Kaggle jobs of 10 fits (P1–P3, 2026-12-01/02), each checked blind and copied to Drive (subfolder `platform-check-2026-12-01`, 41 files, all checked). The numbers were read only after all 30 reruns were in.

**5.9 The main check: 30 fresh seeds per arm** (Section 5.5, Table 6, Figure 6). The rules were written in the log on 2026-12-13, before the first run (README, "Confirmation at 30 seeds per arm").

- **Why.** Every earlier conclusion rested on at most 15 seeds per arm. The tuning verdict depended on five seeds that did poorly, and the T4 rerun missed the bar. An outside review before submission asked whether the gap would hold with more seeds.
- **The design.** The tuned astrocyte (`t2-244`) against LayerNorm, 30 fresh seeds each, 60 fits on free T4s. Training code and settings are those of stage B. Evaluation uses a fresh family of mazes that no model had seen.
- **The rule: two criteria, and "confirmed" needs both.**
  - Means: the gap exceeds 2 pooled s.e.
  - Counts: the numbers of seeds with extrapolation ≥ 0.9 differ by Fisher's exact test, p < 0.05. This criterion was added because a mean describes outcomes that split into "learned it" and "did not" poorly.
- **Result: confirmed on both criteria.**

| | LayerNorm | Tuned astrocyte |
| --- | --- | --- |
| Extrapolation, mean ± s.e. | 0.891 ± 0.029 | 0.536 ± 0.053 |
| Median | 0.967 | 0.570 |
| Seeds ≥ 0.9 | 21 of 30 | 3 of 30 |
| Seeds from 0.5 to 0.9 | 8 | 14 |
| Seeds < 0.5 | 1 | 13 |
| Training mazes, in@T | 0.994 | 0.992 |
| 9×9 mazes, 8T | 0.568 ± 0.041 | 0.312 ± 0.051 |

- **The gap** is 0.354, or 5.83 pooled s.e.; Fisher p ≈ 0.000003. Mann–Whitney: U = 779 of 900, p ≈ 0.000001.
- **What it means.**
  - Both arms solve the training mazes almost equally well. The difference appears when the network has to think longer or follow a longer path.
  - The conclusion no longer rests on a few seeds: 27 of 30 astrocyte seeds fell short of 0.9.
  - Together with stage B (45 seeds each) the gap is 0.342, or 6.36 s.e. This is descriptive only, because the maze families differ.
- **What did not go as expected.** Earlier outcomes split into two groups. Here nearly half of the astrocyte seeds (14 of 30) landed in between, from 0.5 to 0.9. The prepared sentence "outcomes were again bimodal" was removed from the paper, and the log records this.
- **Cautions (all in the paper, Appendix B).**
  - Seven fits were lost to failures, four of the astrocyte and three of LayerNorm. Each was replaced once, with the same variant on the next reserve seed, as the rule required.
  - The plan was one fit at a time on each platform. The last 13 fits ran up to three at once, each on its own GPU.
  - For eight archives the hash printed by the cell was not kept. Each was checked against its own internal record. The decision to count them was made before any result was read. Without seven of them (all among the last twelve fits) both criteria still favour LayerNorm.
  - Blindness was broken once: a broad text search showed excerpts of one finished LayerNorm fit's report. Without that fit the verdict is the same (gap 0.366, 6.08 s.e.).
  - PyTorch is newer than in stage B (2.14.1 instead of 2.11.0), but the same for both arms.
- **What it does not show.** It concerns the tuned astrocyte trained on 5×5 mazes. It does not explain why the astrocyte falls behind. And it does not undo the miss of 5.8: that compared the original astrocyte, and the "not replicated" row stays in Table 1.

**5.10 The read-out check** (Section 6 of the paper, Figure 2, Table 7). The rule was committed on 23 December at 21:28, before any of its evaluations, but after the verdict of 5.9 and after an exploratory look at 20 of the 60 models on 64 mazes. The paper says so.

- **What was done.** The same 60 models of the main check, without training, on fresh mazes, read in two ways: at a single tick, and from the output probability averaged over the last 14 ticks. This needs no extra ticks.
- **Question 1: does the gap survive?** Verdict `gap-not-shown`.

| | LayerNorm | Astrocyte (τ_min = 2) | Gap | s.e. | Seeds ≥ 0.9 |
| --- | --- | --- | --- | --- | --- |
| Single tick | 0.890 ± 0.029 | 0.540 ± 0.054 | 0.350 | 5.71 | 21 and 3 |
| Averaged over 14 ticks | 0.901 ± 0.027 | 0.775 ± 0.058 | 0.126 | 1.97 | 22 and 20 |

- **Question 2: does averaging recover the astrocyte's answer?** Verdict `recovers`: the gain is 0.234 ± 0.041, and 0.193 ± 0.043 on the 14 models we had not looked at. LayerNorm gains 0.011.
- **Which models it helps.** The 21 that keep oscillating go from 0.586 to 0.913. The nine that settled go from 0.434 to 0.453, almost nothing. Every LayerNorm model settles.
- **The original astrocyte (τ_min = 4)** never settles. After averaging all 15 of its seeds are above 0.9 (mean 0.973), against 10 of 15 for the LayerNorm reruns of the same check. This is a description, not evidence: the seeds were known. On fresh seeds it did not hold (5.11).
- **What speaks against us, and is in the paper.**
  - The bar was missed by only 0.03. With a 7-tick window (2.31) and at the most confident tick (2.01) the means criterion favours LayerNorm.
  - In the stage B models averaging closes only 27% of the gap (0.315 → 0.230, 1.99 s.e.), and there the settled models are no worse than the oscillating ones.
  - Both studies pooled (45 models per arm) give 0.161, or 2.81 s.e. The tuned astrocyte is probably still somewhat behind.
  - We expected something else: a smaller gap that would hold. That expectation was written down before the check.
- **What it changes in the older conclusions.** Damping (5.3) removed the oscillation, and in many models the answer went with it. Tuning (5.7) selected its setting by single ticks and so preferred the one that settles more often.

**5.11 The rhythm check: 20 fresh seeds of the original astrocyte** (Section 6.2, Table 8). It tested the lead of 5.10. The rule was committed on 23 December at 22:54, before any of its fits; the text for every verdict was committed before any result was read.

- **What was done.** The original, untuned astrocyte was trained on 20 fresh seeds and compared with the 60 LayerNorm models we already had, on fresh mazes, both read from the averaged output.
- **Verdict `not-confirmed`.** The astrocyte reads 0.885 ± 0.051 and LayerNorm 0.898 ± 0.021 (−0.24 s.e.); 15 of 20 against 43 of 60 seeds reach 0.9.
- **Secondary question, 9×9 mazes:** the astrocyte is ahead, 0.774 against 0.611 (2.62 s.e.). It was declared as secondary, and the paper reports it as that.
- **Our expectation was wrong.** We had written down that the means criterion would pass.
- **One seed fails completely (0.002).** Its activity has a period of 21 ticks, the other 19 have 11 to 14, and it shows the answer at only 20% of its ticks (median of the others 65%). Averaging over its whole cycle does not help either (0.013). So averaging has a limit: the answer must be visible for more than a small part of the cycle. Without it the verdict would be the same (1.11 s.e.). This was computed afterwards.
- **What to say about it.** A pattern on known seeds is a reason to run a test, not a result. We ran the test and it failed.

**5.12 The wider read-out check: 84 more models** (Section 6.1, last paragraph; Table 14). Committed on 24 December at 02:44, before its evaluation. It asks whether "averaging helps where there is a rhythm" also holds for models we had never read that way.

- **All 75 other lattices: `holds`.** The 23 that oscillate gain 0.203 ± 0.048, the 52 that settled 0.014 ± 0.003.
- **The original astrocyte on 7×7 mazes: `no-gain`** (0.060 ± 0.056, 5 seeds). Four of the five had settled, so there was little to average.
- **The Deep Thinking network: `recovers`,** but the gain is only 0.009 ± 0.004. The paper calls it small and builds nothing on it.
- Two of our three written expectations were wrong (the second and the third).

## 6. What the paper does not claim

- That the tuned astrocyte equals LayerNorm: only that no difference was shown after averaging, with the bar missed by 0.03.
- That the original astrocyte beats LayerNorm: it looked so on known seeds, but on 20 fresh ones it did not hold. The lead on 9×9 mazes is a secondary result.
- That the oscillation preserves the answer: we see an association, not a cause.
- That astrocytes are useless, or useful, in general: one design, one task and one lattice size were tested.
- That LayerNorm is always better: on 7×7 the unregulated lattice was as good.
- That a 3D lattice beats a 2D one: this was not compared.

## 7. How to read the tables and figures

- **Table 1:** every predeclared check: rule, outcome, verdict. Read it first. Reviewers will ask about two rows: the platform check ("not replicated") and the last one, the read-out check ("Gap not shown").
- **Table 2:** the pilot. Rows are variants; columns are path length (in/long) and time (T, 2T, 4T). Accuracy falling to the right means poor extrapolation.
- **Table 3:** the damping study; the last column is the energy range.
- **Table 4:** the held-out evaluation; 4T and 8T on larger mazes; the last column counts runs that diverged.
- **Table 5:** the astrocyte tuning: stage A (6 variants, 2 seeds each) and stage B (15 seeds each).
- **Table 6:** the main check: 30 fresh seeds per arm; the two lower rows add stage B.
- **Table 7:** the read-out check: the same models read at a single tick and averaged. The rule covers the first two rows; the rest is descriptive.
- **Table 8:** the rhythm check: 20 fresh seeds of the original astrocyte against 60 LayerNorm models. The rule covers the averaged columns of the first two rows.
- **Tables 9–15** (appendix): the 7×7 replication, the progressive loss, the reproduction check, the platform check (MI300X against the T4 rerun, means and then per seed), the wider read-out check and the Deep Thinking reference.
- **Figure 1:** energy per tick on a log scale. Unregulated: a straight line up; astrocytes: waves; LayerNorm: flat.
- **Figure 2, the most important one.** Left: accuracy at every tick, dashed when read at that tick, solid when averaged. For the astrocytes the dashed line jumps and the solid one is steady. Right: each model before and after averaging.
- **Figure 3** (appendix)**:** one point per seed; less oscillation does not mean better extrapolation.
- **Figure 4:** accuracy on larger mazes against the number of ticks.
- **Figure 5:** the held-out evaluation, one point per seed.
- **Figure 6:** the main check: stage B on the left, the 30 fresh seeds on the right.

## 8. Likely reviewer questions and answers

**1. Why does a negative result on a toy task matter?**
The task is an established benchmark for "thinking longer" (Schwarzschild 2021, Bansal 2022). On it the paper shows not only a negative result but a trap in evaluation: a comparison of two architectures depends on the tick at which the answer is read. This concerns any recurrent network that does not settle.

**2. Did you tune the astrocyte's hyperparameters?**
Yes, in a predeclared study (Section 5.4): six settings of the τ bound and the territory size, and the best of them (τ_min = 2, 2×4×4) tested against LayerNorm on 15 fresh seeds and fresh mazes. The gap remained: 0.317, or 2.91 s.e. It was confirmed on 30 fresh seeds: 0.354, or 5.83 s.e. (Section 5.5). Add, honestly, that in the tuning study itself the tuned astrocyte's results clustered by job and that without the third job the gap would not have been resolved; a rerun of those seeds on one new machine reproduced the split, so the tuning verdict rests largely on five seeds that did poorly. The paper says all of this. The astrocyte's other settings and LayerNorm were not tuned (limitations, Section 8).

**3. The comparison is unfair: LayerNorm is fast and per cell, the astrocyte slow and per territory.**
That is the question: can slow, territorial regulation replace fast normalization? A fast astrocyte (τ = 1) was also tested and did worse.

**4. Why no Deep Thinking (recall) baseline on your mazes?**
Now there is one: Appendix D and Table 15. Their architecture, trained on our task with the same budget and their optimizer, extrapolates to 0.805, below the lattice with LayerNorm (0.976). At the lattice's parameter count it does not learn the task. Their 97% comes from larger mazes and longer training, so absolute numbers remain incomparable; the limitations say so.

**5. The "preregistration" lives in your own repository. Why trust it?**
We do not call it preregistration in an external registry; the paper says the commit history has to be taken on trust. The commit list with dates and the rule log are in the supplementary material.

**6. 5–15 seeds is too few.**
That is why the main claim was tested again on 30 fresh seeds per arm, with a rule written before the runs (Section 5.5): 0.891 against 0.536, 5.83 s.e., with 21 of 30 against 3 of 30 seeds reaching 0.9. For the earlier experiments the objection is right, and the paper says so. The damping study could only detect an effect above about 0.3 (power computed in advance). The held-out comparison, 15 against 15, holds under every method of counting, but retrained on a second GPU platform with the same seeds it fell to 1.88 s.e. (Section 5.3). The 5-seed parts (progressive loss, 7×7) were not repeated at 30 seeds.

**7. Means and standard errors are wrong for a bimodal distribution.**
Agreed, hence Section 7 and the non-parametric checks; they give the same conclusion. In the main check the count of seeds ≥ 0.9 was made a second required criterion in advance, and it also favours LayerNorm (21 against 3). The split is less clear there: 14 of 30 astrocyte seeds lie between 0.5 and 0.9.

**8. The held-out evaluation uses the same models. What does it add?**
It rules out that the result is an accident of the particular development sets. It adds no training seeds, which the limitations state. Fresh seeds come from the tuning study (15 per arm) and the main check (30 per arm), each on its own fresh mazes.

**9. Why may pilot and damping-study seeds be pooled?**
The code of these arms did not change between the two commits: only options switched off for LayerNorm and the slow astrocyte were added. We checked the code and the paper says so.

**10. Maybe astrocytes just need longer training?**
Possibly; the limitations say so. At the training length all main arms are accurate (≥ 0.98); the gap is in extrapolation.

**11. Is your linear sketch of the oscillation rigorous?**
No, and it is presented as a sketch: it suggested the damping study. That study showed that removing the oscillation is not enough: the gap remains. The read-out check added that the oscillation makes the answer hard to read at a single tick.

**12. Why do Harnack et al. find oscillation with fast homeostasis, while you find it with slow?**
They study recurrent networks of neurons in which feedback that is too fast destabilises the network. In our sketch the controlled object is an accumulator and it is the delayed (slow) regulator that oscillates; we do not prove how well the sketch describes the trained network. The paper states the difference and does not claim to reproduce Harnack et al.

**13. Why did the unregulated lattice not diverge on 7×7?**
We do not know: maze size, T and training length all differ, and we did not separate them. This is one of our cautionary findings: the instability that motivates a regulator can disappear when the task changes.

**14. Why exact-match rather than per-cell accuracy?**
Exact-match requires the whole solution to be right, which is the standard in maze work. Per-cell accuracy is also recorded in the data.

**15. Why is transfer to larger mazes so weak compared with Bansal et al.?**
A different architecture, short training (10,000 steps) and an untuned weight α. Our claim is comparative (between regulators), not about record accuracy.

**16. What is new?**
First, a predeclared check shows that reading at one tick can overstate a difference between architectures. Reading the output averaged over a cycle is less exposed to this and needs no extra ticks; the averaging itself is not our invention (question 35). Second, the glia live in the same lattice as the cells they regulate and were tested against normalization. We do not overstate the novelty: cycles in such networks are known (Knutson et al., Anil et al.), and so is averaging the output (Inui et al., October 2026).

**17. Does it matter that the lattice is 3D?**
We did not compare with 2D. The conclusions concern regulators inside this 3D lattice.

**18. Are the parameter counts equal?**
Roughly: 27,841–28,150 for the lattices and 27,483 for the ConvGRU.

**19. Could a different territory size or diffusion change the conclusion?**
Without diffusion the result was worse (there is an ablation). Territory size (1×2×2 and 2×4×4) and the lower bound on τ (2, 4, 8) were tuned in Section 5.4, and the best combination did not close the gap. The larger territory did better on average, but with 2 seeds per variant that is only a hint.

**20. Are the code and data available?**
Yes: the supplementary material contains the code, tests, seed ledger, records and weights of all 105 models, the 42 tuning fits and their 10 reruns, the 30 platform-check reruns, the 60 fits of the main check, and the script that builds every table and figure.

**21. Was AI used?**
Yes, and the paper says so: Appendix B names two AI coding agents, Claude Code and Codex, which launched some of the fits from written instructions. Answer questions about any other help just as honestly. TMLR policy allows language models as a tool and does not require disclosure, but the authors are fully responsible for the content.

**22. Why did the tuned astrocyte barely extrapolate in the third job? Is this an artefact?**
No: it follows the seeds. We checked this with a rule written before any rerun (Section 5.4, paragraph "A reproduction check", and Table 11). The five seeds of job 1 and the five of job 3 were trained again together on one new machine. They split as before (0.841 against 0.118; D = 0.722, 6.76 s.e.). So those five seeds simply did poorly: this is seed variance, not the machine. The stage B verdict uses all 30 fits and is unchanged, but it rests largely on those five seeds, and the paper says so. On 30 fresh seeds (Section 5.5) the conclusion no longer depends on a handful of seeds. Training on the T4 is not bitwise repeatable (seed values moved by 0.077 on average between runs), which the paper also reports.

**23. Your models trained on two different GPU platforms. Does the result depend on the hardware?**
We tested this with a predeclared check (Section 5.3, Tables 12 and 13). The 30 models of the held-out comparison were retrained on NVIDIA T4s with the same seeds, data and initial weights. The means did not move: −0.050 ± 0.078 for the astrocyte and +0.011 ± 0.078 for LayerNorm, so the low T4 value of the original astrocyte (0.331, 2 seeds) was chance across runs. But single seeds moved by 0.17–0.27 on average, and on the T4 the gap was 1.88 s.e. instead of 2.75, below our bar. The main check (Section 5.5) ran entirely on T4s, on 40 different GPUs, and there the gap of the tuned astrocyte was 5.83 s.e. Say it plainly: the direction is the same on both platforms, the margin is not robust at 15 seeds per arm, and per-seed outcomes depend on floating-point details. The paper reports this as a limitation, not as a confirmation. If asked whether this is new: it is not, and the paper says so. Summers & Dinneen (ICML 2021) and Zhuang et al. (MLSys 2022) report the same pattern, averages that do not move and single runs that do; we only measured it for this comparison. Missing the bar is also weak evidence against the effect: even if the MI300X gap were true, the T4 comparison would pass only about 72% of the time.

**24. The title says that a single tick "overstates" the gap. Is that shown?**
The earlier title ("Does Not Outperform") was replaced on 2026-12-23, as the read-out rule required for the verdict `gap-not-shown`. In the new one "Overstates" rests on 0.350 → 0.126 in the main check and 0.315 → 0.230 in stage B: in both, a single tick makes the gap larger. The paper never says "equal".

**25. Table 1 has eleven rows. Was all of this planned from the start?**
Seven rows are the comparisons and checks up to 13 December, the eighth is the main check, the ninth the read-out check, and the last two followed from it: the rhythm check and the wider read-out check. Each rule was written before its own runs, but some checks were declared after the verdicts that prompted them. The caption of Table 1 says which.

**26. Seven fits of the main check were lost and replaced. Did you pick convenient results?**
No. The replacement rule was written in advance: the same variant, the next reserve seed, only once. No number of a lost fit was seen before its replacement was fixed. The causes were technical: four archives were not downloaded in time, two runtimes ended after the browser had suspended the tab, and one cell failed to parse. The losses fell on both arms (four and three). The condensed log in the supplement lists each of them.

**27. You write that blindness was broken. Can the verdict be trusted?**
Yes. What was seen were excerpts of one LayerNorm fit's report, after that fit had been trained and evaluated. The rule, the seeds and the code had been fixed earlier and did not change afterwards. The paper also gives the result without that fit: a gap of 0.366 (6.08 s.e.) and the same verdict. That calculation was declared before any result was read.

**28. The last fits ran in parallel, and eight archives lack the hash comparison. How serious is this?**
These are departures from the plan, and the paper names them itself. The parallel fits ran on different GPUs, with the same code and each on its own preassigned seed, so one fit's training did not touch another's. The archives without a printed hash were checked against their own internal records, which is a weaker check. The calculations without them were made after the result and are labelled so: without seven of the archives the gap is 0.345 (5.20 s.e.), without the last twelve fits 0.360 (5.06 s.e.). Both numbers are in the condensed log.

**29. You thought of averaging after seeing the result. Is this not fitting the analysis to the data?**
The idea did come after an exploratory look, and the paper says so. That is why the rule was written before the check, the mazes are fresh, and the gain was tested separately on the 14 models we had not looked at. The 14-tick window was not tuned: it is the period the paper had already reported. Both arms are read in the same way.

**30. 1.97 against a bar of 2. Do you build the paper on three hundredths?**
No. The rule gives one verdict, "not shown", but the paper does not call the arms equal, reports every other window (two of the four alternatives pass the bar), a 95% bootstrap interval (0.007 to 0.254) and the pooled 2.81 s.e. What is robust is different: averaging recovers the answer (5.7 s.e.), and the counts of seeds ≥ 0.9 level out at 14 ticks and more.

**31. Knutson et al. already showed that maze networks converge to cycles. What is new?**
They concluded that the pattern of convergence does not seem to matter for accuracy as long as the cycle stays among states that decode to the solution. In our lattice the cycle leaves those states, and reading a single tick decides a comparison between two architectures. We did not find earlier work that tests this, which does not mean there is none.

**32. Why not train with the averaged read-out?**
A good next experiment. We tested models that were already trained, and the limitations say so.

**33. Perhaps you just read the answer at an unlucky tick?**
No, and this was checked (after the verdict, and labelled so). Move the declared ticks 0 to 13 ticks earlier: the gap of the tuned astrocyte is 0.27–0.42 every time (4.0–6.4 s.e.). Averaging the 14 accuracies changes nothing either: 0.344 (6.16 s.e.). Only averaging the outputs closes the gap. The reason: a single tuned model's score moves by 0.41 (median) within the cycle and a LayerNorm model's by 0.006, but the models are in different phases, so the mean over 30 seeds is almost the same at every tick. The original astrocyte looked different on its 15 known seeds: its gap passes the bar at 6 of the 14 ticks and misses it at 8. On the 20 fresh seeds LayerNorm is ahead by more than 2 s.e. at all 14.

**34. Olszowiec et al. (2026) report that voting over iterations never helps. Why does averaging help here?**
They voted over all iterations of looped language models, early ones included, and compared with the best single iteration. We average the last 14 ticks, about one period of a measured rhythm. On the same kind of comparison the averaged output is ahead for the tuned astrocyte in the confirmation (0.775 against 0.746 for each model's best tick, chosen with the answers known) and for the original astrocyte (0.973 against 0.946), and slightly behind in stage B (0.667 against 0.678). This was computed after the verdict and is descriptive. We do not claim that averaging helps in language models: the paper says it helps where there is a rhythm.

**35. Inui et al. (October 2026) already average the output over the steps. What is left that is yours?**
The averaging is not ours, and the paper says so plainly (Section 2, "Averaging along the trajectory"). They propose it to make a network solve mazes and Sudoku better, and they train the output head or the whole network for it. Our question is a different one: does the way of reading change the outcome of a comparison between two architectures? We take models that are already trained, train nothing, and fix the rule in advance. The answer: the gap falls from 0.350 to 0.126 and no longer passes the bar. Their paper does not ask this. We found it on 24 December, when every check in this paper had been evaluated, and Appendix B says so.

**36. And the post by Agrawal on the Berkeley site (3 December 2026)?**
It is a blog post and was not peer reviewed. A language model's accuracy jumps from pass to pass: 85.5, 84.0, 89.0, 83.0 and 88.0%. The explanation given is a cycle of two steps. The jumps are largely removed without training, by averaging the states of neighbouring passes and sharing one cache. What it has in common with us: the answer depends on the step at which it is read. The difference: there the cycle itself is damped, while we leave the cycle alone and average the output. In our lattice damping the cycle did not help (Section 5.2). We had seen this page before we wrote the rule, and the paper says so.

## 9. Replying to reviews in TMLR

- Reviews and discussion happen openly on OpenReview. Reply point by point, politely and briefly: for each comment, say what was done and where in the paper (section, table).
- More seeds, tuning τ and the Deep Thinking architecture are already in the paper: point to the section (5.5, 5.4, Appendix D).
- If a reviewer asks for a new experiment we can run (for example, more seeds on 7×7 or other astrocyte settings), write its rule before the runs, agree, give a date and run it on free T4s (Kaggle or Colab); the models are small.
- If a comment is right but the experiment is impossible, narrow the claim (TMLR explicitly encourages this) and add it to the limitations.
- Upload the revised version with a note of what changed.

## 10. Before submitting

1. Read the whole paper and this guide; work through anything unclear.
2. Complete the OpenReview profile (affiliation, conflicts of interest, publications).
3. Add the university, department, city and country to `main.tex` (shown only in the arXiv and camera-ready versions).
4. Choose action editors from the TMLR list.
5. Upload `paper/tmlr/main.pdf` and `paper/build/supplement.zip`.
6. Check the order of author names of Tran Bao et al. (2025) against the paper itself.
7. The title is new (2026-12-23). If a reviewer asks about "Overstates", answer with question 24.
