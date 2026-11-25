# Author's guide to the paper: what was done and how to defend it

*For preparing the TMLR submission. Paper: "Slow Astrocyte-like Gain Control Does Not Replace LayerNorm in a 3D Recurrent Lattice: Four Predeclared Experiments on Maze Extrapolation" (`paper/tmlr/main.pdf`). Every number below comes from the paper's tables, which are built from the run records.*

## 1. The point in one paragraph

We built a three-dimensional recurrent lattice: stacked layers of cells, each cell receiving signals from its 26 neighbours at every tick. Run longer than in training, its activity can grow without bound; the usual remedy is normalization (LayerNorm). We asked whether astrocyte-like regulation can replace it: one slow unit per territory of cells that tracks their activity and sets a shared gain. The answer is **no**. Astrocytes kept the activity bounded but solved mazes "beyond training" (thinking longer, or on longer paths) worse than LayerNorm. This held in four experiments with decision rules written down in advance, including a final check on fresh mazes. The paper is an honest negative result with a careful procedure.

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

**5.2 Replication on 7×7** (T = 64, 12,000 steps). Negative again: differences of −0.032, −0.096 and +0.007, all within noise. Unexpectedly, **the unregulated lattice never diverged** and extrapolated as well as LayerNorm: the problem a regulator is meant to solve disappeared on this task. Why was not tested (maze size, T and training length all differ).

**5.3 Mechanism: damping** (10 seeds per arm). Hypothesis: astrocytes do worse because they oscillate (period about 14 ticks, energy swinging over two decades, and the training read-out sits near a peak). Rule P0–P3 written in advance.
Result: damping removed the oscillation (energy range 2.44 → 0.48 decades) but extrapolation **did not improve**: 0.664 → 0.525, against 0.881 for LayerNorm. **The mechanism was not supported.** Figure 2 shows why: smooth energy does not guarantee extrapolation.

**5.4 Progressive loss** (descriptive, 5 seeds each). Every arm improved (LayerNorm 0.976, astrocytes 0.788, damped 0.618); the order did not change.

**5.5 Held-out evaluation.** All 105 trained models re-evaluated, without retraining, on fresh mazes. Rule: LayerNorm above slow astrocytes by more than 2 s.e. (15 seeds each: 5 from the pilot, 10 from the damping study).
Result: **0.885 ± 0.063 against 0.660 ± 0.053, a difference of 0.225 = 2.75 s.e. — confirmed.** The held-out sets gave the same numbers as the development sets (+0.0004 on average, at most 0.029 per model).

**Robustness checks** (chosen after the result and labelled so in the paper): bootstrap interval for the difference +0.059 to +0.369; permutation test p = 0.0098; Mann–Whitney p = 0.0011; seeds with extrapolation ≥ 0.9: 12 of 15 for LayerNorm against 2 of 15 for astrocytes (Fisher p = 0.0007). The conclusion does not depend on how it is computed.

**Larger mazes.** Trained on 5×5, every model does poorly on 9×9 mazes: the best is 0.654 (LayerNorm with the progressive loss). None of the 50 slow-astrocyte models diverged; 5 of 5 unregulated and 4 of 5 τ = 1 pilot models did. On 7×7 → 13×13 the best is the unregulated lattice (0.812); astrocytes (0.768) are not below LayerNorm (0.683), but with 5 seeds the difference is not resolved.

**5.6 Reference: the Deep Thinking network on our mazes** (descriptive; Section 6.5 and Table 6). The recall network of Bansal et al. (2022) was trained on our task with the budget of experiment 5.4 and the optimizer of their code. At width 128 (783,432 weights, 4 preserved seeds) it extrapolates to 0.805 ± 0.026, 0.802 on the held-out sets and 0.236 on 9×9 mazes at 8T. That is below the lattice with LayerNorm (0.976 and 0.654) and about level with the slow astrocyte (0.788). At width 20, with as many weights as the lattice, it does not even learn the training mazes (in@T 0.13). Three of the 12 fits were lost with the free Colab runtime; they are recorded in the log, and their seeds are never reused.

**5.7 Tuning the astrocyte (running now, no verdict yet).** This answers the expected objection that the astrocyte was never tuned. Every rule was written in the log (README, section "Astrocyte tuning study") before the first run. The paper does not have this section yet; it will be written once there is a verdict.

- **Stage A: selection.** Six variants: τ_min ∈ {2, 4, 8} and a territory of 1×2×2 or 2×4×4, 2 seeds each, naive training. The criterion is the mean extrapolation on the development sets.
  - The selected variant is `t2-244` (τ_min = 2, territory 2×4×4): 0.414 ± 0.179, from seeds of 0.592 and 0.235.
  - Next come the published configuration `t4-244` (0.335) and `t4-122` (0.325).
  - The worst is `t2-122` (0.023).
  - The selection is noisy: with 2 seeds the spread within a variant is as large as the differences between variants. That is why the choice is tested again.
- **A surprise.** On the held-out sets the published configuration scored 0.331 on the T4. In the earlier experiments on the MI300X it scored 0.660 (15 seeds). Two seeds cannot tell chance from a platform effect. Stage B is not affected, because both of its arms train on the T4.
- **Stage B: confirmation.** `t2-244` against LayerNorm, 15 fresh seeds each, evaluated on a family of held-out mazes not used before. The rule:
  - "gap remains" if LayerNorm is ahead by more than 2 pooled standard errors;
  - "tuned better" if it is behind by more than 2;
  - "not resolved" otherwise.
- **Where it stands.** 10 of 30 fits are done. The job with fits 10–19 is running, and fits 20–29 come next. Stage B numbers stay unread until all 30 are in.
- **What happens to the paper is fixed in advance:**
  - "gap remains": the limitation "never tuned" becomes "tuned over τ_min and territory";
  - "not resolved": the claim narrows to the untuned design, and the paper says plainly that tuning may close the gap;
  - "tuned better": the paper is rewritten around that.
- **How it runs.** The fits run on free T4s on Kaggle (fit 0 ran on Colab). Every archive is checked by hash and copied to Google Drive. Fit 0 was first recorded as lost; then its archive turned up on Drive. The rule for that case was written before the archive was opened.

## 6. What the paper does not claim

- That astrocytes are useless in general: one design, one task and one lattice size were tested.
- That LayerNorm is always better: on 7×7 the unregulated lattice was as good.
- That a 3D lattice beats a 2D one: this was not compared.
- That we found why astrocytes fall behind: our hypothesis (the oscillation) was not supported, and no other cause was established.

## 7. How to read the tables and figures

- **Tables 1–2:** rows are variants; columns are path length (in/long) and time (T, 2T, 4T). Accuracy falling to the right means poor extrapolation.
- **Tables 3–4:** the main arms; the "Seeds ≥ 0.9" and "< 0.5" columns show the bimodality.
- **Table 5:** the held-out evaluation; 4T and 8T on larger mazes; the last column counts runs that diverged.
- **Figure 1:** energy per tick on a log scale. Unregulated: a straight line up (exponential growth); astrocytes: waves; LayerNorm: flat.
- **Figure 2:** one point per seed; no link between less oscillation and better extrapolation.
- **Figure 3:** accuracy on larger mazes against the number of ticks.
- **Figure 4:** one point per seed; runs split into "learned it" and "did not".

## 8. Likely reviewer questions and answers

**1. Why does a negative result on a toy task matter?**
The task is an established benchmark for "thinking longer" (Schwarzschild 2021, Bansal 2022). Glia-inspired ideas are gaining ground in machine learning, and an honest test with rules fixed in advance shows where a simple version fails. TMLR judges whether claims are supported, not whether the method is new.

**2. Did you tune the astrocyte's hyperparameters?**
Not in the version being submitted: all variants were trained the same way, and this is listed as a limitation (Section 8). A predeclared tuning study is running now (Section 5.7 of this guide). Six settings of τ_min and territory are compared, and the best is tested against LayerNorm on fresh seeds and fresh mazes. If the gap remains, the answer becomes "we tuned it, and it did not help". If it does not remain, the claim is narrowed or the paper is rewritten. Both cases are also fixed in advance.

**3. The comparison is unfair: LayerNorm is fast and per cell, the astrocyte slow and per territory.**
That is the question: can slow, territorial regulation replace fast normalization? A fast astrocyte (τ = 1) was also tested and did worse.

**4. Why no Deep Thinking (recall) baseline on your mazes?**
Now there is one: Section 6.5 and Table 6. Their architecture, trained on our task with the same budget and their optimizer, extrapolates to 0.805, below the lattice with LayerNorm (0.976). At the lattice's parameter count it does not learn the task. Their 97% comes from larger mazes and longer training, so absolute numbers remain incomparable; the limitations say so.

**5. The "preregistration" lives in your own repository. Why trust it?**
We do not call it preregistration in an external registry; the paper says the commit history has to be taken on trust. The commit list with dates and the rule log are in the supplementary material.

**6. 5–15 seeds is too few.**
Yes, and the paper says so: the damping study could only detect an effect above about 0.3 (power computed in advance). The main comparison is 15 against 15 and holds under every method of counting (bootstrap, permutation, Mann–Whitney, Fisher).

**7. Means and standard errors are wrong for a bimodal distribution.**
Agreed, hence Section 7 and the non-parametric checks; they give the same conclusion.

**8. The held-out evaluation uses the same models. What does it add?**
It rules out that the result is an accident of the particular development sets. It adds no training seeds, which the limitations state.

**9. Why may pilot and damping-study seeds be pooled?**
The code of these arms did not change between the two commits: only options switched off for LayerNorm and the slow astrocyte were added. We checked the code and the paper says so.

**10. Maybe astrocytes just need longer training?**
Possibly; the limitations say so. At the training length all main arms are accurate (≥ 0.98); the gap is in extrapolation.

**11. Is your linear sketch of the oscillation rigorous?**
No, and it is presented as a sketch: it suggested the damping study, and that study showed the oscillation is not the cause.

**12. Why do Harnack et al. find oscillation with fast homeostasis, while you find it with slow?**
They study recurrent networks of neurons in which feedback that is too fast destabilises the network. In our sketch the controlled object is an accumulator and it is the delayed (slow) regulator that oscillates; we do not prove how well the sketch describes the trained network. The paper states the difference and does not claim to reproduce Harnack et al.

**13. Why did the unregulated lattice not diverge on 7×7?**
We do not know: maze size, T and training length all differ, and we did not separate them. This is one of our cautionary findings: the instability that motivates a regulator can disappear when the task changes.

**14. Why exact-match rather than per-cell accuracy?**
Exact-match requires the whole solution to be right, which is the standard in maze work. Per-cell accuracy is also recorded in the data.

**15. Why is transfer to larger mazes so weak compared with Bansal et al.?**
A different architecture, short training (10,000 steps) and an untuned weight α. Our claim is comparative (between regulators), not about record accuracy.

**16. What is new?**
The glia live in the same lattice as the cells they regulate, and they were tested against normalization on a task where "thinking longer" matters; plus a careful negative result with a mechanism test and a held-out evaluation. We do not overstate the novelty.

**17. Does it matter that the lattice is 3D?**
We did not compare with 2D. The conclusions concern regulators inside this 3D lattice.

**18. Are the parameter counts equal?**
Roughly: 27,841–28,150 for the lattices and 27,483 for the ConvGRU.

**19. Could a different territory size or diffusion change the conclusion?**
Without diffusion the result was worse (there is an ablation). Territory size (1×2×2 and 2×4×4) and the lower bound on τ are being tested now, in the tuning study of Section 5.7. Until it ends, the paper lists them as a limitation.

**20. Are the code and data available?**
Yes: the supplementary material contains the code, tests, seed ledger, records and weights of all 105 models, and the script that builds every table and figure.

**21. Was AI used?**
If asked, answer honestly. TMLR policy allows language models as a tool and does not require disclosure, but the authors are fully responsible for the content.

## 9. Replying to reviews in TMLR

- Reviews and discussion happen openly on OpenReview. Reply point by point, politely and briefly: for each comment, say what was done and where in the paper (section, table).
- If a reviewer asks for an experiment we can run (more seeds, tuning τ, the Deep Thinking architecture), agree, give a date and run it on free T4s (Kaggle or Colab); the models are small.
- If a comment is right but the experiment is impossible, narrow the claim (TMLR explicitly encourages this) and add it to the limitations.
- Upload the revised version with a note of what changed.

## 10. Before submitting

1. Read the whole paper and this guide; work through anything unclear.
2. Complete the OpenReview profile (affiliation, conflicts of interest, publications).
3. Add the affiliation to `main.tex` (shown only in the arXiv and camera-ready versions).
4. Choose action editors from the TMLR list.
5. Upload `paper/tmlr/main.pdf` and `paper/build/supplement.zip`.
6. Check the order of author names of Tran Bao et al. (2025) against the paper itself.
