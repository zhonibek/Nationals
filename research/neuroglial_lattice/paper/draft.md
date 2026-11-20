# Slow astrocyte-like homeostasis does not replace normalization in a 3D recurrent lattice: four preregistered experiments

> **Superseded by `tmlr/main.tex`** (the TMLR submission, revised after an internal review on 2026-11-20). This Markdown draft is kept for the record and is no longer updated.

<p class="center">Zhanibek Kassimov<br><em>Draft 1, 2026-11-20. Not for distribution.</em></p>

> **Abstract.** A recurrent lattice in which every cell exchanges signals with its 26 neighbours in three dimensions needs some mechanism to keep its activity bounded, especially when it is run for longer than it was trained. We replace per-cell LayerNorm with slow, territorial gain control modelled on astrocytes and test it on a maze-path task built to reward "thinking longer". Each experiment had its decision rule written down and committed before its runs. In a pilot (30 runs) astrocytes kept the lattice stable but did not extrapolate better than LayerNorm. A replication on larger mazes (30 runs) gave the same verdict, and there the unregulated lattice did not diverge at all. A mechanism test (30 runs) removed the slow loop's oscillation with a derivative term without improving extrapolation. Training with the progressive loss of Bansal et al. (15 runs) improved every arm but left their order unchanged. Finally, a held-out evaluation of all {{models}} trained models on fresh mazes confirmed the comparison fixed in advance: LayerNorm {{heldout_ln}} against slow astrocytes {{heldout_astro}} (difference {{heldout_gap}}, {{heldout_ratio}} pooled standard errors, 15 seeds per arm). No regulator gave good extrapolation to larger mazes. We report the negative result, the bimodal outcomes across seeds that make means a poor summary at these sample sizes, and the procedure that kept the comparisons honest.

## 1 Introduction

Astrocytes respond to neuronal activity with intracellular calcium signals and feed back on synaptic transmission (Araque et al., 1999; Halassa & Haydon, 2010); each covers its own anatomical domain (Bushong et al., 2002), and neuron–astrocyte loops operate across many time scales (Kozachkov et al., 2023a). Several recent models carry these ideas into machine learning, for example by showing that neuron–astrocyte networks can perform the core computation of a Transformer (Kozachkov et al., 2023a). A natural place to test whether such slow, local regulation is useful is a network whose activity actually needs regulating: a recurrent lattice run for many steps.

We built such a lattice. Its state is a stack of 2D grids; every cell reads itself and its 26 neighbours above, below and beside it at every tick, the input is injected into the bottom layer and the answer is read from the top. Without regulation the activity of a trained lattice can grow without bound when it is run longer than in training. The usual remedy is normalization (Ba et al., 2016). We asked whether astrocyte-like regulation — one slow unit per territory of cells, coupled to its neighbours by diffusion and setting a shared gain — can replace it, and whether it helps the lattice extrapolate to harder problems by thinking longer.

The task is the maze-path problem used to study recurrent "thinking" networks (Schwarzschild et al., 2021; Bansal et al., 2022): mark every cell on the shortest path between two rooms; longer paths need more ticks. A model that has learned an algorithm should keep its answer, or improve it, when it is given more ticks or larger mazes than in training. Bansal et al. (2022) showed that networks of this kind tend to "overthink" — degrade when iterated far beyond training — and proposed a recall architecture and a progressive training loss as remedies. Our lattice re-injects the input at every tick, the first of those remedies; we test the second as an add-on.

**What we did and found.** We ran four experiments, each with a decision rule committed to the repository before its runs:

1. **Pilot (H1).** Six variants, 5 seeds each. Astrocytes prevented the divergence of the unregulated lattice but extrapolated worse than LayerNorm; the predeclared verdict was no-go.
2. **Replication on 7×7 mazes.** Same verdict; the unregulated lattice did not diverge on this task and was as good as LayerNorm.
3. **Mechanism (damping) study.** The slow astrocyte loop oscillates. Adding a derivative term removed most of the oscillation and did not improve extrapolation: the mechanism we had proposed was not supported.
4. **Held-out evaluation.** All trained models on fresh mazes from a reserved seed range, including larger mazes: the LayerNorm advantage was confirmed.

A descriptive add-on trained the three main arms with the progressive loss.

**Contributions.** (i) A 3D lattice with glia-like territorial homeostasis living in the same grid, and its code. (ii) A negative result with preregistered rules, a replication, a mechanism test and a held-out confirmation. (iii) Two cautions: the instability that motivates a regulator can vanish when the task changes, and outcomes across seeds are bimodal, so means with standard errors over 5–15 seeds summarize them poorly.

## 2 Related work

**Glia in neural computation.** Glia respond to neuronal activity with calcium elevations and release transmitters that feed back on neurons and synapses, which made astrocytes part of the "tripartite synapse" (Araque et al., 1999; Halassa & Haydon, 2010); protoplasmic astrocytes occupy separate anatomical domains (Bushong et al., 2002). Homeostatic plasticity keeps firing rates in a working range (Turrigiano, 2008). Harnack et al. (2015) show that homeostatic control that is stable for single neurons can drive a recurrent network into persistent oscillations, and that slowing the control prevents this, the more so the stronger the recurrence. In machine learning, neuron–astrocyte networks have been related to Transformers (Kozachkov et al., 2023a) and to dense associative memories (Kozachkov et al., 2023b); astrocyte-inspired mechanisms compress memory in long-context Transformers (Mia et al., 2026) and gate plasticity on slow time scales for continual learning in spiking networks (Dong & He, 2026); and a simulated multicellular astrocyte calcium network, with diffusion through gap junctions, has been coupled to a deep network for anomaly detection (Iskar & Barros, 2025). To our knowledge none places the astrocytes in the same lattice as the neurons they regulate, or tests them against normalization on a task that rewards running longer.

**Normalization.** LayerNorm (Ba et al., 2016) normalizes each unit's pre-activations; divisive normalization is a canonical neural computation (Carandini & Heeger, 2012). Our regulator differs from both in being slow (a state with time constant τ ≥ 4 ticks), shared over a territory and spatially coupled.

**Recurrent networks that think longer.** Convolutional recurrent networks trained on small mazes can solve larger ones when run for more iterations (Schwarzschild et al., 2021). Bansal et al. (2022) identify "overthinking" — degradation when iterating far beyond the training horizon — and remove it with input recall and a progressive loss, reaching 97 % on mazes much larger than the 9×9 training mazes. Varying maze test data along more axes than size shows that these extrapolators fail in several ways (Knutson et al., 2024); other work decides per input how long to iterate (Tran Bao et al., 2025) or regularizes looped language models towards stable fixed points so that more iterations do not collapse performance (Yang et al., 2026). Lattices with bottom-up, lateral and top-down connections include horizontal gated recurrent units (Linsley et al., 2018), Grid LSTMs (Kalchbrenner et al., 2016) and recurrent convolutional networks that grow in breadth, depth and time under resource costs (Butkus et al., 2026); our gated baseline is a 3D convolutional GRU (Ballas et al., 2016).

## 3 Model

**Lattice.** The state is `h ∈ R^(C×Z×H×W)`: `Z = 6` layers of `H×W` cells, each cell a vector of `C = 32` channels. At every tick all cells update at once from one `3×3×3` convolution; there are no long-range links. A `1×1` convolution encodes the three input channels (open cell, start, goal) and injects them into the bottom layer at every tick; a `1×1` convolution reads the top layer.

**Cell.** The leaky cell is `h ← (1 − λ) h + λ · ReLU(g ⊙ (W ∗ h + u))` with `λ = 0.5`, where `u` is the injected input and `g` the gain set by the regulator. It is unbounded. The gated baseline is a 3D ConvGRU with `C = 13`, parameter-matched (27,483 parameters against 27,841–28,150 for the leaky lattices).

**Regulators.** `none`: `g = 1`. `LayerNorm`: each cell's pre-activation is normalized over its channels at every tick. `astro`: one astrocyte per territory of `2×4×4` cells, with a slow state `s` of one log-energy channel and four learned channels:

<p class="center"><code>e = mean_territory(h²)</code>; <code>drive = [log e, W_s · (territory means of h, log e)]</code><br>
<code>s ← s + (1/τ)(drive − s + D Δs)</code>; <code>g = exp(−κ (s₀ − log ρ)) · (1 + ½ tanh(W_g s₁…₄))</code></p>

`Δ` is the six-neighbour Laplacian between territories; `τ ≥ 4`, `0 ≤ D ≤ 1/6`, `κ > 0` and the target `ρ` are learned within these bounds, and the gain starts at 1. Ablations fix `D = 0` (no diffusion) or `τ = 1` (the astrocyte follows activity at once). The **damped** variant adds `−κ_f (ℓ − s₀)` to the exponent, with `ℓ` the current log energy and `κ_f ∈ (0, 1)`; since `ℓ − s₀ = τ ṡ₀`, this is derivative action on the slow loop. It adds one parameter.

**Why the slow loop rings.** Linearize the lattice as a plant whose log energy grows at a rate that rises with the log gain, `ℓ̇ = a + b log g`. The astrocyte is a lagged proportional controller, so the loop is second order with natural period `2π√(τ/(bκ))` and damping ratio `1/(2√(bκτ))`: the slower the astrocyte, the less damped. The derivative term raises the damping ratio to `(bκ_f + 1/τ)/(2√(bκ/τ))` without moving the equilibrium. This sketch motivated the damping study; it is not a model of the trained network. It differs from the rate networks of Harnack et al. (2015), where homeostasis that is too fast causes the oscillation; in our lattice the slow regulator oscillated and the fast one (`τ = 1`) failed differently, with activity growing instead (Figure 1a).

## 4 Task and protocol

**Mazes.** Perfect mazes of `n×n` rooms are carved by randomized depth-first search on a `(2n+1)×(2n+1)` grid, padded with walls to a multiple of 4. The target is every cell on the unique shortest path between a start and a goal room; a path of `L` grid steps needs about `L` ticks.

**Training.** Each step draws 64 fresh mazes from the run's own seed with `2 ≤ L ≤ L_train` and applies binary cross-entropy on the read-out at tick `T`; AdamW (Loshchilov & Hutter, 2019), learning rate 10⁻³, no weight decay, gradient clipping at 1.0. The 5×5 task uses `L_train = 24`, `T = 32` and 10,000 steps; the 7×7 task uses `L_train = 48`, `T = 64` and 12,000 steps. The progressive add-on follows Algorithm 1 of Bansal et al. (2022) with their maze weight `α = 0.01`.

**Evaluation.** Development sets (512 mazes each, shared by all runs): `in` (`L ≤ L_train`) and `long` (`L_train < L ≤ 2L_train`), read at `T`, `2T` and `4T`. A maze counts as solved only if every cell of the padded grid is right. **Extrapolation** is the mean exact-match over in@4T, long@2T and long@4T. **Divergence** is a mean `h²` above 10⁶ or a non-finite value at any evaluated tick. The held-out evaluation (Section 6.4) adds fresh sets from a reserved seed range, 1,024 mazes each, and 512 larger mazes (9×9 or 13×13) read up to `8T`.

**Seeds and hardware.** Training seeds come from disjoint ranges recorded in a ledger that the planner checks before any launch. Training ran on one AMD Instinct MI300X, up to 30 runs sharing the GPU; the trainer refuses any other device. The held-out evaluation ran on an NVIDIA T4 that the evaluation module verified itself; every checkpoint was matched to the hash recorded when its training ended.

## 5 Preregistration

Every rule below was committed to the repository before any run of its experiment; means are over seeds and "pooled s.e." is `√(se₁² + se₂²)`.

- **Pilot (H1).** Go only if (1) astrocytes diverge in no more seeds than LayerNorm, (2) their in@T is at most 0.02 below LayerNorm's, and (3) on at least one of in@4T, long@2T, long@4T they beat LayerNorm by more than one pooled s.e.
- **7×7 replication.** The same rule on the 7×7 task.
- **Damping study.** P0: the damped arm reaches 0.98 on in@T; P1: its energy range (log₁₀ of max/min activity energy over ticks 16–128) is below the slow arm's by more than 2 pooled s.e.; P2: its extrapolation is above the slow arm's by more than 2 pooled s.e.; P3: it is not below LayerNorm's by more than 1 pooled s.e. P1 without P2 means "mechanism not supported".
- **Held-out evaluation.** For the models trained without the progressive loss in the pilot and the damping study (15 seeds per arm), confirmed if LayerNorm's held-out extrapolation exceeds the slow astrocyte's by more than 2 pooled s.e.; everything else descriptive.

These are fixed thresholds, not tests with a multiplicity correction; we report effect sizes with their standard errors throughout. Before the damping study we computed from the pilot's spread that 10 seeds per arm detect, with 80 % power at the 2-s.e. bar, an extrapolation gain of about 0.32 — larger than the pilot's whole astrocyte–LayerNorm gap — so a negative P2 means "no gain above about 0.3", not "no gain".

Deviations, all recorded before the affected results existed: 60 concurrent trainers failed in the GPU library during a smoke test, so campaigns ran at most 30 at a time; the 7×7 plan was cut from 10 seeds in two waves to 5 seeds in one wave after the pilot's speed was measured; and a first held-out run was lost when its cloud runtime disconnected at model 53 of 105 (the repeat reproduced those 53 models exactly).

## 6 Results

### 6.1 Pilot: astrocytes stabilize but do not help

Table 1 gives exact-match accuracy on the development sets. Astrocytes kept every trained lattice bounded, whereas 4 of 5 unregulated lattices diverged when run past their training horizon. Slowness mattered: with `τ = 1` accuracy at 4T collapsed. But astrocytes were below LayerNorm on every extrapolation cell (in@4T 0.675 against 0.924; long@4T 0.588 against 0.842), by 1.07–1.24 pooled standard errors, so check 3 failed and the verdict was **no-go**.

<p class="caption"><strong>Table 1.</strong> Pilot, 5×5 mazes, development sets, mean ± s.e. over seeds.</p>

{{table_pilot}}

Plotting the activity energy at every tick (Figure 1a) shows why the astrocyte arm behaves differently: its energy does not settle but oscillates over two decades with a period of about 14 ticks, while LayerNorm stays flat. Training reads the answer at tick 32, close to a peak; longer horizons read other phases.

![Figure 1](figures/fig1-energy.png)

<p class="caption"><strong>Figure 1.</strong> Median activity energy per tick on the development <code>in</code> mazes. (a) Pilot: the unregulated lattice diverges; the slow astrocyte oscillates; LayerNorm is flat. (b) Damping study: the derivative term removes most of the oscillation.</p>

### 6.2 Replication on 7×7 mazes: the instability disappears

On 7×7 mazes with `T = 64` and 12,000 training steps (Table 2) the verdict was again **no-go**: astrocytes minus LayerNorm was −0.032, −0.096 and +0.007 on the three extrapolation cells, none beyond one pooled s.e. More instructive is what changed: no unregulated lattice diverged, and its extrapolation was as good as LayerNorm's. On this task there was no instability for a regulator to remove. The two tasks differ in maze size, horizon and training length, and we did not test which of these matters.

<p class="caption"><strong>Table 2.</strong> Replication, 7×7 mazes, development sets, mean ± s.e. over 5 seeds.</p>

{{table_7x7}}

### 6.3 Damping removes the oscillation but not the gap

If the oscillation caused the extrapolation gap, damping it should close the gap. It did not (Table 3, Figures 1b and 2). The derivative term cut the energy range from 2.44 to 0.48 decades (P1, 1.96 decades, pooled s.e. 0.15), but extrapolation went down rather than up (damped − slow = −0.139, pooled s.e. 0.147; P2 failed) and stayed far below LayerNorm (−0.356, pooled s.e. 0.162; P3 failed). The verdict was **mechanism not supported**. Figure 2 shows why a smooth activity trace is not enough: damped seeds with almost flat energy span the whole range from failure to near-perfect extrapolation.

<p class="caption"><strong>Table 3.</strong> Damping study, 5×5 mazes, development sets, 10 seeds per arm.</p>

{{table_damping}}

![Figure 2](figures/fig2-damping.png)

<p class="caption"><strong>Figure 2.</strong> Damping study, one point per seed: energy range against extrapolation. Low energy range does not imply extrapolation.</p>

**Progressive loss (descriptive).** Training the same three arms with the progressive loss (Table 4, 5 seeds each) raised every arm and left the order unchanged; LayerNorm with the progressive loss was the strongest configuration in this project, all five seeds at 0.92 or above.

<p class="caption"><strong>Table 4.</strong> Progressive-loss add-on, 5×5 mazes, development sets, 5 seeds per arm.</p>

{{table_progressive}}

### 6.4 Held-out evaluation confirms the comparison

All {{models}} trained models were evaluated, without retraining, on fresh mazes from a seed range reserved since the start of the project. The confirmatory comparison came out as predeclared: LayerNorm {{heldout_ln}} against slow astrocytes {{heldout_astro}}, a difference of {{heldout_gap}} with pooled s.e. {{heldout_pooled}} ({{heldout_ratio}} s.e.; **confirmed**). For the same models, held-out minus development extrapolation was {{dev_heldout_mean}} on average and at most {{dev_heldout_max}} for any model, so the development sets were not special.

<p class="caption"><strong>Table 5.</strong> Held-out evaluation. Extrapolation on reserved-seed mazes of the training size; exact-match on larger mazes (9×9 for 5×5 models, 13×13 for 7×7 models) at 4T and 8T.</p>

{{table_heldout}}

Larger mazes are harder for every regulator (Figure 3). Trained on 5×5 mazes, no arm passes 0.66 on 9×9 mazes; the best is LayerNorm with the progressive loss. None of the {{slow_models}} lattices with a slow astrocyte diverged on the larger mazes ({{slow_diverged}} of {{slow_models}}), whereas every unregulated pilot lattice did. On the 7×7 task the unregulated lattice is again the best on 13×13 mazes, and the slow astrocyte is not below LayerNorm there; with 5 seeds that difference is not resolved.

![Figure 3](figures/fig3-larger.png)

<p class="caption"><strong>Figure 3.</strong> Exact-match on larger mazes against read-out ticks, mean ± s.e. over seeds.</p>

## 7 Seeds split rather than spread

Figure 4 shows held-out extrapolation per seed. Outcomes are bimodal: a run either learns something that extrapolates or it does not. Thirteen of 15 naive LayerNorm seeds are above 0.85, one is at 0.59 and one at 0.09; the damped astrocyte arm has four seeds near 0.97 and five below 0.35. A mean with a standard error describes such a mixture poorly, and at 5–15 seeds per arm a single failed seed moves the mean by 0.06–0.2. The rules we fixed were stated on means and their verdicts stand; a follow-up should predeclare the count of seeds that extrapolate as well.

![Figure 4](figures/fig4-seeds.png)

<p class="caption"><strong>Figure 4.</strong> Held-out extrapolation, one point per seed; bars show mean ± s.e.</p>

## 8 Limitations

The evidence comes from one task family and two maze sizes, with 5–15 seeds per arm; gains below about 0.3 in extrapolation could not have been detected. The astrocyte is one design among many — slow, territorial, diffusively coupled gain control — and other glial functions, such as gating plasticity rather than activity, were not tested. Training was short (10,000–12,000 steps) and the progressive-loss weight was taken from Bansal et al. rather than tuned. The first three experiments reused the same development sets; the held-out evaluation addresses this for the trained models but adds no training seeds.

## 9 Conclusion

On a task built to reward thinking longer, slow astrocyte-like homeostasis kept a 3D recurrent lattice stable but did not let it extrapolate as well as LayerNorm, before or after its oscillation was damped, with or without the progressive loss, on development or held-out mazes. When the task changed, the instability that motivated the regulator disappeared. For glia-like regulation to earn its place, the next test should be a setting where normalization is unavailable or harmful, or a role for glia that normalization does not play, such as regulating where and how fast the network learns.

## Data and code

Code, decision rules, seed ledgers and per-run records are in the project repository (`research/neuroglial_lattice`); every table and figure in this draft is generated from the run records by `paper/build.py`. [Repository link to be added at release.]

## References

- Araque, A., Parpura, V., Sanzgiri, R. P., & Haydon, P. G. (1999). Tripartite synapses: glia, the unacknowledged partner. *Trends in Neurosciences*, 22(5), 208–215.
- Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016). Layer normalization. arXiv:1607.06450.
- Ballas, N., Yao, L., Pal, C., & Courville, A. (2016). Delving deeper into convolutional networks for learning video representations. *ICLR*.
- Bansal, A., Schwarzschild, A., Borgnia, E., Emam, Z., Huang, F., Goldblum, M., & Goldstein, T. (2022). End-to-end algorithm synthesis with recurrent networks: Logical extrapolation without overthinking. *NeurIPS*. arXiv:2202.05826.
- Bushong, E. A., Martone, M. E., Jones, Y. Z., & Ellisman, M. H. (2002). Protoplasmic astrocytes in CA1 stratum radiatum occupy separate anatomical domains. *Journal of Neuroscience*, 22(1), 183–192.
- Butkus, E., Garzón Gupta, K., & Kriegeskorte, N. (2026). Growing a neural network in breadth, depth, and time. arXiv:2605.25174.
- Carandini, M., & Heeger, D. J. (2012). Normalization as a canonical neural computation. *Nature Reviews Neuroscience*, 13, 51–62.
- Dong, Z., & He, W. (2026). Astrocyte-gated multi-timescale plasticity for online continual learning in deep spiking neural networks. *Frontiers in Neuroscience*, 19, 1768235.
- Halassa, M. M., & Haydon, P. G. (2010). Integrated brain circuits: astrocytic networks modulate neuronal activity and behavior. *Annual Review of Physiology*, 72, 335–355.
- Harnack, D., Pelko, M., Chaillet, A., Chitour, Y., & van Rossum, M. C. W. (2015). Stability of neuronal networks with homeostatic regulation. *PLoS Computational Biology*, 11(7), e1004357.
- Iskar, B., & Barros, M. T. (2025). Multiscale astrocyte network calcium dynamics for biologically plausible intelligence in anomaly detection. arXiv:2511.03993.
- Kalchbrenner, N., Danihelka, I., & Graves, A. (2016). Grid long short-term memory. *ICLR*.
- Knutson, B., Rabeendran, A. C., Ivanitskiy, M., Pettyjohn, J., Diniz-Behn, C., Wu Fung, S., & McKenzie, D. (2024). On logical extrapolation for mazes with recurrent and implicit networks. arXiv:2410.03020.
- Kozachkov, L., Kastanenka, K. V., & Krotov, D. (2023a). Building transformers from neurons and astrocytes. *PNAS*, 120(34), e2219150120.
- Kozachkov, L., Slotine, J.-J., & Krotov, D. (2023b). Neuron-astrocyte associative memory. arXiv:2311.08135.
- Linsley, D., Kim, J., Veerabadran, V., & Serre, T. (2018). Learning long-range spatial dependencies with horizontal gated recurrent units. *NeurIPS*. arXiv:1805.08315.
- Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. *ICLR*.
- Mia, M. Z. A., Bal, M., & Sengupta, A. (2026). RMAAT: Astrocyte-inspired memory compression and replay for efficient long-context Transformers. arXiv:2601.00426.
- Schwarzschild, A., Borgnia, E., Gupta, A., Huang, F., Vishkin, U., Goldblum, M., & Goldstein, T. (2021). Can you learn an algorithm? Generalizing from easy to hard problems with recurrent networks. *NeurIPS*. arXiv:2106.04537.
- Tran Bao, H., Nguyen, C. D., Nguyen, D. A., & Hoang, T.-T. (2025). Learning to stop overthinking at test time. arXiv:2502.10954. [Author names as listed on arXiv: Hieu Tran Bao, Nguyen Cong Dat, Nguyen Duc Anh, Hoang Thanh-Tung; check the order of family and given names.]
- Turrigiano, G. G. (2008). The self-tuning neuron: synaptic scaling of excitatory synapses. *Cell*, 135(3), 422–435.
- Yang, X.-W., Han, Z., Zhang, X.-H., Wei, W.-D., Shao, J.-J., Guo, L.-Z., & Li, Y.-F. (2026). Stabilizing recurrent dynamics for test-time scalable latent reasoning in looped language models. *ICML*. arXiv:2605.26733.

## Appendix A: revision notes (remove before submission)

- References checked on 2026-11-20: every arXiv entry against the arXiv API (titles, authors, dates), every journal
  entry against Crossref (title, authors, volume, pages), and every statement about a cited work against its abstract
  (Europe PMC or arXiv). Linsley et al. (2018) had a wrong co-author in draft 1; the claim about Halassa & Haydon
  (2010) was replaced by one their abstract supports, with Bushong et al. (2002) for astrocyte domains.
- Statements about the added works rest on their abstracts, not full texts. Bansal et al. (2022) was read in full.
- Check the order of the Vietnamese author names of Tran Bao et al. (2025) on the paper itself.
- Venue (checked 2026-11-20): TMLR accepts on rolling basis and judges whether claims are supported by evidence
  and of interest, not novelty — the best fit for a careful negative result. ICLR 2027 workshops (26–30 April
  2027; workshop decisions by 26 February 2027) are not listed yet; check for a negative-results or NeuroAI
  workshop when the list appears. An arXiv preprint can go first; port to the chosen LaTeX template.
