# Glial plasticity gating (H3): prior-art check and draft design

Status: **draft, 2026-12-07. Not predeclared. No code and no runs yet.** Nothing below is a decision rule until a
later commit marks it as one; until then any part may change.

## Question

H3 from the literature review: a glial unit per territory of a 3D recurrent lattice gates *learning* (plasticity),
not activity, and this reduces catastrophic forgetting when tasks are learned one after another. The first paper
(`../neuroglial_lattice`) found that slow astrocyte-like gain control does not beat LayerNorm at keeping activity in
range. Its conclusion names this as the next test: a role for glia that normalization does not play.

## Prior art (checked 2026-12-07)

Sources were checked against the arXiv API or the publisher page. A dash means it was not found in the text that
was read.

| Work | Network and learning | What gates plasticity | Spatial? | Baselines and controls |
| --- | --- | --- | --- | --- |
| Velez & Clune 2017, PLOS ONE 12(11):e0187736 (arXiv:1705.07241) | Evolved 5-layer feedforward nets (5-12-8-6-2), 2D node positions, Hebbian lifetime learning, no gradient descent | Two hand-placed point sources of a diffusing modulator, released by season-specific food feedback, Gaussian fall-off within radius 1.5 | Yes: learning is up- or down-regulated in a spatial region | Non-diffusion neuromodulation; no EWC, no random-gating or layout control (not found) |
| Masse et al. 2018, PNAS (arXiv:1802.01569), XdG | Gradient descent, feedforward and recurrent | A random, fixed, task-specific set of units is silenced (activity gating, 80% gated); task identity given | No | Strong only with synaptic stabilization (SI, EWC) |
| Beaulieu et al. 2020 (arXiv:2002.09571), ANML | Meta-learned | A neuromodulatory network gates the forward pass and so indirectly the plasticity | No | OML and others |
| Iyer et al. 2022 (arXiv:2201.00042), Active Dendrites | Gradient descent | Dendritic segments route context-specific activity | No | Meta-World, permuted MNIST |
| Hong & Pavlic 2022 (arXiv:2204.04297) | Random fixed weights plus learned per-task modulation | Per-task modulation parameters | No | Standard CL |
| Gong et al. 2023 (arXiv:2311.03508) | Neuron-synapse-astrocyte model, bandit tasks | Slow astrocyte loop as meta-plasticity across contexts | No | Homogeneous networks, bandit algorithms |
| Dong & He 2026, Front. Neurosci. (doi:10.3389/fnins.2025.1768235), AGMP | Deep spiking nets, local three-factor learning | One slow scalar "astrocyte" per neuron gates the eligibility-trace update | No territories, no diffusion | EWC, online rules; GEM is better than AGMP |
| Rohani et al. 2026 (arXiv:2608.04358), NeuMoSync | Gradient descent | Neuron-specific modulation of activity and plasticity from a global module | No | Plasticity-loss and CL benchmarks |
| Wilmes & Clopath 2020 (bioRxiv 10.1101/2020.09.10.291120) | Spiking recurrent networks | Plasticity gate opened in a subpopulation | Subpopulation | Stability, not continual learning |

**What is taken.** That localizing *where* a network learns can reduce forgetting was shown, in principle, by
Velez & Clune (2017), on a toy task with evolved feedforward nets. Gating units per task (XdG), meta-learned gating
(ANML), per-neuron astrocyte gates (AGMP) and per-neuron modulation (NeuMoSync) also exist.

**What is not found.** (i) Territorial, diffusively coupled glial gating of plasticity in a gradient-trained
*recurrent* network in which every region takes part in every computation; (ii) a test of whether the spatial
structure matters at all, against gating the same amount of plasticity at random; (iii) any comparison of spatial
modulation with per-parameter consolidation (EWC, SI). The contribution would rest on (ii) and (iii), not on the
idea of spatial gating.

## A constraint found while checking: territories need their own synapses

The lattice of the first paper uses one $3\times3\times3$ convolution shared by every cell. A territory therefore
owns no parameters: gating "its" learning can only reweight how much each region contributes to the same shared
gradient, which protects nothing. A real test of H3 needs territory-owned weights. Draft choice: each territory
($2\times4\times4$ cells, 27 territories on the $6\times12\times12$ lattice) has its own $3\times3\times3$ kernel.
This keeps the same arithmetic per tick as the shared convolution (each cell is still multiplied once), raises the
parameter count about 27-fold (≈0.75 M at 32 channels) and gives up translation invariance, so larger-maze
extrapolation is no longer a goal here.

## A risk to state before any run

In a recurrent lattice every territory takes part in every task's computation. Freezing some territories does not
protect a function whose signals also pass through territories that keep learning; per-parameter methods (EWC)
protect by importance wherever it lies. The prediction to beat is therefore: territorial gating works like a
coarse EWC, better than unprotected training and worse than EWC. H3 is interesting only if it beats that
prediction, or if localized plasticity makes the lattice organize into task-specific territories (as Velez & Clune
reported for their modules), which can be measured by knocking out territories.

## Draft kill test (to be fixed before any run)

- **Tasks, learned in order:** T1 the maze-path task of the first paper ($5\times5$ mazes, $T = 32$); T2 flood fill
  (mark every open cell connected to a seed cell in a random obstacle field). The inputs differ, so the task can be
  read from the input; task boundaries are known during training for every arm.
- **Arms:** fine-tuning (no protection); EWC; glial territorial gate; random-territory gate that freezes the same
  number of territories as the glial arm chose, picked at random; joint training on both tasks as a capacity
  reference.
- **Measures:** exact-match on T1 after T2 (retention), on T2 (learning), and their mean; territory knock-out maps.
- **Shape of the rule:** H3 survives only if the glial arm retains T1 better than fine-tuning *and* better than the
  random-territory gate, each by more than 2 pooled s.e., without losing more than a fixed margin on T2. Otherwise
  the line stops, as the first paper's did.
- **Size:** 5 seeds per sequential arm, 3 for joint training, about 25 fits on Kaggle T4; a smoke fit first, to
  measure time per fit and to check that fine-tuning forgets and joint training learns both tasks.
