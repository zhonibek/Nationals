# Glial plasticity gating (H3)

Status: **decision rules predeclared 2026-12-08, before any run** (section "Decision rules"). The prior-art check
and the design draft of 2026-12-07 are kept below as they were written; where the rules differ from the draft, the
rules hold. Results are appended to the log at the end, never edited into the rules.

Code: `glplast/` (tasks, territory lattice, training, jobs, decisions), tests in `tests/`
(`python -m unittest discover -s tests`, CPU only, about 10 s).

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

## Decision rules (predeclared 2026-12-08, before any run)

The code that applies these rules is `glplast/decide.py`, committed with them; its constants are the numbers
below. Every fit runs `glplast.train` on an approved NVIDIA T4 through `glplast.jobs`, which refuses used seeds.

### Model, tasks and arms

- **Lattice.** $6\times12\times12$ cells, 32 channels, leak 0.5, LayerNorm over channels (no affine parameters).
  Every territory of $2\times4\times4$ cells (27 in all) owns its $3\times3\times3$ kernel and bias; the 9 bottom
  territories own the input encoder of their columns, the 9 top territories the read-out. About 0.75 M parameters.
  Initialisation as PyTorch's convolutions, independently per territory.
- **Tasks.** Task 1: maze path ($5\times5$ rooms, path length 2 to 24). Task 2: flood fill (inner cells walls with
  probability 0.40, region of at least 8 cells reaching at most 24 steps from the seed, no goal marker). Batch 64,
  read-out and loss (binary cross-entropy) at tick 32, AdamW at $10^{-3}$, no weight decay, gradient-norm clip 1.0,
  a fresh optimizer for each task.
- **Sequential fit.** Task 1 is learned once from the seed; then every arm starts from that same model and learns
  task 2 from the same task-2 data. The arms differ only in task 2:
  - `finetune`: everything plastic;
  - `random:q`: $k = \mathrm{round}(27q)$ territories frozen, chosen by a permutation fixed by the seed;
  - `glia:q`: $k$ territories frozen, chosen by the glial units: each territory's importance is the loss reduction
    its own parameters produced during task 1, $\sum_{\text{steps}} \sum_{\theta \in \text{territory}}
    -g_\theta\,\Delta\theta$ (the path integral of Zenke et al. 2017, with the unclipped gradient), smoothed by one
    diffusion step between face-neighbouring territories at rate $1/6$; the $k$ most important are frozen;
  - `ewc:lambda`: everything plastic, with the penalty $\frac{\lambda}{2}\sum F(\theta-\theta_1)^2$, $F$ the
    empirical Fisher of task 1 from 256 single-example gradients.
  Frozen means a zero gradient for every parameter the territory owns; the fit checks that those parameters end
  exactly where task 1 left them.
- **Joint fit (reference).** Both tasks at once, 32 + 32 examples per batch, twice the steps of one task.
- **Measures.** Exact-match at tick 32 on fixed sets of 1,024 mazes (seed 8,700,001) and 1,024 flood fields
  (8,700,002): *task 1 after task 1*, *retained* (task 1 after task 2) and *learned* (task 2 after task 2).
  Descriptive: exact-match at tick 64, curves every 1,000 steps on 256 of each, the importance map, and a knock-out
  map (exact-match with each territory silenced, 512 of each set).

### Stage 0: timing (seeds 9,700,000 sequential and 9,700,001 joint)

200 steps per task; arms `finetune random:0.5 glia:0.5 ewc:100`. A pipeline check: only seconds per step are read
(wall-clock of the fit divided by its training steps, evaluations included). The steps per task are 10,000 if
$5 \times 10{,}000$ steps of the slowest timing fit take at most 5.5 hours, else 5,000 if those do, else the study
stops for a dated amendment before any further run. No accuracy of stage 0 enters any decision.

### Stage 1: calibration (seeds 9,700,010 sequential and 9,700,011 joint)

Steps per task from stage 0. Sequential arms: `finetune`, `random:q` for $q \in \{1/3, 1/2, 2/3\}$ and `ewc:lambda`
for $\lambda \in \{1, 10, 10^2, 10^3, 10^4, 10^5\}$. The glial arm does not run in stage 1.

- F1: task 1 after task 1 must reach 0.9. Otherwise stop for a dated amendment.
- F2: fine-tuning must leave retained task 1 at or below 0.5, or there is too little forgetting to test. Otherwise
  stop and redesign.
- F3 (descriptive): whether the joint fit reaches 0.9 on both tasks.
- $q$ is the largest fraction at which the random-territory arm still learns task 2 to 0.9, and $\lambda$ the
  largest value at which EWC does. Both are chosen on task-2 learning alone, never on retention. If no $q$ or no
  $\lambda$ qualifies, stop and redesign.

### Stage 2: the kill test (sequential seeds 9,710,000 to 9,710,004; joint seeds 9,710,100 to 9,710,102)

Arms `finetune`, `random:q`, `glia:q`, `ewc:lambda` with stage 1's $q$ and $\lambda$. A seed is valid if task 1
reached 0.9 and all four arms completed; fewer than 4 valid seeds is **incomplete** (declared replacement seeds from
9,710,010 on, written here before they run). Over the valid seeds, with paired differences and their standard
errors:

- P1: retained(glia) − retained(finetune) above 2 paired s.e.;
- P2: retained(glia) − retained(random) above 2 paired s.e.;
- P3: mean learned task 2 of the glial arm at least 0.9.

**H3 survives** if P1, P2 and P3 all hold; otherwise **no-go**. Descriptive, whatever the verdict: glia − EWC on
retained and on learned (paired, with s.e.), the joint fits, the importance and knock-out maps, and the prediction
stated above (territorial gating as a coarse EWC: better than fine-tuning, worse than EWC).

What each verdict means for the project, fixed now: **survives** → a full study with its own predeclared rule (more
seeds, a standard continual-learning benchmark, SI and XdG as further baselines, the no-diffusion ablation);
**no-go** → the H3 line stops and the result is written up as a negative result.

### Preservation

As for the first paper: every fit's archive is kept with its SHA-256, copied to the computer and to the private
Drive folder before the next job; a fit lost with its runtime keeps a marker and its seed stays consumed; seeds are
added to `glplast/consumed_seeds.json` in the commit that records the results.

## Amendment 1 (2026-12-09, after the stage 0 reading, before any further run)

Stage 0 read "stop: too slow, amend the design" (see the log). Nothing about the hypothesis was seen: no accuracy of
stage 0 was read. The causes were speed, not design: the territory layer trains at 1.05 s per step in plain PyTorch,
and the rule divided each arm's fixed evaluation and knock-out time (about 6 minutes) by only 200 steps. Changes:

1. **Steps per task: 5,000**, chosen by the author on 2026-12-09: the fallback the first rule named. Stages 1 and
   2 run 5,000 steps per task (10,000 for joint fits); curves stay every 1,000 steps.
2. **The layer runs under `torch.compile` on the GPU** (`glplast.train --compile auto`, the default). The function
   is unchanged; before any training each fit compares the compiled layer with the eager one on a fixed random state
   (its own generator) and refuses to train unless output and kernel gradient agree to $10^{-4}$ relative; the check
   is written to `run.json` ("compiled"). Measured on the T4: 0.48 to 0.53 s per step instead of 1.00.
3. **Stage 0b replaces the timing reading** (seeds 9,700,002 sequential and 9,700,003 joint; the same arms and 200
   steps as stage 0, on the compiled code). Read by `python -m glplast.decide timing` (the first rule stays as
   `timing-v1`): training seconds per step is the slowest phase's rate between its last two logged steps (after
   compiling), and the fixed time is what each timing fit spent beyond its training steps (per arm for the
   sequential fit), counted twice. Projected at 5,000 steps: a stage 2 sequential fit
   ($5 \times 5{,}000$ steps and 4 arms' fixed time) and a joint fit ($10{,}000$ steps) must each fit 5.5 hours, and
   a stage 1 sequential fit ($11 \times 5{,}000$ steps and 10 arms' fixed time) must end before the fit's 11-hour
   limit. Then **go**; otherwise stop for a further dated amendment. No accuracy of stage 0b enters any decision.
4. **Stage 1 fits run without knock-out maps** (`--knockout-count 0`): no stage 1 reading uses them, and they cost
   about 4 minutes per arm. Stage 2 keeps them.
5. **Platform.** Any approved NVIDIA T4 (Kaggle or Colab), as the rules already said; a fit runs where a session
   long enough for it is available (a stage 1 fit needs about 9 to 10 hours, so Kaggle). Stage 0's two fits stay
   consumed and are not used again.

## Amendment 2 (2026-12-11, after the stage 0c reading, before any further run)

Stage 0c read "stop" (see the log): a stage 1 fit was projected at 12.1 hours, over the 11-hour limit. The cause was
an implementation detail of Amendment 1: the compile check ran on a batch of 8, after which the compiler served every
later batch size with shape-generic kernels, 0.64 s per step on the T4 instead of 0.44 with kernels for the fixed
batch (measured in the stage 0c runtime with random weights; `runs/h3-timing-c/colab/bench4.py`). Change: the layer
is compiled with static shapes (`torch.compile(..., dynamic=False)`), so each batch size gets its own kernels; the
function, the check and everything else stay as in Amendment 1. **Stage 0d** repeats the timing fits on this code
(seeds 9,700,006 sequential and 9,700,007 joint) and is read by the same rule (`glplast.decide timing`).

## Amendment 3 (written 2026-12-11, before any stage 1 fit ran; takes effect only if the Kaggle stage 1 job has not started by 2026-12-12 09:00 local)

Stage 1's sequential fit needs 8 to 9 hours on one T4; Kaggle, which allows such sessions, has not started a GPU job
since 2026-12-08, and a free Colab session is shorter. Then stage 1 runs in parts that compute the same thing:

1. **Part A** (study h3-calib-a): the sequential fit of seed 9,700,010 with the arm `finetune` only (it trains task 1
   and saves its model), and the joint fit of seed 9,700,011. About 1.4 hours each.
2. **Part B** (study h3-calib-b), after part A is preserved: three continuation fits of seed 9,700,010 that load part
   A's saved task-1 model (`glplast.train --task1-from`, packed into the packet by its hash) instead of training task
   1: `random:0.3333 random:0.5 random:0.6667`; `ewc:1 ewc:10 ewc:100`; `ewc:1000 ewc:10000 ewc:100000`. About 2.1
   hours each. Everything an arm uses is unchanged: the task-1 weights, the frozen sets (from the seed), the task-2
   data (from the seed) and the Fisher (recomputed from the same model and seed). On the CPU the parts give exactly
   the results of one whole fit (tested); on a GPU they differ only by floating-point rounding, as reruns do.
3. **Reading.** `glplast.decide` merges each continuation into the fit that trained its task 1, only if the loaded
   model is byte for byte the model that fit saved, and applies the stage 1 rules unchanged to the merged fit.
4. The queued Kaggle job (`notebook6aa49c56bc` Version 1, which never started) is stopped first, so seeds 9,700,010
   and 9,700,011 are exposed only by these parts. All other stage 1 settings (5,000 steps per task, no knock-out
   maps) and the stage 1 rules stay as they are. Each part is preserved (computer and Drive) before the next starts.

## Amendment 4 (2026-12-12, after part A was preserved, before any part B fit ran and before any stage 1 result was seen)

Free Colab now allows about 1 to 3.5 hours of T4 at a time (on 2026-12-12 the resources panel gave "at most 1 h 20
min" after part A), shorter than a three-arm part B fit (about 2.2 hours), and a runtime cut off mid-fit loses the
fit. So part B (Amendment 3, item 2) runs as **nine one-arm continuation fits** from the same part A task-1 model
(sha256 ad4681ff…c845), in this order: `random:0.3333`, `random:0.5`, `random:0.6667`, `ewc:1`, `ewc:10`, `ewc:100`,
`ewc:1000`, `ewc:10000`, `ewc:100000`; about 50 minutes each. Each arm is computed alone exactly as inside a whole fit
(it restarts from the task-1 weights, its frozen set and task-2 data come from the seed, its Fisher from the same
model and seed, and training uses no global random state; tested on the CPU for an arm run alone). A fit starts only
when the resources panel allows more than its expected length. If a runtime is lost before a fit's archive is
preserved, the loss is recorded and that one arm is rerun from the same task-1 model (nothing from the lost run is
seen; the arm is a deterministic function of the model and the seed). The three-arm part B packet built earlier
(sha256 56fd0aa0…9517) was never run. The arms, the reading (merge, then the stage 1 rules) and everything else stay
as they are.

## Log

- 2026-12-08: rules above committed before any run (36f858a).
- 2026-12-08: stage 0 (timing) started. Campaign `runs/h3-timing/campaign.json` (study h3-timing; fit 0 sequential
  seed 9,700,000, fit 1 joint seed 9,700,001; 200 steps per task), packet `packet-h3-timing.zip` (sha256
  1a2b1cb2…fbd1f, code commit 32575d8), private Kaggle dataset `glplast-h3-packets`, notebook
  `notebookcf4d1eac5b` Version 1 with GPU T4 x2 (cell sha256 da8b5920…8693, checked by downloading the notebook).
- 2026-12-08 23:10 local: Version 1 had stayed "Queued" for about 10.5 hours without starting (output 0 B, GPU
  quota untouched); it was stopped and the same cell, checked again, was saved as Version 2. Nothing had run, so the
  seeds and packet are unchanged.
- 2026-12-08 23:55 local: Version 2 still queued after 43 minutes. A one-minute interactive GPU request on the same
  notebook reported "position in the queue is 1459" and was cancelled at once: Kaggle's T4 pool is saturated, not
  the account (GPU quota used 0 of 30 h, phone verified). Version 2 stays queued and runs unattended when a T4 frees.
- 2026-12-09 01:00 local: Version 2 still queued (about 1 h 50 min). Kaggle's product-feedback thread 757624
  ("Notebook Sessions Stuck in Queue") has reports of the same symptom from other users, posted 1 and 7 hours
  earlier, one with GPU quota almost untouched; no staff answer there yet. That report also says some sessions start
  with no GPU attached: the job then stops before training (`require_t4` refuses a missing or non-T4 device), so no
  seed would be exposed. The plan stays on Kaggle T4; the platform is not changed while it waits, because the first
  paper found differences between platforms.
- 2026-12-09 10:35 local: Version 2 still queued after about 11.5 hours; stopped (Cancelled, output 0 B, never
  started, so no seed was exposed). Stage 0 moved to Google Colab, whose free T4 the rules above already allow
  ("an approved NVIDIA T4"); same packet (sha256 1a2b1cb2…fbd1f), one fit at a time, each preserved before the next.
- 2026-12-09, stage 0 on Colab (notebook `Untitled4.ipynb`, runtime "T4 GPU"; device checked in the runtime: Tesla T4,
  15360 MiB, driver 580.82.07, GPU-7960e3c7…8321; torch 2.14.1+cu130; packet verified, 7 files, commit 32575d8).
  One-line cells generated from the packet's cell code with the Colab paths (`runs/h3-timing/colab/fit-0N.line`,
  sha256 b0433e11… and c2137033…, checked in the editor before running). Fit 0 (sequential, seed 9,700,000): exit 0,
  completed, 2,500 s, archive `h3-timing-fit-00.zip` sha256 3e82542c…89cd. Fit 1 (joint, seed 9,700,001): exit 0,
  completed, 766 s, archive sha256 3fc45f92…467c. `glplast.collect` (blind) matched both archives and every file
  inside them. Copies: this computer (`runs/h3-timing/out`) and the private Drive folder
  `RoboProof/glial-plasticity-h3-timing-t4-20261209` (fit 0 in two parts with a hash manifest, because the upload
  tool takes at most 10 MB; both copies downloaded back and matched). The runtime was then deleted.
- 2026-12-09, **stage 0 reading** (`python -m glplast.decide timing`): seconds per step 2.494 (sequential) and
  1.907 (joint); worst 2.494, so $5 \times 5{,}000$ steps would take about 17 hours: **stop: too slow, amend the
  design.** No accuracy of stage 0 was looked at. Where the time goes (from the training log, no accuracy): training
  1.05 s per step in every phase, and about 343 s per arm of fixed cost (final evaluation and the 27-territory
  knock-out); spread over only 200 steps, that fixed cost more than doubles the per-step figure the rule reads.
- 2026-12-09, speed check on the same T4 before deleting the runtime (random weights and inputs, no planned seed, no
  task data; `runs/h3-timing/colab/bench*.py`), seconds per training step at batch 64 and 32 ticks: the packet's layer
  1.00; one grouped conv3d per territory (same function, 1.57 GB instead of 6.85 GB) 1.51; 27 shifted 32×32 products
  1.37; the packet's layer under `torch.compile` 0.48–0.53, the shifted form compiled 0.60. Compiling the whole
  model had not finished compiling after five minutes and was stopped. The amendment the rule asks for is not yet
  written.
- 2026-12-09: the author chose 5,000 steps per task; Amendment 1 above written and committed before stage 0b.
- 2026-12-09 12:38 local: stage 0b started on Colab (packet `packet-h3-timing-b.zip` sha256 04407735…3842, code
  commit f951b1f; same runtime type, Tesla T4). Fit 0 (seed 9,700,002) passed the compile check and was training
  task 1 (step 100 logged at 129 s; 0.68 s per step over steps 1 to 100, which include the first compilations) when
  the computer running the browser went to sleep at about 12:42; the browser stayed disconnected until 2026-12-11 and
  the runtime was gone. **Exposure-loss marker:** fit 0 of stage 0b was lost before preservation (no archive, no
  evaluation seen); fit 1 (seed 9,700,003) never started. Both seeds are retired in `consumed_seeds.json`.
- 2026-12-11: stage 0b is replaced by **stage 0c**, the same timing fits and the same reading (Amendment 1, item 3)
  on seeds 9,700,004 (sequential) and 9,700,005 (joint). The computer is kept awake while a fit runs.
- 2026-12-11, stage 0c on Colab (packet `packet-h3-timing-c.zip` sha256 2faa6346…7f93, code commit 08b5fcd; Tesla T4,
  GPU-544dd4b1…f019; torch 2.14.1+cu130; packet verified, 8 files; cells `runs/h3-timing-c/colab/fit-0N.line`, sha256
  89d0ee9b… and 8e5d37b9…, checked in the editor). The compile check passed in both fits (output and kernel gradient
  identical to the eager layer). Fit 0 (sequential, seed 9,700,004): exit 0, completed, 1,824 s, archive sha256
  88f437bc…502d. Fit 1 (joint, seed 9,700,005): exit 0, completed, 540 s, archive sha256 07db0d11…de8c. Blind
  `glplast.collect`: both archives and all files matched. Copies: `runs/h3-timing-c/out` and the private Drive folder
  `RoboProof/glial-plasticity-h3-timing-c-t4-20261211` (fit 0 in two parts with a manifest; both downloaded back and
  matched). Fit 0 was preserved on both before fit 1 started.
- 2026-12-11, **stage 0c reading** (`python -m glplast.decide timing`, Amendment 1): training 0.666 to 0.685 s per
  step; fixed time 286 s per arm and 262 s for the joint fit; projected at 5,000 steps per task: stage 2 sequential
  5.39 h, joint 2.05 h, stage 1 sequential 12.06 h, over the 11-hour limit: **stop: too slow, amend the design.** No
  accuracy was looked at. Amendment 2 above follows.
- 2026-12-11, stage 0d on Colab (packet `packet-h3-timing-d.zip` sha256 7d913886…1a0c, code commit 46feee2; same
  runtime as stage 0c). Fit 0 (seed 9,700,006) finished with exit 0 and printed its archive line (sha256 7ce8ac75…70da,
  13,887,709 bytes), but while the browser extension was disconnected the Colab runtime was replaced (the new one
  booted at about 07:24 UTC, another GPU), before the archive was downloaded. **Exposure-loss marker:** stage 0d fit 0
  lost before preservation; no evaluation was seen. Only training-log timing had been watched during the run
  (0.47 to 0.49 s per step), which is not a reading. Fit 1 (seed 9,700,007) never started. Both seeds are retired.
- 2026-12-11: stage 0d is replaced by **stage 0e**, the same fits and reading on seeds 9,700,008 (sequential) and
  9,700,009 (joint), code unchanged. Each fit cell now starts the browser download of its own archive as soon as the
  fit ends, so no fit waits in a runtime for a later step.
- 2026-12-11, stage 0e on Colab (packet `packet-h3-timing-e.zip` sha256 18f379e4…5cf0, code commit f113988, the same
  code as stage 0d; Tesla T4 GPU-e5018204…e7d8; torch 2.14.1+cu130; packet verified, 8 files; cells
  `runs/h3-timing-e/colab/fit-0N.line`, sha256 4cf0ccb4… and 72adc25f…, checked in the editor; each cell downloads its
  archive when the fit ends). Fit 0 (sequential, seed 9,700,008): exit 0, completed, 1,618 s, archive sha256
  c109507a…2987. Fit 1 (joint, seed 9,700,009): exit 0, completed, 452 s, archive sha256 a03db257…1d36. The archive
  lines were read from the notebook output and match the downloaded files; blind `glplast.collect` matched every
  file. Copies: `runs/h3-timing-e/out` and the private Drive folder `RoboProof/glial-plasticity-h3-timing-e-t4-20261211`
  (fit 0 in two parts with a manifest; both downloaded back and matched); fit 0 was preserved on both before fit 1
  started. The runtime was then deleted.
- 2026-12-11, **stage 0e reading** (`python -m glplast.decide timing`): training 0.466 to 0.478 s per step; fixed time
  284 s per arm and 259 s for the joint fit; projected at 5,000 steps per task: stage 2 sequential 3.95 h, joint
  1.47 h, stage 1 sequential 8.89 h: **go: 5,000 steps per task.** No accuracy was looked at. Stage 1 is next; its
  sequential fit (about 7.5 to 9 hours) needs a session longer than a free Colab one.
- 2026-12-11 13:40 local: **stage 1 (calibration) submitted.** Campaign `runs/h3-calib/campaign.json` (study h3-calib;
  fit 0 sequential seed 9,700,010, arms `finetune random:0.3333 random:0.5 random:0.6667 ewc:1 ewc:10 ewc:100
  ewc:1000 ewc:10000 ewc:100000`; fit 1 joint seed 9,700,011; both 5,000 steps per task and `--knockout-count 0`, per
  Amendment 1), packet `packet-h3-calib.zip` (sha256 9004aaae…a0fd, code commit 4fdaeef), private Kaggle dataset
  `glplast-h3-calib`, notebook `notebook6aa49c56bc` Version 1, GPU T4 x2, both fits in parallel on the two GPUs
  (cell sha256 57573615…8e7d, checked by downloading the notebook).
- 2026-12-11 15:10 local: stage 1 Version 1 still "Queued" after about 1.5 hours (output 0 B, GPU quota untouched);
  Kaggle's T4 queue has not recovered since 2026-12-08. It stays queued and runs unattended if a T4 frees.
- 2026-12-11 22:40 local: stage 1 Version 1 still queued after about 9 hours. Amendment 3 written (continuation fits,
  tested to reproduce one whole fit exactly on the CPU); it applies only if the job has not started by the morning.
- 2026-12-12 11:00 local: stage 1 Version 1 had not started (still "Queued" after about 21 hours, output 0 B), so
  **Amendment 3 takes effect.** The version was stopped (Active Events → Stop Session; now "Cancelled", 0 active
  events) before any part ran; seeds 9,700,010 and 9,700,011 were never exposed on Kaggle. Part A (study
  h3-calib-a, packet `packet-h3-calib-a.zip` sha256 26b1c733…efc58, code commit d75255f) runs next on Colab, one fit
  at a time.
- 2026-12-12 11:03 local (06:03 UTC): **part A fit 0 started** (sequential seed 9,700,010, arm `finetune`) on free
  Colab (notebook `Untitled4.ipynb`, cell sha256 63936760…22aa checked in the editor before running): packet sha256
  and `glplast.jobs verify` (8 files, commit d75255f) passed in the runtime; Tesla T4 15,360 MiB, driver 580.82.07,
  GPU-f65eb366-114e-fb87-4e09-bffd4cc3e8c2, torch 2.14.1+cu130. From here seeds 9,700,010 and 9,700,011 count as
  exposed whatever happens to the runtime.
- 2026-12-12 12:36 local: part A fit 0 finished (exit 0, 5,567 s; layer compile check difference 0). Archive
  `h3-calib-a-fit-00.zip` sha256 7560b933…32d7 (5,576,346 bytes), downloaded by the cell and checked blind against the
  ARCHIVE line (`glplast.collect`: completed, Tesla T4, 5 files match); saved model-task1.pt sha256 ad4681ff…c845.
  Archive and cell log copied to Drive (RoboProof/glial-plasticity-h3-calib-a-t4-20261212) and downloaded back with
  the same sha256. Seeds 9,700,010 and 9,700,011 added to the ledger.
- 2026-12-12 12:42 local: part A fit 1 started (joint seed 9,700,011) in the same runtime (same T4 UUID), cell sha256
  5e27a405…5225 checked in the editor before running.
- 2026-12-12, part A fit 1: at about 13:35 local the browser page lost its connection to the runtime (and the
  Chrome extension that drives it disconnected for a while); the runtime kept running, the fit finished (exit 0,
  5,491 s) and the cell's download arrived at 14:13 local. Archive `h3-calib-a-fit-01.zip` sha256 c99890cd…f2af
  (2,792,008 bytes), read from the ARCHIVE line in the tab that ran the cell (same T4 UUID as fit 0) and checked blind
  (`glplast.collect`: completed, 4 files match). The runtime ended later ("inactivity or maximum session length"),
  after the archive was saved. Archive and log copied to the same Drive folder and downloaded back with the same
  sha256. **Part A is complete and preserved**; no stage 1 result has been looked at.
- 2026-12-12 18:01 local: **part B fit 0 started** (continuation of seed 9,700,010, arm `random:0.3333`; study
  h3-calib-b, nine one-arm fits per Amendment 4, packet `packet-h3-calib-b.zip` sha256 da20e4a6…0106, code commit
  756a0e0) on a new free Colab runtime (notebook `Untitled2.ipynb`; resources panel: "at most 1 h 20 min" left, the fit
  needs about 50 minutes); cell sha256 f027ccb0…1f60 checked in the editor; packet sha256 and `glplast.jobs verify`
  (9 files) passed in the runtime; Tesla T4 15,360 MiB, driver 580.82.07, GPU-2f905561-1576-650a-e0d4-c28f6da91a81,
  torch 2.14.1+cu130.
- 2026-12-12 18:44 local: part B fit 0 (`random:0.3333`) finished (exit 0, 2,581 s; loaded task-1 model sha256
  ad4681ff…c845). Archive `h3-calib-b-fit-00.zip` sha256 d0fc089c…bb55 (2,790,060 bytes), checked blind against the
  ARCHIVE line (`glplast.collect`: completed, 4 files match), copied with its log to Drive
  (RoboProof/glial-plasticity-h3-calib-b-t4-20261212) and downloaded back with the same sha256.
- 2026-12-12 18:48 local: part B fit 1 (`random:0.5`) started in the same runtime (same T4 UUID; resources panel: "at
  most 50 min" left, fit 0 took 43 min, and the panel's figure had fallen 30 minutes over the previous 47), cell
  sha256 d2bd9b1b…0bab checked in the editor.
- 2026-12-12, **part B fit 1, attempt 1 lost** (arm `random:0.5`): the cell printed `fit 1 exit 0` and the ARCHIVE
  line (`h3-calib-b-fit-01.zip` sha256 72bce3e6…d958, 2,789,517 bytes, written in the runtime), but its download never
  arrived; by 20:04 local the runtime was gone ("no active sessions"; the free T4 allowance the panel had shown as
  "at most 50 min" ran out at about the time the fit ended). Nothing from that archive was seen. Marker kept in
  `runs/h3-calib-b/colab/fit-01-attempt1-lost.txt` and in the seed ledger; per Amendment 4 the arm is rerun from the
  same task-1 model. Working rule from now on: start a part B fit only if the panel shows at least 15 minutes more
  than the fit's expected length (about 45 minutes), i.e. at least 60 minutes.
- 2026-12-13 01:40 local: part B stays on Colab only (the user's decision; Kaggle, whose T4 queue has not started a
  job since 2026-12-08, is not used for stage 1). Colab refused a T4 ("cannot connect to a GPU because of usage
  limits"); the CPU fallback was declined and nothing ran. The remaining eight arms (fit 1 rerun, fits 2-8) resume when
  the free allowance returns, one fit at a time under the 60-minute rule.
- 2026-12-13 02:20 local: free Colab T4 time now goes first to the lattice paper's predeclared confirmation at 30
  seeds per arm (`research/neuroglial_lattice/README.md`, 60 fits, stop date 2026-12-31), because that paper has a
  submission date and Kaggle starts no GPU work. Part B's eight remaining arms resume on Colab when that study has
  ended; nothing about part B's design, seeds or order changes.
