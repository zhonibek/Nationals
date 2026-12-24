# Condensed research log

This is a shortened version of the project log. The full log is about 5,200 lines. It is kept with the code and is
available to the editor on request.

**What is kept.** Every predeclared rule with the commit that fixed it, every amendment, every verdict, every lost
run and its replacement, and every deviation that bears on how far a result can be trusted.

**What is left out.** Day-to-day operation: session limits, uploads and backup copies, costs, scheduling, hash
listings, operator logs, and interruptions that lost nothing.

**How to check the order.** `commits.txt` lists every commit that touched the project, in UTC, with identifying
names removed. Times below are local (UTC+5). The commit times come from the project's own repository, not from an independent
registry.

## 1. Rules and when they were fixed

| Study | Rule committed | First run | GPU | Verdict |
|---|---|---|---|---|
| Pilot, 5×5 | 2026-11-13 01:43, `87e8fde` | 2026-11-13 14:44 | MI300X | no-go |
| Replication, 7×7 | 2026-11-13 14:23, `7f097ca`; revised 15:25, `2232abf` | 2026-11-13 17:44 | MI300X | no-go |
| Damping | 2026-11-13 21:50, `89e21b5` | 2026-11-14 00:28 | MI300X | mechanism-not-supported |
| Progressive loss | 2026-11-13 22:52, `775bd4a` | 2026-11-14 02:55 | MI300X | descriptive, no rule |
| Held-out evaluation | 2026-11-17 17:20, `839dde8` | 2026-11-18 | T4 | confirmed |
| Reference network | 2026-11-21 03:15, `3f8548a` | 2026-11-21 03:16 | T4 | descriptive, no rule |
| Tuning, stages A and B | 2026-11-23 17:12, `a48ccc3` | 2026-11-24 | T4 | gap-remains |
| Reproduction check | 2026-11-27 22:11, `f318f38` | 2026-11-27 22:14 | T4 | follows the seed |
| Platform check | 2026-12-01 14:27, `e64058c` | 2026-12-01 | T4 | no shift detected; held-out verdict not replicated |
| Confirmation | 2026-12-13 01:56, `480c441` | 2026-12-13 11:08 | T4 | {{VERDICT_SHORT}} |
| Read-out check | 2026-12-23 21:28, `4708cae` | 2026-12-23 21:31 | T4 | gap-not-shown; recovers |
| Rhythm study | 2026-12-23 22:54, `238ea8b` | 2026-12-23 23:41 | T4 | not-confirmed; astrocyte-better-on-larger |
| Wider read-out check | 2026-12-24 02:44, `8f8c938` | 2026-12-24 10:46 | T4 | holds; no-gain; recovers |

The reproduction and platform checks were declared after the verdicts that prompted them, and before any of their own
runs. The read-out check was declared after the confirmation's verdict and an exploratory look, and before any of its
evaluations. The full text of the rules is in Appendix A of the paper and in the code: `campaign.py`, `damping.py`,
`heldout.py`, `tuning.py`, `platform_check.py`, `confirm.py`, `readout.py` and `rhythm.py`.

## 2. Studies before the confirmation

Extrapolation is the mean exact-match over in@4T, long@2T and long@4T. Values are mean ± standard error over seeds.

**Pilot (30 runs, 5 seeds per variant).** All runs completed. Astrocytes diverged in no seed and matched LayerNorm on
in@T, but were below it on in@4T, long@2T and long@4T, by 1.07 to 1.24 pooled s.e. The third condition failed.

**Replication on 7×7 mazes (30 runs).** Before launch the plan was cut from 10 seeds in two waves to 5 seeds in one
wave, because the pilot showed how slow the astrocyte variants were. Astrocyte minus LayerNorm was −0.032, −0.096 and
+0.007 on the three cells. No unregulated network diverged, unlike in the pilot.

**Damping (30 runs, 10 seeds per arm).** The derivative term cut the energy range by 1.96 decades (s.e. 0.15).
Extrapolation did not improve: damped minus slow −0.139 (s.e. 0.147), damped minus LayerNorm −0.356 (s.e. 0.162). A
power calculation made before any result showed that only a gain of about 0.32 would be detected.

**Progressive loss (15 runs, 5 seeds per arm).** Descriptive. Every arm improved and the order did not change.

**Held-out evaluation (105 models, no training).** LayerNorm 0.885 ± 0.063, slow astrocyte 0.660 ± 0.053, gap 0.225
(2.75 pooled s.e.). A first attempt was lost at model 53 of 105 when its runtime disconnected; the repeat gave
identical numbers for those 53 models.

**Reference network (12 fits).** Descriptive. The optimizer recipe was switched to that of the original code after a
200-step smoke fit diverged, before any accuracy existed. Nine fits were preserved and three lost with their runtimes: fit 4
(seed 9,400,004), fit 6 (9,400,006) and one of two replacements (9,400,011). Fit 6 had already printed a
development-set extrapolation of 0.969; it is reported separately and not pooled.

**Tuning, stage A (12 fits).**

- A timing rule fixed in advance cut the plan from 3 seeds per setting to 2.
- The study moved from Colab to Kaggle before its second fit, with the same GPU model, code and rules (`9eb62da`,
  2026-11-24 17:22).
- Fit 0 was first recorded as lost and later found preserved. The rule for accepting it was committed before its
  archive was opened (`8d1b642`, 2026-11-25 00:35). No hash printed by its runtime survived, so its check is weaker
  than the others.
- Selected: `t2-244`, with 0.414 ± 0.179. With 2 seeds per setting the selection is noisy.

**Tuning, stage B (30 fits, 15 fresh seeds per arm).** LayerNorm 0.887 ± 0.046, tuned astrocyte 0.571 ± 0.099, gap
0.317 (2.91 pooled s.e.). Seeds at or above 0.9: 11 of 15 against 4 of 15 (Fisher p = 0.027). No fit was lost. Results
stayed unread until all 30 fits were in.

*Found after the verdict:* the astrocyte's outcomes cluster by batch (means 0.901, 0.621 and 0.189), and without the
third batch the gap would be 0.82 pooled s.e. This prompted the next check.

**Reproduction check (10 reruns).** The first batch's seeds again beat the third's when trained together on one new
machine: D = 0.722 (6.76 pooled s.e.). The clustering came from the seeds, not the machines. No rerun was bitwise
identical to its original, and a single seed's value moved by up to 0.26. The reruns do not enter the tuning verdict.

**Platform check (30 paired reruns).** All 30 pairs were valid. MI300X minus T4 was −0.050 ± 0.078 for the astrocyte
and +0.011 ± 0.078 for LayerNorm: no shift detected for either. On the T4 reruns alone the held-out gap was 0.163, or
1.88 pooled s.e., short of the bar of 2, so the held-out verdict did not replicate there.

## 3. Confirmation at 30 seeds per arm

**Design, fixed on 2026-12-13 before any run.** The tuned astrocyte (`t2-244`) against LayerNorm, 30 fresh seeds each
(9,520,000 to 9,520,059, arms alternating). Training is that of tuning stage B. Evaluation uses a fresh held-out
family, `confirm-2026-12-13`.

**Rule.** Two criteria, each reading `layernorm`, `astrocyte` or `neither`:

- *Means:* the gap exceeds 2 pooled standard errors.
- *Counts:* the numbers of seeds at or above 0.9 differ with Fisher's exact p < 0.05.

Both `layernorm` gives **confirmed**; one of them, **confirmed on that criterion only**; both `neither`,
**not-confirmed**; any `astrocyte`, **reversed**; fewer than 26 preserved seeds in either arm, **incomplete**. The text
each verdict puts into the paper was also written in advance.

**Losses.** A lost fit's seed is never reused. The fit is replaced once, with the same variant, by the next unused seed
from 9,520,100 on.

**Stop.** When every fit has ended, or on 2026-12-31 23:59, whichever comes first.

### Amendments

None changed the arms, seeds, training code, evaluation sets or decision rule.

| No. | Committed | What it says | Used? |
|---|---|---|---|
| 1 | 2026-12-13 02:00, `7892f20` | Kaggle starts no GPU work, so fits run on Colab T4s, one at a time. A pair may span two sessions; its second fit then runs first in the next one. A fit starts only if the session has at least 55 minutes left | yes, up to b-07; see "Weaker checks and deviations" |
| 2 | 2026-12-13 02:08, `7c79905` | The paper's title changes to "Does Not Outperform", after an outside review and before any run | yes |
| 3 | 2026-12-13 21:06, `ebec470` | Two fits at once on one T4, if a timing test shows that it pays | no: the test never ran |
| 4 | 2026-12-14 03:16, `317f0d0` | A teammate may run fits b-20 to b-29 | no: no fit ran under it |
| 5 | 2026-12-14 15:39, `a921b4b` | Lightning AI T4s for fits a-24 to a-29 | yes |
| 6 | 2026-12-14 23:21, `86267bd` | Lightning AI T4s also for a-03 and a-04 | yes |
| 7 | 2026-12-15 20:08, `ad2a2b3` | Fit a-05 is closed: its launch cell failed to parse, and nothing ran. Its replacement is r2. The entry is dated 02:10 but was committed at 20:08, two minutes before r2 started | yes |
| 8 | 2026-12-15 21:03, `e548e31` | Modal T4s for b-18 and b-19 | no: withdrawn at 21:05, no GPU was given |
| 9 | 2026-12-15 21:22, `80f5d45` | A second operator; a lock so that only one fit runs; the launch cell checks the hash of the code it runs. A fit counts as started once training is launched; a cell that fails earlier may be run again. The closure of a-05 stands | yes; the lock was not used after b-07 |
| 10 | 2026-12-16 01:52, `278ffc6` | The paper discloses how the fits were run, lost and seen. A descriptive check repeats the rule without replacement r1 (see "Blindness") | yes |
| 11 | 2026-12-16 14:17, `83dbfe6` | A change of the operator's working set-up. It is dated 03:15 but was committed after the one fit it covers, a-10, had run and been lost | no preserved fit |
| 12 | 2026-12-16 17:30, `b6bdd53` | Another change of the operator's working set-up | no fit |
| 13 | 2026-12-22 14:47, `5bc7048` | The runtime itself copies each finished archive to the backup folder, because four finished fits had been lost with their downloads. The fit cells do not change | for r7 and b-07 |
| 14 | 2026-12-23 19:31, `a0fd56f` | All 60 preserved fits count, also the seven whose printed hash was not kept. How many fits ran at once plays no part. Written after the last fit and before any result was read | yes |

### Who ran the fits, and on what

- The author and two AI coding agents (Claude Code and Codex) launched the fits, following written instructions.
- **Order.** Not the index order: a-00 to a-02, b-20 to b-23, a-24 to a-29 with r1 alongside, a-03, a-04, r2, a-06 to
  a-10, r3, a-11 to a-23, b-24, b-25, r4, b-26 to b-28, r5, b-29, r6, b-00 to b-06, r7, then b-07 to b-19, partly side by side. The changes followed platform
  availability and the rule that a replacement runs next. No result was known at any of these choices.
- **Software.** The training code is identical in every packet. All fits used torch 2.14.1+cu130. The eight fits on
  Lightning AI (four per arm) ran with Python 3.14.7 and numpy 2.5.5; Colab had Python 3.13 and numpy 2.4.6
  (recorded on 2026-12-15). Tuning stage B had used torch 2.11.0+cu130.

### Lost fits and their replacements

Seven fits were lost, four `t2-244` and three LayerNorm. No metric of any of them was seen before its replacement was fixed.

| Lost fit | Variant | Seed | Date | What happened | Replacement (seed) |
|---|---|---|---|---|---|
| b-23 | LayerNorm | 9,520,053 | 2026-12-14 | Finished with exit 0; the laptop slept, the archive was not downloaded and the runtime ended | r1 (9,520,100) |
| a-05 | LayerNorm | 9,520,005 | 2026-12-15 | The launch cell failed to parse; nothing ran | r2 (9,520,101) |
| a-10 | `t2-244` | 9,520,010 | 2026-12-16 | Finished with exit 0; the archive was not downloaded and the runtime ended | r3 (9,520,102) |
| b-24 | `t2-244` | 9,520,054 | 2026-12-18 | The browser suspended the notebook's tab and the runtime ended; no exit line was seen | r4 (9,520,103) |
| b-28 | `t2-244` | 9,520,058 | 2026-12-21 | The same as b-24 | r5 (9,520,104) |
| b-29 | LayerNorm | 9,520,059 | 2026-12-21 | Finished with exit 0; the laptop slept before the download and the runtime ended | r6 (9,520,105) |
| b-06 | `t2-244` | 9,520,036 | 2026-12-22 | Finished with exit 0; the laptop's network was down for 36 minutes, the archive was not downloaded and the runtime ended | r7 (9,520,106) |

### Blindness

No result was to be read before every fit had ended. The last one ended on 2026-12-23 at 19:15; the decision was computed
at 19:39.

- **One breach.** While replacement r2 was being prepared, a broad text search by one agent printed excerpts of r1's
  finished held-out report into its working output. The note was committed on 2026-12-15 at 20:08. r1 had already been
  trained and evaluated, and no value was used. The verdict counts r1 as planned; the same rule without it is reported
  as a descriptive check, declared before any result was read.
- **Old outputs seen.** On 2026-12-15 and 2026-12-16 one agent's browser tool printed old cell outputs of a shared
  notebook. A scan that printed no values found metrics only in the cells of earlier, already reported experiments.
  Later fits ran in a clean notebook.

### Weaker checks and deviations

- **b-20.** The hash its cell printed was not kept. Its archive was matched against two copies saved independently.
- **b-08, b-09, b-12, b-14, b-15, b-17 and b-18.** The hash their cells printed was not kept either. Each archive agrees
  with its own fit record, file by file, and counts under amendment 14. Without these seven the gap is 0.345 (5.20 pooled
  s.e.) and 19 of 27 LayerNorm seeds against 3 of 26 astrocyte seeds reach 0.9; this was computed after the result.
- **b-07 to b-19 did not run one at a time.** Up to three ran at once, each on its own T4; no two shared a GPU at the same
  time. The two fits of a pair did not always share a machine: b-14 and b-18 (astrocyte) ran on one GPU, b-15 and b-17
  (LayerNorm) on another. Without b-08 to b-19 the gap is 0.360 (5.06 pooled s.e.), also computed after the result.
- **r1 and b-05.** Their cells were executed again after the fit had ended. The runner refuses to run a fit twice, so
  nothing was trained again; the cell then printed exit 1 and offered the first run's archive once more.
- **b-03 to b-05 and b-08 to b-19.** The time left in the session before each start was not recorded, so the 55-minute
  condition of amendment 1 cannot be confirmed for them. All of them finished normally.
- **Backup copies.** For a-13, a-20, a-21, b-03, b-04 and most of b-08 to b-19, the next fit started before the second
  copy of the archive was made, against the plan. Nothing was lost by it.
- **The log itself.** Until 2026-12-16 some entry times were corrected in place, and on that date one running total was
  overwritten by mistake. The repository keeps every version.

### Fits

{{FITS}}

### Result

{{VERDICT}}

## 4. Read-out check

**Why.** While the paper was being revised on 2026-12-23, the confirmation's models were read at every tick for the first
time: 20 of the 60 models, 64 development mazes, on a laptop's CPU. Many astrocyte models solved a maze at some ticks of
their cycle and not at others. The rule was then committed (`4708cae`, 21:28) before any evaluation under it.

**What was run.** Evaluation only, on one Tesla T4: the 60 models of the confirmation (16:31 to 16:51 UTC) and, as a
declared descriptive part, the 90 models of stage B, the platform check and the damping study (16:51 to 17:21 UTC), all on
a fresh family of mazes. All 150 models were evaluated and none was rejected. The cells printed progress only; no number was
read before both parts had ended. The browser held back the second download, and it was fetched from the runtime's file
panel; both archives equal the hashes their cells had printed.

**Result** (`5b114b8`, 22:26). `gap-not-shown` and `recovers`.

| 30 models per arm | LayerNorm | `t2-244` | Gap | Pooled s.e. | At 0.9 or more |
|---|---|---|---|---|---|
| Single tick | 0.890 ± 0.029 | 0.540 ± 0.054 | 0.350 | 5.71 | 21 and 3 |
| Averaged over 14 ticks | 0.901 ± 0.027 | 0.775 ± 0.058 | 0.126 | 1.97 | 22 and 20 |

- The means criterion missed its bar of 2 by 0.03. Other windows, declared as descriptive: 2.31 (7 ticks), 1.92 (21), 1.96
  (28); the most confident of 14 ticks: 2.01.
- Mean gain of the astrocyte: 0.234 ± 0.041 over all 30 models, 0.193 ± 0.043 over the 14 not looked at before.
- *The expectation was wrong.* Written before the run: a smaller gap that still holds.
- *Stage B, descriptive:* averaging closes only 27% of its gap (0.315 to 0.230, 1.99 pooled s.e.), and its settled astrocyte
  models do no worse than its oscillating ones.
- *After the verdict, not declared:* stage B and the confirmation pooled, 45 models per arm, give 2.81 pooled s.e. The
  original astrocyte against all 60 LayerNorm models trained on T4s reads 0.973 against 0.897 (3.49 pooled s.e.). The paper
  reports only the declared comparison of that arm, as a lead.

- *Added on 2026-12-24, not declared:* the declared ticks were not an unlucky choice. Moved 0 to 13 ticks earlier, the gap of the
  tuned astrocyte stays between 0.27 and 0.42 (4.0 to 6.4 pooled s.e.), and the mean accuracy over the 14 ticks leaves it at
  0.344 (6.16). Only averaging the outputs closes it. For the original astrocyte the tick does decide: its gap passes the bar
  of 2 at 6 of the 14 ticks. A 95% bootstrap interval for the averaged gap of the confirmation is 0.007 to 0.254.

**What it changed in the paper,** as fixed with the rule: the title, the abstract, the introduction and the conclusion. No
earlier verdict changed.

**Earlier work on averaging.** On 2026-12-23, about half an hour before the rule, we had seen a post on cycles in a looped
language model (Agrawal, "Breaking the Limit Cycle in Looped Transformers", 2026-12-03), which averages states, and a short
search had not found work that averages the output over a cycle. Such work exists: "Invariant-Measure Reasoners" (Inui,
Konishi and Kawahara, arXiv 2610.10996, 2026-10-07). We found it on 2026-12-24 at about 20:30, after the evaluations of
Sections 4 to 6 had ended. The paper now cites both and no longer lists the averaged read-out among its contributions. No
rule, window or analysis changed.

## 5. Rhythm study: the original astrocyte on fresh seeds

Declared on 2026-12-23 at 22:54 (`238ea8b`) to test the lead of Section 4: 20 fresh seeds of the original astrocyte against
the 60 LayerNorm models already trained on T4s, both read from the averaged output on another fresh family of mazes. The
rule is in `rhythm.py`. *Expectation, written before the fits:* the means criterion passes; the counts criterion is less certain.

- **Amendment 1**, committed before any fit (`136f85c`, 23:23), gave fits 10 to 19 to one Kaggle job; fits 0 to 9 stayed on Colab.
- **Amendment 2** (2026-12-24), committed before any of fits 0 to 9 and before any result was read, gave these to a second
  Kaggle job with the same cell, because Colab's free limit was used up.
- **Fits.** They ran from 23:41 on 2026-12-23 to about 07:50 on 2026-12-24, and all 20 ended normally. None was lost or replaced.
- **The paper's text** for each verdict was committed before any result was read.
- **Evaluation** on 2026-12-24 at 10:46, one session with two T4s, the wider read-out check on the second GPU. The log showed
  progress only, and no number was read before both parts had ended.

**Result** (`afe5ebb`). `not-confirmed`; on 9x9 mazes, the secondary question, `astrocyte-better-on-larger`.

| Averaged over 14 ticks | Original astrocyte, 20 fresh | LayerNorm, 60 | Difference |
|---|---|---|---|
| Extrapolation | 0.885 ± 0.051 | 0.898 ± 0.021 | −0.013, −0.24 pooled s.e. |
| At 0.9 or more | 15 of 20 | 43 of 60 | Fisher p = 1.00 |
| 9x9 mazes at 4T | 0.774 ± 0.055 | 0.611 ± 0.030 | +0.163, 2.62 pooled s.e. |

- *The expectation was wrong.* On the known seeds 15 of 15 had reached 0.9.
- At single ticks LayerNorm is ahead by more than 2 pooled s.e. at each of the last 14 ticks. All 20 astrocytes oscillate, and
  averaging raises them from 0.614 to 0.885.
- *After the verdict, not declared:* one seed (9530002) fails outright, 0.002. Its activity has a period of 21 ticks, against 11
  to 14 in the other 19, and it shows the answer at only 20% of its ticks (median of the others 65%). Averaging over its whole
  cycle fails too (0.013 with 21 ticks). Without it the arm reads 0.931 ± 0.022 and neither
  criterion passes either (1.11 pooled s.e., 15 of 19 seeds). The declared other windows give −0.58 (7 ticks), −0.22 (21) and
  −0.41 (28).

## 6. Wider read-out check: 84 models never read averaged before

Declared on 2026-12-24 at 02:44 (`8f8c938`), while the fits of Section 5 were running and before any of its own evaluations: all
75 remaining lattices and the 9 reference networks, read without training on fresh mazes of the size each was trained on. The rule is in
`readout_wide.py`. The models' accuracy at a few single ticks and their energy were known; no averaged number was.

**Result** (`afe5ebb`). Mean gain of the averaged over the single-tick read-out, per model:

| Question | Gain | Verdict | Expected |
|---|---|---|---|
| 1. The 23 oscillating lattices, against the 52 settled | 0.203 ± 0.048 against 0.014 ± 0.003 | holds | holds |
| 2. Original astrocyte on 7x7, 5 seeds | 0.060 ± 0.056 | no-gain | recovers |
| 3. Deep Thinking network of width 128, 4 seeds | 0.009 ± 0.004 | recovers | no-gain |

- *Two of the three expectations were wrong.* On 7x7 mazes four of the five astrocytes had settled.
- *One prepared sentence was weakened.* The text for `recovers` in question 3 said that the read-out "also matters for a published
  architecture". The gain of 0.009 does not support that, so the paper calls it small instead.
