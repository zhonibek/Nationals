# Condensed research log

This is a shortened version of the project log. The full log is about 6,600 lines. It is kept with the code and is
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
| Swap check | 2026-12-24 19:18, `f0f68c1` | 2026-12-24 19:27 | T4 | astrocyte-recovers; rhythm not-shown |
| Change check | 2026-12-24 21:06, `51137d0` | 2026-12-24 21:21 | T4 | not-cheaper; astrocyte-safer |
| Wider swap check | 2026-12-25 00:07, `9449bc0` | 2026-12-25 00:12 | T4 | astrocyte-recovers; four groups unclear |
| Study of the regulator | 2026-12-25 01:13, `d29b93d` | 2026-12-25 01:17 | T4 | territory helps; progressive loss not-shown |
| Reverse change | 2026-12-26 03:58, `bad5229` | 2026-12-26 11:03 | T4 | cannot-solve; costs |
| Early change | 2026-12-27 00:33, `1e3d97d` | 2026-12-27 03:00 | T4 | loses; control passes; territory helps |
| Reading check | 2026-12-27 20:56, `611a84e` | 2026-12-27 23:29 | T4 | not-read-in; pool-sets-it; warns on both platforms |
| Published networks | 2026-12-27 21:40, `dfa0b0a` | 2026-12-28 01:45 | T4 | some; not-heard |
| Remedies | 2026-12-27 21:11, `725a396` | 2026-12-27 23:40 | T4 | helps (loud input); helps (input normalized apart); repairs (used states); all louder |
| Silence check | 2026-12-27 21:58, `c98d2ed` | 2026-12-27 23:47 | T4 | silence |
| Old answer | 2026-12-28 03:03, `200663e` | 2026-12-28 03:05 | T4 | old-answer; any-state-holds |
| The route after a change | 2026-12-28 03:45, `4bcf04a` | 2026-12-28 03:47 | T4 | lets-go; no-trace |
| Cell by cell | 2026-12-28 03:59, `068ffee` | 2026-12-28 04:06 | T4 | lets-go; mostly-missing |
| Stream | 2026-12-28 04:12, `d8b085b` | 2026-12-28 04:37 | T4 | stays; helps |
| Sudoku study | 2026-12-28 00:00, `ee848d3` | 2026-12-28 02:58 | T4 | no-failure; four arms not-shown |
| Louder boards | 2026-12-28 05:18, `872ea42` | 2026-12-28 05:26 | T4 | mixed |
| Quiet board | 2026-12-28 08:47, `6ec31db` | 2026-12-28 08:56 | T4 | quiet-fails; warns |
| Larger mazes | 2026-12-28 10:28, `02b0e82` | 2026-12-28 12:59 | T4 | does-not-fit; no-warning |
| A constant in LayerNorm | 2026-12-28 12:21, `cad4ba4`; amended 12:56, `3ab207b` | 2026-12-29 01:26 | T4 | does-not-hold |
| Letting go | 2026-12-28 13:56, `2f83278` | 2026-12-28 15:16 | T4 | lets-go; by-the-board |
| Self-check | 2026-12-28 16:31, `3c220aa` | 2026-12-30 20:25 | T4 | they-notice; our lattices unclear |
| Exchange | 2026-12-29 19:38, `bc5b116` | 2026-12-30 18:53 | T4 | silence-counts; cannot-tell; both |
| A pause | 2026-12-30 01:45, `1e46e2d` | 2026-12-30 16:47 | T4 | does-not-forget; any-activity |
| An input that is loud where it changes | 2026-12-30 01:45, `1e46e2d` | 2026-12-30 17:20 | T4 | does-not-notice; fades; not-small |
| The hum | 2026-12-30 22:36, `3d4f4da` | 2026-12-30 22:55 | T4 | tells-them-apart; the traces suffice; part |
| A rhythm | 2026-12-31 00:22, `9913794` | 2026-12-31 00:44 | T4 | unclear; costs; needs-the-swing |
| A held regulator | 2026-12-31 02:04, `31f7f42` | 2026-12-31 02:19 (lost), 02:36 | T4 | takes-it-held; in-the-network; cannot-be-held |
| The whole way | 2026-12-31 04:17, `c05f9d1` | 2026-12-31 14:10 | T4 | higher-up; nearly-all; the-right-maze; a-quieter-way-costs |
| A held regulator on sudoku | 2026-12-31 04:17, `c05f9d1` | 2026-12-31 14:37 | T4 | unclear; the-other-way-round (per box); cannot-be-held (per cell) |
| Listening time | 2026-12-31 16:19, `10b887d` | 2026-12-31 18:03 | T4 | goes-with-it; the-swing-keeps-them-listening; explains-the-lead; quieter-is-shorter |
| Further training | 2026-12-31 16:19, `10b887d` | 2026-12-31 18:41 | T4 | repairs (asked); helps (small); stays (control); no-cost-shown; listens-longer; louder |
| Asking elsewhere | 2026-12-31 22:38, `2daef23` | 2026-12-31 22:57 | T4 | helps, costs (a sixteenth of the board); repairs, costs (a quarter); repairs-elsewhere (published); every control stays |
| Noise in place of a used state | 2027-01-01 03:41, `987bec7` | 2027-01-01 04:14 | T4 | helps, a-used-state-does-more (lattices); some: repairs, noise-is-enough (TRM mlp); not-shown, a-used-state-does-more (HRM, TRM attention); no-cost-shown |

The borrowed architecture (`bc5b116`, 2026-12-29 19:38) is in Section 30.

The reproduction and platform checks were declared after the verdicts that prompted them, and before any of their own
runs. The read-out check was declared after the confirmation's verdict and an exploratory look, and before any of its
evaluations. The swap check and the change check followed an exploratory look at 12 networks; the reverse change was declared
while the networks of the study before it were training; the rule of the early change was written with the numbers of the
reverse change known. The reading check, the published networks and the silence check each followed an exploratory look, whose networks or
puzzles they leave out; the old answer was asked after the verdict on the published networks. The full text of the rules is in Appendix E of the paper, for the first eleven checks in `earlier.pdf`, and in the code: `campaign.py`, `damping.py`,
`heldout.py`, `tuning.py`, `platform_check.py`, `confirm.py`, `readout.py`, `rhythm.py`, `readout_wide.py`, `swap.py`, `change.py`,
`swap_wide.py`, `cause.py`, `onecell.py`, `early.py`, `reading.py`, `silence.py`, `published.py`, `oldanswer.py`, `newroute.py`, `answers.py`, `stream.py`,
`sudoku_study.py`, `louder.py`, `sudoku_quiet.py`, `larger.py`, `remedies.py`, `floor.py`, `release.py`, `selfcheck.py`, `exchange.py`, `borrowed.py`, `notice.py`, `hum.py`, `pulse.py`, `held.py`, `way.py`, `held_boards.py`, `listening.py`, `further.py`, `asked.py` and `noise.py`.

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
| 4 | 2026-12-14 03:16, `317f0d0` | Another operator may run fits b-20 to b-29 | no: no fit ran under it |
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

## 7. Swap check: a new maze while the network runs

**The look it comes from.** On 2026-12-24, after every verdict above, the maze was changed under 12 trained networks. All 6
original astrocytes solved the new maze; 4 of 6 LayerNorm networks did not. The rule was then committed (`f0f68c1`, 19:18)
before any evaluation under it. Its primary question leaves these 12 networks out.

**What was run.** 155 trained networks, no training, on a fresh family of mazes: 20 original astrocytes and 60 LayerNorm
networks trained on T4s, 45 tuned and 15 earlier original astrocytes, and 15 networks on 7x7 mazes. After 4T ticks every maze is
replaced, the state is kept, and the answer is read 4T ticks later, averaged over 14 ticks.

**Result** (`1c7659d`, 21:15).

| Question | Result | Verdict | Expected |
|---|---|---|---|
| 1. Who solves the new maze? 14 astrocytes against 54 LayerNorm | 0.843 ± 0.055 against 0.386 ± 0.048, 6.2 pooled s.e.; 6 of 14 against 7 of 54 at 0.9 or more, p = 0.020 | astrocyte-recovers | yes |
| 2. Is it the rhythm? Loss of settled against oscillating astrocytes | 0.102 ± 0.075 against 0.009 ± 0.003 | not-shown | no: rhythm-frees |
| 3. 11x11 and 13x13 mazes at 8T | 0.595 ± 0.065 against 0.387 ± 0.031 | astrocyte-transfers-better | yes |
| 4. Reading each maze at its energy peak | gains 0.243 ± 0.041 and 0.320 ± 0.066 | recovers | yes |

- *An earlier work the rule should have named:* Anil et al. (2022) start a network from the fixed point of another input.
- *After the verdict, not declared:* of the 46 LayerNorm networks at 0.9 or more in the usual test, 8 stay there after a new maze.

## 8. Change check: does going on cost less than starting again?

Declared on 2026-12-24 at 21:06 (`51137d0`), before the numbers of Section 7 were read (about 21:14), after an exploratory look
at the same 12 networks. The 155 networks of Section 7, 240 fresh problems, no training. The two checks use the same networks
and are not independent evidence.

**Result** (`6a26a8e`, 22:31). `not-cheaper`.

| Question | Result | Verdict | Expected |
|---|---|---|---|
| 1. Ticks after a goal moved by 4 cells over ticks from zero, 9x9 | 0.855 ± 0.099, bar 0.5 | not-cheaper | no: cost-follows-the-change |
| 2. Share of 5x5 problems kept, 14 astrocytes against 54 LayerNorm | 0.955 ± 0.020 against 0.559 ± 0.050 | astrocyte-safer | yes |
| 3. Who answers sooner, 5x5, 9x9, 13x13 | see the paper, Appendix G | not-shown; astrocyte-sooner; astrocyte-sooner | yes, all three |
| 4. A moved wall | 0.902 ± 0.076 | not-shown | no: holds |
| 5. Replication on 45 tuned and 15 earlier astrocytes | 0.850 ± 0.037 and 0.645 ± 0.053 | not-replicated | no: replicates |

- *Why the look misled us (after the verdict):* it had used six of the strongest networks. Theirs is a ratio of 0.356, that of
  the 14 others 0.855.
- The rule tied a training pilot to `cost-follows-the-change`. It was not started.

**Both checks join the paper.** The two rules said that no outcome would change this paper, which was then about the last step
only. The decision to include them was taken after both results had been read, and logged on 2026-12-24 at 22:55 (`bc0b1a0`). The
paper says so. It reports all their verdicts, including the four that went against our expectation.

## 9. Wider swap check: 99 networks that never had a new maze

Declared on 2026-12-25 at 00:07 (`9449bc0`), with the result of Section 7 known. It names what the two rules before it should have
named: Bansal et al. (2022) had already changed the maze under a running network and moved its goal.

**Result** (`ae6fbea`, 00:55).

| Question | Result | Verdict | Expected |
|---|---|---|---|
| 1. The same comparison on networks trained on the MI300X, 15 per arm | 0.975 ± 0.008 against 0.310 ± 0.092, 7.2 pooled s.e. | astrocyte-recovers | yes |
| 2. LayerNorm with the progressive loss, 5 networks | loss 0.321 ± 0.193 | unclear | no: loses |
| 3. Deep Thinking network, 4 networks | loss 0.042 ± 0.037 | unclear | no: keeps |
| 4. Astrocyte without diffusion; damped; fast | loss 0.086 ± 0.082; 0.027 ± 0.022; 0.162 ± 0.147 | unclear; keeps; unclear | only the damped one |

The networks of question 1 share their seeds with networks of Section 7: another platform, not fresh seeds.

## 10. Study of the regulator: one change to LayerNorm at a time

Declared on 2026-12-25 at 01:13 (`d29b93d`) before any fit. Two arms of 20 fresh seeds, trained on T4s: LayerNorm with the
progressive loss, and LayerNorm with one mean and one variance per territory of 32 cells. Reference: the 60 LayerNorm networks
of Section 7, evaluated again in the same session.

- **Pilot.** Two seeds per arm. One number was read, the accuracy on the training task at T: 0.996, 1.000, 1.000, 1.000. All four
  count among the 40.
- **Fits.** All 40 ended normally between 2026-12-25 and 2026-12-26; none was lost or replaced.
- **Blindness.** Nothing about a change of the maze was computed before all 40 were trained. The rule of Section 11 was
  committed before this result.

**Result** (`b7e2b2d`, 2026-12-26 09:55).

| After a new maze | LayerNorm, 60 | progressive loss, 20 | territory, 20 |
|---|---|---|---|
| Exact-match | 0.383 ± 0.046 | 0.429 ± 0.090 | 0.830 ± 0.053 |
| Against LayerNorm | | 0.5 pooled s.e. | 6.3 pooled s.e. |
| At 0.9 or more | 8 of 60 | 4 of 20 | 12 of 20 |
| Without a change | 0.903 ± 0.020 | 0.902 ± 0.037 | 0.931 ± 0.037 |
| Verdict; price | | not-shown; no-cost-shown | helps; no-cost-shown |

- *One of the two expectations was wrong:* we had expected `helps` for the progressive loss as well.
- `helps` and not `repairs`: the mean loss plus 2 s.e. is 0.193, the bar was 0.1. The paper says "part of the cause".

## 11. Reverse change: an astrocyte that sees one cell

Declared on 2026-12-26 at 03:58 (`bad5229`), before the verdict of Section 10, and to be started only if the territory arm there
`helps` or `repairs`. 20 fresh seeds of the original astrocyte with one unit per cell and no diffusion, against the 35 original
astrocytes trained on T4s. All 20 fits ended normally; none was lost or replaced.

**Result** (`e777335`, 23:55). `cannot-solve`, and the price is `costs`. Both expectations were wrong (`loses`, `no-cost-shown`).

- In the usual test the arm reads 0.247 ± 0.065 against 0.924 ± 0.030. Only 4 of 20 networks reach 0.5; the rule asked for 10. So
  nothing follows about recovery, and after a new maze (0.073 ± 0.050 against 0.923 ± 0.025) it is not counted as evidence.
- *A weakness of the plan:* the pilot read the accuracy at T (1.000 and 1.000), while the rule scores the answer at 4T.
- *After the verdict, not declared:* at T all 20 networks answer (0.987 on the training sizes); by 4T most have lost the answer.

## 12. Early change: the maze is replaced at T

Declared on 2026-12-27 at 00:33 (`1e3d97d`), a second attempt at the question of Section 11, **with the numbers of Section 11
known**. No training: the 55 networks of Section 11 and the 80 of Section 10 with LayerNorm or with the territory. The maze is
replaced at T, and a new maze is solved if its answer shows at any of the next 4T ticks. LayerNorm in place of the arm is a control
that must come out as `loses`. The rule excludes a third attempt with these networks.

**Result** (`04df0c7`, 03:35). `loses`; the control passes; the territory `helps`. All three were expected.

| New mazes solved after a change at T | Networks | Score | At 0.9 or more |
|---|---|---|---|
| Astrocyte that sees one cell | 20 | 0.099 ± 0.068 | 2 of 20 |
| Original astrocyte | 35 | 0.993 ± 0.002 | 35 of 35 |
| LayerNorm | 60 | 0.423 ± 0.050 | 12 of 60 |
| LayerNorm, one mean and variance per territory | 20 | 0.872 ± 0.048 | 15 of 20 |

- *After the verdict, not declared:* if the maze is replaced after 8 ticks, the networks that see one cell show the answer of the
  first maze 24 ticks later in 0.770 of the cases. For the original astrocytes the mean of this share is never above 0.014.
- *A numerical error, found by the second script:* our function for Fisher's exact test used an absolute tolerance and counted a
  few tables too many when p is tiny. It is fixed. No verdict changes.
- *How the checks were run:* every evaluation of Sections 7 to 12 was one session with two T4s, the log printed progress only, and
  no number was read before both parts had ended. Each verdict was recomputed from the raw records by a second script that shares
  no code with the first (`code/recheck/`).

## 13. Reading check: why is the next maze missed?

Declared on 2026-12-27 at 20:56 (`611a84e`) after an exploratory look at 13 trained networks on a CPU; for loudness only, the 20
networks with the progressive loss had been looked at too. The look had shown that failing LayerNorm networks recover if the two layers that
receive the maze are cleared, or if the new maze enters four times as large for 16 ticks. No training: 185 networks, 512 fresh mazes.
Primary: the 54 LayerNorm networks trained on T4s that were not in the look. 41 of them lose at least 0.1.

**Result** (`62878f7`, 2026-12-28 00:11). `not-read-in`. The first four answers were expected; for the fifth we had written
that it was open.

| Question | Result | Verdict |
|---|---|---|
| 1. Place: share of the loss that comes back if the two bottom layers, or the four upper ones, are cleared | 0.726 ± 0.058; 0.016 ± 0.008 | bottom |
| 2. The new maze, or a third one, four times as large for 16 ticks | 0.691 ± 0.056; 0.045 ± 0.030 | heard |
| 3. Loudness in the usual run against the score after a change, 54 networks | Spearman 0.76, p = 0.00001 (usual score: 0.07, p = 0.61) | warns |
| 4. Loudness with one mean and variance per territory against per cell; original astrocytes against those that see one cell | 0.599 against 0.321 (11.4 pooled s.e.); 0.601 against 0.086 (20.6) | pool-sets-it |
| 5. Question 3 for the 15 LayerNorm networks trained on the MI300X | Spearman 0.60, p = 0.019 | warns |

- *What it does not explain:* 10 of the 41 get back less than half when the bottom layers are cleared, 13 when the maze is loud.

## 14. Published networks: the next puzzle under twelve solvers trained by others

Declared on 2026-12-27 at 21:40 (`dfa0b0a`) after a look at two of them, 12 sudokus and 4 mazes. 12 public checkpoints of the Hierarchical Reasoning
Model and the Tiny Recursive Model, our own inference code, no training; 256 mazes or 1,024 sudokus without those of the look.

**Result** (`21bb3d9`, 2026-12-28 02:58). `some`: 8 of the 11 networks that count lose, one short of the three quarters that `general` asks for. All 7
sudoku networks lose (0.55 to 0.86 from the usual start, 0.00 to 0.06 after another puzzle); of the 4 maze networks 1 loses, 1 keeps its score, 2 are unclear.

- A louder board: `not-heard` for 6 of the 8, `heard` for the maze network of the Hierarchical Reasoning Model, `shaking` for one sudoku network. *We had
  expected* `shaking` *or* `unclear`.
- Twice the time: `still-behind` for all 8, as expected.
- *Not reproduced:* one sudoku network solves 0.554 where the paper reports 0.747. Its page gives no number of its own. It does not count.
- *Descriptive:* starting only the answer state anew brings back everything in four sudoku networks and 0.16 to 0.28 of the loss in the other three.

## 15. Silence check: why is the input quiet?

Declared on 2026-12-27 at 21:58 (`c98d2ed`), while the reading check waited in the queue, after a look at 33 trained networks. The networks and mazes of
Section 13, the usual run only, without the networks of the look: 54 with LayerNorm per cell, 17 per territory, 33 original astrocytes, 18 that see one cell.

**Result** (`8454fb8`, 2026-12-28 00:01). `silence`, all three questions as expected.

| Networks | Quiet cells | One wall adds | Loudness |
|---|---|---|---|
| LayerNorm per cell | 0.420 ± 0.030 | 0.456 | 0.324 ± 0.010 |
| LayerNorm per territory | 0.630 ± 0.033 | 0.478 | 0.588 ± 0.021 |
| Astrocyte per territory | 0.740 ± 0.009 | 0.397 | 0.590 ± 0.018 |
| Astrocyte that sees one cell | 0.145 ± 0.033 | 0.427 | 0.087 ± 0.018 |

- Within the 54 networks quiet cells and loudness go together, Spearman 0.60 (p = 0.00001).
- The check was repeated in another session with two other GPUs: the same verdict, differences below 0.001 in the shares.
- *A slip in the second script:* it added truth values and stopped. One line was repaired after the first script had printed its verdict.

## 16. Old answer: what do the published sudoku solvers show?

Declared on 2026-12-28 at 03:03 (`200663e`), after the verdict of Section 14 and a look at two networks on 22 puzzles. The 8 published sudoku networks, 512 puzzles.

**Result** (`28f7cd3`, 03:31). `old-answer`, as expected: in 6 of 8 networks 0.96 to 1.00 of the cells in which the two solutions differ still show
the old digit 16 steps after the puzzle was exchanged. They show the digits printed in the new puzzle no more often than chance (0.11 to 0.14; chance is
0.11). The other two networks let go (0.22 and 0.07).

- A control, without an expectation: if the cells of the answer state change places at random, at most 0.14 of the loss comes back, `any-state-holds` in all eight.
- *How the checks were run:* Sections 13 to 17 were run on Tesla T4s, the logs printed progress only, and each verdict was recomputed by a second script that shares
  no code with the first. The scripts for Sections 13 to 15 and 17 were written before the results, the one for Section 16 while its check was running.

## 17. What do wrong answers look like? The maze network of others, then our own

**Why.** A draft of the paper said that in the maze network of the Hierarchical Reasoning Model, as in our lattices, the old answer goes and nothing comes. For that
network this had not been measured.

*The route after a change*, declared on 2026-12-28 at 03:45 (`4bcf04a`). **Result** (`068ffee`, 03:59): `lets-go`, as expected, and `no-trace`. The network marks 0.02 of the
old route and 0.94 of the new one, against 0.97 from its usual start. *The sentence was wrong*: it does read the new maze, and misses by a few cells. The same question was then
open for our own networks.

*Cell by cell*, declared on 2026-12-28 at 03:59 (`068ffee`), with that result known. The networks and mazes of Section 13. **Result** (`4c70c69`, 04:42): `lets-go`, as expected, and
`mostly-missing`, for which we had no expectation.

| 41 LayerNorm networks that lose | From a blank state | After a change |
|---|---|---|
| Solved in full | 0.912 ± 0.023 | 0.240 ± 0.044 |
| Marked of the new route only | 0.944 ± 0.018 | 0.383 ± 0.046 |
| Marked of the old route only | 0.003 ± 0.002 | 0.129 ± 0.022 |

- *After the verdict, not declared:* within the 54 networks, the quieter the input, the more of the old route is left (Spearman -0.56). In 183 of 185 mazes the maze network of the
  Hierarchical Reasoning Model still marks the goal of the old maze; without the two cells of the old start and goal it solves 0.39 of the new mazes instead of 0.005.

## 18. Stream: eight mazes in a row

Declared on 2026-12-28 at 04:12 (`d8b085b`) while the check of Section 17 was running. The 115 networks with LayerNorm per cell, per territory and with original
astrocytes, eight mazes of 4T ticks each, the state never cleared. **Result**: `stays` and `helps`, both expected.

| Networks | 1st maze | 2nd | 3rd | 8th |
|---|---|---|---|---|
| LayerNorm per cell, 54 not looked at | 0.892 | 0.376 | 0.372 | 0.369 |
| LayerNorm per territory, 20 | 0.930 | 0.826 | 0.818 | 0.810 |
| Original astrocytes, 35 | 0.922 | 0.920 | 0.921 | 0.922 |

## 19. Sudoku study: a second task with networks of our own

**Pilot** (2026-12-27, Colab T4). 8 networks at two learning rates; only the usual score was read. The recipe became that of the mazes: 10,000 steps, learning rate 0.001.

Declared on 2026-12-28 at 00:00 (`ee848d3`), before any fit. Five arms of 20 networks with shared seeds. All 100 completed; none was lost. Nothing about a change of
the puzzle was computed before all were trained.

**Result** (`00cc684`, 08:35). `no-failure`. *Against our expectation* (`fails`, with little confidence). As the rule had fixed, the abstract says so and the title names mazes.

| Arm | From a blank state | After another puzzle | Loss | Verdict |
|---|---|---|---|---|
| LayerNorm per cell | 0.956 ± 0.003 | 0.898 ± 0.006 | 0.059 ± 0.006 | reference, `keeps` |
| One mean and variance per box | 0.966 ± 0.002 | 0.921 ± 0.005 | 0.045 ± 0.004 | not-shown |
| One for the whole board | 0.964 ± 0.003 | 0.920 ± 0.007 | 0.044 ± 0.005 | not-shown |
| Per cell, board four times as large | 0.950 ± 0.003 | 0.924 ± 0.004 | 0.027 ± 0.003 | not-shown |
| Per cell, trained from used states | 0.888 ± 0.018 | 0.887 ± 0.018 | 0.001 ± 0.003 | not-shown; costs |

- The expectations for the other arms (`used` repairs, `grid` and `loud` help) could not come true either: 18 of 20 reference networks keep their score.
- *After the verdict, not declared:* a board four times as large for 16 ticks at the change brings the small loss back (0.954), a third puzzle does not (0.900).

## 20. Louder boards for the published sudoku solvers

Declared on 2026-12-28 at 05:18 (`872ea42`), because a draft of the paper said that these networks keep the old answer whatever the input says, and only one loud board had
been tried. A first run ended at 05:47 and its session closed before the archive was saved; its log printed no result. The same file ran again at 08:34.

**Result**: `mixed`, as expected. Of the six networks that a board four times as large in one step had not freed, two are freed by a louder or longer one (0.82 and 0.73 of the loss
comes back) and four hold (at most 0.30). The sentence was changed.

## 21. Quiet board: does the failure appear on sudoku once the input is quiet?

Declared on 2026-12-28 at 08:47 (`6ec31db`), after the verdict of Section 19 and before any fit. Two arms of 20 networks, trained as the reference of the sudoku study and with its seeds; the board
enters one quarter (`quarter`) or one sixteenth (`sixteenth`) as large. The 20 reference networks are tested again. Expected: `quiet-fails`, with `sixteenth` failing (fair confidence) and `quarter` open.

**Fits.** Four of ten networks each, on T4s. The first part of `sixteenth` was lost at 10:07, three minutes before its end, when Colab closed the session; the same ten seeds ran again on Kaggle.
After the first part of each arm all ten networks solved at least half of the puzzles, so both went on.

The last fit and the test ran in one session on Kaggle, with time limits written down before it started (`1be2e83`).

**Result** (`65b790b`, 13:44). `quiet-fails`, as expected.

| Board | Loudness | From a blank state | After another puzzle | Loss | Verdict |
|---|---|---|---|---|---|
| As in the sudoku study | 0.457 ± 0.004 | 0.956 ± 0.003 | 0.898 ± 0.006 | 0.059 ± 0.006 | reference, `keeps` |
| One quarter | 0.185 ± 0.003 | 0.946 ± 0.004 | 0.757 ± 0.012 | 0.189 ± 0.010 | `fails` |
| One sixteenth | 0.047 ± 0.001 | 0.930 ± 0.009 | 0.000 | 0.930 ± 0.009 | `fails` |

- Loudness `warns` over the 40 networks (rank correlation 0.87). A louder board is `heard` by `quarter` (0.91 ± 0.02 of the loss comes back) and `not-heard` by `sixteenth` (0.01 ± 0.01). Both arms cost a little in the usual test.
- *After the verdict, not declared:* the networks of `sixteenth` show the old digit in 0.98 of the cells in which the two solutions differ, and the digits printed in the new puzzle no more often than chance (0.11), as the published solvers of Section 16 do.
- As the rule had fixed, the paper claims the cause on two tasks, and its title keeps the mazes.

## 22. Larger mazes: is the input louder where less is lost?

Declared on 2026-12-28 at 10:28 (`02b0e82`), after the scores of these 25 networks were known and before the loudness of any was measured. Expected: `fits`, with fair confidence; no expectation for the second question.

**Result** (`a16b531`, 13:45). `does-not-fit` and `no-warning`. *Against our expectation.* The five LayerNorm networks lose 0.140 ± 0.062, against 0.584 ± 0.097 for the 15 trained on 5x5 mazes, but their input is not shown to be louder: 0.352 ± 0.021 against
0.327 ± 0.019, 0.9 pooled s.e. Over 22 networks of five kinds loudness and the kept share have a rank correlation of 0.38 (p = 0.08). As the rule had fixed, the paper says that loudness does not explain why larger mazes are missed less, and does not claim it as a sign there.

## 23. The remedies: three changes to training

Declared on 2026-12-27 at 21:11 (`725a396`), before the verdict of Section 13 was known and before any fit. Three arms of 20 fresh seeds, LayerNorm per cell with one change: an input four times as large (`loud`), the input normalized apart from the
recurrent signal (`split`), half of the training batches started from the state that the batch before left (`used`). Expected: `loud` and `split` louder and helping, `split` with less confidence; `used` helping, with fair confidence.

**Pilot** (2026-12-28). Two seeds per arm, both numbers read without any change of the maze. All three arms pass and go on.

**Result** (`61dfcce`, 2027-01-02, 15:19). 60 fits on Kaggle, two Tesla T4s, all with exit 0: 6 in the pilot, 21 on 28 December, 33 on 2 January. *Amendment* (`4772887`, before the test): all networks and the 60 of the reference are tested in one session on one T4 on Colab, one part after the other, because both places on Kaggle were taken; 86 minutes. Score after a new maze against 0.383 ± 0.046 of the reference: (1) `loud` `helps`, 0.643 ± 0.082 (2.8 pooled s.e.), 10 of 20 networks at 0.9 or more; `louder` (0.830 against 0.321); `gains` in the usual test
(0.984 against 0.903). (2) `split` `helps`, 0.778 ± 0.062 (5.1), 12 of 20; `louder` (1.195); `no-cost-shown`. (3) `used` `repairs`, 0.980 ± 0.004 (12.8), 20 of 20; `louder` (0.538); `gains` (0.980). As expected, except that a gain in the usual test was not. *Descriptive:* 18 of the 40 networks with a louder input stay below 0.9. In `loud` a still larger maze frees all 10 that lose, in `split` it does nothing, because the separate normalization takes the size out again. `used` has the hidden price of Section 39 (no answer left 32 ticks after the maze is gone; 0.23 of the mazes of
half size instead of 0.42). *Changes in the paper:* Section 7 with Figure 4, the abstract, Table 1, the advice, the limits and the conclusion; a part of the appendix with a table. The paragraph on the networks whose own signal was made small moved to the appendix.

## 24. A constant in LayerNorm: may a cell stay quiet although it is normalized on its own?

Declared on 2026-12-28 at 12:21 (`cad4ba4`), before any fit, because the draft said that no intervention had shown the part of silence. One arm of 20 fresh seeds: LayerNorm per cell with
`(d - mean) / sqrt(variance + c^2)`, c = 1. Three steps against the 60 LayerNorm networks: more quiet cells, a louder input, more of the next mazes solved.

**Amendment** at 12:56 (`3ab207b`), before any fit: the first version called every arm without a louder input `breaks-at-loudness`, also one that takes the next maze. Such an arm is now `silence-without-loudness`. Expected: more of
the next mazes solved, with fair confidence; no expectation for the loudness.

**Pilot with c = 1** on 2026-12-29 (Colab, one Tesla T4, two fits one after the other, none lost). Both networks hold the task: 0.996 and 1.000 on the training mazes at T, 0.987 and 0.953 over both kinds of mazes at 4T. Their share of quiet cells is 0.00 and 0.26, mean 0.13, where the rule asks for more than 0.5:
`too-busy`. As the rule says, the pilot is repeated with c = 2 on seeds of its own, and the other 18 networks with c = 1 are not trained.

**Pilot with c = 2** the same evening, in the same way (`038d703`). Network 0 holds the task (1.000 and 0.872), network 1 has lost its answer by 4T (1.000 and 0.000). Their share of quiet cells is 0.30 and 0.00, mean 0.15: `too-busy`.

**Pilot with c = 4.** Both numbers of the task: 1.000 and 0.000 for network 0, 1.000 and 0.152 for network 1. Share of quiet cells 0.00 and 0.02, mean 0.01: `does-not-hold`.

**Result**: `does-not-hold`. With the last constant no network keeps the task, so the arm was not trained and nothing about a change of the maze was computed. The limitation in the paper stays. *Descriptive:* four of the six networks grow the drive of their cells to a median of 5.0 or more (usual: 1.5 to 2.2) and have hardly a quiet cell; the other two keep a drive of the usual size and still have few (0.26 and 0.30).

## 25. Letting go: does a board of the usual size free the networks with the quietest one?

Declared on 2026-12-28 at 13:56 (`2f83278`), after the verdict of Section 21: a board four times as large had not freed the networks trained with one sixteenth, but it is still a quiet one. No training, 512 fresh puzzles. No expectation worth the name (`lets-go`, with
little confidence).

**Result** (`73fbc69`, 15:19). `lets-go`, `by-the-board`. The new board 16 times as large for 16 ticks brings back 0.94 ± 0.01 of the loss, an equally large third puzzle 0.00. From a blank state the loud board changes nothing. *Descriptive:* 64 times as large brings back all of it, 4 times
0.01 ± 0.01; after the loud third puzzle the first solution is gone, too, but the new one does not come. As the rule had fixed, the paper says that the last answer holds only as long as the board is quiet.

## 26. The networks that clearing the entrance does not free

*A look at saved records on 2026-12-28 (`02a892f`), nothing run, descriptive.* Of the 41 failing LayerNorm networks of Section 13, 31 are freed by clearing the two bottom layers, 28 by a maze four times as loud and 36 by one eight times as loud; 37 by one of the three. The other four show 0.85 to 0.98 of the changed walls in
their bottom layers and still mark only 0.14 to 0.42 of the new route. A draft had said that a quarter to a third of the failing networks are freed by none of the treatments; that was wrong and has been corrected.

## 27. Self-check: can a network notice by itself that it has missed the problem?

Declared on 2026-12-28 at 16:31 (`3c220aa`), after a look at saved answers and before any run. Eight problems in a row, changes at unknown times, a loop that clears the state when the answer keeps contradicting the input. Expected: the published networks notice, with confidence; our lattices close to one half;
the sudoku networks notice with a sixteenth of the board and not with a quarter.

**Result** (`e0ee59e`, 22:01 on 2026-12-30; Colab, one Tesla T4; the amendment is in Section 29). `they-notice`: 8 of the 9 published networks that count and lose; the loop brings back 0.95 to 1.00 of what clearing at every change does, and they solve 0.52 to 0.89 of the problems after the first instead of 0.00 to 0.21. The ninth, a TRM for mazes, loses only 0.10: `unclear`. Our
lattices: `unclear`, 0.55 ± 0.06 over the 39 of 54 that lose. Sudoku with a sixteenth of the board: `notice`, 1.00 ± 0.00; with a quarter: `do-not-notice`, 0.08 ± 0.02. A loop that also checks the rules of the puzzle brings back all of the loss in each group. None of the 132 networks is harmed. Every expectation came true. *Descriptive:* in the losing lattices the loop clears the
state in 0.53 of the mazes that they miss without it, and then 0.90 of these are solved. One of the 14 parts stopped at 21:47 before it began, because the public server answered with an error instead of the network, and ran again at 21:55 with the same code (`d4ddff1`). *Changes in the paper:* it recommends the loop where the last answer stays, and says that a mixture can fit the
input and that there the rules of the puzzle have to be checked, too.

## 28. The draft read against the records

*2026-12-29 (`4722ea6`), nothing trained, no verdict and no rule changed; whatever is new is descriptive.* One number was wrong: 8 of the 20 networks with LayerNorm per 32 cells stay below 0.9 after a new maze, not a quarter. Four sentences said more than the records and were cut back: the next problem is read only in
part (0.76 of the changed walls arrive in the failing networks, against 0.08 just before the change), loudness goes with the score on the next problem but does not separate the failing networks cleanly (0.77 of the pairs), fewer cells stay quiet with LayerNorm per cell (0.42 against 0.63), and the failure is that of the lattices with
LayerNorm per cell. Results against the story moved from the appendix to the main text. In a rank test every comparison between groups of our networks behind Table 1 has p < 0.001.

## 29. Exchange: three links tested in the other direction

Declared on 2026-12-29 at 19:38 (`bc5b116`), after that review and before any of its runs. Trained networks only. (1) Each kind of network gets the activity of the other, cell by cell in the same order: does the loudness follow? (2) The next maze at half its size for the networks with LayerNorm per 32 cells and for the original
astrocytes: do they miss it? How much of the gap between the two kinds follows the loudness? (3) Networks trained on 5x5 and on 7x7 mazes, each on both: is it the training or the maze? Expected: `silence-counts` with fair confidence; `misses-when-quiet` for the networks per 32 cells and `the-training`, both with little confidence.

**Amendment** on 2026-12-30 (`bb8a8f1`), before any run: the exchange and the self-check may run on a single T4 on Colab. Rules, code, networks and seeds stay.

**Result** (`411dd19`, 20:00; Colab, one Tesla T4, 57 minutes). (1) `silence-counts`, as expected, but only a `part`: 0.12 (0.08 to 0.16) of the gap in loudness between the two kinds of LayerNorm follows the activity of the cells; for the two kinds of astrocytes 0.39 (0.36 to 0.42). (2) `cannot-tell`: only 6 of the 20 networks per 32 cells solve half of the mazes at half size from a
blank state, and the rule asks for 10; these six lose 0.20 ± 0.08 more. The original astrocytes: `takes-it-anyway`, 0.02 ± 0.01 more over 27 networks. How much of the gap in the loss follows the loudness cannot be said for the same reason. (3) `both`: on the same 7x7 mazes the networks trained on 5x5 mazes lose 0.570 ± 0.100 and the five trained on 7x7 mazes 0.065 ± 0.029; the first
lose 0.049 ± 0.024 less there than on 5x5 mazes. Loudness on 7x7 mazes `goes-with-the-score` of the networks trained on 5x5 mazes (rank correlation 0.68 over 67). *Descriptive, computed after the verdicts:* the largest part of the gap in loudness, 0.42 (0.33 to 0.54), is that the signals of neighbouring cells add up better with LayerNorm per cell; the quiet cells make up 0.13. The program
stopped at the line that prints the verdict, after it had written it; the line was mended and the file is the same. *Changes in the paper:* the quiet cells are a small part of the reason, their figure is in the appendix and Table 1 no longer names them; a quiet maze does not stop every network; the difference on larger mazes is mostly the training.

## 30. Borrowed architecture: LayerNorm in the network of Bansal et al.

Declared with Section 29, before any fit. Their recall network, their recipe and their progressive loss, with one added line, a LayerNorm of the drive of the recurrent step: `cell` with one mean and variance per cell, `map` with one for the whole map, 10 fresh seeds each. Does `cell` fail, and does `map` help? A pilot of two seeds per arm
reads no number about a change of the maze. Expected: `as-in-ours`, with little confidence.

**Result**: [WAITS FOR RESULTS]

## 31. Two ways that need no word: a pause, and an input that is loud where it changes

Declared together on 2026-12-30 at 01:45 (`1e46e2d`), after a look across the finished studies and before any of their runs. Trained networks only, 256 fresh mazes, primary the 54 LayerNorm networks per cell that were not in the look of Section 13. (1) An empty field between two mazes, for 16 to 128 ticks: do the networks forget by themselves?
And the same field from a blank state: is it the old maze that is in the way, or any activity? (2) What enters is the maze plus three times its difference from a running mean of what entered before: does it bring the next maze in, against a false change of the same size, over eight mazes in a row, and when only the goal moves? Harmed networks are
named. The second runs only after the verdict on the first. Expected: `does-not-forget` and `any-activity`, both with little confidence; `notices` and `lasts` with fair confidence, `small-too` with little.

**Result of the pause** (`05378a6`, 17:10; Colab, one Tesla T4, 12 minutes). `does-not-forget`: a pause of 128 ticks brings back 0.14 ± 0.05 of the loss. `any-activity`: the empty field alone, with no maze before, costs 0.79 ± 0.06 of what a maze costs. *Descriptive:* in 9 of 40 networks the pause wipes out the first maze, and 6 of
these 9 miss the next one all the same.

**Result of the loud change** (`2d00003`, 17:48; Colab, one Tesla T4, 26 minutes). `does-not-notice`: 0.36 ± 0.06 of the loss comes back, a false change makes it worse (−0.15 ± 0.04), and a whole new maze four times as loud for 16 ticks brings back 0.69 ± 0.06 on the same mazes. `fades` (0.31 ± 0.06 on mazes 3 to 8) is a misleading name: the share is
the same from the second maze to the eighth. `not-small` (−0.14 ± 0.14). None of the 115 networks is harmed. All three expectations were wrong. The paper gets one sentence on the empty field, and no advice to use an input that adapts.

## 32. The hum: a signal that all cells share, or the old maze?

Declared on 2026-12-30 at 22:36 (`3d4f4da`), after the results of Sections 27 and 29 and a look at the six networks that every check since Section 13 leaves out, on old mazes, and before its run. The look changed the question. The first idea was that neighbouring cells fit each other; but when they exchanged their directions, loudness hardly changed. Their signals add up because a part of them, the *hum*, is
the same in all cells and mazes. Trained networks only, 512 fresh mazes. At the change the two bottom layers keep only the hum, or only the rest, the traces of the old maze. Primary: the networks per cell that were not in the look, lose at least 0.1 and are freed by clearing. Expected: the traces `they-suffice`, with confidence; the hum `unclear`, because there are two kinds of networks; its size `tells-them-apart`, with
fair confidence; a `part` of the gap in loudness, with little.

**Result** (`1f52a25`, 23:31; Colab, one Tesla T4, 28 minutes, no break). All four as expected. With the traces alone 0.053 ± 0.023 of the loss comes back, with the hum alone 0.393 ± 0.083 (30 networks); the control, both made smaller, brings back 0.000 ± 0.007. The size of the hum before the change goes with what comes back with the hum alone: rank correlation −0.62, p = 0.0003; the limit fixed after the look sorts 24 of
30 right. Without the hum 0.30 (0.17 to 0.40) of the gap in loudness between the two kinds of LayerNorm is gone. *Descriptive:* with the hum alone 17 networks get back less than 0.2 and 10 more than 0.8; the pause of Section 31 had the same two kinds in it (rank correlation 0.85 over 29 networks). *Changes in the paper:* a few sentences in the main text, a paragraph, a table and a figure in the appendix. The limitation that
most of the gap in loudness is not explained stays.

## 33. A rhythm: does it protect the astrocytes from a quiet maze, and does it help LayerNorm networks?

Declared on 2026-12-31 at 00:22 (`9913794`), after a remark that the draft does not fully explain the lead of the territorial astrocytes, and after looks at 17 networks that earlier looks had used, on old mazes. Most of the lead is the shared territory, which LayerNorm can have, too (Section 10). What is left is that astrocytes take even a maze at half its size. In the looks two ideas did not hold: that they read the new maze in their silent
phase, and that LayerNorm keeps the old maze alive because it restores the size of the activity at once. Two could not be tested without breaking the network: calming the swing of a trained network, and keeping its activity from falling. One thing did something: with a maze 8 times as large in 4 of every 32 ticks, always, four of four failing LayerNorm networks took the next maze. (1) Does this rhythm help the 54 networks per cell that were not
in the look, in a row of mazes that change at unknown times? (2) Is it the rhythm, or does the same input do as well if it is spread evenly? (3) What does it cost? (4) Do trained astrocyte networks whose activity has settled lose a quiet maze, and those that swing not? Expected: `helps` and `the-rhythm` with fair confidence, `costs` but at most 0.05, `needs-the-swing` with little confidence.

**Result** (`b29dfc4`, 01:34; Colab, one Tesla T4, 40 minutes, no break). (1) `unclear`: the rhythm brings back 0.479 ± 0.094 of what clearing at every change does, over 40 networks. *Against our expectation*; the four networks of the look, which do well again, were not typical. (2) `the-rhythm`: the same input spread evenly brings back 0.285 ± 0.068. (3) `costs`: 0.078 ± 0.019 fewer first mazes are solved, more than we had expected, and 21 of the 80
networks do worse with the rhythm than without. (4) `needs-the-swing`: on the quiet next maze the 16 settled astrocyte networks that can be tested lose 0.338 ± 0.087 of their score, the 24 that swing 0.062 ± 0.025, and LayerNorm per 32 cells, the control, 0.311 ± 0.078. *Descriptive, computed after the verdict:* the settled networks also have the quieter input (0.44 against 0.65), and in a line with both only loudness counts; for the original
astrocytes, which all swing, loudness is not enough (0.07 lost where it is below 0.5, against 0.47 for settled networks). *Changes in the paper:* no advice about a rhythm; Section 6 gives the comparison of settled and swinging networks and says that loudness explains it as well. The last sentence was not in the text written before the run; without it the paper would claim too much.

## 34. A held regulator: do the astrocytes protect their networks by what they do, or is it in the networks?

Declared on 2026-12-31 at 02:04 (`31f7f42`), after the result of Section 33, which compared different networks and could not tell the swing from loudness, and after looks at 14 networks of earlier looks. One thing is changed inside the same trained networks: the regulator is held at its mean over all mazes and the last cycle, so that nothing can answer to a change and the swing dies down. An idea of the look did not hold, that astrocyte networks forget the first maze
sooner. (1) Do networks with held astrocytes still take the next maze at half its size? (2) Also those whose swing has died down? (3) Do networks with LayerNorm per 32 cells, held in the same way, lose more? (4) Can LayerNorm per cell be held at all? Expected: `takes-it-held` twice, with confidence, `in-the-network`, with fair confidence, `cannot-be-held`, with confidence.

**Result** (`158139d`, 03:41; Colab, one Tesla T4, 31 minutes). All four as expected. (1) `takes-it-held`: held, the original astrocytes lose 0.025 ± 0.007 of their score on a half-size maze (28 networks); the control, LayerNorm per 32 cells at work, loses 0.282 ± 0.073. (2) `takes-it-held` for the 26 whose swing has died down, too (0.026 ± 0.007), and for 13 networks from the other platform (0.050 ± 0.019). (3) `in-the-network`, by little: held,
LayerNorm per 32 cells loses 0.128 ± 0.048 (15 networks, 2.1 pooled s.e. more). (4) `cannot-be-held`: 52 of 52 networks with LayerNorm per cell lose the maze that they had solved. *Descriptive, and more telling than the verdicts:* to be held helps LayerNorm. The 13 networks per 32 cells that can be tested both ways lose 0.282 ± 0.073 at work and 0.095 ± 0.044 held; 12 of them lose less (exact paired test, p 0.0007). So 0.70 of the gap to
the astrocytes (0.43 to 1.01) goes with what LayerNorm does after the change. It turns the activity up again, and the half-size maze stays at 0.67 of the usual loudness instead of 0.79 (17 of 17 networks; measured after the verdict). What is left of the gap is open. *A first run was lost* after a quarter of an hour, when the browser put its page to sleep; it had printed no result, and the second run took the same seeds and files. *Changes in the paper:* Section 6
says that the difference is not what the astrocytes do but what LayerNorm does; the comparison of settled and swinging networks is now in the appendix only, with a paragraph, a table and a figure on the held regulator. The sentence written before the run, that the protection is in the trained networks, went in only in part.

## 35. The whole way: is the next maze quiet only where it comes in, or also further up?

Declared on 2026-12-31 at 04:17 (`c05f9d1`), after the result of Section 34 and looks at 21 networks on old mazes. Four of the 41 networks that miss the next maze had been freed by nothing that we tried. The maze comes in at the bottom layer and the answer is read at the top, so the new maze has to be heard by five more layers. In the looks, with every signal from below 4 times as large for 16 ticks, all failing networks took the next maze, and with a third maze on that way none did. (1) Does
this free the networks that a louder maze alone does not (primary)? (2) How much of the loss of all networks comes back? (3) Is the right maze needed? (4) Does a quieter way cost networks that cope? Expected: `higher-up`, with fair confidence; `nearly-all`, with little; `the-right-maze`, with confidence; the last open.

**Result** (`9c2f069`, 15:00; Colab, one Tesla T4, 27 minutes). (1) `higher-up`: 0.778 ± 0.081 of the loss comes back in the 12 networks to which a louder maze gives back less than half, 9 of them are freed. The four that nothing had freed all are (0.93, 0.75, 0.82, 1.02). (2) `nearly-all`: 0.881 ± 0.029 over all 41, against 0.694 ± 0.055 with the louder maze alone. (3) `the-right-maze`: 0.060 ± 0.024 with a third maze. (4) `a-quieter-way-costs`, by little: 0.022 ± 0.010 more of the score (23 networks).
Three networks are not freed by the louder way, but had been by a maze 8 times as large, so none of the 41 is left without a cure. *What did not hold:* networks trained on 7x7 mazes do not hear the maze better further up, as the looks had suggested; and nothing in the usual run tells which networks need the whole way. *A mistake:* our first count left out four networks that share their seeds with looked-at networks of the other platform, 50 instead of the 54 of the rule. Corrected; every
verdict is the same (first count: 0.778, 0.878, 0.063, 0.023). *Changes in the paper:* Section 4 says that the maze has to be heard all the way up, in place of "for them we have no explanation"; a paragraph, a table and a figure in the appendix.

## 36. A held regulator on sudoku: does LayerNorm at work do harm there, too?

Declared together with Section 35, after a look at eight pilot networks for sudoku that no check uses, in which it was the other way round than on mazes. The 60 networks of the sudoku study with LayerNorm per board, per box and per cell, everything else as in Section 34. Expected: per board `the-other-way-round`, with fair confidence; per box open; per cell `cannot-be-held`, with confidence.

**Result** (`9c2f069`, 15:00; same session, 5 minutes). Per board `unclear`, *against our expectation*: 0.062 ± 0.008 of the score lost at work and 0.132 ± 0.044 held (20 networks, 15 of them lose more held). Per box `the-other-way-round`: 0.073 ± 0.013 and 0.362 ± 0.133, over the 8 networks that can be held at all. Per cell `cannot-be-held`, 20 of 20. So the harm that LayerNorm does at work on a quiet maze does not show on sudoku. *Changes in the paper:* Section 6 limits its sentence, and the appendix
has a paragraph and a table.

## 37. Before and after training: networks are born loud (descriptive)

Measured on 2026-12-31 (`10b887d`), no rule. The initial weights of a network follow from its seed. All 185 lattices of the reading check before training and after it, 8 old mazes. Before training all seven groups are about equally loud (0.65 to 0.75 on average), and this says nothing about the next maze (rank correlation -0.04 over the 60 networks with LayerNorm per cell, 0.77 after training). Training makes the recurrent weights 3.1 to 4.3 times as large in all groups and what one wall adds 1.2 to 1.5
times. The network's own signal grows in 185 of 185 networks: 4.6 times with LayerNorm per cell, 2.1 to 2.3 times where 32 cells are regulated together, because there the activity goes down in return. *A sentence of the draft was wrong:* that networks read the maze in the silence of the first ticks and are not asked to go on listening. In a look most of 115 networks need the maze for more than half of the 32 ticks. The paper now has this measurement in its place.

## 38. Listening time: does a network that listens longer lose less when another problem comes?

Declared on 2026-12-31 at 16:19 (`10b887d`), after the look of Section 37: from a blank state the maze is there for k ticks and then a dull input. 19 of 60 networks with LayerNorm per cell need it for 12 ticks at most, none of 35 with the original astrocyte; and on a next maze of half size nothing is left of the astrocytes' lead at the same listening time. (1) Does it go with the loss within four groups that the look did not measure (primary)? (2) Do astrocyte networks that swing listen longer than settled ones? (3) Does it explain the lead of the astrocytes,
on fresh mazes? (4) On sudoku, do networks with a quieter board listen for a shorter time? Expected: 1 and 3 as in the look, with confidence; 2 and 4 with fair confidence.

**Result** (`52c3416`; Colab, one Tesla T4, 33 minutes). All four as expected. (1) `goes-with-it`: mean rank correlation -0.43 over 88 networks in four groups (-0.20, -0.61, -0.44, -0.36), p = 0.0001. (2) `the-swing-keeps-them-listening`: 21.6 ± 0.3 ticks for the 31 networks that swing, 12.1 ± 1.5 for the 34 that have settled. (3) `explains-the-lead`: the original astrocytes lose 0.28 less on a next maze of half size (0.12 to 0.45), and 0.00 less at the
same listening time (-0.14 to 0.13); without the networks that answer from memory 0.19 and 0.01. (4) `quieter-is-shorter`: 20.1 ticks of the usual board, 10.0 of a quarter, a single one of a sixteenth. *What limits it* (descriptive): where 32 cells share a regulator, listening time goes with loudness (0.71 and 0.87) and says nothing beside it; with LayerNorm per cell it does (-0.38). *Changes in the paper:* a paragraph in Section 6, a part of the appendix with a table and a figure, and the open sentence on the held regulator has its answer.

## 39. Further training: is it enough to ask?

Declared at the same time. Ten trained networks with LayerNorm per cell that lose at least half of the next mazes, 1,000 more steps, three arms with the same mazes: `on`, as before; `asked`, half of the batches from the state that the batch before left; `small`, as before, but the recurrent signal is first divided by what its weights have grown. Expected: `asked` `repairs`, with fair confidence; `on` `stays`, with confidence; `small` open.

**Result** (`52c3416`; same session, 104 minutes in five parts). (1) `asked` `repairs`: 0.967 ± 0.015 of the loss comes back, in all ten networks; after another maze they solve 0.966 instead of 0.126. On 128 other mazes 0.95 is reached after 250 steps. (2) `small` `helps`: 0.659 ± 0.112. (3) `on` `stays`: 0.032 ± 0.025. (4) `no-cost-shown` for both (-0.013 ± 0.013 and -0.008 ± 0.015 in mazes solved from a blank state). (5) `asked` `listens-longer` (21.9 ticks against 12.4) and is `louder` (0.38 against 0.29). Expected as it came;
`small` was open. *What the usual test does not show* (a look with separate code, 24 old mazes): after `asked` the networks take five mazes in a row (0.99 of the second to the fifth, before 0.12), but 32 ticks after the maze is gone none of their answers is left (0.32 before, 0.29 in the control), and they solve 0.27 of the mazes of half size from a blank state instead of 0.60. *Loudness does not say everything:* nine trained networks as loud as the repaired ones that need their maze as long solve 0.59 of the next mazes, against 0.97. *Changes in the paper:*
Section 7 opens with this result, Table 1 has a link more, a part of the appendix with a table and a figure.

## 40. Asking elsewhere: does it repair sudoku networks, ours and published ones?

Declared on 2026-12-31 at 22:38 (`2daef23`), after the result of Section 39. Two arms that draw the same puzzles in the same order, 1,000 more steps: `on`, every puzzle from a blank state; `asked`, with probability one half from the state that the puzzle before it left. Our 40 networks with a board one sixteenth (primary) and one quarter as large; and of each kind of published sudoku solver (HRM, TRM with attention, TRM with a token-mixing MLP) the one that had lost the most, trained by the public code of their authors, with a smaller batch
and learning rate. Expected: `on` `stays` everywhere, with confidence; a quarter `repairs`, with fair confidence; a sixteenth and the published networks open.

**Result** (`21273fc`, `95f77e8`; Colab, two sessions on one Tesla T4 each, 37 and 65 minutes, every part ended). (1) A sixteenth `helps`: 0.53 ± 0.07 of the loss comes back, next puzzles 0.000 ± 0.000 -> 0.480 ± 0.062; it `costs`, -0.307 ± 0.062 from a blank state. Exactly 15 of 20 networks still solve half of the puzzles, the fewest that the rule allows. (2) A quarter `repairs`: 0.78 ± 0.05, next puzzles 0.742 ± 0.011 -> 0.899 ± 0.008; it `costs`, -0.022 ± 0.007. (3) Published: all three `repairs`, so
`repairs-elsewhere`. Next puzzles 0.000 -> 0.598 (HRM), 0.676 and 0.652 (TRMs); loss that comes back 1.10 (1.03 to 1.18), 0.96 (0.92 to 1.01), 0.76 (0.72 to 0.81). No cost shown for the first two, the third `costs` (-0.176 ± 0.021). (4) Every control `stays`; the published ones solve at most 0.008 of the next puzzles. *A look with separate code* (128 other puzzles): five puzzles in a row and a change after two steps are taken as well; both TRMs no longer keep their answer on an empty board (0.97 and 1.00 before,
0.08 and 0.00 after); loudness hardly changes (0.23, 0.35, 0.32 before, 0.28, 0.34, 0.34 after). *Deviation in the run:* the browser held back the copies of single parts for a while; the whole bundles have the hashes that the notebooks printed. *Changes in the paper:* a paragraph in Section 8, a clause in the abstract, Table 1, the advice, the limits and the conclusion; a part of the appendix with two tables and a figure. The cuts that had been prepared for the results of the remedies were made now.

## 41. Noise in place of a used state: is any unusual start enough?

Declared on 2027-01-01 at 03:41 (`987bec7`), after the results of Sections 39 and 40. A used state is not the usual start, and it holds another problem; which of the two repairs? Anil et al. (2022) start half of the problems from zeros and the rest from Gaussian noise. The ten lattices of Section 39 and the three published solvers of Section 40, once more from the same weights with the same problems and draws; where `asked` had started from a used state, they start from noise of the same size. The arms `on` and `asked` are those on record.
(1) Does noise repair (primary)? (2) Is it enough, or does a used state do more (0.1 of the next problems, 2 s.e.)? (3) The price. Expected: in the lattices noise helps and a used state does more; for the published networks noise is not enough.

**Result** (`72f1109`; Colab, one Tesla T4, 78 minutes, nine parts, all ended). (1) Lattices `helps`: 0.518 ± 0.085 of the loss comes back, next mazes 0.126 -> 0.577 (0.152 in the control). Published `some`: `trm-sudoku-mlp-4` `repairs` (next puzzles 0.000 -> 0.768, loss that comes back 0.90, 0.85 to 0.94), `hrm-sudoku` and `trm-sudoku-att-3` `not-shown` (0 of 512 each). (2) `a-used-state-does-more` for the lattices (0.389 ± 0.073), `hrm-sudoku` (0.598 ± 0.022) and `trm-sudoku-att-3` (0.676 ± 0.021); `noise-is-enough` for
`trm-sudoku-mlp-4`, where noise is ahead (-0.115 ± 0.024), *against our expectation*. (3) `no-cost-shown` in all four. *Descriptive:* from fresh noise all networks solve afterwards about as many problems as from their usual start (lattices 0.36 -> 0.95, HRM 0.03 -> 0.57, TRMs 0.20 -> 0.68 and 0.54 -> 0.83). So two published networks have become indifferent to random starts and still miss every next puzzle. In a look at 24 old mazes the lattices trained from used states solve 0.98 of the mazes from noise, although they had never started from it (0.35 before, 0.30 in the control): used states teach what noise teaches, and not the other way round. *Changes in the paper:* a
paragraph at the end of Section 8, the advice and the limits; a paragraph, a table and rows in the table of the look in the appendix. The sentence that a test from random states does not show the failure was not in the texts written before the run.
