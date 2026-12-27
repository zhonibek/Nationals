# Author's guide to the paper: what was done, what it means and how to defend it

For preparing the TMLR submission and a possible interview. Paper: "The Last Step and the Blank Start: Two Assumptions That Decide Which Recurrent Network Wins" (`paper/tmlr/merged.pdf`), working title. The numbers below come from the same files as the numbers in the paper. The Russian version, `ru-guide.md`, has the same sections and the same question numbers. The answers in Section 9 are written to be spoken: practise them aloud.

## 1. The point in one paragraph

Some networks solve a harder problem by repeating the same step more often. They are usually tested in one way: start from a blank state and read the answer at the last step. We show that each of these two habits can decide which of two networks looks better. We compare two ways of keeping a network's activity bounded: LayerNorm, and a slow regulator modelled on astrocytes. **At the last step LayerNorm is better:** 0.891 ± 0.029 against 0.536 ± 0.053. **Averaged over one cycle of the oscillation, the gap is not shown any more.** **When the maze is replaced while the network runs, the order turns round:** networks with the astrocyte solve 0.843 ± 0.055 of the new mazes, networks with LayerNorm only 0.386 ± 0.048. The usual score gives no warning of this. We found part of the cause: it matters how many cells share one normalization.

## 2. The one table to remember

The same networks (60 with LayerNorm, 20 with the original astrocyte), tested in three ways. This is Table 1 of the paper.

| Test | LayerNorm | Astrocyte | Predeclared comparison and verdict |
| --- | --- | --- | --- |
| Blank start, last step | 0.885 ± 0.023 | 0.611 ± 0.075 | LayerNorm ahead: confirmed on 30 fresh seeds (tuned astrocyte) |
| Blank start, averaged over a cycle | 0.897 ± 0.021 | 0.886 ± 0.051 | Gap not shown |
| New maze, state kept | 0.383 ± 0.046 | 0.888 ± 0.041 | Astrocyte recovers, on two platforms |

Remember the meaning: **the networks did not change, only the test did.**

## 3. Glossary

| Term | Meaning in the paper |
| --- | --- |
| Lattice | The state of the network: 6 layers of cells, 32 numbers per cell. A cell receives signals from its 26 neighbours |
| Tick | One update of all cells. The maze is shown to the network at every tick |
| T | Ticks used in training: 32 for 5×5 mazes, 64 for 7×7. "4T" means four times longer |
| Regulator | What sets the gain g: nothing, LayerNorm or an astrocyte |
| Original and tuned astrocyte | They differ in the lower bound of τ, that is, in speed: 4 ticks for the original, 2 for the tuned one |
| Territory | A block of 2×4×4 cells, 32 in all. One astrocyte per block |
| Exact-match | A maze counts as solved only if **every** cell of the answer is right |
| in / long | Paths no longer than in training / longer, up to twice |
| Extrapolation | Mean exact-match of in at 4T, long at 2T and long at 4T |
| Averaged read-out | The mean probability of each cell over the last 14 ticks, with a threshold of ½ |
| Blank start | The state is zero before the problem arrives |
| Used start | The network has worked on another maze for 4T ticks, and the state is not reset |
| Usual score | The mean of in and long at 4T from a blank start, averaged read-out |
| Loss in Sections 6 and 7 | The usual score minus the score after the maze has changed. Not the training loss |
| Seed | The random seed of one training run; different seeds are independent repeats |
| s.e., pooled s.e. | Standard error of a mean; for a difference of two means √(se₁² + se₂²) |
| Fisher's exact test | Compares how many networks of each group reach 0.9 |
| Predeclared | Written and committed **before** the runs that the rule judges |
| Descriptive | Computed without a rule, or after the verdict. An observation, not evidence |

## 4. The model in plain words

At every tick a cell mixes half of its old activity with half of a new value: ReLU of its neighbours' signals plus the input, multiplied by g. Without a regulator g = 1, and activity can grow without bound.

- **LayerNorm** brings the 32 numbers of each cell, at every tick, to zero mean and the same spread.
- **The astrocyte** slowly follows the energy (mean squared activity) of its territory. If the energy is above a target, it lowers g. Four more learned channels adjust g, and neighbouring astrocytes exchange their state (diffusion).

**Why the astrocyte oscillates.** It reacts late. It is like a shower with a long pipe: you turn the tap, the water changes later, and you over-correct every time. The period is about 14 ticks. Appendix C has a sketch of the formula; it is an explanation, not a proof.

**How the two regulators differ.** In at least six ways, and this matters for Section 7 of the paper:

- LayerNorm sees one cell, the astrocyte 32;
- LayerNorm acts at once, the astrocyte slowly;
- LayerNorm works on the input of a cell, the astrocyte on the energy of its state;
- LayerNorm subtracts the mean, the astrocyte only multiplies;
- LayerNorm removes the scale completely, the astrocyte to a learned degree κ (0.43 on average; 0.5 would remove it completely, so this difference is small);
- the astrocyte has learned channels and diffusion.

So "astrocyte against LayerNorm" does not tell **what** helps. That is what Section 7 is for.

## 5. The task and the three tests

A maze with exactly one path between any two rooms. Mark every cell on the path from start to goal. A path of length L needs about L ticks, so ticks are "time to think". The task is an established one (Schwarzschild et al., 2021; Bansal et al., 2022).

Training: 10,000 steps with 64 new mazes each, 5×5 mazes, paths up to 24 cells, answer read at tick 32, AdamW with learning rate 0.001. Every run starts from a blank state.

1. **Blank start, last step.** The usual test.
2. **Blank start, averaged over a cycle.** The same ticks, but the outputs of the last 14 are averaged. No training needed.
3. **Used start.** The network works on one maze for 4T ticks, the maze is replaced by another, the state is kept, and the answer to the new maze is read 4T ticks later.

Every network sees the maze at every tick, so it "knows" of the change at once.

## 6. The experiments in order

**6.1 The usual test: the astrocyte loses** (Section 4 of the paper).

- **Pilot, 5×5:** astrocytes kept activity bounded (4 of 5 unregulated networks diverged) but extrapolated worse: 0.675 against 0.924 on in@4T, 0.588 against 0.842 on long@4T.
- **7×7:** negative again, and here no unregulated network diverged.
- **Damping:** the oscillation went away (energy range 2.44 → 0.48 decades), the score did not improve. Verdict: mechanism not supported.
- **Fresh mazes:** LayerNorm ahead by 0.225 (2.75 s.e.). The same 30 seeds on another GPU: 0.163 (1.88 s.e.), below the bar of 2, verdict "not replicated". The means had not moved, but single networks change a lot.
- **Tuning:** we varied the lower bound of τ and the size of the territory. The best setting was behind by 0.317 (2.91 s.e.), resting largely on five seeds that did poorly.
- **Main check, 30 fresh seeds per arm:** 0.891 ± 0.029 against 0.536 ± 0.053, 5.83 s.e.; 21 of 30 against 3 of 30 reach 0.9. **Confirmed.** The question seemed settled.

**6.2 The answer oscillates: the read-out check** (Section 5.1, Figure 1, Table 6).

- We looked for the first time at the answer at every tick (20 of the 60 networks). Many astrocyte networks that "fail" at 4T solve the same mazes at other ticks. Then we wrote a rule and tested all 60 networks on new mazes.
- **Single tick:** gap 0.350 (5.71 s.e.). **Averaged over 14 ticks:** 0.126 (1.97 s.e., bar 2); 22 and 20 of 30 networks reach 0.9. Verdict: **gap not shown.** Averaging closed 64% of the gap.
- **This does not prove equality.** The bar was missed by 0.03, and two of four other ways of reading pass it. The tuned astrocyte is probably still somewhat behind.
- **It is not an unlucky tick.** The gap is there at each of the 14 ticks (4.0–6.4 s.e.). Averaging the accuracies instead of the outputs leaves it in place.
- **Averaging helps where there is a rhythm.** Oscillating networks: 0.586 → 0.913; settled ones: 0.434 → 0.453. The same on 75 other lattices: +0.203 ± 0.048 against +0.014 ± 0.003.

**6.3 A lead that did not hold** (Section 5.2, Table 7). On 15 known seeds the original astrocyte, averaged, looked better than LayerNorm. We did not claim it; we trained 20 fresh seeds: 0.885 ± 0.051 against 0.898 ± 0.021 (−0.24 s.e.). Verdict: **not confirmed.** On larger mazes the astrocyte is ahead (9×9: 0.774 against 0.611), but that was a secondary question.

**6.4 A new maze while the network runs** (Section 6.1, Figure 2, Table 5). This is the main new result.

- **Where the idea came from.** We first tried it on 12 networks: all 6 astrocyte networks solved the new maze, 4 of 6 LayerNorm networks did not. Then we wrote a rule. The primary question is judged **without these 12**.
- **Result:** 0.843 ± 0.055 against 0.386 ± 0.048 (6.2 s.e.); 6 of 14 against 7 of 54 reach 0.9. Verdict: **astrocyte recovers.**
- **LayerNorm is not the weaker network here.** Without a change the same networks score 0.893, the astrocyte networks 0.840.
- **LayerNorm does not "hold on" to the old answer:** it shows the old path in 0.3% of the cases. Where it fails, it gives neither the old answer nor the new one.
- **Second platform** (networks trained on the MI300X): 0.975 ± 0.008 against 0.310 ± 0.092 (7.2 s.e.). They share seeds with the first check: another platform, not fresh seeds.

**6.5 The usual score gives no warning** (Section 6.2). Of 46 LayerNorm networks with a usual score of 0.9 or more, 8 stay there after a new maze and 30 fall below 0.5. With the MI300X networks: 10 of 58 stay. The two scores are almost unrelated (r = 0.07); for the astrocyte one all but determines the other (r = 0.98). A small change is enough: move the goal by 2 cells, and LayerNorm solves 0.68 instead of 0.90. All of this was computed after the verdicts.

**6.6 What we tested and could not show** (Sections 6.3 and 6.4).

- **The rhythm.** We expected that the oscillation frees the network from its old state. Not shown: settled astrocyte networks lose 0.102 ± 0.075, oscillating ones 0.009 ± 0.003 (1.2 s.e.). The damped astrocyte hardly oscillates and keeps its score.
- **Is going on cheaper than starting again?** No. After the goal moved by 4 cells it takes 0.86 ± 0.10 of the time from zero; the bar was 0.5. The early look misled us: it had used six of the strongest networks.
- **Going on is safer, though:** the astrocyte keeps 0.955 of the problems, LayerNorm 0.559. These are the same networks, so it is not independent evidence.
- **Four small groups without an answer** (4 to 10 networks each): LayerNorm with the progressive loss, the Deep Thinking network, the astrocyte without diffusion and the fast astrocyte. One or two networks fail in each (Appendix D).

**6.7 Part of the cause: how many cells share one normalization** (Section 7, Figure 3, Table 3). We took LayerNorm and changed one thing at a time, 20 fresh seeds each.

| After a new maze | Score | At 0.9 or more | Verdict |
| --- | --- | --- | --- |
| LayerNorm, one cell (60 networks) | 0.383 ± 0.046 | 8 of 60 | reference |
| With the progressive loss | 0.429 ± 0.090 | 4 of 20 | not shown to help |
| One mean and one variance for 32 cells | 0.830 ± 0.053 | 12 of 20 | **helps**, 6.3 s.e. |

- No price is shown in the usual test: 0.931 ± 0.037 against 0.903 ± 0.020.
- **It helps but does not repair.** One network falls from 0.99 to 0.20. That is why the paper says "part of the cause", not "the cause".
- These networks **do not oscillate**. So leaving an old maze does not need the rhythm.
- **Why it may help (a guess).** Plain LayerNorm brings even an almost silent cell to full size, so no cell can go quiet and the old maze stays in the state.

**6.8 The other direction, first attempt: no answer** (Section 7 and Appendix D). If a territory helps LayerNorm, an astrocyte without one should fail. We trained 20 networks whose astrocyte sees one cell and has no diffusion. But they lose their answer even without a change: 0.247 ± 0.065 against 0.924 ± 0.030; only 4 of 20 reach 0.5, and the rule asked for 10. Verdict: **cannot solve, nothing follows about the cause.** The mistake was in the plan: the pilot read the accuracy at T, but the rule needed it at 4T.

**6.9 Second attempt: the astrocyte needs its territory.** At T these networks still answer. So the maze is replaced at T, and an answer counts if it shows at any of the next 4T ticks. No training.

| New mazes after a change at T | Solved | At 0.9 or more |
| --- | --- | --- |
| Astrocyte that sees one cell | 0.099 ± 0.068 | 2 of 20 |
| Original astrocyte | 0.993 ± 0.002 | 35 of 35 |
| LayerNorm (control) | 0.423 ± 0.050 | 12 of 60 |
| LayerNorm with a territory | 0.872 ± 0.048 | 15 of 20 |

- Verdict: **it loses the ability to leave the old maze** (−13.2 s.e.). The control worked. Both directions agree.
- **Say this yourself:** it was the second attempt, and its rule was written with the numbers of the first one known. The rule excludes a third attempt with these networks.
- **Seen after the verdict:** 8 ticks on the first maze are enough. The maze is replaced, and 24 ticks later the network shows the answer of the **first** one in 77% of the cases. For the original astrocyte it is 1.4%. We do not know why.

## 7. What the paper does NOT claim

- That the astrocyte is better than LayerNorm in general. Only in one of three tests.
- That the two are equal after averaging. "Not shown" does not mean "equal".
- That LayerNorm is bad for recurrent networks in general. One small lattice and one task were tested.
- That we found the whole cause. We found part of it.
- That the oscillation is the reason. We tested it; it was not shown.
- That we were the first to change the maze mid-run or to average the answer. Bansal et al. (2022) did the first, Inui et al. (2026) the second.
- That the progressive loss is useless. Only that it was not shown to help with our recipe and a weight of 0.01.
- That a 3D lattice is better than a 2D one. We did not compare them.

## 8. Tables and figures

- **Table 1:** three tests of the same networks. Start your explanation here.
- **Figure 1:** the answer at every tick. Dashed: read at that tick; solid: averaged. The astrocytes' dashed line jumps.
- **Table 2:** the main check with 30 seeds.
- **Figure 2, the most important one.** Left: at time 0 the maze is replaced; the orange line comes back, the blue one does not. Middle: every dot is a network; the blue dots at the lower right do well in the usual test and fail after the change. Right: how large the change has to be.
- **Figure 3 and Table 3:** one change to LayerNorm at a time.
- **Table 4** (appendix): all checks with their rules and verdicts in order, the failed ones included.
- **Table 5:** all 254 networks before and after a new maze.
- **Tables 6–18 and Figures 4–8** (Appendices E and F): read-out, rhythm, pilot, 7×7, progressive loss, damping, fresh mazes, tuning, repeated seeds, two platforms, 84 networks, the Deep Thinking network.

## 9. Questions from reviewers and in the interview

**1. What is your paper about, in one minute?**
Networks that think by repeating a step are usually tested from a blank state and read at the last step. We show that each of these habits decided which of two regulators looked better. At the last step LayerNorm wins. Averaged over a cycle, the gap is not shown any more. And when the maze changes while the network runs, networks with an astrocyte-like regulator recover and most networks with LayerNorm do not.

**2. What is the main result?**
The change of the maze: 0.843 ± 0.055 against 0.386 ± 0.048, and the same on a second platform. And that the usual score is silent about it: of 58 good LayerNorm networks, 10 stay good.

**3. Did you show that the astrocyte is as good as LayerNorm?**
No. After averaging the gap is 1.97 standard errors, just under our bar, and two of four other ways of reading pass it. "Not shown" does not mean "equal".

**4. What did you expect at first, and what happened?**
We started with a question: does the astrocyte help the network think longer? It did not. Then we expected the gap to survive averaging. It did not. We expected the rhythm to be the reason, and going on to be cheaper. Neither was confirmed. These three expectations were in our log before the runs, and the verdicts are in Table 4.

**5. Why does LayerNorm fail on the new maze?**
Part of the reason is that it normalizes every cell alone. With one mean and variance for 32 cells the score goes from 0.383 to 0.830. We do not know the whole reason.

**6. Why do you say "part of the cause"?**
Because the change helps but does not repair: with an early change of the maze a quarter of these networks stay below 0.9. And the change does two things at once: it keeps differences between cells, and it lets a cell go silent. We did not separate them.

**7. The reverse experiment worked at the second attempt. Is that not fishing?**
It is a fair question, and the paper raises it itself. The first attempt could not answer: the networks had lost their answer before the maze changed. In the second one the networks are the same, the mazes are new, and the rule and a control were written before the evaluation. But we knew the numbers of the first attempt, and they pointed the same way. The rule excluded a third attempt in advance.

**8. Why did you need LayerNorm as a control?**
We already knew that LayerNorm loses the ability to leave an old maze. If the new measure had missed that, we could not have trusted it about the astrocyte. It did see it: 0.423 ± 0.050 against 0.993 ± 0.002.

**9. Bansal et al. already changed the maze mid-run. What is new?**
Their networks that see the input at every step recovered. Ours see it too, and with LayerNorm most do not recover. So access to the input is not enough. New is that it depends on the regulator and on how many cells it sees, and that the usual score does not show it. The rules of our first two checks should have named their work; we noticed it later, and the paper says so.

**10. Inui et al. already average the answer. What is yours?**
Averaging is not ours. They train for it, to make the network solve more. We train nothing and ask a different question: does the way of reading change a comparison between two architectures?

**11. And Shi et al., where a network cannot leave a wrong answer?**
It is the same trap from another side: their network was stuck on a wrong Sudoku solution, and a hint in the input did not help. They look for the answer to one problem. We ask which part of the network makes the old state hard to leave.

**12. Why not simply reset the state?**
You can, if you know when the problem has changed. Then the usual score is the right one. Our question matters when the network runs on and nobody tells it that the input is new.

**13. You added the maze-change checks after you knew their results. Is that honest?**
The rules of the first two checks said that they would not change this paper. We decided to include them after the verdicts, because they answer the question that averaging leaves open. The paper asks the reader to keep that in mind, and reports all their verdicts, including four that went against our expectation.

**14. Did you invent averaging after seeing the result?**
The idea came after a look at 20 networks, and the paper says so. That is why the rule was written before the evaluation, the mazes were new, and the gain is also reported for the 14 networks we had not looked at: 0.193 ± 0.043. The window of 14 ticks is the period we had reported earlier.

**15. 1.97 against a bar of 2. Does the paper rest on three hundredths?**
No. We do not call the networks equal, and we report all other ways of reading. What is solid is that averaging brings the astrocyte's answer back (+0.234 ± 0.041). And the main new result, the change of the maze, is far from the bar.

**16. Perhaps you just picked an unlucky tick?**
No. The gap is between 0.27 and 0.42 at each of the 14 ticks. Only averaging the outputs closes it.

**17. One toy task and a small network. Why does it matter?**
The task is an established one, and the network is small, so we could train hundreds of them and see the spread. We do not generalize to all networks. We suggest a test that costs almost nothing and show a case where it changes the conclusion.

**18. The rules are in your own repository. Why should we trust them?**
There is no independent registry, and the paper says so. There is a commit history with times, a condensed log in the supplement, and the full log is available to the editor.

**19. What does "predeclared" mean?**
The decision rule was written and committed before the runs that it judges, together with what we expected and what each outcome would change in the paper.

**20. Why two criteria, and why a bar of 2?**
A network tends to solve almost everything or almost nothing, and a mean hides that. So besides the means (more than 2 standard errors apart) we count how many networks reach 0.9 (Fisher's test, p < 0.05). Two standard errors is roughly a 95% level.

**21. You ran many checks. Could something have passed by chance?**
Our rules are thresholds, not tests corrected for the number of checks, and the paper says so. That is why we give effect sizes everywhere. The main ones are large, 6 to 13 standard errors.

**22. You tuned the astrocyte but not LayerNorm?**
Yes, two settings of the astrocyte. That is in its favour, and at a single tick it still lost. In the maze-change checks the main arm was the **original**, untuned astrocyte.

**23. You trained on two kinds of GPU. Does that matter?**
The means did not move, but single networks change a lot. So the main comparisons are made within one platform, and the maze change was tested on both.

**24. Were any runs lost?**
Seven in the main check. Each was replaced once, by a rule written in advance. None of the 60 runs of Section 7 was lost. Appendix B lists every loss.

**25. Was blindness ever broken?**
Once: a text search showed excerpts of the report of one finished LayerNorm network. No decision depended on it, and without that network the verdict is the same (6.08 standard errors).

**26. You found an error in your own Fisher test?**
Yes, the second, independent script found it. For tiny p the function added a little too much, less than one part in ten billion. No verdict and no printed number changed. It is fixed and described in Appendix B.

**27. What do you suggest to others?**
Two cheap additions. Look at the accuracy at every step, and average the answer over a cycle if the network does not settle. And test the network from a state that another problem has left behind. Neither needs training.

**28. Which regulator should one use?**
On our task LayerNorm with a shared territory has the better half of both: its answer is steady, one tick reads it, and it mostly survives a new maze. But we tested one size of the territory and one task.

**29. What would you do next?**
Separate the territory from the diffusion in the astrocyte. Find out why a network that sees one cell commits to the first maze within 8 ticks. Test a second task. Train networks on problems that change while they run.

**30. Did you use AI tools?**
Yes, and say so plainly. AI agents, working from written instructions, wrote and ran most of the code and helped with the text; Appendix B names Claude Code and Codex, which launched runs. The author is responsible for the content. Say "I can explain the methods and the results" only once it is true.

**31. What did you personally decide?**
There is no ready answer here, and there should not be. Write down three or four decisions that were yours: for example, to go on after a negative result, to merge the two papers, to look for the cause, to give the astrocyte a second attempt.

## 10. Five numbers to know by heart

1. **5.83 s.e.** LayerNorm's lead at the last step, 30 seeds per arm.
2. **0.350 → 0.126.** How the gap falls after averaging.
3. **0.843 against 0.386.** A new maze while the network runs.
4. **10 of 58.** How many good LayerNorm networks stay good.
5. **0.383 → 0.830.** What a shared territory gives LayerNorm.

## 11. Answering TMLR reviews

- The discussion is public on OpenReview. Answer point by point, short and polite: what was done and where it is in the paper.
- If a reviewer asks for a new experiment that we can afford, write the rule first and then run it. The networks are small, and free T4s are enough.
- If a criticism is right but the experiment is impossible, narrow the claim and add it to the limitations. The journal encourages this.
- Do not argue with what the paper itself admits: one task, a second attempt, our own repository instead of a registry.

## 12. Before submitting

1. Read the whole paper, then this guide. Clear up everything that is unclear.
2. Answer the questions of Section 9 aloud without looking. The interview asks for video.
3. Open `paper/explorer/explorer.html`, move the tick and watch the astrocyte's answer appear and disappear.
4. Decide on the title and on the 20-dollar fee.
5. Write one or two sentences on how this work fits your plans.
6. Check your OpenReview profile and choose editors from the list in `tmlr-submission.md`.
7. Upload `paper/tmlr/merged.pdf` and `paper/build/supplement.zip` (build the archive again first).
