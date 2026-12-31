# Answers for reviews and an interview

These are spoken answers to the questions in section 8 of the Russian guide (`ru-guide.md`), under the same numbers. Paper: "Too Quiet to Be Read: Why Recurrent Maze Solvers Can Miss the Next Problem". Practise them aloud. Every number comes from the files that make the paper.

**1. What is your paper about, in one minute?**
Networks that think by repeating a step are always tested from a clean memory. We did not clean the memory and gave them the next problem straight away. Most of our maze networks lose it: 0.90 from a clean memory, 0.38 after another maze. The usual test does not notice. The reason is that the input is too quiet: every cell is normalized on its own, that makes the network's own activity louder, and a part of the new problem is drowned. You can measure this loudness in advance. We tested this cause by an experiment on a second task. On sudoku our networks cope, but if we feed them the board sixteen times weaker, they solve none after another puzzle and go on showing the last solution. Play the new board loudly for a short time, and they solve almost everything again. Most published sudoku solvers that we tested show the last solution, too.

**2. Bansal et al. already changed the maze under a running network. What is new?**
Their networks that see the input at every step recovered, so the lesson was that a network needs access to the input. Ours see the input at every step, too, and most of those with LayerNorm do not recover. So access is not enough. Their architecture, trained on our mazes with their recipe, copes in our test, too: 0.840 ± 0.024 and 0.798 ± 0.056, four networks. So the two results do not contradict each other. What we add is a cause, a measure that one can take in advance and that goes with the score on the next problem, and the fact that the usual test does not notice the failure.

**3. Why not simply clear the state?**
If you know when the problem changes, do that. Then the usual score is the right one, and the paper says so. Our question matters when the input changes and nobody tells the network, or when one hopes to save work by going on from the last answer. We also looked for a way that needs no signal. A pause between the problems brings back 0.14 of the loss, and an input that is loud only where it changes 0.36. That is not enough. What works better is to compare the answer with the input and to clear the state when the two contradict each other. In 8 of the 9 published networks that lose this brings back 0.95 to 1.00 of the loss, in our lattices 0.55. To be fair: if you can store the last input and compare it with the new one, that is simpler still.

**4. How did you find the cause?**
We looked at 13 networks first. If we set the two bottom layers to zero, where the maze comes in, the network solves the new maze. If we clear the four upper layers, it does not. So it is not the old answer at the top that blocks it. It is the activity at the entrance. Then we wrote a rule and tested 54 networks that we had not looked at: 0.73 of the loss comes back, against 0.02. It does not always take a maze to leave this activity there: in most networks an empty field is enough. There are two kinds of networks. In some a hum, a signal that is the same in all cells and mazes, keeps the next maze out by itself; in the others the old maze has to be there. How strong the hum is in the usual test tells us which kind we have (rank correlation −0.62).

**5. How do you know it is loudness and not just any shock?**
We compared two shocks of the same size. The new maze four times as loud brings back 0.69 of the loss. A third, unrelated maze four times as loud, and then the new one, brings back 0.05. The shock is the same. Only the right input helps.

**6. What is loudness, and why does it matter?**
It is what one opened wall adds to the signal of a cell, divided by the whole signal. You measure it in the usual test and change nothing. On our 5×5 mazes it goes with the score on the next problem: the rank correlation is 0.76, against 0.07 for the usual score. It is an order and no clean line: a network that keeps its score has a louder input than one that fails in 0.77 of the pairs. It also works on sudoku with quiet boards: 0.87 over two groups of networks, mostly because the groups differ, and 0.52 within the group with a quarter of the board. On 7×7 mazes it works for the networks trained on small mazes (0.68 over 67 networks), but for those trained on large ones we could not show it. So our practical advice is to test the next problem, and to measure loudness when you look for the reason.

**7. Why is the input quiet with LayerNorm per cell?**
A normalization brings its group to one fixed size. If the group is a single cell, every cell sings at full volume, and the input drowns in the chorus. If the group is 32 cells, a few can speak while the others are quiet, and the input is heard. But the quiet cells explain only 0.12 of the difference. The signals of the neighbours do more: they add up better if every cell is normalized on its own.

**8. Is that proven?**
In part, and the paper says where the line is. An experiment shows that a quiet input causes the failure: on sudoku we changed nothing but the size of the input, and after another puzzle the networks solve 0.90, 0.76 and none. If the input is made loud for 16 steps, the last ones solve 0.874 ± 0.012 again. An experiment also shows where the quiet comes from: if we change only the size of the group, loudness goes from 0.32 to 0.60, and the networks solve 0.83 of the next mazes instead of 0.38. How much of this the quiet cells do we have measured by an experiment, too. We exchanged the activity between trained networks and left the weights alone, and loudness went only 0.12 of the way from one kind to the other. If we take out the hum, the signal that all cells share, another 0.30 of the difference is gone. The rest we have described, but not tested. There is also an experiment inside the same networks: if LayerNorm stops working after the change, they lose 0.09 of their score on a quiet maze instead of 0.28 (question 10). And if the new maze is loud on its whole way up, 0.88 ± 0.03 of all the loss comes back (question 9). And we have not shown that a quiet input stops every network. The original astrocytes take even a maze at half its size.

**9. How many networks can you not explain?**
None. 41 networks fail. 31 of them get back more than half when we clear the bottom layers, 28 when the maze is four times as loud, and 36 when it is eight times as loud. Four were freed by nothing: the walls of the new maze showed in their bottom layers, and they still did not solve it. It turned out that the maze can fade further up, too. It passes six layers, and each has to hear it from the one below. For 16 steps we made every signal from below four times as large, and all four networks solved the new maze. Over all 41 networks 0.88 ± 0.03 of the loss comes back this way, and 0.06 ± 0.02 if another maze takes the loud way. What we cannot do is to say beforehand which network needs the whole way and which only a loud input.

**10. Why is there an astrocyte in the paper, and where does its lead come from?**
Nearly all of the lead is the shared territory. LayerNorm per cell solves 0.383 ± 0.046 of the next mazes, LayerNorm with the same territory of 32 cells 0.830 ± 0.053, and the original astrocyte 0.888 ± 0.041. The rest shows when the next maze is half as loud. Astrocytes take even that, and LayerNorm with the territory loses 0.31 ± 0.08 of its score on it. We first thought that the astrocyte does something at the change, because its activity swings, down and up again about every 14 ticks. So we held its gain at one value, the same for all mazes, and waited until the swing had died down. The same networks still take the quiet maze (they lose 0.02 ± 0.01). Then we held LayerNorm in the same way, and that was the surprise: it got better. The same 13 networks lose 0.28 ± 0.07 while LayerNorm works and 0.09 ± 0.04 while it is held. So it is not the astrocyte that protects, it is LayerNorm that does harm: when the maze gets quieter it turns the network's own activity up again, and the maze stays quiet. This explains about 0.70 of the difference on the quiet maze. We cannot explain the rest, and the paper says so. And do not generalize: we asked the same on sudoku, and there LayerNorm at work does no harm that we could show (0.06 ± 0.01 lost, held 0.13 ± 0.04, the difference is not clear).
It is a second, very different way to regulate 32 cells together. If the size of the group is what matters, it should cope as well, and it does. An astrocyte that sees a single cell loses this ability: 0.099 against 0.993. Two mechanisms, one conclusion.

**11. Is this one toy task with small networks?**
There are two tasks. On mazes our networks fail by themselves. On sudoku they cope, but they fail once we make their input quiet, which is what our cause predicts. The title names mazes because only there does ordinary training end in the failure. We also tested twelve networks that others have published, with 5 to 27 million weights. Our own network is small, so we could train hundreds of them and see the spread, instead of judging from one. Name the weak spot yourself: on 7×7 mazes LayerNorm loses less, 0.14 instead of 0.58, although the input of these networks is not louder. There are only five of them. It is mostly the training on large mazes and not the mazes themselves, but we do not know why it helps. The limitations of the paper say so.

**12. You blame a quiet input. Why do the published networks fail?**
There are two cases, and we see both in our own networks. HRM on mazes is like our lattices: a louder input brings back 0.93 of the loss, and what is left in its answer is the old goal. The sudoku networks keep the old answer, like ours with the quietest input. But they hold on more firmly: a board 16 times as large frees ours, and of the published ones 4 of 6 still hold on. They have two memories, and the answer is read from the one that never sees the problem directly. If we clear that one alone, 4 of the 7 networks solve the new puzzle completely.

**13. Maybe you run the published networks wrongly?**
From their usual start our code gives their published results. For 11 of the 12 networks we are within 0.1 of the reported score. The twelfth did not match, and we did not count it. On random weights, one pass of our code agrees with the authors' code to about one part in a million.

**14. Their authors always start from a fixed state. Is this fair criticism?**
It is not a criticism. The paper says that the authors never ask their networks to go on from an old state. We show what to expect if somebody does.

**15. What do you recommend?**
Four things. Test your network on the next problem without clearing its state; that costs one more run. Compare the answer with the input: if they contradict each other for a while, the network has missed the problem and its state should be cleared. We tried this with problems that change at unknown times: it helped 8 of the 9 published networks that lose, and it harmed none. For our lattices it is only half of what is needed; there one has to check the rules of the puzzle, too. Loudness helps to look for the reason, but it does not replace the test. And if the input is quiet, on our mazes it helps to normalize more than one cell at a time. (The remedies in training will be added when their results are in.)

**16. What does "predeclared" mean?**
The rule that decides an outcome was written down and committed before the runs that it judges. Next to it we wrote what we expected and what each outcome would change in the paper. That way we cannot look at the numbers first and choose the criterion afterwards.

**17. The rules are in your own repository. Why should we trust them?**
There is no independent registry, and the paper says so. There is a commit history with times, a condensed log in the supplement, and a table with every check, including those that failed.

**18. Why two criteria, and why two standard errors?**
Our networks solve either almost everything or almost nothing, and a mean hides that. So besides the means, which must differ by more than two standard errors, we count how many networks reach 0.9, with Fisher's exact test at 0.05.

**19. You ran many checks. Could something have passed by chance?**
The rules are thresholds, not tests corrected for the number of checks. That is why we always give the size of the effect. The main ones are large: 6.3, 11.4 and 6.2 standard errors.

**20. Which of your expectations were wrong?**
The main one: we expected our networks to fail on sudoku by themselves. They did not, until we made their input quiet. We expected the networks for 7×7 mazes, which lose less, to have a louder input; they do not, and the paper says so. We also expected a loud board to shake the published sudoku networks free; one loud step did almost nothing. A draft of ours said that HRM on mazes behaves like our networks. Then we noticed that we had not measured it, measured it, and corrected the sentence: it is nearly right and keeps the old goal. Earlier, four other expectations failed: the astrocyte did not help a network to think longer, the progressive loss did not help, the rhythm was not the reason, and going on from an old answer was not cheaper. And we expected an input that is loud only where it changes to bring back more than half of the loss; it brought back 0.36. We also expected a rhythm in the input to help LayerNorm networks: a maze 8 times as large in 4 of every 32 ticks. On the networks of our look it brought back nearly everything, in the check 0.48 ± 0.09, and 21 of 80 networks did worse with it. So we do not recommend it.

**21. How did this work begin?**
With another question: can an astrocyte help a network to think longer? It could not; LayerNorm was better. Then we found that the astrocyte's answer oscillates and that one can average it. And then we changed the maze under a running network and saw that good networks with LayerNorm fail. The appendix tells this story in short, with its failures; the details are in the supplement, in `earlier.pdf`.

**22. Does the graphics card matter?**
The means do not move, but single networks change a lot. So we compare networks within one platform, and we checked the failure and the link with loudness on both.

**23. Did you use AI?**
Yes, say so plainly. AI agents wrote and ran most of the code from written instructions and helped with the text; the appendix names Claude Code and Codex. The author is responsible for the content. Say "I can explain the methods and the results" only when that is true.

**24. Which decisions were yours?**
There is no ready answer here, and there should not be one. Write down three or four decisions that you made yourself, for example to postpone the submission and look for the cause, to add a second task, to simplify the paper, to test the published networks.
