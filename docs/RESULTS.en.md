# All results

Each row is a comparison whose decision rule was frozen before the run: 96 held-out tasks from 4 repositories never used in training, paired bootstrap over tasks, 95% confidence intervals in percentage points. The table and the figure are generated from the raw outputs in [`docs/data/`](data/) by `scripts/results_table.py`, and a test fails if they drift.

<!-- results:start -->
| Experiment | Held-out pass@1 | Delta [95% CI] | Verdict | Record |
|---|---|---|---|---|
| RFT: the 7B teacher's (7.29%) passing trajectories distilled into a 1.5B student | 0.26% → 6.25% | +5.99 [+2.86, +9.64] | improved | [Round 1](EXPERIMENT_SWESMITH_RFT_ROUND1.md) |
| GRPO, 12 steps | 6.25% → 9.64% | +3.39 [+0.26, +7.03] | improved (marginal) | [Round 2](EXPERIMENT_GRPO_ROUND2.md) |
| Independent re-evaluation of the same two policies | 7.03% → 9.90% | +2.86 [0.00, +5.73] | not replicated | [Replication](EXPERIMENT_REPLICATION.md) |
| GRPO, 25 steps, hardened harness | 6.51% → **11.98%** | **+5.47 [+2.08, +9.11]** | improved | [Round 3](EXPERIMENT_GRPO_ROUND3.md) |
| Fixed vs relabelled history (non-inferiority, margin −2) | 6.90% → 5.86% | −1.04 [−2.99, +0.91] | non-inferiority not shown; not adopted | [Round 4](EXPERIMENT_LABELS_AB.md) |
| GRPO, 29 steps, prefix packing, independent rerun with another seed | 6.90% → **12.37%** | **+5.47 [+2.21, +9.11]** | improved; replicated | [Round 5](EXPERIMENT_GRPO_ROUND5.md) |
| SFT student retrained on fixed labels vs the original (non-inferiority, margin −2) | 6.90% → 6.51% | −0.39 [−2.08, +1.30] | non-inferiority not shown (by 0.08); not adopted | [Round 6](EXPERIMENT_LABELS_SFT.md) |
| Round 5's adapter trained 46 more GRPO steps vs round 5 | 12.37% → 10.81% | −1.56 [−4.69, +1.56] | no further gain detected; late collapse | [Round 7](EXPERIMENT_GRPO_ROUND7.md) |
| Pipelined GRPO (rollouts overlap training) vs round 5's synchronous run (non-inferiority, margin −2) | 12.37% → **14.32%** | +1.95 [−0.91, +5.21] | non-inferior, now the default; GRPO time −12.6% | [Round 8](EXPERIMENT_GRPO_ROUND8.md) |
| The round 7 adapter the health guard keeps (v26) vs round 5 | 12.37% → 10.81% | −1.56 [−4.43, +0.91] | no gain detected: more training on the same tasks stopped helping | [Round 9](EXPERIMENT_GRPO_ROUND9.md) |
| Round 8's policy trained on 14 fresh tasks vs round 8 | 14.32% → 14.58% | +0.26 [−2.08, +2.34] | no gain detected: the new tasks were learned, held-out did not move | [Round 10](EXPERIMENT_GRPO_ROUND10.md) |
<!-- results:end -->

![Frozen comparisons: differences with 95% confidence intervals](figures/frozen_comparisons.svg)

Three things to keep in mind:

- **The gains do not add up.** The two +5.47 results are independent GRPO runs from the same SFT student.
- **These pass rates were measured while the agent could see the grader's tests.** Counting only repairs that were complete before the agent touched any test, the GRPO gain holds in rounds 5, 8 and 10; in round 3 the interval includes 0. See [test visibility](TEST_VISIBILITY.md) (Chinese).
- **Passing the tests is not the same as restoring the behaviour.** 209 of 841 passing patches did not. Each round's record repeats its comparison with those counted as failures.

Not in the table: a learned verifier picks as well as an untrained rule that reads the last test result ([round 13](EXPERIMENT_SELECTION_ROUND13.md)); a 3B student shows no detectable difference, −2.86 [−7.29, +0.91] ([round 12](EXPERIMENT_GRPO_ROUND12.md)); mutants predict which tasks have weak tests only modestly, AUC 0.70 [0.52, 0.85] ([audit](ANALYSIS_REWARD_STRENGTH.md)); with one API model on 61 sealed held-out tasks, our harness and mini-SWE-agent repair 85.2% and 83.6%, +1.6 [−3.3, +6.6], no detectable difference ([harness comparison](EXPERIMENT_HARNESS_COMPARISON.md)). Rounds [11](EXPERIMENT_GRPO_ROUND11.md), [14](EXPERIMENT_SEALED_ROUND14.md) and [15](EXPERIMENT_SEALED_ROUND15.md) are frozen and have not run.

Rounds 1 to 10 took 38.2 GPU hours, about ¥125.
