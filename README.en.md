# Coding Agent RL

A coding agent that repairs bugs in Python repositories, and the full loop that trains it: task environment, grader, SFT, GRPO and evaluation. Everything ran on one A100 40GB.

![A real attempt by the trained 1.5B model on funcy](docs/figures/demo.gif)

This is a recorded attempt by the trained 1.5B model on a repository it never saw: search, read, edit, run the tests, submit. An independent grader decides.

[Technical report](docs/TECH_REPORT.md) (Chinese)　·　[All results](docs/RESULTS.en.md)　·　[Comparison with open-source agents](docs/OPEN_SOURCE_COMPARISON.md) (Chinese)　·　[中文](README.md)

## Results

![Held-out pass@1: base 0.26%, SFT 6.90%, GRPO 14.32%, 7B teacher 7.29%](docs/figures/pass_rates.en.svg)

- **SFT.** 619 samples filtered from a 7B teacher's passing trajectories, used to fine-tune Qwen2.5-Coder-1.5B. Edit actions succeed 49.5% of the time instead of 10.4%, and pass@1 goes from 0.26% to 6.25% (6.90% when re-evaluated with 8 samples per task).
- **GRPO.** Three runs from the same SFT student, with test results as the reward. The two whose comparison with SFT was the preregistered primary metric each gain 5.47 points (6.51% → 11.98% and 6.90% → 12.37%). The third overlaps sampling with training and reaches 14.32% in 29 steps, about twice the 7B teacher. It is 7.4 points above SFT with a 95% confidence interval of [+3.4, +12.0], a secondary metric of that round.
- **Single-GPU efficiency.** Training the turns that share a prefix as one sequence cuts the time per training turn by 36%. Overlapping sampling with training shortens the GRPO stage by another 12.6%.
- **Against mini-SWE-agent.** With one API model, the same 61 sealed held-out tasks, and the same sandbox and grader, the two harnesses repair 85.2% and 83.6%, no detectable difference. Ours reads 47% fewer input tokens and writes 63% more output tokens. Reading the failures located three defects on our side; options that address them exist and are not measured yet. [Results](docs/EXPERIMENT_HARNESS_COMPARISON.md) (Chinese)

Every decision rule was fixed before its run, and the experiments that did not work are published too: training longer on the same tasks, on fresh tasks, or with a 3B student brought no detectable gain.

## Three findings worth a closer look

**1. A verifier with an AUC of 1 was reading the answer.** A 1.5B verifier trained to pick one of eight candidate patches scored an AUC of 1.000 on six evaluation pools. An untrained rule, "did the last test run pass", picked equally well on every task. The cause was that the grader's tests had been in the agent's workspace all along. Cutting the 7,486 held-out attempts at their first contact with the tests and counting only repairs that were already complete, GRPO still beats SFT, 4.95% → 10.03%. The environment was then rebuilt: the tests that expose a bug, and every copy of them, are only restored for grading. All 278 tasks were checked one by one: no test or document left in a workspace fails only because of the bug. [Analysis](docs/TEST_VISIBILITY.md) (Chinese)

**2. Passing the tests is not the same as fixing the bug.** 841 passing patches were compared with the source before the bug was injected, and 209 had not restored its behaviour. One made `clear()` on a read-only dict return silently instead of raising `TypeError`. Leaving out both these patches and every repair finished after touching the tests, the round 8 policy in the figure still beats SFT, 4.17% → 7.68%, with a 95% interval of [+0.5, +6.8] points. Under this strictest, post hoc count the intervals of the other two runs include zero. Executable [hidden checks](tasks/hidden_checks/) now cover these cases. Mutants of the original code predict which tasks have weak tests, but only modestly (AUC 0.70). [Audit](docs/ANALYSIS_REWARD_STRENGTH.md) (Chinese)

**3. A policy can collapse while the reward curve stays flat.** In a longer run the pass rate on the training tasks was 46.9% at both ends, while the share of invalid actions rose from about 1% to over 74%, roughly 9 steps before entropy moved. Training now watches that share, stops after two consecutive batches above 4%, and keeps the last healthy policy. [Round 7](docs/EXPERIMENT_GRPO_ROUND7.md) (Chinese)

## Try it on your own repository

Any OpenAI-compatible endpoint works. The command runs on a copy and only writes a patch.

```bash
python -m pip install -e .
export LLM_API_KEY=...
python -m coding_agent_rl fix --repo path/to/repo --issue "total() drops the first price" \
  --test "python -m pytest -q" --base-url https://.../v1 --model <model> --environment bubblewrap
git -C path/to/repo apply "$PWD/fix.patch"
```

The commands the model writes, and the grader, run in a bubblewrap sandbox: no network, no home directory, and only the copy of the repository is writable. It needs Linux and the `bubblewrap` package. Elsewhere leave the flag out to use Docker, and pass an image with your dependencies as `--docker-image`.

Without a model, `python -m coding_agent_rl demo --output runs/demo` runs scripted repairs on three bundled repositories and writes an HTML report.

## How it works

```mermaid
flowchart LR
    T[SWE-smith instances<br/>admission and sealing checks] --> H[agent loop<br/>tools · context policy · budget ledger]
    V[vLLM<br/>hot-loaded LoRA] <-->|requests / token IDs · logprobs · prompt digests| H
    H -->|source changes only| G[isolated grader<br/>clean copy · one verdict line · timeout = fail]
    H --> A[(requests · trajectory · result)]
    G --> A
    A --> S[SFT: passing trajectories only]
    A --> R[GRPO: group advantages · TIS · clip-higher]
    S --> M[LoRA]
    R --> M
    M -->|about 0.7 s| V
```

| Part | What it does |
|---|---|
| Agent | 12 tools over many turns. Context is counted with the model's own tokenizer, with six policies including a sliding window, observation masking and rolling summaries. A repeated failing action is pointed out, then stopped |
| Environment | No Docker: one virtual environment per repository, commands run as `nobody` with time and memory limits. For each of the 278 tasks, the visible tests pass on the unrepaired code, the grader rejects it, and the grader accepts the original source |
| Grading | Applies only source changes to a clean copy, then runs the failing and the regression tests. Five distortions were found and fixed, among them standard-library shadowing, forged verdict lines and uncounted timeouts |
| Training | GRPO on one GPU next to vLLM. Prompts are compared token for token between sampler and trainer: 27,727 training turns over six runs, all identical |
| Evaluation | Paired bootstrap over tasks, non-inferiority tests, independent reruns, and every passing patch reviewed |

## Scope

- The evaluation is 96 synthetic bugs in 4 repositories. It is not a SWE-bench score and cannot be compared with one.
- The pass rates above were measured with the grader's tests visible; the dark part of each bar is a lower bound that does not depend on them. The re-evaluation in the new environment has a [frozen protocol](docs/EXPERIMENT_SEALED_ROUND14.md) and has not run yet.
- One or two seeds per training setup.
- The GPU containers used for training forbid namespaces. There commands run as `nobody` behind file permissions, which is not a security sandbox.

## Code

The agent loop is in [`runner.py`](src/coding_agent_rl/runner.py), tools and grading in [`environment.py`](src/coding_agent_rl/environment.py), sealing in [`sealing.py`](src/coding_agent_rl/sealing.py), and GRPO in [`learning/grpo_core.py`](src/coding_agent_rl/learning/grpo_core.py) and [`scripts/grpo_harness.py`](scripts/grpo_harness.py). Protocols, results and raw data are in [`docs/`](docs/), mostly in Chinese. The core library uses only the Python standard library.

```bash
python -m pip install -e ".[dev]" && python -m pytest -q
```
