# Coding Agent RL · Verifiable post-training for a code-repair agent

A coding agent that repairs Python repositories, and a verifiable loop for post-training it.

- The agent searches a repository, edits files, runs tests and submits a patch.
- An isolated grader applies the patch to a clean workspace.
- Evaluation, rejection-sampling fine-tuning (RFT), GRPO and candidate selection share the same execution harness.

Every experiment ran on one A100 40GB, and every conclusion was tested against criteria frozen before the run. Each module was compared with the source of mini-SWE-agent, SWE-agent, OpenHands, Agentless, R2E-Gym and DeepSWE, and SkyRL; the choices and reasons are in [the comparison](docs/OPEN_SOURCE_COMPARISON.md) (in Chinese).

[**Download the offline report and replay kit (308 KiB)**](https://github.com/Frank1E666/coding-agent-rl/raw/refs/heads/main/docs/CodingAgent-replay.zip) · [Agent loop](src/coding_agent_rl/runner.py) · [Raw results](docs/data/) · [中文](README.md)

Unzip and open `docs/coding-agent.html` in a browser. The interactive report is in Chinese. It includes eight inference budgets, patch audits and a 46-step training trace. Run `python -B scripts/build_evidence.py --check` with Python 3.11+ from the extracted directory to reproduce the report offline.

## What changed?

- **Repair quality.** On 96 SWE-smith tasks from four held-out repositories, RFT raised the 1.5B student's pass@1 from **0.26% to 6.25%**. Two GRPO runs each gained **5.47 percentage points** over their respective baselines. [All comparisons](#results)
- **Training time.** Overlapping rollouts and training on one A100 40GB reduced the GRPO stage from **11,157 to 9,755 seconds (−12.57%)** for the same workload. The result met the prespecified non-inferiority margin. [Round 8](docs/EXPERIMENT_GRPO_ROUND8.md)
- **Grading quality.** Comparing passing patches with the original implementation identified behavioral deviations in **33 of 110** passing patches in round 8. For instance, a TinyDB patch silently accepted writes that should raise `TypeError`. [Attempt](docs/data/selection/round8_eval.jsonl#L33) · [Hidden check](tasks/hidden_checks/msiemens__tinydb.10644a0e.func_basic__xewv2osl.py) · [Regrade](docs/data/round8/hidden_regrade.json#L147)
- **Candidate selection.** With 8 samples per task, submitting one the agent itself finished raises expected success from **14.58% to 21.15%**; OpenHands' `AgentFinishedCritic` uses the same signal. Agentless-style majority voting over normalized patches does worse on the 1.5B student, **17.36%** (−3.78 points against the finish rule, [−7.49, −0.70]), because the eight patches are mostly all different. [Round 13](docs/EXPERIMENT_SELECTION_ROUND13.md)

## Do we need to generate all eight patches?

We replayed **4,608 historical attempts** from six pools on the same 96 tasks. A batch policy selects uniformly among finished candidates, falling back to all candidates when none finished. A sequential policy stops at the first `finish` and otherwise picks the first attempt after reaching the cap. Neither uses grades to select.

Under a uniform random ordering of the same finite pool, both rules give each patch the same selection probability across policies. At a cap of eight in round 10, the expected selected pass rate was **21.15%** for both policies. Early stopping reduced expected attempts from **768 to 402.15** and expected input tokens by **41.10%**. In round 7 only 18 tasks had a finished candidate and the estimated input reduction was **5.38%**. Online latency and cost remain unmeasured.

[Original selection study](docs/ANALYSIS_FINISH_SELECTOR.md) · [Retrospective budget analysis](docs/FINISH_BUDGET.md) · [Implementation](scripts/finish_budget.py) · [All six pools](docs/data/finish_budget.json)

## Results

Each row is a comparison whose decision rule was frozen before the run: 96 held-out tasks from 4 repositories never used in training, paired bootstrap over tasks (10,000 resamples), 95% confidence intervals in percentage points. Generated from the raw outputs in `docs/data/` by `scripts/results_table.py`; a test fails if this table, the Chinese one or the figure drifts from the data.

<!-- results:start -->
| Experiment | Held-out pass@1 | Delta [95% CI] | Verdict | Record |
|---|---|---|---|---|
| RFT: the 7B teacher's (7.29%) passing trajectories distilled into a 1.5B student | 0.26% → 6.25% | +5.99 [+2.86, +9.64] | improved | [Round 1](docs/EXPERIMENT_SWESMITH_RFT_ROUND1.md) |
| GRPO, 12 steps | 6.25% → 9.64% | +3.39 [+0.26, +7.03] | improved (marginal) | [Round 2](docs/EXPERIMENT_GRPO_ROUND2.md) |
| Independent re-evaluation of the same two policies | 7.03% → 9.90% | +2.86 [0.00, +5.73] | not replicated | [Replication](docs/EXPERIMENT_REPLICATION.md) |
| GRPO, 25 steps, hardened harness | 6.51% → **11.98%** | **+5.47 [+2.08, +9.11]** | improved | [Round 3](docs/EXPERIMENT_GRPO_ROUND3.md) |
| Fixed vs relabelled history (non-inferiority, margin −2) | 6.90% → 5.86% | −1.04 [−2.99, +0.91] | non-inferiority not shown; not adopted | [Round 4](docs/EXPERIMENT_LABELS_AB.md) |
| GRPO, 29 steps, prefix packing, independent rerun with another seed | 6.90% → **12.37%** | **+5.47 [+2.21, +9.11]** | improved; replicated | [Round 5](docs/EXPERIMENT_GRPO_ROUND5.md) |
| SFT student retrained on fixed labels vs the original (non-inferiority, margin −2) | 6.90% → 6.51% | −0.39 [−2.08, +1.30] | non-inferiority not shown (by 0.08); not adopted | [Round 6](docs/EXPERIMENT_LABELS_SFT.md) |
| Round 5's adapter trained 46 more GRPO steps vs round 5 | 12.37% → 10.81% | −1.56 [−4.69, +1.56] | no further gain detected; late collapse | [Round 7](docs/EXPERIMENT_GRPO_ROUND7.md) |
| Pipelined GRPO (rollouts overlap training) vs round 5's synchronous run (non-inferiority, margin −2) | 12.37% → **14.32%** | +1.95 [−0.91, +5.21] | non-inferior, now the default; GRPO time −12.6% | [Round 8](docs/EXPERIMENT_GRPO_ROUND8.md) |
| The round 7 adapter the health guard keeps (v26) vs round 5 | 12.37% → 10.81% | −1.56 [−4.43, +0.91] | no gain detected: more training on the same tasks stopped helping | [Round 9](docs/EXPERIMENT_GRPO_ROUND9.md) |
| Round 8's policy trained on 14 fresh tasks vs round 8 | 14.32% → 14.58% | +0.26 [−2.08, +2.34] | no gain detected: the new tasks were learned, held-out did not move | [Round 10](docs/EXPERIMENT_GRPO_ROUND10.md) |
<!-- results:end -->

![Frozen comparisons: differences with 95% confidence intervals](docs/figures/frozen_comparisons.svg)

Eight training runs (RFT, six GRPO runs, one SFT retrain), two evaluation-only experiments and one label A/B took 38.2 GPU hours (about ¥125). Rounds 11 (round 8 with another seed) and 12 (a 3B student) are frozen but did not run: the GPU instance was stopped by the platform when the account balance ran out.

## Compared with open-source coding agents

| Module | This project | Open-source practice |
|---|---|---|
| Agent loop | About 12 JSON tools, each command in a fresh process, context budget counted with the real tokenizer | mini-SWE-agent uses bash only; R2E-Gym and DeepSWE use 4 tools; OpenHands a terminal and an editor |
| Environment | No Docker: one venv per repository, commands run as `nobody` with resource limits | SWE-smith uses an image per repository; SWE-MiniSandbox uses chroot at about 5% of Docker's storage |
| Reward | Credit only when all F2P and P2P tests pass, timeouts fail; weak fixes measured against the pre-bug source and hidden checks | DeepSWE uses the same binary reward; OpenAI's audit found flawed tests in 59.4% of hard SWE-bench Verified problems |
| Selection | Finish rule, patch voting, a learned verifier (round 13) | OpenHands critics, Agentless voting, execution-free verifiers such as SWE-RM |
| RL | GRPO with clip-higher, TIS, token-level loss, a one-step pipeline, prefix packing and a collapse guard; leave-one-out advantages and compact filtering as options | DeepSWE's GRPO++, SkyRL's pluggable estimators and losses |

## How it works

```mermaid
flowchart LR
    T[SWE-smith instances<br/>three admission checks] --> H[run_task harness<br/>tools · context policy · budget ledger]
    V[vLLM<br/>runtime LoRA] <-->|requests / token IDs · logprobs · prompt digests| H
    H -->|editable files only| G[isolated grader<br/>python -I · unique verdict line · timeout = fail]
    H --> A[(calls · trajectory · result)]
    G --> A
    A --> S[RFT: passing trajectories only<br/>logits only at trained tokens]
    A --> R[GRPO: group advantages · TIS · clip-higher<br/>prompt digests checked before training]
    S --> M[LoRA]
    R --> M
    M -->|hot-loaded, ~0.7 s| V
```

- **Environment without Docker.** One venv per repository; every run asserts the package under test is imported from the working tree; three admission checks (clean tests pass twice, the injected bug fails at least one test, results are stable). 288/288 tasks admitted, 0 of 37,237 pass-to-pass tests dropped.
- **Reward you can trust.** The grader starts with `python -I -B`, needs a unique verdict line, and counts a timeout as a failure: a policy must never be able to avoid a negative reward by hanging (an "ungraded" timeout is removed from its GRPO group and gets no gradient, which makes hanging better than failing). Passing patches are compared with the pre-bug source (`scripts/review_patches.py --original`) to measure what the tests do not cover.
- **Token-exact data path.** vLLM returns sampled token IDs and log-probabilities; the harness records them with a blake2b digest of the prompt tokens. The trainer re-renders each prompt and trains only turns whose digest matches: 27,727 training turns over six runs, all matched; trainer and sampler log-probabilities differ by about 0.002 nat.
- **Single-GPU colocated GRPO.** vLLM holds 45% of the memory and hot-loads a new LoRA each step; the trainer uses the rest. Token-level loss, clip-higher, truncated importance sampling against the sampler's log-probabilities, minibatch PPO, prefix packing (consecutive turns of an attempt trained as one sequence, gradients identical), and an optional pipeline that samples the next step while the current one trains.
- **Health monitoring.** Every step records the invalid-action share and output length; `--halt-invalid-share` stops a run after consecutive unhealthy batches and `final.json` names the last healthy policy.
- **Operations.** Experiment rounds are chained only after a clean finish, an idle GPU and a verified code-tree hash; finished rollouts are archived and packed with per-file SHA-256 checks; all drivers refuse to run on a busy GPU.

## Quick start

CPU only:

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m coding_agent_rl demo --output runs/demo   # scripted repairs on three bundled fixtures, 9 runs, HTML report
```

Building the local SWE-smith tasks (CPU, needs access to Hugging Face and GitHub):

```bash
python -m pip install -e ".[swesmith]"
python scripts/select_swesmith_instances.py <SWE-smith shard dir> instances.jsonl selection.json
python scripts/build_swesmith_local.py --instances instances.jsonl --repos <mirror clones> \
  --venvs <venv dir> --output swesmith --plugin src/coding_agent_rl/pytest_outcomes.py \
  --extras configs/swesmith-extras.json
```

Rollouts, RFT and GRPO on a GPU host:

```bash
scripts/autodl/serve_vllm.sh <model dir> teacher           # listens on 127.0.0.1:18017 only
scripts/autodl/run_pool.sh --config configs/swesmith-vllm-tokens.toml --tasks swesmith/train.jsonl \
  --samples 4 --output /opt/coding-agent/work/teacher        # agent commands run as nobody
python scripts/sft_data_from_runs.py --attempts <attempts.jsonl> --output sft.jsonl
python scripts/train_sft_lora.py --model <student> --data sft.jsonl --output out/sft --merge
python scripts/compare_pools.py --baseline <before> --candidate <after> --split eval
python scripts/grpo_harness.py --base-model <model> --tasks swesmith/train.jsonl \
  --config configs/swesmith-vllm-tokens.toml --output out/grpo --rollouts /opt/coding-agent/work/grpo \
  --pack-turns --pipeline --halt-invalid-share 0.04
```

`docs/REPRODUCE.md` has every round's exact commands, and `scripts/autodl/` holds the frozen driver of each round.

## Method

Every experiment has a protocol committed before it runs (question, setup, primary metric, decision rule, secondary metrics, budget, known limitations); results are appended below it and never edit the criteria. Corrections are appended with their evidence (for example, an early claim that RL increased weak fixes was withdrawn after a pooled test gave p = 0.26). Superiority comparisons need the interval's lower bound above 0; non-inferiority comparisons (system changes) need it above −2 points.

## Repository

- `src/coding_agent_rl/`: the harness, grader, tasks, token accounting and the GRPO core (standard library only; torch and tokenizers are optional).
- `scripts/`: training (`grpo_harness.py`, `train_sft_lora.py`), evaluation pools, comparisons (`compare_pools.py`), analysis tools, and the GPU-host drivers in `scripts/autodl/`.
- `docs/`: experiment records (`EXPERIMENT_*.md`), the technical report (`TECH_REPORT.md`), reproduction and development guides, and raw outputs in `docs/data/`. The documents are written in Chinese.
- Engineering: 1,000+ tests (Linux and Windows, Python 3.11 and 3.13), ruff and mypy, a full-suite job with the GPU host's training stack on CPU (line plus branch coverage 90%, floor 89%), and lock files for the GPU host.

## Limitations

Four held-out repositories; synthetic bugs whose passing fixes are mostly one-line reversions; tests that cover only the main symptoms of each bug; one seed per configuration.
