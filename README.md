# Coding Agent RL · 代码修复智能体的可验证后训练

一个修复 Python 仓库缺陷的 coding agent，以及它的可验证后训练闭环。

- Agent 搜索代码、编辑文件、运行测试并提交补丁；
- 独立评分器在干净的工作区重新验证补丁；
- 评测、拒绝采样微调（RFT）、GRPO 和候选挑选共用这套执行环境。

全部实验在一张 A100 40GB 上完成，每个结论都按运行前冻结的判据检验。各模块与 mini-SWE-agent、SWE-agent、OpenHands、Agentless、R2E-Gym 和 DeepSWE、SkyRL 的源码逐项对照过，取舍和理由见[与开源 coding agent 的对照](docs/OPEN_SOURCE_COMPARISON.md)。

[**下载交互演示与复现包（308 KiB）**](https://github.com/Frank1E666/coding-agent-rl/raw/refs/heads/main/docs/CodingAgent-replay.zip)　·　[代码入口](src/coding_agent_rl/runner.py)　·　[实验数据](docs/data/)　·　[技术复盘](docs/TECH_REPORT.md)　·　[English](README.en.md)

> 解压后双击 `docs/coding-agent.html`。可切换 8 档预算、检查误判样本、回看 46 步训练曲线。演示无需安装依赖、配置密钥或连接 GPU。

## 这个项目验证了什么？

- **修复能力**　从 SWE-smith 的 12 个 Python 仓库构建 288 道任务，留出 4 个仓库共 96 题。1.5B 学生模型经 RFT 后，pass@1 从 **0.26% 提高到 6.25%**。两轮 GRPO 相对各自基线均提高 **5.47 个百分点**。[训练结果](#结果)
- **单卡训练效率**　在 A100 40GB 上，让下一批采样与当前批次的训练重叠。相同工作量下，GRPO 阶段从 **11,157 秒缩短至 9,755 秒（−12.57%）**，通过率达到预设的非劣标准。[同步与流水线对照](docs/EXPERIMENT_GRPO_ROUND8.md)
- **评分可信度**　第八轮有 110 份补丁通过原测试。对照注入缺陷前的源码，发现其中 **33 份**仍有行为偏差，集中在 8 道题。[逐份复核记录](docs/data/round8/original_check.json)
- **候选挑选**　每题采样 8 次时，按 agent 是否主动 `finish` 挑一份，期望成功率从 **14.58% 提到 21.15%**。OpenHands 的 `AgentFinishedCritic` 用的是同一个信号。Agentless 式的补丁多数投票在 1.5B 学生上反而更差：**17.36%**，比 finish 规则低 3.78 个百分点，区间 [−7.49, −0.70]。原因是 8 个补丁大多互不相同，投票没有共识可用。[第十三轮](docs/EXPERIMENT_SELECTION_ROUND13.md)

## 一道题需要生成全部 8 份补丁吗？

如果 Agent 已经主动调用 `finish`，能否直接提交这份补丁？用六组历史记录共 **4,608 次尝试**回放两种策略。每组都是同一批 96 题，每题最多 8 次。

1. **全量生成**。先生成 8 份，再从主动结束的候选中随机选一份。若没有候选主动结束，就从全部候选中随机选。
2. **首次结束即停**。按随机顺序逐份尝试，遇到第一个主动结束的候选就停。若 8 次都没有，就选第一份。

两种策略都在选定后才查看评分。固定候选集合并均匀随机打乱顺序后，两种策略对同一份补丁的选中概率相同。第十轮两种策略的期望选中通过率均为 **21.15%**，早停使期望尝试量从 **768 次降至 402.15 次**。

[![每题上限 8 次时，相对全量生成的期望输入 token 降幅。第十轮 41.10%，第七轮 5.38%。](docs/figures/finish-savings.svg)](docs/FINISH_BUDGET.md)

**收益取决于模型的结束行为。** 第十轮有 75 道题至少一次主动结束，预计少用 41.10% 的输入 token。第七轮只有 18 道题，预计只少用 5.38%。这些是事后回放估算，线上延迟和费用仍待实测。

[推导与固定顺序回放](docs/FINISH_BUDGET.md)　·　[原始选择实验](docs/ANALYSIS_FINISH_SELECTOR.md)　·　[早停实现](scripts/finish_budget.py)　·　[六组结果 JSON](docs/data/finish_budget.json)

## 为什么测试通过了，补丁仍然有问题？

以 TinyDB 的只读字典 `FrozenDict` 为例。调用 `clear()` 和 `popitem()` 应该抛出 `TypeError`。一份补丁让这两个操作静默返回，字典内容虽然没变，调用者却收不到异常。原测试给它判了通过，隐藏检查捕获了遗漏。

[原始尝试](docs/data/selection/round8_eval.jsonl#L33) → [源码复核](docs/data/round8/original_check.json#L87) → [隐藏检查](tasks/hidden_checks/msiemens__tinydb.10644a0e.func_basic__xewv2osl.py) → [复评结果](docs/data/round8/hidden_regrade.json#L147)

第八轮将轻微和严重偏差都计为失败时，pass@1 从 **14.32% 变为 10.03%**。这是对评分口径的敏感性分析。[复核脚本](scripts/replay_patch_audit.py)分别列出检查失败、超时与复核结论。

## 结果

每一行都是一次运行前冻结判据的比较：留出的 4 个仓库共 96 题，按题配对 bootstrap，区间为 95% 置信区间（百分点）。

<!-- results:start -->
| 实验 | 留出集 pass@1 | 差值 [95% CI] | 结论 | 记录 |
|---|---|---|---|---|
| RFT：7B 教师（7.29%）的通过轨迹蒸馏到 1.5B 学生 | 0.26% → 6.25% | +5.99 [+2.86, +9.64] | 提升 | [第一轮](docs/EXPERIMENT_SWESMITH_RFT_ROUND1.md) |
| GRPO 12 步 | 6.25% → 9.64% | +3.39 [+0.26, +7.03] | 提升（边缘） | [第二轮](docs/EXPERIMENT_GRPO_ROUND2.md) |
| 同一对策略独立复现评测 | 7.03% → 9.90% | +2.86 [0.00, +5.73] | 未复现 | [复现](docs/EXPERIMENT_REPLICATION.md) |
| GRPO 25 步，加固后的 harness | 6.51% → **11.98%** | **+5.47 [+2.08, +9.11]** | 提升 | [第三轮](docs/EXPERIMENT_GRPO_ROUND3.md) |
| 固定标注 vs 重新标注（非劣性，界限 −2） | 6.90% → 5.86% | −1.04 [−2.99, +0.91] | 非劣性未证明，不采用 | [第四轮](docs/EXPERIMENT_LABELS_AB.md) |
| GRPO 29 步，前缀打包，换种子独立重复 | 6.90% → **12.37%** | **+5.47 [+2.21, +9.11]** | 提升，重复成功 | [第五轮](docs/EXPERIMENT_GRPO_ROUND5.md) |
| 在固定标注上重训 SFT 学生 vs 原学生（非劣性，界限 −2） | 6.90% → 6.51% | −0.39 [−2.08, +1.30] | 非劣性未证明（差 0.08），不采用 | [第六轮](docs/EXPERIMENT_LABELS_SFT.md) |
| 在第五轮的 adapter 上继续训练 GRPO 46 步 vs 第五轮 | 12.37% → 10.81% | −1.56 [−4.69, +1.56] | 未检测到进一步提升，后期失稳 | [第七轮](docs/EXPERIMENT_GRPO_ROUND7.md) |
| 流水线 GRPO（rollout 与训练重叠）vs 第五轮的同步训练（非劣性，界限 −2） | 12.37% → **14.32%** | +1.95 [−0.91, +5.21] | 非劣，此后默认流水线；GRPO 用时 −12.6% | [第八轮](docs/EXPERIMENT_GRPO_ROUND8.md) |
| 失稳检测保留的第七轮 adapter（v26）vs 第五轮 | 12.37% → 10.81% | −1.56 [−4.43, +0.91] | 未检测到提升：同样的题上继续训练不再提高 | [第九轮](docs/EXPERIMENT_GRPO_ROUND9.md) |
| 在 14 道新题上继续训练第八轮的策略 vs 第八轮 | 14.32% → 14.58% | +0.26 [−2.08, +2.34] | 未检测到提升：新题上学会了，留出集不变 | [第十轮](docs/EXPERIMENT_GRPO_ROUND10.md) |
<!-- results:end -->

![十一次冻结判据的比较：差值与 95% 置信区间](docs/figures/frozen_comparisons.svg)

| | 要点 | 证据 |
|---|---|---|
| **奖励覆盖** | 把通过补丁与注入缺陷之前的源码对照。第八轮发现 17 份轻微偏差、16 份严重偏差，合计 33/110，集中在 8 道题。同期 47 份有对应隐藏检查的通过补丁中，14 份通过、25 份失败、8 份超时。超时与检查失败分开记录。把所有标出偏差的候选按失败计，该轮 pass@1 从 14.32% 变为 10.03%。 | [第八轮复核](docs/EXPERIMENT_GRPO_ROUND8.md) · [检查记录](docs/data/round8/hidden_regrade.json) |
| **一致性** | 训练端与采样端的 prompt 在 token 层面完全一致：六轮 27,727 个训练 turn 的摘要全部吻合。同步训练时 logprob 平均差 ≤ 0.0035 nat（失稳阶段除外），TIS 从未截断；流水线训练的数据落后一次更新，平均差 ≤ 0.0048，被截断的 token 最多 0.06% | [技术复盘 §4](docs/TECH_REPORT.md) |
| **稳定性** | 在第五轮的 adapter 上继续训练，第 36 步以后失稳：无效动作（不是合法 JSON 的输出）从约 1% 升到 74% 到 83%，熵从 0.1 升到 3.0，训练题上的通过率始终不变。无效动作比例比熵早约 9 步出现异常，只看奖励发现不了。评测中，能解的题照常解，解不出的题陷入重复输出。新加的失稳检测（无效动作比例连续 2 批超过 4% 就停）会保留 v26，它行为正常，但留出集同样没有提升（第九轮） | [第七轮](docs/EXPERIMENT_GRPO_ROUND7.md) |
| **系统** | 单卡 7B agent rollout 受 prefill 限制（prompt token 是生成的 108 到 141 倍）。前缀打包把训练编码的 token 减少 2.9 到 3.1 倍，loss 和梯度等价；用于第五轮的 GRPO 训练后，每个训练 turn 的用时降低 36%，训练占每步时间从 59% 降到 43%，瓶颈转到 rollout。改成固定标注可到 4.48 倍（事先估计 4.43 倍），但见上表第四轮。按题测试时限把 rollout 的 p90 从 631 秒降到 235 秒。流水线（第八轮）在单卡上只省 12.6%：采样和训练争用同一张 GPU，各慢约 1.7 和 1.9 倍 | [基准](docs/BENCH_ROLLOUT_2026-11-06.md)、[打包](docs/PREFIX_PACKING.md) |

八次训练（RFT、六次 GRPO、一次固定标注的 SFT 重训）、两次只评测的实验（复现、第九轮）和一次标注 A/B 共 38.2 GPU 小时，按 3.28 元/小时约 125 元。留出集上通过的 827 个补丁都逐条人工检查过，没有发现篡改，并且都与原始源码对照过。原始输出在 [`docs/data/`](docs/data/)。

```mermaid
flowchart LR
    T[SWE-smith 实例<br/>三条件准入] --> H[run_task harness<br/>工具 · 上下文策略 · 预算账本]
    V[vLLM<br/>运行时 LoRA] <-->|请求 / token ID · logprob · prompt 摘要| H
    H -->|只应用可编辑文件| G[隔离评分器<br/>python -I · 唯一判定行 · 超时即失败]
    H --> A[(calls · trajectory · result)]
    G --> A
    A --> S[RFT：只用通过的轨迹<br/>只在训练 token 处算 logits]
    A --> R[GRPO：组内优势 · TIS · clip-higher<br/>训练前核对 prompt 摘要]
    S --> M[LoRA]
    R --> M
    M -->|热加载，约 0.7 秒| V
```

## 与开源 coding agent 的对照

| 模块 | 本项目 | 开源的做法 |
|---|---|---|
| Agent 循环 | 约 12 个 JSON 工具，每条命令单独起进程，按 tokenizer 精确计数的上下文预算 | mini-SWE-agent 只用 bash；R2E-Gym 和 DeepSWE 用 4 个工具；OpenHands 用终端加编辑器 |
| 执行环境 | 不用 Docker，每个仓库一个 venv，命令以 `nobody` 运行并设资源上限 | SWE-smith 每仓库一个镜像；SWE-MiniSandbox 用 chroot，存储约为 Docker 的 5% |
| 奖励 | F2P 和 P2P 全过才给分，超时记失败；对照原始源码和隐藏行为检查量化弱修复 | DeepSWE 同样是二值奖励；OpenAI 审计发现 SWE-bench Verified 的难题里 59.4% 测试有缺陷 |
| 候选挑选 | finish 规则、补丁投票、学习的验证器（第十三轮） | OpenHands 的 critic、Agentless 的投票、SWE-RM 等免执行验证器 |
| RL | GRPO：clip-higher、TIS、token 级聚合、一步流水线、前缀打包、失稳检测；LOO 优势和 compact filtering 可选 | DeepSWE 的 GRPO++、SkyRL 的可插拔优势估计和损失 |

逐模块的源码出处、数字和取舍见 [OPEN_SOURCE_COMPARISON.md](docs/OPEN_SOURCE_COMPARISON.md)。

## 技术要点

- **奖励可信。**
  - 发现并修复了 5 类评分失真：标准库遮蔽、伪造判定行、git index 被改写、超时被当成"未评分"、统一超时导致的长尾。
  - 原则：每一条"排除"规则，都要问策略能不能主动触发它。
  - 每个通过的补丁都与注入 bug 之前的源码对照（`scripts/review_patches.py --original`），量出测试覆盖不到的部分。
  - 详见 [技术复盘 §3](docs/TECH_REPORT.md)。
- **不依赖 Docker 的环境。** 每个仓库一个 venv，每次运行都断言被测包从当前树导入，准入有三个条件。288/288 题准入，37,237 个 P2P 测试 0 丢弃。
- **token 级数据通路。**
  - 记录采样 token、behavior logprob 和 prompt 摘要；训练前比对摘要，不一致的 turn 不训练。
  - SFT 只在需要预测训练 token 的位置算 logits，16k 样本的显存从约 34 GiB 降到 11.8 GiB，数学上等价。
- **单卡共置的 GRPO。** vLLM 占 45% 显存，训练进程用其余显存。每步保存 LoRA 并热加载，服务不重启。支持 token 级聚合、clip-higher、TIS 和 minibatch PPO。
- **为训练效率设计上下文。** 同一段前缀既决定推理时的前缀缓存命中，也决定训练时能否打包。前缀打包在 CPU 上验证了与逐 turn 前向等价，第五轮起用于 GPU 训练；`revision_labels = fixed` 让历史在窗口滑动之前只追加不改写。数据见 [PREFIX_PACKING.md](docs/PREFIX_PACKING.md)。
- **轨迹可以换一种上下文写法重放。** 记录下来的尝试可以按另一种标注方式重建每一条请求（`coding_agent_rl.learning.rerender`），先在原模式下逐条复现记录的请求才放行：第一轮的 658 条 SFT 样本全部一致。这样换上下文格式不需要重新 rollout。
- **可复核的结论。**
  - 协议先提交再运行，按题做配对 bootstrap，另外报告剔除可疑样本后的结果。
  - 偏差和事故都写进实验记录，例如试跑里一个变量覆盖的 bug、一次以为已停止的后台任务覆盖了服务器文件。

## 快速开始

### 离线复现报告

下载[交互演示与复现包](https://github.com/Frank1E666/coding-agent-rl/raw/refs/heads/main/docs/CodingAgent-replay.zip)并完整解压，打开 `docs/coding-agent.html`。在解压目录或仓库根目录执行以下命令，可用 32 份归档输入重新计算并核对报告及结果 JSON。需要 Python 3.11 或更高版本，仅使用标准库。

```bash
python -B scripts/build_evidence.py --check
```

<details>
<summary>展开查看预算控制面板预览</summary>

![交互报告展示随机期望、固定顺序结果和行为偏差敏感性分析](docs/figures/finish-budget.png)

</details>

### 在本地运行一次脚本化修复

只需 CPU：

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m coding_agent_rl demo --output runs/demo   # 脚本化修复，9 次运行，附 HTML 报告
```

构建 SWE-smith 本地任务（只需 CPU，需要访问 HF 和 GitHub）：

```bash
python -m pip install -e ".[swesmith]"
python scripts/select_swesmith_instances.py <SWE-smith 分片目录> instances.jsonl selection.json
python scripts/build_swesmith_local.py --instances instances.jsonl --repos <镜像克隆目录> \
  --venvs <venv 目录> --output swesmith --plugin src/coding_agent_rl/pytest_outcomes.py \
  --extras configs/swesmith-extras.json
```

在 GPU 主机上跑 rollout、RFT 和 GRPO：

```bash
scripts/autodl/serve_vllm.sh <模型目录> teacher           # 只监听 127.0.0.1:18017
scripts/autodl/run_pool.sh --config configs/swesmith-vllm-tokens.toml --tasks swesmith/train.jsonl \
  --samples 4 --output /opt/coding-agent/work/teacher        # 以 nobody 身份运行 agent 命令
python scripts/sft_data_from_runs.py --attempts <attempts.jsonl> --output sft.jsonl
python scripts/train_sft_lora.py --model <学生模型> --data sft.jsonl --output out/sft --merge
python scripts/compare_pools.py --baseline <训练前> --candidate <训练后> --split eval
python scripts/grpo_harness.py --base-model <模型> --tasks swesmith/train.jsonl \
  --config configs/swesmith-vllm-tokens.toml --output out/grpo --rollouts /opt/coding-agent/work/grpo --pack-turns
```

## 模块

| 路径 | 作用 |
|---|---|
| `runner.py` | 单个任务的执行循环：模型 → 动作 → 环境 → 独立评分 |
| `context.py`、`budget.py` | 上下文策略（full / recent / mask / mask-read / summary / structured）。预算在调用前预留，调用后按实际用量对账 |
| `environment.py` | 文件工具、命令执行、Docker、隔离评分器、git 快照、任务级解释器和网络策略 |
| `models.py` | OpenAI 兼容客户端：拒绝重定向，可选记录 token ID 和 logprob |
| `pytest_outcomes.py` | 记录每个测试节点的精确结果，不依赖解析日志 |
| `learning/grpo_core.py` | 分组、优势、token 级损失、TIS、前缀打包的布局（纯函数，有单元测试） |
| `learning/rerender.py` | 按另一种标注方式重建记录过的请求，先逐条复现原请求 |
| `scripts/` | SWE-smith 构建、rollout 池、RFT、GRPO、对比分析、基准测试 |
| `scripts/autodl/` | 共享 GPU 实例上的隔离运行脚本 |

## 文档

- **[技术复盘：从评测 harness 到 RL 环境](docs/TECH_REPORT.md)**（先读这篇）
- [与开源 coding agent 的逐模块对照](docs/OPEN_SOURCE_COMPARISON.md)
- [复现指南](docs/REPRODUCE.md)：硬件、费用、部署和每一轮的命令
- [变更记录](CHANGELOG.md)：按版本整理的主要变化
- [开发与实验流程](docs/DEVELOPMENT.md)：本地检查、CI、代码约定，以及每一轮实验从协议到结果的流程
- 实验记录：
  - [第一轮 RFT](docs/EXPERIMENT_SWESMITH_RFT_ROUND1.md)
  - [GRPO 试跑](docs/EXPERIMENT_GRPO_PILOT.md)
  - [第二轮 GRPO](docs/EXPERIMENT_GRPO_ROUND2.md)
  - [复现评测](docs/EXPERIMENT_REPLICATION.md)
  - [第三轮 GRPO（加固后的 harness）](docs/EXPERIMENT_GRPO_ROUND3.md)
  - [第四轮：固定标注的非劣性 A/B](docs/EXPERIMENT_LABELS_AB.md)
  - [第五轮：前缀打包下的第二次 GRPO 训练](docs/EXPERIMENT_GRPO_ROUND5.md)
  - [第六轮：在固定标注的历史上重训 SFT 学生](docs/EXPERIMENT_LABELS_SFT.md)
  - [第七轮：在第五轮的基础上继续训练 GRPO](docs/EXPERIMENT_GRPO_ROUND7.md)
  - [第八轮：流水线 GRPO（rollout 与训练重叠）](docs/EXPERIMENT_GRPO_ROUND8.md)
  - [第九轮：失稳检测保留的 adapter（第七轮的 v26）](docs/EXPERIMENT_GRPO_ROUND9.md)
  - [第十轮：在新题上继续训练第八轮的策略](docs/EXPERIMENT_GRPO_ROUND10.md)
  - [第十一轮：换种子重复第八轮](docs/EXPERIMENT_GRPO_ROUND11.md)（已冻结，待运行）
  - [第十二轮：3B 学生，同样的 SFT 和 GRPO 流程](docs/EXPERIMENT_GRPO_ROUND12.md)（已冻结，2026-12-21 开始运行）
  - [第十三轮：按补丁内容和学习的验证器挑选候选](docs/EXPERIMENT_SELECTION_ROUND13.md)
  - [离线分析：用 agent 自己的主动结束挑选尝试](docs/ANALYSIS_FINISH_SELECTOR.md)
  - [rollout 吞吐基准](docs/BENCH_ROLLOUT_2026-11-06.md)、[前缀打包](docs/PREFIX_PACKING.md)
- [代码审查与修复（2026-11-05）](docs/CODE_REVIEW_2026-11-05.md)、[项目历史](docs/HISTORY.md)、[SWE-bench 协议](docs/EXPERIMENT_PROTOCOL.md)、[训练说明](docs/TRAINING.md)
- 工程：1,000 多个测试；CI 覆盖 Linux 和 Windows、Python 3.11 和 3.13，另有 ruff（含 bugbear）、mypy（库和脚本），以及一个装了 GPU 主机训练栈（CPU 版 torch）的全量测试任务：GRPO 和 SFT 的 loss、前缀打包与参考计算一致，库的行加分支覆盖率不低于 89%（当前 90%）。GPU 主机的环境按锁文件安装（`requirements-gpu-host.lock.txt`），与各轮实验所用的版本完全一致
