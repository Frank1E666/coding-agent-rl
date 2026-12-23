# 与主流开源 Coding Agent 的逐模块对照（2026-12）

这份文档回答三个问题：高质量的开源 coding agent 在每个模块上是怎么做的，本项目对应的做法是什么，以及哪些做法值得采纳。结论按模块写，每条都给出出处，方便核对。

**读了什么。** 2026-12-21 浅克隆并阅读了下列仓库的源码，括号里是读到的提交：

- mini-SWE-agent（`eea7bc9`，2026-12-18）
- SWE-agent（`3ea751c`，2026-07-16）
- OpenHands 和 OpenHands software-agent-sdk（`d2a519e`、`3c9210e`，2026-12-21）
- Agentless（`5ce5888`）
- R2E-Gym（`0d94c4e`）
- rLLM，即 DeepSWE 的训练代码（`7b47687`）
- SkyRL（`d182556`，2026-12-19）
- SWE-smith（`9b74ac0`）
- Aider（`5dc9490`）
- Codex CLI（`37c4a20`）

论文和文章读了 DeepSWE 的技术博客、SWE-MiniSandbox（arXiv 2602.11210）、SWE-RM（arXiv 2512.21919），以及 OpenAI 2026-02-23 关于不再报告 SWE-bench Verified 的说明。来源列在文末。

## 一张表看全局

| 模块 | 本项目 | 开源的主流做法 | 结论 |
|---|---|---|---|
| Agent 循环 | 约 12 个 JSON 工具（检索、分页读取、按行替换、写文件、运行命令、公开测试、diff、记忆、`finish`），每条命令单独起进程 | mini-SWE-agent 只给 bash，线性消息历史即训练数据；R2E-Gym 和 DeepSWE 用 4 个工具（bash、搜索、字符串替换编辑器、finish）；OpenHands 用终端加字符串替换编辑器 | 工具集与 R2E/OpenHands 同类，保留；动作格式改为模型原生的工具调用，列入计划 |
| 上下文管理 | 滑动窗口、观测遮蔽、滚动摘要，共用一个 token 预算账本 | mini-SWE-agent 在用到窗口 90% 时截断最早的轮次或让模型写结构化摘要；SWE-agent 只保留最近 N 条观测；OpenHands 用可组合的 condenser | 三种做法本项目都有，且按 tokenizer 精确计数；保留 |
| 执行环境 | 不用 Docker：每个仓库一个 venv，命令以 `nobody` 身份运行，CPU、内存、时间有上限 | SWE-smith、R2E-Gym、DeepSWE 用每仓库或每题一个 Docker 镜像；SWE-MiniSandbox 用 chroot 加 mount namespace，存储降到 Docker 的约 5% | 方向与 SWE-MiniSandbox 一致；允许非特权命名空间的机器上可以改用 bubblewrap 沙箱（2026-12-23） |
| 评分与奖励 | 隔离评分器（`python -I -B`、唯一判定行、超时即失败），对照注入缺陷前的源码复核通过的补丁，11 道题有隐藏行为检查 | DeepSWE：选定的 F2P 和 P2P 测试在 5 分钟内全过得 1 分；OpenAI 审计发现难题里 59.4% 的测试有缺陷，过窄或过宽 | 本项目在测试过弱这一侧走得更远；保留，并在文档里与 OpenAI 的结论对照 |
| 候选选择 | 按 agent 是否主动 `finish` 挑选：第十轮每题 8 次时期望成功率 14.58% → 21.15%；早停省 41% 输入 token | OpenHands 的 `AgentFinishedCritic` 用同一信号（finish 加非空补丁）；Agentless 对规范化后的补丁多数投票；R2E-Gym、DeepSWE 把执行型验证器和模型打分的验证器混合，SWE-RM 强调 AUC 和校准 | 两种都试过（[第十三轮](EXPERIMENT_SELECTION_ROUND13.md)）：补丁投票更差；验证器只学会了读最后一次测试结果，要在封存后的环境里重测 |
| RL 配方 | 单卡共置 GRPO：clip-higher、TIS、token 级聚合、可选去掉 std 归一化、小批量、前缀打包、一步流水线、失稳检测 | DeepSWE 的 GRPO++：留一（LOO）优势、不加 KL、不加熵、去掉 std 归一化、按最大长度归一的序列聚合、对超长或超时轨迹做 compact filtering；SkyRL 还提供 RLOO、GSPO、CISPO 等 | LOO 优势和 compact filtering 作为可选项加入，默认不变 |
| 评测 | 留出 4 个仓库 96 题，运行前冻结判据，按题配对 bootstrap | 业界从 SWE-bench Verified 转向 SWE-bench Pro、SWE-rebench、SWE-bench-Live；同一模型换 harness 分数可差 10 个点以上 | 与 mini-SWE-agent 用同一个模型实测过，[没有检测到差别](EXPERIMENT_HARNESS_COMPARISON.md)；继续用冻结判据；标准基准的无 Docker 子集列为后续选项 |

## Agent 循环与动作格式

**mini-SWE-agent** 的 `DefaultAgent` 只有 196 行（`agents/default.py`）。
- 每一步把消息发给模型，执行返回的 bash 命令，再把输出作为观测追加到同一份消息列表。
- 每条命令在新的子 shell 里执行，`cd` 和环境变量不会保留，提示词要求 agent 自己写成 `cd dir && ...`。
- 停止条件有四种：步数上限（SWE-bench 配置为 250）、费用上限、墙钟上限、连续 3 次格式错误。
- 提交方式是先 `git diff > patch.txt`，检查后执行 `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt`。
- 推荐流程是"复现、修改、再跑复现脚本、测边界情况"。
- 消息列表本身就是轨迹，保存格式记为 `mini-swe-agent-1.1`。这让同一份记录可以直接用于 SFT 和 RL。

**SWE-agent** 把精力放在 agent-computer interface（ACI）上。工具按目录组织成包：带窗口的文件查看器、做语法检查的窗口编辑、Anthropic 式字符串替换编辑器 `edit_anthropic`、搜索、`filemap`、提交前复核 `review_on_submit_m` 等。它的最近一次提交是 2026-07，mini-SWE-agent 的 README 把后者作为默认推荐。

**R2E-Gym 和 DeepSWE** 只给 4 个工具：执行 bash、搜索、文件编辑器（查看、创建、字符串替换、插入、撤销）和提交。**OpenHands** 的 SDK 用终端、字符串替换编辑器和任务清单。

**本项目**的工具集合与 R2E-Gym、OpenHands 是同一类：
- `search`、`read_file`（分页）、`replace_lines`、`write_file` 对应它们的搜索和编辑器；
- `run` 对应 bash，每条命令新起进程，与 mini-SWE-agent 相同；
- 多出来的 `public_test`、`diff`、`remember`/`recall` 是方便小模型的快捷方式。

差别在动作格式：本项目让模型在正文里输出 JSON，上述项目都用模型原生的工具调用（function calling）。第七轮的失稳就表现为 JSON 不合法的输出从约 1% 升到 74% 到 83%。改用原生工具调用，可以把这类格式错误交给 vLLM 的工具解析器和 chat template 处理。代价是动作格式变了，之前的策略需要在新格式上重新训练，所以列为计划项，不在已有轮次上改。

用 API 模型时这个差别也看得到：2026-12-23 的[同模型对比](EXPERIMENT_HARNESS_COMPARISON.md)里，本项目有 4% 到 5% 的步骤是无效动作，多半是模型在 JSON 前面多说了一段话；mini-SWE-agent 的格式错误不到 1%。`reply_format=tolerant` 可以接受这类回复，默认关闭。

## 上下文管理

三家开源实现对应本项目已有的三种策略：

- **截断**：mini-SWE-agent 的 `TruncateContext` 在上下文达到窗口的 90% 时，丢掉最早的若干轮。系统提示和任务保留，剩余部分控制在窗口的 50% 以内，并且只在 assistant 消息处切开，工具调用和它的结果不会被拆开。本项目的滑动窗口做的是同一件事。
- **遮蔽旧观测**：SWE-agent 的 `LastNObservations` 只保留最近 N 条观测，其余替换成一行省略说明。本项目的观测遮蔽与它相同。
- **摘要压缩**：mini-SWE-agent 的 `CompactContext` 在 90% 时让模型按 8 个小节写摘要（任务、做法、关键决定、改过的文件、代码细节、重要输出、错误、下一步），替换掉之前的对话。OpenHands 的 `LLMSummarizingCondenser` 类似。本项目的滚动摘要属于这一类。

本项目的不同之处是按真实 tokenizer 计数，并把每次请求的预留和实际用量记在账本里；mini-SWE-agent 用的是估计值。这一部分保留。

## 执行环境与隔离

| 做法 | 例子 | 存储 | 隔离强度 |
|---|---|---|---|
| 每题一个镜像 | SWE-Gym | 2.4k 题 6 TB | 容器 |
| 每仓库一个镜像 | SWE-smith | 50k 题 295 GB | 容器 |
| chroot 加 mount namespace，venv 拷入 | SWE-MiniSandbox | 50k 题 13.5 GB | 弱于容器，作者明确说不适合运行恶意代码 |
| 每仓库一个 venv，命令以 `nobody` 运行并设资源上限 | 本项目 | 288 题，12 个 venv | 进程级，靠文件权限隔离 |

存储一列取自 SWE-MiniSandbox 的表 1。

SWE-MiniSandbox 还报告了两个数字：环境准备时间是 Docker 的约 25%（23.6 秒对 88.9 秒），在同样的 SWE-smith 任务上做 RL，3B 模型的 SWE-bench Verified 从 5.8% 到 9.2%，7B 从 7.0% 到 11.8%。

本项目在 2026-11 构建 SWE-smith 任务时就选择了不用 Docker，与 SWE-MiniSandbox 的方向一致。它在两点上更进一步：
- 评分器在干净的副本上只应用允许修改的源码，再运行可信的测试；
- 准入时要求干净测试两次通过、注入的缺陷至少让一个测试失败、结果稳定，288 题全部通过准入。2026-12-23 又加上"缺陷必须在 agent 可编辑的文件里"，排除 10 题。

有一步当时漏掉了：SWE-smith 官方会从任务分支里删掉含有失败测试的文件，本项目没有删，agent 在前十三轮一直能看到评分用的测试。影响和修复见 [TEST_VISIBILITY.md](TEST_VISIBILITY.md)。

缺的是文件系统隔离：agent 的命令理论上能读到工作区以外、`nobody` 有权限读的文件。mini-SWE-agent 提供了基于 bubblewrap 的环境（非特权、可关网络、只读绑定）。

2026-12-21 在 GPU 主机（AutoDL 容器）上检查过这两条路：
- `unshare --user` 和 `unshare --mount` 都返回 Operation not permitted；
- 进程的有效能力里有 `cap_sys_chroot`、`cap_setuid`、`cap_setgid`，没有 `cap_sys_admin`；
- 也没有安装 bubblewrap。

所以 bubblewrap 和 SWE-MiniSandbox 的 chroot 加 mount 命名空间方案在这类非特权 GPU 容器里都跑不起来。只用 chroot 而没有绑定挂载，就得把整个解释器和依赖拷进每个根目录，代价接近镜像。本项目的进程级隔离是在这个约束下的选择：命令以 `nobody` 运行，加资源上限；评分器在干净副本上另起进程；任务文件对 `nobody` 只读。

2026-12-23 起，允许非特权命名空间的机器可以用 `--environment bubblewrap`（[`sandbox.py`](../src/coding_agent_rl/sandbox.py)）。与 mini-SWE-agent 的 bubblewrap 环境相比有三点不同：默认断网，只留沙箱内的本机回环；只挂载 PATH 上解释器所在的目录，看不到家目录和其他任务；评分器也在沙箱里运行，因为它执行的是模型写的代码。

## 评分与奖励

DeepSWE 的奖励是二值的：补丁让选定的 F2P 和 P2P 测试在 5 分钟内全部通过就给 1 分，否则给 0。本项目的奖励规则相同，并额外处理了几种可被 RL 利用的评分失真：
- 预装的包遮蔽了被修改的源码；
- 伪造的判定行；
- 超时被当作"未评分"，从 GRPO 组里删掉后反而比失败更划算。

OpenAI 在 2026-02-23 的说明里，审计了 o3 在 64 次运行中不能稳定解出的 138 道 SWE-bench Verified 题，发现 59.4% 有实质性的测试或描述问题：
- 35.5% 的测试过窄，卡住了实现细节，正确的修复也会失败；
- 18.8% 的测试过宽，检查描述里没有提到的行为。

本项目量化的是相反的一侧，即测试过弱：
- 把通过的补丁与注入缺陷前的源码逐份对照；
- 在 11 道已知有测试盲区的题上写了可执行的隐藏行为检查；
- 第八轮把标出偏差的补丁都算作失败时，pass@1 从 14.32% 变为 10.03%。

两边合起来说明，二值的测试奖励在两个方向上都会出错。

## 结束判断与候选选择

| 选择方式 | 实现 | 用到的信号 |
|---|---|---|
| 是否主动结束 | OpenHands `AgentFinishedCritic`；本项目的 finish 选择 | 最后一步是 finish，且补丁非空 |
| 补丁多数投票 | Agentless `rerank.py` | 去掉注释和空白差异后，出现次数最多的补丁 |
| 执行型验证 | Agentless、R2E-Gym、DeepSWE | 回归测试和模型生成的复现测试 |
| 免执行的验证器 | SWE-Gym、DeepSWE、SWE-RM | 一个读完整条轨迹和补丁、输出 YES/NO 概率的模型 |
| 混合 | R2E-Gym、DeepSWE | 两类信号合起来 |

规模参考：
- DeepSWE（32B）单次 pass@1 为 42.2%，16 选 1 的混合选择达到 59%；作者说大部分收益在每题 8 个候选时就能拿到。
- SWE-RM 的论点是，只看 best-of-k 不够，还要看 AUC 和校准（ECE）。校准差的打分器用作 RL 奖励时，在它报告的四个基准上都明显不如只用执行结果。

OpenHands 的 SDK 还把 critic 用在运行时：agent 调用 finish 时，如果分数低于阈值，就追加一条提示让它继续修改。

本项目的 finish 选择在第十轮把每题 8 次的期望成功率从 14.58% 提到 21.15%，同一批候选的 pass@8 是 25.00%。两者之间还有 3.85 个百分点的空间，学出来的验证器或补丁投票可能拿到一部分。所需数据是训练集上各轮 GRPO 的 rollout，都带补丁和通过与否的标签。结果见[第十三轮](EXPERIMENT_SELECTION_ROUND13.md)：验证器拿到了全部空间，但一条不用训练的规则也能做到，因为评分测试对 agent 可见。

## 强化学习配方

DeepSWE 在 GRPO 上做了 7 处修改，这里逐条与本项目对照。

| 修改 | DeepSWE 的理由 | 本项目 |
|---|---|---|
| clip-higher（上界 0.28） | 鼓励探索，稳定熵 | 已有，0.2/0.28 |
| 不加 KL | 不把策略限制在 SFT 模型附近 | 已有，从未使用 KL |
| 不做 std 归一化 | 去掉难度偏差 | 已有选项 `--no-std-scale`，默认未开 |
| 按最大长度归一的序列聚合 | 去掉长度偏差 | 有 token 级和序列级两种聚合，没有按最大长度归一的那种 |
| 留一（LOO）优势 | 降低方差且不引入偏差 | 没有，计划加入 |
| compact filtering | 对达到最大上下文、生成超时、达到最大步数的轨迹屏蔽损失 | 没有，且本项目有意把超时记为失败，见下 |
| 不加熵损失 | 熵损失会让熵指数增长并崩溃 | 已有，从未使用熵损失 |

**compact filtering 与本项目的取舍。** DeepSWE 的理由是：碰到上限的轨迹即使碰巧通过也不该被奖励，屏蔽它们能推迟奖励崩溃。本项目早期发现了它的反面：如果超时的尝试不计失败，在 GRPO 组里，挂起就比明确失败更划算。所以本项目把超时、达到步数上限都记为 0 分并参与训练。两种做法各有风险。计划把 compact filtering 作为可选项加入，默认不开，并在冻结的协议下比较两者的无效动作比例和留出集通过率。

**SkyRL** 把优势估计和策略损失做成了可注册的组件：
- 优势估计：GAE、GRPO、RLOO、REINFORCE++、MaxRL；
- 策略损失：常规 PPO、dual-clip、GSPO、CISPO、rollout IS、clip-cov、KL-cov、SAPO 等。

本项目的 `grpo_core` 是函数式的小核心，计划按同样的方式把优势估计做成可选项，先加 LOO。

**系统层面的规模对比：**
- DeepSWE 用 64 张 H100 训练 6 天，每步 512 个容器，跑在 Kubernetes 上；
- SWE-MiniSandbox 用 8 张 B200 和 Ray；
- 本项目只有一张 A100 40GB，所以做了几件让单卡跑得动的事：vLLM 与训练共置并运行时热加载 LoRA、前缀打包、一步流水线、分块计算 logprob、按 token 核对 prompt 摘要。

在读过的这些框架里，没有看到按 token 核对 prompt 的做法。最接近的是用 TIS 或 rollout IS 修正采样端和训练端的数值差异，本项目也用了 TIS。

## 评测口径

- OpenAI 在 2026-02-23 停止报告 SWE-bench Verified，理由是测试缺陷和数据污染，并建议改报 SWE-bench Pro 的公开集。
- SWE-bench Pro 的第二版有 11 个仓库的 642 道题。
- SWE-rebench 在 2026-12-15 发布了最后一次排行榜更新。
- SWE-bench-Live 每月补充新题。

还有一篇论文（arXiv 2604.00362）指出，同一个模型换一个 harness，SWE-bench Verified 可以相差 10 个点以上。

本项目的评测是在 SWE-smith 合成缺陷上，用 4 个从未训练过的仓库，在运行前冻结判据，并按题配对 bootstrap 给出区间。这个口径与标准基准不可直接比较。

如果要补一个标准基准的数字，较现实的路线是：参考 SWE-MiniSandbox 的思路，为 SWE-bench Verified 里纯 Python 的仓库构建不用 Docker 的环境，并用金标准补丁逐题核对评分一致。工作量大，排在后面。

## 采纳计划

按价值和成本排序。状态随 PR 更新。

| 优先级 | 内容 | 参照 | 需要 GPU | 状态 |
|---|---|---|---|---|
| P0 | 项目更名为 coding-agent-rl，README 按 coding agent 的主线重写 | — | 否 | 更名已完成（PR #102），README 待重写 |
| P0 | 候选选择模块：finish critic、空补丁过滤、规范化补丁投票、按分数选择、混合；离线 best-of-n 评估 | OpenHands、Agentless | 否 | 已完成（PR #103） |
| P0 | GRPO 的 LOO 优势和 compact filtering，作为可选项，配单元测试 | DeepSWE、SkyRL | 否 | 已完成（PR #103） |
| P1 | 从各轮训练 rollout 构建验证器数据集，训练免执行验证器（YES/NO），冻结协议后在留出仓库上报告 AUC、ECE、best-of-8 | SWE-Gym、SWE-RM | 是，约 3 小时 | 已完成（第十三轮 B），结论是环境有泄漏 |
| P0 | 把失败测试移出 agent 的工作区，逐题核对，再复评和重训 | SWE-smith 官方流程、SWE-bench | 复评和重训需要，约 6 小时 | 环境已完成；第十四、十五轮已冻结，待 GPU |
| P1 | 运行已冻结的第十二轮（3B 学生）和第十一轮（换种子复现） | — | 是，约 13 小时 | 第十二轮已完成，未检测到差别；第十一轮待 GPU |
| P2 | 原生工具调用的动作格式，与 JSON 格式比较无效动作比例 | mini-SWE-agent、R2E-Gym | 是 | 计划 |
| P2 | bubblewrap 文件系统隔离作为可选执行后端 | mini-SWE-agent | 否 | 已完成（2026-12-23），用于允许非特权命名空间的机器；GPU 主机不允许，仍用 `nobody` 加权限隔离（见上文） |
| P3 | SWE-bench Verified 纯 Python 子集的无 Docker 评测 | SWE-MiniSandbox | 是 | 待定 |

## 来源

- mini-SWE-agent：https://github.com/SWE-agent/mini-swe-agent（`src/minisweagent/agents/default.py`、`context/truncate.py`、`context/compact.py`、`config/benchmarks/swebench.yaml`、`environments/extra/bubblewrap.py`）
- SWE-agent：https://github.com/SWE-agent/SWE-agent（`tools/`、`sweagent/agent/history_processors.py`）
- OpenHands software-agent-sdk：https://github.com/OpenHands/software-agent-sdk（`openhands-sdk/openhands/sdk/critic/impl/agent_finished.py`、`agent/critic_mixin.py`、`context/condenser/`、`security/`）
- Agentless：https://github.com/OpenAutoCoder/Agentless（`agentless/repair/rerank.py`、`agentless/test/`）
- DeepSWE：https://www.together.ai/blog/deepswe；训练脚本 https://github.com/agentica-project/rllm（`scripts/agent/swe/deepswe_32b.sh`）
- SkyRL：https://github.com/NovaSky-AI/SkyRL（`skyrl/backends/skyrl_train/utils/ppo_utils.py`）
- R2E-Gym：https://github.com/R2E-Gym/R2E-Gym
- SWE-smith：https://github.com/SWE-bench/SWE-smith
- SWE-MiniSandbox：https://arxiv.org/abs/2602.11210
- SWE-RM：https://arxiv.org/abs/2512.21919
- OpenAI，Why SWE-bench Verified no longer measures frontier coding capabilities：https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/
- SWE-bench Pro：https://github.com/scaleapi/SWE-bench_Pro-os；SWE-rebench：https://swe-rebench.com/；SWE-bench-Live：https://github.com/microsoft/SWE-bench-Live
- harness 对分数的影响：https://arxiv.org/abs/2604.00362
