# Coding Agent RL

一个自动修复 Python 仓库缺陷的 coding agent，以及训练它的完整闭环：任务环境、评分器、SFT、GRPO 和评测。全部实验在一张 A100 40GB 上完成。

![训练后的 1.5B 模型修复 funcy 的一次真实尝试](docs/figures/demo.gif)

上图回放的是训练后的 1.5B 模型在一个没见过的仓库上的真实尝试：搜索、阅读、编辑、运行测试、提交，最后由独立评分器判定。

[技术复盘](docs/TECH_REPORT.md)　·　[全部结果](docs/RESULTS.md)　·　[与开源 agent 的对照](docs/OPEN_SOURCE_COMPARISON.md)　·　[复现指南](docs/REPRODUCE.md)　·　[English](README.en.md)

## 结果

![留出集一次修复成功率：1.5B 原模型 0.26%，SFT 6.90%，GRPO 14.32%，7B 教师 7.29%](docs/figures/pass_rates.zh.svg)

- **SFT**：从 7B 教师通过测试的轨迹里筛出 619 条样本，微调 Qwen2.5-Coder-1.5B。编辑动作的成功率从 10.4% 升到 49.5%，一次修复成功率（pass@1）从 0.26% 升到 6.25%，改为每题采样 8 次复测是 6.90%。
- **GRPO**：以测试结果为奖励，从同一个 SFT 学生出发训练了三次。预先登记为主指标的两次都提升 5.47 个百分点（6.51% → 11.98%，6.90% → 12.37%）。第三次让采样与训练重叠，29 步达到 14.32%，接近 7B 教师的两倍；它比 SFT 高 7.4 个百分点，95% 置信区间 [+3.4, +12.0]，在那一轮是次要指标。
- **单卡训练效率**：把同一条轨迹里共享前缀的多轮样本合并训练，每个训练 turn 的耗时降低 36%。让采样和训练重叠，GRPO 阶段再缩短 12.6%。
- **与 mini-SWE-agent 对比 harness**：同一个 API 模型、同样 61 道封存后的留出题、同一个沙箱和评分器，修复率 85.2% 对 83.6%，没有检测到差别；输入 token 少 47%，输出 token 多 63%。读失败轨迹定位出自己的三个缺陷，已加上修正选项，效果还没有测。[结果和诊断](docs/EXPERIMENT_HARNESS_COMPARISON.md)

每轮实验的判据都在运行前写定。没有效果的实验同样公布，例如在同样的题上继续训练、换新题、换 3B 学生，都没有带来可检测的提升。

## 三个值得细看的发现

**一、AUC 等于 1 的验证器，其实在读答案。** 为了从 8 份候选补丁里挑一份，训练了一个 1.5B 验证器，它在六个评测池上的 AUC 都是 1.000。一条不用训练的规则"最后一次测试是否通过"得到了完全相同的结果。追查下去，原因是评分用的测试一直放在 agent 的工作区里。于是把留出集上的 7,486 次尝试在"第一次接触测试"处切开重算，只算在这之前就修好的，GRPO 相对 SFT 仍然是 4.95% → 10.03%。随后重建了环境，把会暴露缺陷的测试和它们的副本移走，只在评分时还原，278 道题逐一核对：工作区里的测试和文档，没有一个只在有缺陷的代码上失败。[完整分析](docs/TEST_VISIBILITY.md)

**二、测试通过，不等于修好了。** 把 841 份通过测试的补丁与注入缺陷之前的源码逐份对照，其中 209 份没有恢复原有行为。例如一份补丁让只读字典的 `clear()` 静默返回，而不是抛出 `TypeError`。把这类补丁和碰过测试才修好的都剔除，图中第八轮的 GRPO 相对 SFT 仍然是 4.17% → 7.68%，95% 置信区间 [+0.5, +6.8]；另外两次训练在这个最严的事后口径下区间包含 0。为此写了可执行的[隐藏行为检查](tasks/hidden_checks/)，还试了用变异体在训练之前找出测试太弱的题，效果有但不强，AUC 为 0.70。[奖励强度审计](docs/ANALYSIS_REWARD_STRENGTH.md)

**三、策略已经坏了，奖励曲线看不出来。** 延长训练时，训练题的通过率前后都是 46.9%，而无效动作的比例从约 1% 升到 74% 以上，比熵早约 9 步出现异常。现在训练脚本会在线监测这个比例，连续两批超过 4% 就停止，并保留最后一个正常的策略。[第七轮](docs/EXPERIMENT_GRPO_ROUND7.md)

## 在自己的仓库上试一下

任何兼容 OpenAI 接口的模型都可以用。命令在副本上工作，只输出补丁，不改动你的仓库。

```bash
python -m pip install -e .
export LLM_API_KEY=...
python -m coding_agent_rl fix --repo path/to/repo --issue "total() 漏掉了第一个价格" \
  --test "python -m pytest -q" --base-url https://.../v1 --model <模型名> --environment bubblewrap
git -C path/to/repo apply "$PWD/fix.patch"
```

模型写出的命令和评分都在 bubblewrap 沙箱里执行：没有网络，看不到家目录，只能改工作区的副本。它需要 Linux 和 `bubblewrap` 软件包。其他系统去掉这个参数，默认用 Docker，用 `--docker-image` 指定装好依赖的镜像。

没有模型也可以跑通整个流程：`python -m coding_agent_rl demo --output runs/demo` 会用预设的动作修复三个自带的小仓库，并生成 HTML 报告。

## 系统

```mermaid
flowchart LR
    T[SWE-smith 实例<br/>准入与封存核对] --> H[agent 执行循环<br/>工具 · 上下文策略 · 预算账本]
    V[vLLM<br/>运行时热加载 LoRA] <-->|请求 / token ID · logprob · prompt 摘要| H
    H -->|只应用源文件改动| G[隔离评分器<br/>干净副本 · 唯一判定行 · 超时即失败]
    H --> A[(请求 · 轨迹 · 结果)]
    G --> A
    A --> S[SFT：只用通过的轨迹]
    A --> R[GRPO：组内优势 · TIS · clip-higher]
    S --> M[LoRA]
    R --> M
    M -->|约 0.7 秒| V
```

| 部分 | 做法 |
|---|---|
| Agent | 12 个工具，多轮执行。上下文按模型自己的分词器计数，有滑动窗口、观测遮蔽、滚动摘要等六种策略。同一个失败动作先提示，再终止 |
| 环境 | 不依赖 Docker，每个仓库一个虚拟环境，命令以 `nobody` 身份运行，限制时间和内存。278 道题逐题核对：没修过的代码上，看得见的测试全部通过而评分器判失败；换回原始源码，评分器判通过 |
| 评分 | 在干净副本上只应用源文件改动，再运行缺陷复现测试和回归测试。修复了标准库遮蔽、伪造判定行、超时漏计等 5 类评分失真 |
| 训练 | 单卡共置的 GRPO，采样端和训练端的 prompt 在 token 层面逐轮核对，六轮共 27,727 个训练 turn 全部一致 |
| 评测 | 按题配对的 bootstrap，另有非劣性检验、独立复现和逐份补丁复核 |

逐模块与 mini-SWE-agent、SWE-agent、OpenHands、Agentless、R2E-Gym、DeepSWE 和 SkyRL 的源码做过对照，取舍和理由见[对照文档](docs/OPEN_SOURCE_COMPARISON.md)。

## 适用范围

- 评测是 4 个仓库上的 96 道合成缺陷，不是 SWE-bench 的分数，不能直接比较。
- 上面的通过率是在评分测试可见的环境里测的，深色部分是不受影响的下界。新环境里的复评[已经写好协议](docs/EXPERIMENT_SEALED_ROUND14.md)，还没有运行。
- 每种训练设置只有一到两个种子。
- 训练用的 GPU 容器不允许创建命名空间，命令以 `nobody` 身份运行，靠文件权限隔离，不是安全沙箱。

## 代码和文档

| 路径 | 内容 |
|---|---|
| [`src/coding_agent_rl/runner.py`](src/coding_agent_rl/runner.py) | 单次尝试的执行循环 |
| [`environment.py`](src/coding_agent_rl/environment.py)、[`sandbox.py`](src/coding_agent_rl/sandbox.py)、[`sealing.py`](src/coding_agent_rl/sealing.py) | 工具、命令执行、隔离评分，断网沙箱，把失败测试移出工作区 |
| [`context.py`](src/coding_agent_rl/context.py)、[`budget.py`](src/coding_agent_rl/budget.py) | 上下文策略和 token 预算 |
| [`learning/grpo_core.py`](src/coding_agent_rl/learning/grpo_core.py)、[`scripts/grpo_harness.py`](scripts/grpo_harness.py) | GRPO 的优势、损失、重要性采样修正，以及单卡训练流程 |
| [`exposure.py`](src/coding_agent_rl/exposure.py)、[`reward_strength.py`](src/coding_agent_rl/reward_strength.py)、[`selection.py`](src/coding_agent_rl/selection.py) | 测试接触分析、奖励强度审计、候选补丁挑选 |
| [`docs/`](docs/) | 每轮实验的协议和结果、原始数据、[开发流程](docs/DEVELOPMENT.md)、[变更记录](CHANGELOG.md) |

核心库只依赖 Python 标准库。1,200 多个测试在 Linux 和 Windows 上运行，另有一个任务用 CPU 版 torch 核对 GRPO、SFT 的损失和梯度。

```bash
python -m pip install -e ".[dev]" && python -m pytest -q
```
