# scripts

按流水线阶段分组。每个脚本的文件头都有完整的说明和用法。端到端的命令见 [docs/REPRODUCE.md](../docs/REPRODUCE.md)。

## 任务构建（SWE-smith，不依赖 Docker）

| 脚本 | 作用 |
|---|---|
| `select_swesmith_instances.py` | 预注册的实例选择：固定种子，划分训练和留出仓库，并按补丁和测试规模筛选 |
| `build_swesmith_local.py` | 每个仓库一个 venv。准入有四个条件，每次运行都断言导入来源；生成 verifier 和任务清单 |
| `seal_tasks.py` | 把会暴露缺陷的测试移出 agent 的仓库，由 verifier 在评分时还原，删掉 venv 里的原包源码，再用 harness 逐题核对 |
| `audit_reward_strength.py` | 训练之前给每道题的测试打分：用部分修复和变异体，看哪些错误的程序会被当成修好 |
| `add_test_timeouts.py` | 用准入记录给已有的任务清单补上按题的测试时限 |

## rollout、评测与结果

| 脚本 | 作用 |
|---|---|
| `rollout_pool.py` | 每题并发运行 K 次 `run_task`，输出 `attempts.jsonl` 和 `summary.json`（无偏 pass@k） |
| `compare_pools.py` | 两个池按题配对做 bootstrap，可以剔除可疑样本（`--drop-flagged`） |
| `summarize_round.py` | 一轮的汇总：各池 pass@k、状态、编辑成功率、篡改审计、SFT 数据、loss 曲线、阶段耗时和费用 |
| `review_patches.py` | 列出一个池里每个通过补丁的改动，用于逐条的防作弊检查；加 `--original` 时与注入 bug 之前的源码对照，打印剩余差异 |
| `regrade_hidden.py` | 用 `tasks/hidden_checks/` 里的隐藏行为检查重新评分通过的补丁；每个检查先要在注入 bug 之前的源码上通过 |
| `mark_failures.py` | 把对照原始源码后判定为没有恢复原有行为的补丁算作失败，生成用于敏感性比较的 attempts 文件 |
| `pool_behaviour.py` | 描述一个池里策略的行为：状态分布、主动结束时确实修好的比例、各仓库的通过数、每次尝试的步数和 token、各工具的调用次数 |
| `exposure_report.py` | 把每次尝试在第一次接触测试处切开，统计在那之前就已修好的次数，并重算各轮比较 |
| `visibility_figure.py` | 从上一个脚本的输出生成 README 的通过率图，`--check` 由测试运行 |
| `results_table.py` | 从 `docs/data/comparisons.json` 和各轮的原始比较输出生成 `docs/RESULTS.md`、`docs/RESULTS.en.md` 的结果表和森林图（`docs/figures/frozen_comparisons.svg`）；记录写的结论与区间在冻结规则下不一致时报错，`--check` 由测试运行 |
| `select_by_finish.py` | 每题只按 agent 自己是否主动结束挑一个尝试，与随机挑一个（pass@1）做按题配对 bootstrap，并报告 pass@k、没有主动结束的题数和结束的精确率 |
| `select_tasks.py` | 按此前的 rollout 从任务清单里选题：去掉某些台账里解出过的题，或只留解出至少 K 次的题；路径改成绝对路径（第十轮的候选题和训练题） |
| `pack_rollouts.py` | 把已完成的评测池的 `runs/` 打成一个压缩包：写入时逐个文件计算 SHA-256，读回压缩包核对目录、符号链接和每个文件一致后才删除 `runs/`，`attempts.jsonl` 等台账留在原处；分析脚本遇到打包过的池会报错并给出恢复命令 |
| `limit_events.py` | 统计被 harness 限制终止的命令：按题测试时限、命令内存上限，以及 verifier 的超时和内存超限 |

## 训练

| 脚本 | 作用 |
|---|---|
| `sft_data_from_runs.py` | 拒绝采样：只保留通过的轨迹，每题有上限，有篡改信号的排除；`--revision-labels` 把同一批轨迹按另一种标注方式重新渲染（先逐条复现记录的请求） |
| `train_sft_lora.py` | 多 turn 轨迹的 LoRA SFT，只在训练 token 处计算 logits |
| `grpo_harness.py` | 单卡 GRPO：harness rollout 加 LoRA 热加载、TIS、clip-higher、minibatch，以及前缀打包（`--pack-turns`）；`--init-adapter` 从保存的 adapter 继续训练；`--pipeline` 让 rollout 与上一步的训练重叠；每步记录无效动作比例和每次尝试的输出 token，`--halt-invalid-share` 在连续几批超过界限时停止并保留最后一个正常的策略（`final.json`）；`--keep-adapters K` 只在磁盘上保留 v0、最后 K 个、vLLM 仍在用的和失稳检测要保留的 adapter |
| `probe_grpo_memory.py` | 在 GPU 主机上用训练脚本自己的 `update()` 跑一次最长序列的 GRPO 更新，报告 torch 的峰值显存和整张卡的占用（可与 vLLM 同时运行），用于换模型规模之前确认放得下 |

## 系统测量

| 脚本 | 作用 |
|---|---|
| `bench_rollout.py` | rollout 吞吐随并发数的变化，以及 vLLM 的前缀缓存命中率 |
| `bench_turn_packing.py` | 在真实 rollout 上统计前缀打包能省多少 token，并给链断开的原因分类 |
| `bench_context_build.py` | 上下文构造的耗时（CPU） |
| `vllm_metrics.py` | 读取 vLLM 计数的快照，或对两个快照求差 |

## GPU 主机（`autodl/`）

| 脚本 | 作用 |
|---|---|
| `deploy.sh`、`setup_isolated.sh` | 部署代码与数据；建立隔离的环境（独立 CPython、vLLM/torch），完成准入，下载模型 |
| `serve_vllm.sh`、`stop_vllm.sh`、`run_pool.sh` | 只监听本机的 vLLM，只停自己启动的服务；rollout 以 `nobody` 执行，系统盘剩余空间不足时拒绝启动 |
| `chain_round.sh` | 上一轮正常结束后才启动下一轮：检查完成标记、GPU 空闲，核对新代码树的哈希后归档上一轮的 rollout、部署、按冻结的参数启动 |
| `archive_rollouts.sh` | 把已完成的 rollout 从系统盘移到数据盘并留下符号链接：先复制，核对文件数和字节数一致后才删除源目录 |
| `round1_rft.sh`、`grpo_pilot.sh`、`round2_grpo.sh`、`replicate_eval.sh`、`round3_grpo.sh`、`round4_labels_ab.sh`、`round5_grpo.sh`、`round6_labels_sft.sh`、`round7_grpo.sh`、`round8_grpo.sh`、`round9_eval.sh`、`round10_fresh_tasks.sh`、`round11_seed.sh`、`round12_3b.sh`、`round13_verifier.sh`、`round14_sealed.sh`、`round15_sealed_grpo.sh`、`bench.sh` | 各轮实验的驱动脚本，对应 `docs/EXPERIMENT_*.md`。GPU 被占用、或本项目已有别的实验脚本在运行时，都拒绝启动 |
| `recon.sh` | 只读的环境勘察 |

## 早期阶段（2026 年 10 月：上下文策略研究与 SWE-bench 试验）

`demo_feedback_control.py`、`demo_governance.py`、`validate_read_loop.py`、`replay_read_memory.py`、`probe_action_reserve.py`、`probe_history_format.py`、`grade_protocol_probe.py`、`prepare_swebench_pilot.py`、`run_mini_swe_baseline.py`、`verify_hf_snapshot.py`、`restore_v5_cloud.sh`

这些脚本服务于早期的上下文策略研究和 SWE-bench 试验，记录见 [docs/HISTORY.md](../docs/HISTORY.md)。
