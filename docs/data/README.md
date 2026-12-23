# 原始输出

各轮实验在 GPU 主机上写出的原始结果，原样复制，没有改动。每一轮的问题、判据和解读在对应的实验记录里。

| 目录或文件 | 内容 | 实验记录 |
|---|---|---|
| `round1/` | 第一轮 RFT：教师采样、学生基线、SFT 和评测 | [EXPERIMENT_SWESMITH_RFT_ROUND1.md](../EXPERIMENT_SWESMITH_RFT_ROUND1.md) |
| `round2/` | 第二轮 GRPO（12 步） | [EXPERIMENT_GRPO_ROUND2.md](../EXPERIMENT_GRPO_ROUND2.md) |
| `replication/` | 两个策略的独立复现评测 | [EXPERIMENT_REPLICATION.md](../EXPERIMENT_REPLICATION.md) |
| `round3/` | 第三轮 GRPO（加固后的 harness，25 步），以及对照原始源码的复核 | [EXPERIMENT_GRPO_ROUND3.md](../EXPERIMENT_GRPO_ROUND3.md) |
| `round4/` | 第四轮：固定标注与重新标注的非劣性 A/B（SFT 学生，每题 8 次），含 vLLM 计数和打包统计 | [EXPERIMENT_LABELS_AB.md](../EXPERIMENT_LABELS_AB.md) |
| `round5/` | 第五轮：前缀打包下的第二次 GRPO 训练（每题 8 次评测），含对照原始源码和隐藏检查的结果 | [EXPERIMENT_GRPO_ROUND5.md](../EXPERIMENT_GRPO_ROUND5.md) |
| `hidden_checks/` | 隐藏行为检查的重新评分：每个检查在原始源码和带 bug 源码上的结果，以及 9 个评测池中每个相关通过补丁的结果 | [tasks/hidden_checks/README.md](../../tasks/hidden_checks/README.md) |
| `round6/` | 第六轮：在固定标注上重训的 SFT 学生（每题 8 次评测），含 SFT 训练记录、vLLM 计数、打包统计、对照原始源码和隐藏检查的结果 | [EXPERIMENT_LABELS_SFT.md](../EXPERIMENT_LABELS_SFT.md) |
| `round7/` | 第七轮：在第五轮的 adapter 上继续训练 GRPO（每题 8 次评测），含对照原始源码、隐藏检查、敏感性比较和每步 rollout 的行为统计 | [EXPERIMENT_GRPO_ROUND7.md](../EXPERIMENT_GRPO_ROUND7.md) |
| `round8/` | 第八轮：流水线 GRPO（每题 8 次评测），含对照原始源码、隐藏检查、敏感性比较、每步 rollout 的行为统计和训练 token 构成 | [EXPERIMENT_GRPO_ROUND8.md](../EXPERIMENT_GRPO_ROUND8.md) |
| `round9/` | 第九轮：失稳检测保留的第七轮 adapter（v26）的评测，含对第七轮 v46 的比较、对照原始源码、隐藏检查和行为统计 | [EXPERIMENT_GRPO_ROUND9.md](../EXPERIMENT_GRPO_ROUND9.md) |
| `round10/` | 第十轮：在新题上继续训练第八轮的策略，含选题结果、训练的逐步指标和 `final.json`、对照原始源码、隐藏检查、敏感性比较和行为统计 | [EXPERIMENT_GRPO_ROUND10.md](../EXPERIMENT_GRPO_ROUND10.md) |
| `selection/` | 离线分析：六个评测池的原始台账（`attempts.jsonl`，原样复制）和按主动结束挑选的结果 | [ANALYSIS_FINISH_SELECTOR.md](../ANALYSIS_FINISH_SELECTOR.md) |
| `selection13/` | 第十三轮：带补丁指纹的六个评测池台账，A 的补丁投票结果（`part_a.jsonl`），B 的验证器结果、AUC 与校准、遮蔽输入后的打分（`part_b*.json*`） | [EXPERIMENT_SELECTION_ROUND13.md](../EXPERIMENT_SELECTION_ROUND13.md) |
| `test_visibility/` | 每个评测池里每题的尝试数、通过数、接触测试之前就已修好的次数、其中又恢复了原有行为的次数（`pools.json`），以及 288 道题的封存核对结果（`sealing.jsonl`） | [TEST_VISIBILITY.md](../TEST_VISIBILITY.md) |
| `reward_strength/` | 30 道留出题的部分修复和变异体结果（`held_out.jsonl`），以及第一到第十轮每题的通过数和弱修复数（`weak_fixes.json`） | [ANALYSIS_REWARD_STRENGTH.md](../ANALYSIS_REWARD_STRENGTH.md) |
| `bench_rollout_2026-11-06.json` | rollout 吞吐随并发数的变化 | [BENCH_ROLLOUT_2026-11-06.md](../BENCH_ROLLOUT_2026-11-06.md) |
| `packing_round3_steps0-3.json` | 第三轮前 4 步上前缀打包的 token 节省和断点分类 | [PREFIX_PACKING.md](../PREFIX_PACKING.md) |
| `commit_map_20261111.json` | 2026-11-11 历史改写前后的 commit ID 对照，代码树不变 | |

## 每轮目录里的文件

| 文件 | 来源 | 内容 |
|---|---|---|
| `compare_*.json` | `scripts/compare_pools.py` | 按题配对的 bootstrap：两边的 pass@1、差值、95% 置信区间、结论、变好和变差的题数。`_drop_flagged` 剔除了有补丁信号的尝试 |
| `results.json`、`results.md` | `scripts/summarize_round.py` | 各评测池的 pass@k、状态分布、`edit_file` 成功率、篡改审计、阶段耗时和费用 |
| `steps.jsonl` | 驱动脚本 | 每个阶段的耗时 |
| `grpo_metrics.jsonl` | `scripts/grpo_harness.py` | GRPO 每一步：通过率、保留的组、prompt 摘要不一致数、logprob 差、TIS、clip 比例、熵、rollout 和训练用时 |
| `limit_events.jsonl` | `scripts/limit_events.py` | 被按题测试时限、命令内存上限终止的命令，以及 verifier 的超时和内存超限 |
| `original_check.json` | `scripts/review_patches.py --original` 加人工判断 | 每个评测池中与注入 bug 之前的源码一致、行为等价、没有恢复原有行为（轻微或严重）的补丁数，以及每个没有恢复的补丁和理由 |
| `vllm_*.json`、`packing_*.json` | `scripts/vllm_metrics.py`、`scripts/bench_turn_packing.py` | 第四轮每个评测池前后的 vLLM 计数快照及其差值（prompt token、前缀缓存命中），以及打包训练的 token 节省和断点分类 |
| `behaviour.json` | `scripts/pool_behaviour.py` | 每个评测池和每个训练步的 rollout：状态、主动结束的精确率、各仓库通过数、每次尝试的步数和 token、各工具（含无效动作）的调用次数 |
| `selection.json` | 第十轮的驱动脚本 | 选题池的规模、通过数，以及选中的每道题在 4 次采样中的通过次数 |
| `grpo_final.json` | `scripts/grpo_harness.py` | 训练结束时保留的策略版本、adapter 路径、实际步数和停止原因（steps、max_minutes 或 halted） |
| `token_mix.jsonl` | 事后分析（第五、七、八轮） | 每步按训练脚本重建分组和优势，每个 turn 按被抽中的概率乘回复长度计权：无效动作或有效动作、优势为正或为负，各占期望训练 token 的比例 |
| `compare_eval_weak_*.json` | `scripts/mark_failures.py` 加 `compare_pools.py` | 把没有恢复原有行为的补丁算作失败后的配对比较（事后的敏感性分析） |

评测池本身（每次尝试的轨迹、请求记录和补丁）体积较大，留在 GPU 主机上。
