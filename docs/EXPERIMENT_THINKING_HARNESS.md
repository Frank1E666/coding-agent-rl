# 思考型模型的两个选项有没有用

本协议在运行前冻结，写于 2026-12-23 09:17 UTC。这两个选项还没有用真实模型跑过一次。运行后只追加结果，不修改下面的判据。

## 问题

[与 mini-SWE-agent 的对比](EXPERIMENT_HARNESS_COMPARISON.md)里读出了本项目 harness 的三个缺陷：思考内容没有留在历史里，回复被截断时不说明原因，JSON 前后有文字就算无效动作。为此加了 `history_reasoning=keep` 和 `reply_format=tolerant`。

这里回答：**两个选项一起打开，修复率会不会变差，输出 token 会不会变少？** 据此决定 `coding-agent-rl fix` 要不要默认打开。

## 设置

- **题目**：封存后的 182 道**训练题**，不用留出题。改法是看过留出题上的失败之后想出来的，再用留出题验证就是在测试集上调参。训练题上的失败轨迹没有用来设计这两个选项，只在试跑里看过 6 道题的 12 次尝试。
- **对比**：`ours`（与上次对比完全相同的设置）和 `ours-thinking`（只多打开这两个选项），每题各 1 次，紧挨着排队，题目顺序固定打乱。
- **模型**：`qwen3.7-flash`，打开思考，temperature 0.7。三个缺陷在它上面都出现过，单价约为 `qwen3.8-flash` 的四分之一。
- 其余与上次相同：bubblewrap 沙箱，60 次调用上限，每次回复最多 8,192 token，同一个评分器。

## 判据（冻结）

差值都是"打开减关闭"，按题配对 bootstrap（10,000 次，种子 0），95% 置信区间。

- **主指标**：
  - 修复率的区间下界大于 −5 个百分点，算"没有变差"；
  - 每次尝试的输出 token 的区间上界小于 0，算"变少"。
- **决定**：两条都满足，`fix` 默认打开这两个选项；否则保持默认关闭，并写明是哪一条不满足。训练和评测小模型的设置不受影响，始终保持严格格式。
- **次要指标**（只做描述）：费用、输入 token、调用次数、用时，无效动作的比例和种类，因卡住而停止的次数，被截断的回复数。

## 预算

按上次的单价（本项目每次约 0.027 元）估计，364 次约 10 元。费用上限 11 元，到上限就停，只用两边都跑过的题下结论，并写明题数。

## 已知局限

- 只有一个模型，每题 1 次。
- 两个选项一起测，分不清各自的作用。
- 训练题的仓库和留出题不同，结论不能直接当作留出题上的数字。

## 运行

```bash
python scripts/compare_harnesses.py run --tasks <封存任务>/train.jsonl --output runs/thinking-qwen3.7-flash \
  --harness ours --harness ours-thinking --samples 1 --workers 12 --limit-yuan 11 \
  --model qwen3.7-flash --base-url https://dashscope.aliyuncs.com/compatible-mode/v1 \
  --api-key-env DASHSCOPE_API_KEY --price 32000:0.2:0.04:0.8 --price 1000000:0.6:0.12:2.4
python scripts/compare_harnesses.py report --input runs/thinking-qwen3.7-flash --pair ours-thinking ours
```
