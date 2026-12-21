"""Train an execution-free verifier on attempt records and score held-out attempts (round 13, part B).

    python scripts/train_verifier.py --base-model MODEL_DIR --records RECORDS_DIR --output OUT_DIR

docs/EXPERIMENT_SELECTION_ROUND13.md freezes the setup, and the defaults below are those values.
Records come from scripts/extract_attempts.py, one JSONL file per pool.
- Training: every graded attempt of the training split (the 8 training repositories), except
  round 7's GRPO steps 36 and later, where that run had collapsed, and except the 10% of training
  tasks kept for validation.
- Scoring: the six held-out evaluation pools.

The verifier reads one user message: the issue, the newest steps that fit the step budget, the
final patch, and a YES/NO question. It is trained with cross-entropy on the answer token only.
Only the last position's logits are computed (logits_to_keep=1), so long inputs stay cheap. Its
score is the probability of YES against NO at that position. Labels (resolved, status) never
enter the input.

Writes adapter/, scores.jsonl (held-out pools, named as in docs/data/selection13),
validation_scores.jsonl, metrics.json and config.json.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable
import hashlib
import json
import math
from pathlib import Path
import random
import re
import time

from coding_agent_rl.selection import auc, ece

EVAL_POOLS = {"round4-relabel": "round4_relabel_sft", "round5-eval-grpo": "round5_eval",
              "round7-eval-grpo": "round7_eval", "round8-eval-grpo": "round8_eval",
              "round9-eval-v26": "round9_eval", "round10-eval-grpo": "round10_eval"}
PROMPT = """You are reviewing an attempt by a coding agent to fix an issue in a Python repository.

<issue>
{issue}
</issue>

<steps>
{steps}
</steps>

<patch>
{patch}
</patch>

Did this attempt resolve the issue? Answer {yes} or {no}."""


def excluded(pool: str) -> bool:
    """Round 7's GRPO steps from 36 on, after that run collapsed."""
    match = re.fullmatch(r"round7-grpo-step-(\d+)", pool)
    return match is not None and int(match.group(1)) >= 36


def validation_task(task_id: str) -> bool:
    return int(hashlib.sha256(task_id.encode()).hexdigest(), 16) % 10 == 0


def clip(text: str, budget: int, count: Callable[[str], int]) -> str:
    """The longest prefix of text within budget tokens, marked when something was cut."""
    if count(text) <= budget:
        return text
    low, high = 0, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        if count(text[:middle]) <= budget:
            low = middle
        else:
            high = middle - 1
    return text[:low] + "\n...(truncated)"


def render(record: dict, count: Callable[[str], int], *, issue_tokens: int = 1500, steps_tokens: int = 6144,
           patch_tokens: int = 1500, observation_chars: int = 400, yes: str = "YES", no: str = "NO") -> str:
    lines = [f"[{i}] {s['tool']} {s['args']} -> {'ok' if s['ok'] else 'failed'}: {s['output'][:observation_chars]}"
             for i, s in enumerate(record["steps"], 1)]
    kept: list[str] = []
    used = 0
    for line in reversed(lines):
        cost = count(line + "\n")
        if used + cost > steps_tokens:
            break
        kept.append(line)
        used += cost
    omitted = len(lines) - len(kept)
    steps = (f"({omitted} earlier steps omitted)\n" if omitted else "") + "\n".join(reversed(kept))
    return PROMPT.format(issue=clip(record["issue"], issue_tokens, count), steps=steps,
                         patch=clip(record["patch"], patch_tokens, count) or "(empty patch)", yes=yes, no=no)


def load_records(directory: Path) -> tuple[list[dict], list[dict], list[dict]]:
    """(training, validation, held-out scoring) records, split as the protocol freezes."""
    train: list[dict] = []
    validation: list[dict] = []
    scoring: list[dict] = []
    for path in sorted(directory.glob("*.jsonl")):
        pool = path.stem
        if excluded(pool):
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if pool in EVAL_POOLS:
                scoring.append({**record, "pool": EVAL_POOLS[pool]})
            elif record["split"] == "train":
                (validation if validation_task(record["task_id"]) else train).append({**record, "pool": pool})
    return train, validation, scoring


def answer_ids(tokenizer, yes: str, no: str) -> tuple[int, int]:
    ids = [tokenizer.encode(word, add_special_tokens=False) for word in (yes, no)]
    if any(len(i) != 1 for i in ids):
        raise ValueError(f"{yes!r} and {no!r} must each be one token, got {ids}")
    return ids[0][0], ids[1][0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch", type=int, default=32, help="attempts per optimizer step (gradient accumulation)")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--warmup", type=float, default=0.03)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--alpha", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--issue-tokens", type=int, default=1500)
    parser.add_argument("--steps-tokens", type=int, default=6144)
    parser.add_argument("--patch-tokens", type=int, default=1500)
    parser.add_argument("--observation-chars", type=int, default=400)
    parser.add_argument("--yes", default="YES")
    parser.add_argument("--no", default="NO")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, help="use only this many training records (tests)")
    args = parser.parse_args(argv)

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    started = time.time()
    args.output.mkdir(parents=True, exist_ok=False)
    train, validation, scoring = load_records(args.records)
    if args.limit:
        train = train[:args.limit]
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    yes_id, no_id = answer_ids(tokenizer, args.yes, args.no)

    def count(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False))

    def encode(record: dict) -> list[int]:
        text = render(record, count, issue_tokens=args.issue_tokens, steps_tokens=args.steps_tokens,
                      patch_tokens=args.patch_tokens, observation_chars=args.observation_chars, yes=args.yes, no=args.no)
        return tokenizer.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                             tokenize=True, return_dict=False)

    torch.manual_seed(args.seed)
    dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=dtype).to(args.device)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
                                             target_modules=targets, task_type="CAUSAL_LM"))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    rng = random.Random(args.seed)
    order = [i for _ in range(args.epochs) for i in rng.sample(range(len(train)), len(train))]
    updates = math.ceil(len(order) / args.batch)
    warmup = max(1, int(args.warmup * updates))

    def rate(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, updates - warmup)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)

    def answer_logits(ids: list[int]):
        output = model(input_ids=torch.tensor([ids], device=args.device), logits_to_keep=1, use_cache=False)
        return output.logits[0, -1, [yes_id, no_id]].float()

    model.train()
    losses, lengths = [], []
    for position, index in enumerate(order):
        ids = encode(train[index])
        lengths.append(len(ids))
        target = torch.tensor(0 if train[index]["resolved"] else 1, device=args.device)
        loss = torch.nn.functional.cross_entropy(answer_logits(ids)[None], target[None])
        (loss / args.batch).backward()
        losses.append(loss.item())
        if (position + 1) % args.batch == 0 or position + 1 == len(order):
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
    trained = time.time()
    model.save_pretrained(args.output / "adapter")

    model.eval()

    def score(records: list[dict]) -> list[float]:
        with torch.no_grad():
            return [torch.softmax(answer_logits(encode(r)), dim=0)[0].item() for r in records]

    def write(path: Path, records: list[dict], scores: list[float]) -> None:
        path.write_text("".join(json.dumps({"pool": r["pool"], "task_id": r["task_id"], "sample": r["sample"],
                                            "score": s}) + "\n" for r, s in zip(records, scores, strict=True)))

    def quality(records: list[dict], scores: list[float]) -> dict:
        labels = [r["resolved"] for r in records]
        both = 0 < sum(labels) < len(labels)
        return {"attempts": len(records), "resolved": sum(labels), "auc": auc(scores, labels) if both else None,
                "ece": ece(scores, labels)}

    validation_scores = score(validation)
    scoring_scores = score(scoring)
    write(args.output / "validation_scores.jsonl", validation, validation_scores)
    write(args.output / "scores.jsonl", scoring, scoring_scores)
    window = max(1, len(losses) // 10)
    metrics = {"validation": quality(validation, validation_scores),
               "pools": {name: quality([r for r in scoring if r["pool"] == name],
                                       [s for r, s in zip(scoring, scoring_scores, strict=True) if r["pool"] == name])
                         for name in EVAL_POOLS.values()},
               "train_loss_first_tenth": sum(losses[:window]) / window,
               "train_loss_last_tenth": sum(losses[-window:]) / window,
               "seconds": {"train": round(trained - started), "score": round(time.time() - trained)}}
    config = {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "train_attempts": len(train), "train_resolved": sum(r["resolved"] for r in train),
              "validation_attempts": len(validation), "scored_attempts": len(scoring), "updates": updates,
              "input_tokens_mean": sum(lengths) / max(1, len(lengths)), "input_tokens_max": max(lengths, default=0)}
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
    (args.output / "config.json").write_text(json.dumps(config, indent=1) + "\n")
    print(json.dumps({"metrics": metrics, "config": config}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
