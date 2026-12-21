"""Round 13's verifier: the frozen data split, the input it reads, and a tiny end-to-end run on CPU."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


verifier = load("train_verifier")


def words(text):
    return len(text.split())


def record(task="t1", sample=0, resolved=True, steps=3, split="train", patch="--- a/m.py\n+++ b/m.py\n-x\n+y\n"):
    return {"task_id": task, "sample": sample, "split": split, "issue": "fix the sign of x " * 3, "patch": patch,
            "resolved": resolved, "status": "finished",
            "steps": [{"tool": "run", "args": f'{{"command": "step {i}"}}', "ok": i % 2 == 0, "output": "out " * 50}
                      for i in range(steps)]}


def test_the_input_keeps_the_newest_steps_within_budget_and_never_the_labels():
    text = verifier.render(record(steps=40), words, steps_tokens=60, observation_chars=12)
    assert "earlier steps omitted" in text and "[40] run" in text and "[1] run" not in text
    assert "resolved" not in text and "finished" not in text.replace("finish", "")
    kept = text.split("<steps>")[1].split("</steps>")[0].strip().splitlines()
    assert kept[0] == "(34 earlier steps omitted)" and sum(words(line) for line in kept[1:]) <= 60
    clipped = verifier.render(record(), words, issue_tokens=4)
    assert "<issue>\nfix the sign of \n...(truncated)\n</issue>" in clipped
    assert "(empty patch)" in verifier.render(record(patch=""), words)
    assert verifier.render(record(), words).endswith("Answer YES or NO.")


def test_records_split_as_the_protocol_freezes(tmp_path):
    rows = {"round7-grpo-step-0035": [record("a")], "round7-grpo-step-0036": [record("b")],
            "round10-eval-grpo": [record("e", split="eval")], "round2-grpo-eval": [record("f", split="eval")],
            "round1-teacher-train": [record(t) for t in ("t1", "t2", "t3", "t4", "t5", "t6", "t7", "t8", "t9", "t10",
                                                         "t11", "t12", "t13", "t14", "t15", "t16")]}
    for pool, items in rows.items():
        (tmp_path / f"{pool}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in items))
    train, validation, scoring = verifier.load_records(tmp_path)
    assert {r["task_id"] for r in scoring} == {"e"} and scoring[0]["pool"] == "round10_eval"
    assert "b" not in {r["task_id"] for r in train + validation} and "f" not in {r["task_id"] for r in train + validation}
    assert {r["task_id"] for r in validation} == {r["task_id"] for r in train + validation if verifier.validation_task(r["task_id"])}
    assert len(train) + len(validation) == 17 and validation


def test_tiny_verifier_trains_and_scores_on_cpu(tmp_path, capsys):
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    import torch

    chars = sorted(set("abcdefghijklmnopqrstuvwxyz0123456789<>[]{}()/_-.:+\"', \nYESNO"))
    vocab = {ch: i for i, ch in enumerate(chars)} | {"[UNK]": len(chars)}
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Split(tokenizers.Regex("."), behavior="isolated")
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", eos_token=">", pad_token="[UNK]")
    fast.chat_template = "{% for m in messages %}<{{ m['content'] }}>{% endfor %}{% if add_generation_prompt %}:{% endif %}"
    model_dir = tmp_path / "model"
    fast.save_pretrained(model_dir)
    torch.manual_seed(0)
    config = transformers.Qwen2Config(vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096)
    transformers.Qwen2ForCausalLM(config).save_pretrained(model_dir)
    records = tmp_path / "records"
    records.mkdir()
    train = [record(f"t{i}", resolved=i % 3 == 0, steps=2) for i in range(12)]
    (records / "round3-grpo-step-0000.jsonl").write_text("".join(json.dumps(r) + "\n" for r in train))
    held = [record(f"h{i}", s, resolved=s == 0, steps=2, split="eval") for i in range(2) for s in range(2)]
    (records / "round10-eval-grpo.jsonl").write_text("".join(json.dumps(r) + "\n" for r in held))
    out = tmp_path / "out"
    assert verifier.main(["--base-model", str(model_dir), "--records", str(records), "--output", str(out),
                          "--device", "cpu", "--yes", "Y", "--no", "N", "--batch", "4", "--issue-tokens", "40",
                          "--steps-tokens", "80", "--patch-tokens", "40", "--observation-chars", "10"]) == 0
    scores = [json.loads(line) for line in (out / "scores.jsonl").read_text().splitlines()]
    assert [(s["pool"], s["task_id"], s["sample"]) for s in scores] == [("round10_eval", f"h{i}", s) for i in range(2) for s in range(2)]
    assert all(0.0 <= s["score"] <= 1.0 for s in scores)
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["pools"]["round10_eval"]["attempts"] == 4 and metrics["pools"]["round10_eval"]["auc"] is not None
    assert (out / "adapter" / "adapter_config.json").exists()
    with pytest.raises(ValueError, match="one token"):
        verifier.answer_ids(fast, "YES", "NO")
