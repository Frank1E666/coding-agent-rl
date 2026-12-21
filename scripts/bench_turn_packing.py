"""How many tokens prefix packing saves on real GRPO rollouts (CPU only).

For every attempt in the given step pools, renders each agent turn with the
policy's chat template, keeps the turns whose prompt digest matches what the
sampler saw, and counts the tokens a trainer encodes with one forward per turn
versus one forward per prefix chain (grpo_harness.py --pack-turns). Both modes
train exactly the same completion tokens.

Each chain break is classified: the next prompt still extends the previous
prompt but the chat template re-tokenized the agent's reply differently from
how it was sampled, or the context policy rewrote the history. Rewrites are
split at the message level into those caused only by relabelling earlier
events stale after an edit, and window slides or rebuilds. The last field
estimates the reduction if revision labels were fixed when recorded
(revision_labels = "fixed"), scaling the measured reduction by the ratio of
packed lengths with and without relabel breaks.
"""
from __future__ import annotations

import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
import re

from transformers import AutoTokenizer

from coding_agent_rl.learning.grpo_core import chain_layout, extract_turns, pack_turns
from coding_agent_rl.models import token_digest


RELABEL = re.compile(r"stale: observed at an older revision; revalidate before relying on it|current revision")


def relabel_breaks(run_dir: Path) -> tuple[Counter, int, int]:
    """Message-level breaks between consecutive agent requests, and the tokens a packed trainer would encode
    now versus with revision labels fixed at recording time (revision_labels = "fixed").

    Uses the server's own token counts per request as sequence lengths.
    """
    calls = [json.loads(line) for line in (run_dir / "calls.jsonl").read_text(encoding="utf-8").splitlines()]
    calls = [call for call in calls if call.get("purpose") == "agent" and "response" in call]
    sizes = [call["response"]["input_tokens"] + call["response"]["output_tokens"] for call in calls]
    unlabel = lambda messages: [{**m, "content": RELABEL.sub("", m["content"])} for m in messages]  # noqa: E731
    causes: Counter = Counter()
    packed = {"now": sizes[-1] if sizes else 0, "fixed": sizes[-1] if sizes else 0}  # every last chain ends here
    for index in range(1, len(calls)):
        previous, call = calls[index - 1], calls[index]
        head = previous["messages"] + [{"role": "assistant", "content": previous["response"]["content"]}]
        exact = call["messages"][:len(head)] == head
        relabel_only = not exact and unlabel(call["messages"])[:len(head)] == unlabel(head)
        causes["extends" if exact else "relabel_only" if relabel_only else "window_or_rebuild"] += 1
        for mode, joined in (("now", exact), ("fixed", exact or relabel_only)):
            if not joined:  # a chain ended at the previous request
                packed[mode] += sizes[index - 1]
    return causes, packed["now"], packed["fixed"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokenizer", required=True, help="the policy's model directory")
    parser.add_argument("pools", nargs="+", type=Path, help="GRPO step pools (step-NNNN directories)")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    totals: Counter = Counter()
    chain_lengths: Counter = Counter()
    for pool in args.pools:
        for line in (pool / "attempts.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            prompts, completions = [], []
            causes, packed_now, packed_fixed = relabel_breaks(Path(row["result_path"]).parent)
            totals.update({f"message_{key}": value for key, value in causes.items()})
            totals["server_packed_tokens_now"] += packed_now
            totals["server_packed_tokens_fixed_labels"] += packed_fixed
            for turn in extract_turns(Path(row["result_path"]).parent):
                prompt = tokenizer.apply_chat_template(turn.messages, tokenize=True, add_generation_prompt=True,
                                                       return_dict=False)
                if token_digest(prompt) != turn.prompt_digest:
                    totals["prompt_mismatch"] += 1
                elif turn.completion_ids:
                    prompts.append(prompt)
                    completions.append(turn.completion_ids)
            chains = pack_turns(prompts, completions)
            chain_lengths.update(len(chain) for chain in chains)
            for previous, current in itertools.pairwise(chains):  # why each chain ended
                before, after = prompts[previous[-1]], prompts[current[0]]
                totals["break_retokenized_reply" if after[:len(before)] == before else "break_history_rewritten"] += 1
            totals["attempts"] += 1
            totals["turns"] += len(prompts)
            totals["sequences"] += len(chains)
            totals["completion_tokens"] += sum(len(c) for c in completions)
            totals["per_turn_tokens"] += sum(len(p) + len(c) - 1 for p, c in zip(prompts, completions, strict=True))
            totals["packed_tokens"] += sum(len(chain_layout(prompts, completions, chain)[0]) for chain in chains)
    report = {**totals, "turns_per_sequence": round(totals["turns"] / max(1, totals["sequences"]), 2),
              "token_reduction": round(totals["per_turn_tokens"] / max(1, totals["packed_tokens"]), 2),
              "estimated_token_reduction_with_fixed_labels": round(
                  totals["per_turn_tokens"] * totals["server_packed_tokens_now"]
                  / max(1, totals["packed_tokens"] * totals["server_packed_tokens_fixed_labels"]), 2),
              "chain_length_counts": dict(sorted(chain_lengths.items()))}
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
