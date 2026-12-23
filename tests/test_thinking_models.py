"""Options for thinking models: earlier thinking stays in the history, and replies are read less strictly.

Found by comparing the harness with mini-SWE-agent on one thinking model (docs/EXPERIMENT_HARNESS_COMPARISON.md).
Both are off by default, because the trained models learned the strict format.
"""
import json
from pathlib import Path

import pytest

from coding_agent_rl.budget import TokenCounter
from coding_agent_rl.models import parse_action, single_action
from coding_agent_rl.runner import run_task
from coding_agent_rl.schema import ModelResponse, RunConfig
from coding_agent_rl.tasks import load_tasks

READ, FINISH = '{"tool": "read_file", "path": "slugify.py"}', '{"tool": "finish"}'


@pytest.mark.parametrize("text, expected", [
    ("All tests pass.\n\n" + FINISH, {"tool": "finish"}),
    (f"First I look.\n```json\n{READ}\n```", {"tool": "read_file", "path": "slugify.py"}),
    (READ + "\n<tool_call>\n" + READ, {"tool": "read_file", "path": "slugify.py"}),          # the same action twice
    ("The dict {'a': 1} and {\"b\": 2} are data. " + FINISH, {"tool": "finish"}),
    ('{"tool": "write_file", "path": "a.py", "content": "x = {\\"tool\\": \\"finish\\"}"}', None),   # an action inside an argument
    (READ + "\n" + FINISH, None), ("no action here", None), ("", None), ('{"tool": 3}', None), ("{" * 50, None),
])
def test_one_action_is_found_in_prose_and_never_guessed(text, expected):
    found = single_action(text)
    if expected is None and found is not None:
        assert parse_action(found)["tool"] == "write_file"   # the whole object, not the text it writes
    else:
        assert (parse_action(found) if found else None) == expected


class Thinker:
    """Plays back (reply, thinking, finish reason) and records the requests."""
    name = "thinker"

    def __init__(self, *turns):
        self.turns, self.requests = list(turns), []

    def complete(self, messages, max_output_tokens, *, purpose="agent"):
        self.requests.append(messages)
        content, reasoning, finish = self.turns.pop(0)
        return ModelResponse(content, 100, 10, "provider", self.name, finish_reason=finish, reasoning=reasoning)


def attempt(tmp_path, model, **options):
    task = load_tasks(Path(__file__).parents[1] / "tasks/local.jsonl", "dev")[0]
    config = RunConfig(provider="openai-compatible", model="thinker", allow_local_execution=True, context_tokens=60_000,
                       total_tokens=1_000_000, strategy="recent", repeat_policy="stop", **options)
    result = run_task(task, config, tmp_path, model=model)
    events = [json.loads(line) for line in (Path(result["result_path"]).parent / "trajectory.jsonl").read_text().splitlines()]
    return result, events


TURNS = [("Let me read it.\n" + READ, "digits are dropped by the pattern", "stop"), ("", "long thoughts", "length"), (FINISH, "done", "stop")]


def test_tolerant_replies_and_kept_thinking(tmp_path):
    model = Thinker(*TURNS)
    result, events = attempt(tmp_path, model, history_reasoning="keep", reply_format="tolerant")
    assert result["status"] == "finished" and [e["action"]["tool"] for e in events] == ["read_file", "invalid_action", "finish"]
    assert "reached the output limit of 1024 tokens" in events[1]["output"] and "nothing was run" in events[1]["output"]
    last = [m for m in model.requests[-1] if m["role"] == "assistant"]
    assert last == [{"role": "assistant", "content": TURNS[0][0], "reasoning_content": "digits are dropped by the pattern"},
                    {"role": "assistant", "content": "", "reasoning_content": "long thoughts"}]
    assert events[1]["reasoning"] == "long thoughts"


def test_the_defaults_change_nothing(tmp_path):
    model = Thinker(*TURNS)
    _, events = attempt(tmp_path, model)
    assert [e["action"]["tool"] for e in events] == ["invalid_action", "invalid_action", "finish"]
    assert "Return exactly one JSON object" in events[0]["output"] and events[0]["output"] == events[1]["output"]
    assert all(set(m) == {"role", "content"} for request in model.requests for m in request)
    assert not any("reasoning" in e for e in events)


def test_kept_thinking_counts_toward_the_budget():
    counter = TokenCounter("byte")
    message = {"role": "assistant", "content": "x"}
    assert counter.messages([{**message, "reasoning_content": "1234567"}]) == counter.messages([message]) + 7


@pytest.mark.parametrize("options, message", [
    ({"history_reasoning": "yes"}, "history_reasoning must be"), ({"reply_format": "loose"}, "reply_format must be"),
    ({"history_reasoning": "keep", "history_format": "transcript"}, "needs history_format=chat"),
])
def test_invalid_options(options, message):
    with pytest.raises(ValueError, match=message):
        RunConfig(**options).validate()
