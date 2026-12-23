"""The comparison with mini-SWE-agent: accounting, paired statistics, and both agents end to end.

The end-to-end tests talk to a stub endpoint on loopback that plays back a fixed repair, so no model is
involved. mini-SWE-agent itself runs only when MINI_SWE_COMPARE_REPO names a checkout of the pinned release
and its dependencies are installed; CI does that in the contract step.
"""
import importlib.util
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import threading

import pytest

if sys.platform != "linux":
    pytest.skip("the comparison runs in the Linux-only sandbox", allow_module_level=True)

from coding_agent_rl.environment import EnvironmentError
from coding_agent_rl.sandbox import bubblewrap_version

ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location("compare_harnesses", ROOT / "scripts/compare_harnesses.py")
compare_harnesses = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = compare_harnesses   # dataclasses look the module up by name
SPEC.loader.exec_module(compare_harnesses)
Ledger, Price, SpendingLimit = compare_harnesses.Ledger, compare_harnesses.Price, compare_harnesses.SpendingLimit
OURS, MINI = compare_harnesses.OURS, compare_harnesses.MINI
UPSTREAM = os.environ.get("MINI_SWE_COMPARE_REPO")

PRICES = [Price.parse("9000000:10:2:30"), Price.parse("1000000:1:0.2:3")]
MILLION = {"input": 1_000_000, "cached": 400_000, "output": 100_000}   # 0.6 + 0.08 + 0.3 yuan


def test_requests_are_priced_by_tier_with_cached_input_at_its_own_price(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl", PRICES, 1.0)
    assert ledger.add("a", MILLION) == pytest.approx(0.98)
    assert ledger.add("a", {**MILLION, "input": 1_000_001}) == pytest.approx(9.8, rel=1e-4)


def test_the_limit_counts_requests_of_earlier_runs(tmp_path):
    path = tmp_path / "ledger.jsonl"
    first = Ledger(path, PRICES, 1.5)
    first.check()
    first.add("ours/a/0/x", MILLION)
    first.check()
    second = Ledger(path, PRICES, 1.5)
    assert second.total == pytest.approx(0.98)
    second.add("mini-swe-agent/a/0/y", MILLION)
    with pytest.raises(SpendingLimit, match="1.96 yuan reached the limit of 1.50"):
        second.check()
    assert second.attempt_total("ours/a/0/x") == {**MILLION, "yuan": pytest.approx(0.98), "requests": 1}


def row(harness, task, sample, resolved, yuan=0.1, **extra):
    return {"harness": harness, "task_id": task, "repo": task[0], "sample": sample, "status": "finished", "resolved": resolved,
            "submission_resolved": resolved is True, "calls": 10, "commands": 10, "seconds": 5.0,
            "usage": {"input": 1000, "cached": 500, "output": 100, "yuan": yuan, "requests": 10}, **extra}


def test_differences_are_paired_by_task_and_ungraded_attempts_are_failures():
    rows = [row(OURS, "a1", 0, True, 0.2), row(OURS, "a1", 1, True, 0.2), row(MINI, "a1", 0, False, 0.4), row(MINI, "a1", 1, True, 0.4),
            row(OURS, "b1", 0, None, 0.2), row(OURS, "b1", 1, False, 0.2), row(MINI, "b1", 0, True, 0.6), row(MINI, "b1", 1, True, 0.6)]
    report = compare_harnesses.compare(rows)
    assert (report["tasks"], report["attempts_per_harness"]) == (2, 4)
    assert (report[OURS]["resolved"], report[MINI]["resolved"]) == (0.5, 0.75)
    assert report[OURS]["ungraded"] == 1 and report[OURS]["by_repo"] == {"a": 1.0, "b": 0.0}
    assert report["difference"]["resolved"]["mean"] == pytest.approx(-0.25)
    assert report["difference"]["resolved"]["ci95"] == [-1.0, 0.5]
    assert report["difference"]["yuan"]["mean"] == pytest.approx(-0.3)
    assert report[OURS]["yuan_per_resolved"] == pytest.approx(0.4)
    assert report["discordant_tasks"] == {"only_ours": 1, "only_mini-swe-agent": 1}


def test_unequal_numbers_of_attempts_are_refused():
    with pytest.raises(ValueError, match="different numbers of attempts"):
        compare_harnesses.compare([row(OURS, "a1", 0, True), row(OURS, "a1", 1, True), row(MINI, "a1", 0, True)])


def test_report_over_several_runs_and_without_a_repository(tmp_path, capsys):
    first = [row(OURS, "tomli__1", 0, True), row(MINI, "tomli__1", 0, False), row(OURS, "funcy__1", 0, True), row(MINI, "funcy__1", 0, True)]
    second = [row(OURS, "tomli__1", 0, True), row(MINI, "tomli__1", 0, True), row(OURS, "funcy__1", 0, False), row(MINI, "funcy__1", 0, True)]
    for name, rows in (("a", first), ("b", second)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "attempts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    folders = [str(tmp_path / "a"), str(tmp_path / "b")]

    def report(*arguments):
        assert compare_harnesses.main(["report", *arguments]) == 0
        return json.loads(capsys.readouterr().out)

    both = report("--input", *folders)
    assert (both["tasks"], both["attempts_per_harness"]) == (2, 4)
    assert both["difference"]["resolved"]["mean"] == 0.0   # +0.5 on tomli, -0.5 on funcy
    assert report("--input", *folders, "--exclude-repo", "tomli")["difference"]["resolved"]["mean"] == -0.5
    assert report("--input", folders[0])["difference"]["resolved"]["mean"] == 0.5
    # The second run stops at its limit before mini-SWE-agent's last attempt: that task leaves the pooled comparison.
    (tmp_path / "b" / "attempts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in second[:-1]))
    pooled = report("--input", *folders)
    assert (pooled["tasks"], pooled["tasks_left_out"], pooled["difference"]["resolved"]["mean"]) == (1, 1, 0.5)
    assert report("--input", folders[0])["tasks"] == 2


def test_the_published_results_follow_from_the_published_attempts(capsys):
    data, text = ROOT / "docs/data/harness_comparison", (ROOT / "docs/EXPERIMENT_HARNESS_COMPARISON.md").read_text(encoding="utf-8")

    def interval(found, scale, digits):
        parts = [f"{scale * value:+.{digits}f}" for value in (found["mean"], *found["ci95"])]
        return "{} [{}, {}]".format(*parts).replace("-", "−")

    for model, tasks in (("qwen3.8-flash", 61), ("qwen3.7-flash", 96)):
        assert compare_harnesses.main(["report", "--input", str(data / model)]) == 0
        report = json.loads(capsys.readouterr().out)
        ours, mini, difference = report[OURS], report[MINI], report["difference"]
        assert report["tasks"] == tasks and ours["ungraded"] == mini["ungraded"] == 0
        assert f"{100 * ours['resolved']:.1f}% 对 {100 * mini['resolved']:.1f}%，{interval(difference['resolved'], 100, 1)}" in text
        assert f"{ours['yuan']:.3f} 对 {mini['yuan']:.3f}" in text and interval(difference["yuan"], 1, 3) in text
        assert interval(difference["input"], 1e-3, 0) in text and interval(difference["output"], 1e-3, 1) in text
        assert f"{ours['yuan_per_resolved']:.3f} 对 {mini['yuan_per_resolved']:.3f}" in text
    assert compare_harnesses.main(["report", "--input", str(data / "qwen3.8-flash"), str(data / "qwen3.7-flash")]) == 0
    pooled = json.loads(capsys.readouterr().out)
    assert pooled["tasks"] == 61 and interval(pooled["difference"]["resolved"], 100, 1) in text


FIXED = "text.replace('[^a-z]+', '[^a-z0-9]+')"
OUR_ACTIONS = [{"tool": "read_file", "path": "slugify.py"},
               {"tool": "edit_file", "path": "slugify.py", "old": "[^a-z]+", "new": "[^a-z0-9]+"}, {"tool": "finish"}]
MINI_COMMANDS = ["cat slugify.py && echo kept > /tmp/note",
                 f"cat /tmp/note && python3 -c \"p = 'slugify.py'; text = open(p).read(); open(p, 'w').write({FIXED})\"",
                 "git diff -- slugify.py > patch.txt && cat patch.txt",
                 "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt"]


@pytest.fixture
def endpoint(monkeypatch):
    """Plays back one repair per conversation; the number of earlier replies in a request selects the next step."""
    try:
        bubblewrap_version()
    except EnvironmentError as exc:
        if os.environ.get("REQUIRE_BUBBLEWRAP"):
            raise
        pytest.skip(str(exc))
    monkeypatch.setenv("TEST_KEY", "a-secret-key")
    monkeypatch.setenv("OPENAI_API_KEY", "")   # restored afterwards: the script sets it for LiteLLM
    monkeypatch.setenv("no_proxy", "127.0.0.1")

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.server.requests.append(request)
            step = sum(message["role"] == "assistant" for message in request["messages"])
            if "tools" in request:
                message = {"role": "assistant", "content": "", "tool_calls": [{"id": f"call_{step}", "type": "function", "function": {
                    "name": "bash", "arguments": json.dumps({"command": MINI_COMMANDS[step]})}}]}
            else:
                message = {"role": "assistant", "content": json.dumps(OUR_ACTIONS[step])}
            body = json.dumps({"id": "x", "object": "chat.completion", "created": 1, "model": "stub",
                               "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
                               "usage": {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100,
                                         "prompt_tokens_details": {"cached_tokens": 600}}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.requests = []
    threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def compare(endpoint, output, *extra):
    task, = [row for line in (ROOT / "tasks/local.jsonl").read_text().splitlines() if (row := json.loads(line))["id"] == "slugify-digits"]
    task["metadata"]["grading_scope"] = "editable_only"   # as in the SWE-smith tasks: patch.txt is not a repair
    manifest = output.with_suffix(".jsonl")
    manifest.write_text(json.dumps({**task, **{name: str(ROOT / "tasks" / task[name]) for name in ("repo", "verifier")}}) + "\n")
    return compare_harnesses.main(["run", "--tasks", str(manifest), "--output", str(output),
                                   "--model", "stub", "--base-url", f"http://127.0.0.1:{endpoint.server_port}/v1", "--api-key-env", "TEST_KEY",
                                   "--price", "1000000:1:0.2:3", *extra])


def test_our_harness_is_metered_and_a_finished_run_is_not_repeated(endpoint, tmp_path):
    arguments = ("--harness", OURS, "--limit-yuan", "1")
    assert compare(endpoint, tmp_path / "out", *arguments) == 0
    result, = compare_harnesses.read_rows(tmp_path / "out/attempts.jsonl")
    assert (result["status"], result["resolved"], result["calls"]) == ("finished", True, 3)
    assert result["usage"] == {"input": 3000, "cached": 1800, "output": 300, "yuan": pytest.approx(3 * 0.00082), "requests": 3}
    assert compare(endpoint, tmp_path / "out", *arguments) == 0
    assert len(endpoint.requests) == 3
    with pytest.raises(ValueError, match="other settings"):
        compare(endpoint, tmp_path / "out", *arguments, "--temperature", "0")


def test_the_thinking_variant_differs_only_in_its_two_options(endpoint, tmp_path, capsys):
    assert compare(endpoint, tmp_path / "out", "--harness", OURS, "--harness", "ours-thinking", "--limit-yuan", "1", "--limit", "1") == 0
    rows = {row["harness"]: row for row in compare_harnesses.read_rows(tmp_path / "out/attempts.jsonl")}
    configs = {name: json.loads((Path(row["run_dir"]) / "result.json").read_text())["config"] for name, row in rows.items()}
    changed = {key for key, value in configs["ours"].items() if configs["ours-thinking"][key] != value}
    assert changed == {"history_reasoning", "reply_format"}
    capsys.readouterr()
    assert compare_harnesses.main(["report", "--input", str(tmp_path / "out"), "--pair", "ours-thinking", "ours"]) == 0
    assert json.loads(capsys.readouterr().out)["difference"]["resolved"]["mean"] == 0.0


def test_reaching_the_limit_leaves_no_row_and_the_attempt_can_be_resumed(endpoint, tmp_path):
    assert compare(endpoint, tmp_path / "out", "--harness", OURS, "--limit-yuan", "0.001") == 1
    assert len(endpoint.requests) == 2   # the second request crossed the limit, the third was never sent
    assert not (tmp_path / "out/attempts.jsonl").exists()
    assert compare(endpoint, tmp_path / "out", "--harness", OURS, "--limit-yuan", "1") == 0
    assert len(compare_harnesses.read_rows(tmp_path / "out/attempts.jsonl")) == 1


@pytest.mark.skipif(not UPSTREAM, reason="needs MINI_SWE_COMPARE_REPO, a checkout of the pinned mini-SWE-agent release")
def test_both_real_agents_repair_and_are_graded_alike(endpoint, tmp_path):
    assert compare(endpoint, tmp_path / "out", "--upstream-repo", UPSTREAM, "--limit-yuan", "1") == 0
    rows = {row["harness"]: row for row in compare_harnesses.read_rows(tmp_path / "out/attempts.jsonl")}
    assert set(rows) == {OURS, MINI}
    mini = rows[MINI]
    assert (mini["status"], mini["resolved"], mini["submission_resolved"], mini["calls"]) == ("Submitted", True, True, 4)
    assert mini["usage"]["yuan"] == pytest.approx(4 * 0.00082)
    first = next(request for request in endpoint.requests if "tools" in request)
    assert "/testbed" in first["messages"][1]["content"] and "unittest discover" in first["messages"][1]["content"]
    assert first["max_completion_tokens"] == 8192 and first["enable_thinking"] is True and first["temperature"] == 0.7
    saved = "".join(path.read_text(errors="replace") for path in (tmp_path / "out").rglob("*") if path.is_file())
    assert "a-secret-key" not in saved
    report = compare_harnesses.compare(list(rows.values()))
    assert report["difference"]["resolved"] == {"mean": 0.0, "ci95": [0.0, 0.0]}


@pytest.mark.skipif(not UPSTREAM, reason="needs MINI_SWE_COMPARE_REPO, a checkout of the pinned mini-SWE-agent release")
def test_the_limit_stops_the_real_upstream_loop_without_its_retries(endpoint, tmp_path):
    assert compare(endpoint, tmp_path / "out", "--upstream-repo", UPSTREAM, "--harness", MINI, "--limit-yuan", "0.001") == 1
    assert len(endpoint.requests) == 2
