"""Run this harness and mini-SWE-agent on the same tasks with the same model, sandbox and grader.

mini-SWE-agent keeps its released loop, prompts, tool and context policy. This script supplies what
a user would: the workspace (one bubblewrap environment per attempt, exactly as for our harness), the
model endpoint, a price ledger, and the command that runs the visible tests, which our agent reaches
through its public_test tool. When an agent stops, the same private verifier grades its workspace, so
source changes that mini-SWE-agent made but never submitted still count for it.

  compare_harnesses.py run --tasks eval.jsonl --upstream-repo <mini-swe-agent checkout> ...
  compare_harnesses.py report --input <output directory> [...] [--exclude-repo NAME] [--pair A B]

A third agent, ours-thinking, is our harness with the two options for thinking models switched on. Comparing
it with `ours` measures those options alone.

Every request is priced from the provider's usage record and appended to <output>/ledger.jsonl. Once
the recorded total reaches --limit-yuan nothing more is sent; interrupted attempts leave no row and
run again with the same command. Tasks are taken in a fixed random order, so a run that stops at the
limit has covered a random subset. `report` with several directories averages over them per task, and
uses the tasks that both agents attempted in every one of them.
"""
from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures
from dataclasses import asdict, dataclass, replace
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from types import SimpleNamespace
from typing import Any
import uuid

from coding_agent_rl.models import OpenAICompatibleModel
from coding_agent_rl.runner import run_task, source_fingerprint
from coding_agent_rl.sandbox import BubblewrapEnvironment
from coding_agent_rl.schema import ModelResponse, RunConfig, Task
from coding_agent_rl.selection import bootstrap
from coding_agent_rl.tasks import load_tasks

UPSTREAM_VERSION = "3.1.0"
UPSTREAM_SHA = "eea7bc9f9c5eed05a176203c4eb8734c95d26e1e"
UPSTREAM_CONFIG = "src/minisweagent/config/benchmarks/swebench.yaml"
OURS, THINKING, MINI = "ours", "ours-thinking", "mini-swe-agent"
VARIANTS: dict[str, dict[str, Any]] = {OURS: {}, THINKING: {"history_reasoning": "keep", "reply_format": "tolerant"}, MINI: {}}
WORKDIR = "/testbed"   # named in mini-SWE-agent's prompt
VISIBLE_TESTS = "\n\nThe project's tests that are available here run with:\n```bash\n{command}\n```"
USAGE_FIELDS = ("input", "cached", "output")


class SpendingLimit(RuntimeError):
    """The approved amount is used up. Nothing more may be sent."""


@dataclass(frozen=True)
class Price:
    """Yuan per million tokens for requests of up to `max_input` input tokens."""
    max_input: int
    fresh_input: float
    cached_input: float
    output: float

    @classmethod
    def parse(cls, text: str) -> Price:
        limit, *prices = text.split(":")
        return cls(int(limit), *map(float, prices))


def request_cost(prices: list[Price], usage: dict[str, int]) -> float:
    tier = next((price for price in prices if usage["input"] <= price.max_input), prices[-1])
    return ((usage["input"] - usage["cached"]) * tier.fresh_input + usage["cached"] * tier.cached_input
            + usage["output"] * tier.output) / 1e6


class Ledger:
    """Append-only record of every request. Its total survives restarts, so a resumed run cannot overspend."""

    def __init__(self, path: Path, prices: list[Price], limit: float):
        self.path, self.prices, self.limit = path, sorted(prices, key=lambda price: price.max_input), limit
        self.lock = threading.Lock()
        rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        self.total = sum(row["yuan"] for row in rows)

    def check(self) -> None:
        with self.lock:
            if self.total >= self.limit:
                raise SpendingLimit(f"recorded spending {self.total:.2f} yuan reached the limit of {self.limit:.2f}")

    def add(self, attempt: str, usage: dict[str, int]) -> float:
        yuan = request_cost(self.prices, usage)
        with self.lock:
            self.total += yuan
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"attempt": attempt, **usage, "yuan": yuan, "time": round(time.time(), 1)}) + "\n")
        return yuan

    def attempt_total(self, attempt: str) -> dict[str, float]:
        with self.lock:
            rows = [row for line in self.path.read_text().splitlines() if (row := json.loads(line))["attempt"] == attempt] \
                if self.path.exists() else []
        return {**{field: sum(row[field] for row in rows) for field in USAGE_FIELDS},
                "yuan": sum(row["yuan"] for row in rows), "requests": len(rows)}


class MeteredClient:
    """Our harness's own API client behind the ledger."""

    def __init__(self, config: RunConfig, ledger: Ledger, attempt: str):
        self.client, self.ledger, self.attempt = OpenAICompatibleModel(config), ledger, attempt
        self.name = self.client.name

    def complete(self, messages: list[dict[str, str]], max_output_tokens: int, *, purpose: str = "agent") -> ModelResponse:
        self.ledger.check()
        response = self.client.complete(messages, max_output_tokens, purpose=purpose)
        self.ledger.add(self.attempt, {"input": response.input_tokens, "cached": response.cached_input_tokens or 0,
                                       "output": response.output_tokens})
        return response


class SandboxedShell:
    """mini-SWE-agent's environment protocol on top of this project's sandbox."""

    def __init__(self, environment, check_finished):
        self.environment, self.check_finished = environment, check_finished
        self.config = SimpleNamespace(cwd=environment.workdir)
        self.commands = 0

    def execute(self, action: dict, cwd: str = "") -> dict:
        self.commands += 1
        result = self.environment.execute({"tool": "run", "command": action["command"]})
        output = {"output": result["output"], "returncode": -1 if result["timed_out"] else result["returncode"],
                  "exception_info": "The command timed out." if result["timed_out"] else ""}
        self.check_finished(output)   # raises upstream's Submitted on the submission command
        return output

    def get_template_vars(self, **kwargs) -> dict:
        return {"cwd": self.environment.workdir, **kwargs}

    def serialize(self) -> dict:
        return {"info": {"config": {"environment": self.environment.provenance}}}


def load_upstream(path: Path) -> SimpleNamespace:
    """Import mini-SWE-agent from a clean checkout of the pinned release and nothing else."""
    root = path.resolve(strict=True)
    def git(*arguments: str) -> str:
        return subprocess.run(["git", "-C", str(root), *arguments], check=True, capture_output=True, text=True).stdout.strip()
    if (head := git("rev-parse", "HEAD")) != UPSTREAM_SHA:
        raise ValueError(f"mini-SWE-agent must be at {UPSTREAM_SHA} (v{UPSTREAM_VERSION}); found {head}")
    if git("status", "--porcelain", "--untracked-files=all", "--", "src/minisweagent"):
        raise ValueError("mini-SWE-agent source must be clean")
    os.environ.update(MSWEA_SILENT_STARTUP="1", LITELLM_LOCAL_MODEL_COST_MAP="True",
                      MSWEA_GLOBAL_CONFIG_DIR=tempfile.mkdtemp(prefix="mini-swe-agent-"))   # not the user's settings
    sys.path.insert(0, str(root / "src"))
    package = importlib.import_module("minisweagent")
    if Path(str(package.__file__)).resolve() != root / "src/minisweagent/__init__.py":
        raise ValueError("another mini-SWE-agent installation shadows the pinned checkout")
    import yaml
    return SimpleNamespace(
        Agent=importlib.import_module("minisweagent.agents.default").DefaultAgent,
        Model=importlib.import_module("minisweagent.models.litellm_model").LitellmModel,
        check_finished=lambda output: importlib.import_module("minisweagent.environments.local")
        .LocalEnvironment._check_finished(None, output),
        config=yaml.safe_load((root / UPSTREAM_CONFIG).read_text(encoding="utf-8")))


def metered_upstream_model(upstream, ledger: Ledger, attempt: str, **config):
    """Upstream's model class. Only the request is wrapped: check the limit before it, price it after."""

    class Metered(upstream.Model):
        abort_exceptions = [*upstream.Model.abort_exceptions, SpendingLimit]

        def _query(self, messages, **kwargs):
            ledger.check()
            response = super()._query(messages, **kwargs)
            usage = response.usage.model_dump()
            self.last_yuan = ledger.add(attempt, {
                "input": usage["prompt_tokens"], "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
                "output": usage["completion_tokens"]})   # includes reasoning tokens
            return response

        def _calculate_cost(self, response) -> dict[str, float]:
            return {"cost": self.last_yuan}   # LiteLLM has no price for this model

    return Metered(**config)


def grade_submission(task: Task, config: RunConfig, run_dir: Path, submission: str) -> bool:
    """Grade the patch text mini-SWE-agent submitted, applied to a fresh copy, as SWE-bench would."""
    if not submission.strip():
        return False
    environment = BubblewrapEnvironment(task, config, run_dir / "submission")
    try:
        applied = subprocess.run(["git", "apply", "--whitespace=nowarn", "-"], cwd=environment.workspace, text=True,
                                 input=submission, capture_output=True)
        return applied.returncode == 0 and environment.grade()["resolved"] is True
    finally:
        environment.close()
        shutil.rmtree(run_dir / "submission", ignore_errors=True)


def run_ours(task: Task, config: RunConfig, run_dir: Path, ledger: Ledger, attempt: str, upstream) -> dict:
    result = run_task(task, config, run_dir, model=MeteredClient(config, ledger, attempt))
    return {"status": result["status"], "error": result["error"], "resolved": result["resolved"],
            "evaluation_status": result["evaluation"]["status"], "calls": result["calls"], "commands": result["steps"],
            "submitted": result["status"] == "finished",
            "submission_resolved": result["status"] == "finished" and result["resolved"] is True,
            "patch_path": result["patch_path"], "run_dir": str(Path(result["result_path"]).parent)}


def run_mini(task: Task, config: RunConfig, run_dir: Path, ledger: Ledger, attempt: str, upstream) -> dict:
    environment = BubblewrapEnvironment(task, config, run_dir)
    shell = SandboxedShell(environment, upstream.check_finished)
    model = metered_upstream_model(
        upstream, ledger, attempt, **{key: value for key, value in upstream.config["model"].items()
                                      if key not in {"model_name", "model_kwargs"}},
        model_name="openai/" + config.model, context_window=config.context_tokens // 4,
        model_kwargs={**upstream.config["model"]["model_kwargs"], "api_base": config.base_url, "temperature": config.temperature,
                      "max_completion_tokens": config.max_output_tokens,
                      "extra_body": {"enable_thinking": config.api_enable_thinking}})
    agent = upstream.Agent(model, shell, **{**upstream.config["agent"], "step_limit": config.max_steps, "cost_limit": 0.0,
                                            "output_path": None})
    error = None
    try:
        info = agent.run(task.issue + VISIBLE_TESTS.format(command=shlex.join(task.test_command)))
    except SpendingLimit:
        raise
    except Exception as exc:   # upstream re-raises whatever stopped it, e.g. a provider error after its retries
        info, error = {"exit_status": type(exc).__name__, "submission": ""}, f"{type(exc).__name__}: {exc}"[:500]
    (run_dir / "mini.traj.json").write_text(json.dumps(agent.serialize(), indent=1), encoding="utf-8")
    evaluation = environment.grade()
    environment.close()
    (run_dir / "patch.diff").write_text(environment.patch(), encoding="utf-8")
    (run_dir / "submission.diff").write_text(info["submission"], encoding="utf-8")
    return {"status": info["exit_status"], "error": error, "resolved": evaluation["resolved"],
            "evaluation_status": evaluation["status"], "calls": agent.n_calls, "commands": shell.commands,
            "submitted": info["exit_status"] == "Submitted",
            "submission_resolved": grade_submission(task, config, run_dir, info["submission"]),
            "patch_path": str(run_dir / "patch.diff"), "run_dir": str(run_dir)}


def prepare(task: Task, manifest: Path, command_timeout: int) -> Task:
    """The same workspace path and command limit for both agents."""
    plugin = manifest.resolve().parent / "plugin"   # manifests sealed before 2026-12-23 do not name it
    metadata = {"grader_paths": [str(plugin)] if plugin.is_dir() else [], **task.metadata, "test_timeout_seconds": command_timeout}
    return replace(task, workdir=WORKDIR, metadata=metadata)


def run(args: argparse.Namespace) -> int:
    config = RunConfig(
        provider="openai-compatible", model=args.model, base_url=args.base_url, api_key_env=args.api_key_env,
        environment="bubblewrap", command_memory_mb=4096, temperature=args.temperature, max_steps=args.max_calls,
        api_enable_thinking=args.thinking, api_max_tokens_field="max_completion_tokens", api_max_retries=8,
        max_output_tokens=args.max_output_tokens, min_action_output_tokens=1024, timeout_seconds=300,
        # Counted in bytes, three to four per token: the whole history fits, so nothing is masked or summarised.
        context_tokens=args.context_bytes, total_tokens=50_000_000,
        strategy="recent", repeat_policy="stop", revision_labels="fixed")
    config.validate()
    args.output.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(args.output / "ledger.jsonl", args.price, args.limit_yuan)
    upstream = load_upstream(args.upstream_repo) if MINI in args.harness else None
    os.environ["OPENAI_API_KEY"] = os.environ[args.api_key_env]   # where LiteLLM looks; never part of a saved configuration
    tasks = [prepare(task, args.tasks, args.command_timeout) for task in load_tasks(args.tasks, "all", args.task)]
    random.Random(0).shuffle(tasks)
    tasks = tasks[:args.limit]
    settings = {"config": asdict(config), "prices": [asdict(price) for price in ledger.prices], "upstream": {"version": UPSTREAM_VERSION, "sha": UPSTREAM_SHA,
                "config": UPSTREAM_CONFIG, "litellm": importlib.metadata.version("litellm") if upstream else None},
                "tasks": args.tasks.name, "command_timeout": args.command_timeout,
                "source_fingerprint": source_fingerprint()}
    recorded = args.output / "settings.json"
    if recorded.exists() and json.loads(recorded.read_text()) != settings:
        raise ValueError(f"{recorded} was written with other settings; use a new output directory")
    recorded.write_text(json.dumps(settings, indent=1) + "\n")
    rows_path = args.output / "attempts.jsonl"
    done = {(row["harness"], row["task_id"], row["sample"]) for row in read_rows(rows_path)}
    # Both agents take a task one after the other, so a slow or limited hour at the provider hits both alike.
    jobs = [(harness, task, sample) for sample in range(args.samples) for task in tasks for harness in args.harness
            if (harness, task.id, sample) not in done]
    lock = threading.Lock()

    def attempt(harness: str, task: Task, sample: int) -> dict:
        ledger.check()
        key = f"{harness}/{task.id}/{sample}/{uuid.uuid4().hex[:8]}"
        run_dir = args.output / "runs" / harness / f"{task.id}__s{sample}__{key[-8:]}"
        started = time.monotonic()
        outcome = (run_mini if harness == MINI else run_ours)(
            task, replace(config, seed=sample, **VARIANTS[harness]), run_dir, ledger, key, upstream)
        row = {"harness": harness, "task_id": task.id, "repo": task.metadata.get("source_repo", ""), "sample": sample, **outcome,
               "usage": ledger.attempt_total(key), "seconds": round(time.monotonic() - started, 1)}
        with lock, rows_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
        return row

    stopped, failed = None, 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(attempt, *job) for job in jobs]
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            try:
                row = future.result()
            except SpendingLimit as exc:
                stopped = str(exc)
                continue
            except Exception:   # a fault of this script or the machine, not of an agent: no row, so it runs again
                failed += 1
                traceback.print_exc()
                continue
            print(f"[{index}/{len(jobs)}] {row['harness']:<14} {row['task_id'][:52]:<52} {row['status']:<16} resolved={row['resolved']} "
                  f"calls={row['calls']} yuan={row['usage']['yuan']:.3f} total={ledger.total:.2f}", flush=True)
    print(f"{len(jobs)} attempts requested, {failed} faults, {ledger.total:.2f} yuan recorded"
          + (f"; stopped: {stopped}" if stopped else ""))
    return 1 if stopped or failed else 0


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def complete_tasks(rows: list[dict], first: str, second: str) -> list[dict]:
    """The rows of tasks that both agents attempted equally often in every run; a run that hit its limit leaves gaps."""
    runs = {row["sample"][0] for row in rows}
    seen: dict[str, dict[tuple, set[str]]] = {}
    for row in rows:
        if row["harness"] in {first, second}:
            seen.setdefault(row["task_id"], {}).setdefault(row["sample"], set()).add(row["harness"])
    whole = {task for task, samples in seen.items()
             if {run for run, _ in samples} == runs and all(names == {first, second} for names in samples.values())}
    return [row for row in rows if row["task_id"] in whole]


def compare(rows: list[dict], first: str = OURS, second: str = MINI) -> dict:
    """Per-harness totals and paired differences (first minus second) over tasks both agents attempted."""
    grouped: dict[str, dict[str, list[dict]]] = {first: {}, second: {}}
    for row in rows:
        if row["harness"] in grouped:
            grouped[row["harness"]].setdefault(row["task_id"], []).append(row)
    tasks = sorted(set(grouped[first]) & set(grouped[second]))
    for task in tasks:
        if len({row["sample"] for row in grouped[first][task]} ^ {row["sample"] for row in grouped[second][task]}):
            raise ValueError(f"{task}: the two agents have different numbers of attempts")
    if not tasks:
        raise ValueError("no task was attempted by both agents")

    def value(row: dict, name: str) -> float:
        if name in {"resolved", "submission_resolved"}:
            return float(row[name] is True)   # an attempt without a verdict is not a repair
        return float(row["usage"][name] if name in {*USAGE_FIELDS, "yuan"} else row[name])

    names = ("resolved", "submission_resolved", "yuan", "input", "cached", "output", "calls", "commands", "seconds")
    means = {harness: {name: [sum(value(row, name) for row in by_task[task]) / len(by_task[task]) for task in tasks] for name in names}
             for harness, by_task in grouped.items()}
    report: dict[str, Any] = {"tasks": len(tasks), "attempts_per_harness": sum(len(grouped[first][task]) for task in tasks)}
    for harness in (first, second):
        used = [row for task in tasks for row in grouped[harness][task]]
        resolved = sum(value(row, "resolved") for row in used)
        report[harness] = {**{name: sum(means[harness][name]) / len(tasks) for name in names},
                           "ungraded": sum(row["resolved"] is None for row in used),
                           "yuan_per_resolved": sum(value(row, "yuan") for row in used) / resolved if resolved else None,
                           "statuses": dict(Counter(row["status"] for row in used).most_common()),
                           "by_repo": {repo: sum(value(row, "resolved") for row in used if row["repo"] == repo)
                                       / sum(row["repo"] == repo for row in used) for repo in sorted({row["repo"] for row in used})}}
    report["difference"] = {}
    for name in names:
        deltas = [a - b for a, b in zip(means[first][name], means[second][name], strict=True)]
        report["difference"][name] = {"mean": sum(deltas) / len(deltas), "ci95": list(bootstrap(deltas))}
    pairs = list(zip(means[first]["resolved"], means[second]["resolved"], strict=True))
    report["discordant_tasks"] = {f"only_{first}": sum(a > b for a, b in pairs), f"only_{second}": sum(a < b for a, b in pairs)}
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    execute = commands.add_parser("run")
    execute.add_argument("--tasks", type=Path, required=True)
    execute.add_argument("--task", action="append", help="only these task IDs")
    execute.add_argument("--output", type=Path, required=True)
    execute.add_argument("--upstream-repo", type=Path, help=f"checkout of mini-SWE-agent v{UPSTREAM_VERSION}")
    execute.add_argument("--harness", action="append", choices=list(VARIANTS), help="default: ours and mini-swe-agent")
    execute.add_argument("--limit", type=int, help="only the first N tasks of the fixed random order")
    execute.add_argument("--samples", type=int, default=1)
    execute.add_argument("--workers", type=int, default=6)
    execute.add_argument("--model", required=True)
    execute.add_argument("--base-url", required=True)
    execute.add_argument("--api-key-env", default="LLM_API_KEY")
    execute.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=True)
    execute.add_argument("--temperature", type=float, default=0.7)
    execute.add_argument("--max-calls", type=int, default=60)
    execute.add_argument("--max-output-tokens", type=int, default=8192)
    execute.add_argument("--context-bytes", type=int, default=480_000)
    execute.add_argument("--command-timeout", type=int, default=60)
    execute.add_argument("--price", type=Price.parse, action="append", required=True, metavar="MAX_INPUT:FRESH:CACHED:OUTPUT",
                         help="yuan per million tokens for requests up to MAX_INPUT tokens; repeat for each tier")
    execute.add_argument("--limit-yuan", type=float, required=True)
    summarize = commands.add_parser("report")
    summarize.add_argument("--input", type=Path, nargs="+", required=True)
    summarize.add_argument("--pair", nargs=2, choices=list(VARIANTS), default=[OURS, MINI], metavar=("A", "B"), help="report A minus B")
    summarize.add_argument("--exclude-repo", action="append", default=[], metavar="NAME", help="leave out tasks whose ID starts with NAME")
    args = parser.parse_args(argv)
    if args.command == "report":
        rows = [{**row, "sample": (index, row["sample"])} for index, folder in enumerate(args.input)
                for row in read_rows(folder / "attempts.jsonl") if not row["task_id"].startswith(tuple(args.exclude_repo) or ("\0",))]
        kept = complete_tasks(rows, *args.pair)
        left_out = len({row["task_id"] for row in rows}) - len({row["task_id"] for row in kept})
        print(json.dumps({**compare(kept, *args.pair), "tasks_left_out": left_out}, indent=1))
        return 0
    args.harness = args.harness or [OURS, MINI]
    if MINI in args.harness and args.upstream_repo is None:
        parser.error("running mini-SWE-agent needs --upstream-repo")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
