"""Model boundary. Scripted responses are plumbing fixtures, never model results."""
from __future__ import annotations

import hashlib
import json
import http.client
import os
import random
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from .schema import ModelResponse, RunConfig


class ModelError(RuntimeError):
    pass


REFUSED_STATUS = frozenset({429, 500, 502, 503, 504})
LONGEST_WAIT_SECONDS = 60.0


def retry_delay(attempt: int, retry_after: str | None) -> float:
    """Seconds before resending: the provider's Retry-After when it is a number, else 2, 4, 8 ... with jitter."""
    try:
        seconds = float(retry_after or "")
    except ValueError:
        seconds = 2.0 ** (attempt + 1) * random.uniform(0.75, 1.25)
    return min(max(seconds, 0.0), LONGEST_WAIT_SECONDS)


def token_digest(ids: list[int]) -> str:
    """Platform-independent digest of a token ID sequence."""
    return hashlib.blake2b(struct.pack(f"<{len(ids)}I", *ids), digest_size=16).hexdigest()


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def http_error_302(self, request, response, code, message, headers):
        # A billed completion and its credentials belong only to the configured endpoint.
        raise urllib.error.HTTPError(request.full_url, code, "Redirects disabled", headers, response)

    http_error_301 = http_error_302
    http_error_303 = http_error_302
    http_error_307 = http_error_302
    http_error_308 = http_error_302


class OpenAICompatibleModel:
    def __init__(self, config: RunConfig):
        self.config = config
        self.name = config.model
        if not self.name:
            raise ValueError("Set --model to the exact model/version served by your endpoint")
        parsed = urllib.parse.urlsplit(config.base_url.rstrip("/"))
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("--base-url must be an HTTP(S) API root, typically ending in /v1")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("Do not put credentials, query parameters, or fragments in --base-url")
        self.key = os.environ.get(config.api_key_env, "")
        if not self.key and parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError(f"Missing API key environment variable: {config.api_key_env}")
        self.url = config.base_url.rstrip("/") + "/chat/completions"
        self._opener = urllib.request.build_opener(_NoRedirectHandler())

    def complete(self, messages: list[dict[str, str]], max_output_tokens: int, *, purpose: str = "agent") -> ModelResponse:
        body: dict[str, Any] = {
            "model": self.name,
            "messages": messages,
            self.config.api_max_tokens_field: max_output_tokens,
            "temperature": self.config.temperature,
            "stream": False,
        }
        if self.config.api_enable_thinking is not None:
            body["enable_thinking"] = self.config.api_enable_thinking
        if self.config.api_logprobs:
            # vLLM extensions: tokens come back as "token_id:<n>", so the exact
            # sampled IDs survive instead of being re-tokenized from text, and
            # return_token_ids adds the prompt IDs the server rendered.
            body["logprobs"] = True
            body["return_tokens_as_token_ids"] = True
            body["return_token_ids"] = True
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        request = urllib.request.Request(self.url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
        try:
            data = json.loads(self._send(request))
        except (OSError, json.JSONDecodeError, UnicodeError, http.client.HTTPException) as exc:
            raise ModelError(f"Provider transport/JSON failure ({type(exc).__name__}); usage unknown; no retry") from None
        try:
            content = data["choices"][0]["message"]["content"]
            usage = data["usage"]
            input_tokens, output_tokens = usage["prompt_tokens"], usage["completion_tokens"]
            actual_model = data.get("model", self.name)
            if not isinstance(content, str):
                raise ValueError("non-text completion")
            if not isinstance(actual_model, str) or not actual_model:
                raise ValueError("invalid model name")
            if any(type(x) is not int or x < 0 for x in (input_tokens, output_tokens)):
                raise ValueError("invalid token usage")
            details = usage.get("prompt_tokens_details")
            cached = details.get("cached_tokens") if isinstance(details, dict) else None
        except (KeyError, IndexError, TypeError, ValueError):
            raise ModelError("Endpoint must return text content, a string model name when present, and non-negative integer prompt_tokens/completion_tokens; usage unknown") from None
        message = data["choices"][0]["message"]
        reasoning = message.get("reasoning_content") or message.get("reasoning")   # the two names endpoints use
        finish = data["choices"][0].get("finish_reason")
        token_ids = logprobs = digest = None
        if self.config.api_logprobs:
            try:
                entries = data["choices"][0]["logprobs"]["content"]
                if not all(isinstance(e["token"], str) and e["token"].startswith("token_id:") for e in entries):
                    raise ValueError("tokens are not token IDs")
                token_ids = [int(e["token"].removeprefix("token_id:")) for e in entries]
                logprobs = [float(e["logprob"]) for e in entries]
                if len(token_ids) != output_tokens:
                    raise ValueError("token record does not cover the billed completion")
                if data["choices"][0]["token_ids"] != token_ids:
                    raise ValueError("returned token IDs disagree with the log-probability record")
                prompt_ids = data["prompt_token_ids"]
                if not isinstance(prompt_ids, list) or len(prompt_ids) != input_tokens:
                    raise ValueError("prompt token IDs do not cover the billed prompt")
                digest = token_digest(prompt_ids)
            except (KeyError, IndexError, TypeError, ValueError, struct.error) as exc:
                raise ModelError(f"Endpoint did not return a token ID and log probability for every completion token ({exc}); "
                                 "vLLM needs logprobs=true, return_tokens_as_token_ids=true and return_token_ids=true") from None
        return ModelResponse(content, input_tokens, output_tokens, "provider", actual_model,
                             completion_token_ids=token_ids, completion_logprobs=logprobs,
                             finish_reason=finish if isinstance(finish, str) else None, prompt_token_digest=digest,
                             cached_input_tokens=cached if type(cached) is int and cached >= 0 else None,
                             reasoning=reasoning if isinstance(reasoning, str) and reasoning else None)

    def _send(self, request: urllib.request.Request) -> bytes:
        """One billed completion. Only a refusal without a completion is sent again, never a request
        whose response was lost: that one may have been billed and its usage is unknown."""
        for attempt in range(self.config.api_max_retries + 1):
            try:
                with self._opener.open(request, timeout=self.config.timeout_seconds) as response:
                    raw = response.read(8_000_001)
                if len(raw) > 8_000_000:
                    raise ModelError("Provider response exceeds the 8 MB response limit; usage unknown")
                return raw
            except urllib.error.HTTPError as exc:
                # Provider error bodies can echo keys or full prompts. Never persist them.
                exc.close()
                if exc.code not in REFUSED_STATUS or attempt == self.config.api_max_retries:
                    sent = f"sent {attempt + 1} times" if attempt else "request was not retried"
                    raise ModelError(f"Provider HTTP {exc.code}; {sent}; usage may be unknown") from None
                time.sleep(retry_delay(attempt, exc.headers.get("Retry-After") if exc.headers else None))
        raise AssertionError("unreachable")


class ScriptedModel:
    """Known actions used only to exercise file editing, budgets and graders offline.

    This class receives an explicit action script. It does not solve tasks, and its
    measurements must never be reported as LLM quality or SWE-bench performance.
    """

    name = "scripted-smoke-v1"

    def __init__(self, actions: list[dict[str, Any]], counter):
        self.actions = list(actions)
        self.counter = counter
        self.index = 0

    def complete(self, messages: list[dict[str, str]], max_output_tokens: int, *, purpose: str = "agent") -> ModelResponse:
        if purpose == "summary":
            text = "Offline fixture summary: inspect the source, preserve the issue requirements, verify the current revision before finishing."
        elif purpose == "reflection":
            text = "Offline fixture reflection: inspect the failed tool evidence and check the current source before retrying. This is not a verified repair."
        else:
            action = self.actions[self.index] if self.index < len(self.actions) else {"tool": "finish"}
            self.index += 1
            text = json.dumps(action, ensure_ascii=False)
        if self.counter.count(text) > max_output_tokens:
            # Simulate a genuinely truncated completion, not a free oversized action.
            while text and self.counter.count(text) > max_output_tokens:
                text = text[:-1]
        return ModelResponse(text, self.counter.messages(messages), self.counter.count(text), "scripted_estimate", self.name)


def single_action(text: str) -> str | None:
    """The one JSON action inside a reply that also holds prose, or None if there is none or more than one."""
    decoder, found, position = json.JSONDecoder(), [], 0
    while (start := text.find("{", position)) >= 0:
        try:
            value, position = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            position = start + 1
            continue
        if isinstance(value, dict) and isinstance(value.get("tool"), str) and value not in found:
            found.append(value)
    return json.dumps(found[0], ensure_ascii=False) if len(found) == 1 else None


def parse_action(text: str) -> dict[str, Any]:
    candidate = text.strip()
    if candidate.startswith("```") and candidate.endswith("```"):
        lines = candidate.splitlines()
        candidate = "\n".join(lines[1:-1]).strip()
    try:
        action = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ValueError("Return exactly one JSON object with a 'tool' field; no prose") from exc
    if not isinstance(action, dict) or not isinstance(action.get("tool"), str):
        raise ValueError("Action must be a JSON object with a string 'tool' field")
    allowed = {"list_files", "read_file", "search", "write_file", "edit_file", "replace_lines", "run", "public_test", "diff", "remember", "recall", "finish"}
    if action["tool"] not in allowed:
        raise ValueError("Unknown tool; allowed: " + ", ".join(sorted(allowed)))
    if action["tool"] == "public_test" and set(action) != {"tool"}:
        raise ValueError("public_test accepts no parameters; its command comes from the task manifest")
    string_fields = {
        "read_file": ("path",), "search": ("query",),
        "write_file": ("path", "content"), "run": ("command",),
        "edit_file": ("path", "old", "new"), "replace_lines": ("path", "new"),
        "remember": ("note", "source"), "recall": ("event_id",),
    }
    for field in string_fields.get(action["tool"], ()):
        if not isinstance(action.get(field), str):
            raise ValueError(f"{action['tool']} requires a string '{field}'")
    if action["tool"] in {"list_files", "search"} and "path" in action and not isinstance(action["path"], str):
        raise ValueError(f"{action['tool']} field 'path' must be a string")
    if action["tool"] == "replace_lines":
        for field in ("start_line", "end_line"):
            if type(action.get(field)) is not int:
                raise ValueError(f"replace_lines requires an integer '{field}'")
    integer_fields = {
        "read_file": ("start_line", "end_line"), "recall": ("offset", "limit"),
        "list_files": ("offset", "limit"), "search": ("offset", "limit"),
    }
    for field in integer_fields.get(action["tool"], ()):
        if field in action and type(action[field]) is not int:
            raise ValueError(f"{action['tool']} field '{field}' must be an integer")
    return action
