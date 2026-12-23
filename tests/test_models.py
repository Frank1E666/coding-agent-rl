import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from coding_agent_rl.models import ModelError, OpenAICompatibleModel, parse_action, retry_delay
from coding_agent_rl.schema import RunConfig


@pytest.fixture
def server():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.server.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            refused = self.server.refusals.pop(0) if self.server.refusals else None
            self.send_response(refused or self.server.status)
            self.send_header("Content-Type", "application/json")
            if refused:
                self.send_header("Retry-After", "7")
            self.end_headers()
            body = self.server.body
            self.wfile.write(body if isinstance(body, bytes) else json.dumps(body).encode())

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    httpd.requests = []
    httpd.refusals = []
    httpd.status = 200
    httpd.body = {"model": "version-pinned", "choices": [{"message": {"content": '{"tool":"finish"}'}}], "usage": {"prompt_tokens": 30, "completion_tokens": 6}}
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()
    thread.join()


def model(server):
    return OpenAICompatibleModel(RunConfig(model="requested-version", base_url=f"http://127.0.0.1:{server.server_port}/v1"))


def test_real_http_protocol_and_usage(server):
    response = model(server).complete([{"role": "user", "content": "test"}], 17)
    assert response.input_tokens == 30 and response.output_tokens == 6
    assert response.model == "version-pinned"
    assert server.requests[0]["max_tokens"] == 17
    assert server.requests[0]["stream"] is False


@pytest.mark.parametrize("thinking", [None, False, True])
def test_thinking_mode_is_explicit_and_does_not_replace_output_cap(server, thinking):
    config = RunConfig(model="requested-version", base_url=f"http://127.0.0.1:{server.server_port}/v1",
                       api_enable_thinking=thinking, api_max_tokens_field="max_completion_tokens")
    response = OpenAICompatibleModel(config).complete([{"role": "user", "content": "test"}], 17)
    body, = server.requests
    assert ("enable_thinking" in body) == (thinking is not None)
    if thinking is not None:
        assert body["enable_thinking"] is thinking
    assert body["max_completion_tokens"] == 17 and "max_tokens" not in body
    assert response.input_tokens == 30 and response.output_tokens == 6


@pytest.mark.parametrize("invalid", [0, 1, "false", []])
def test_invalid_thinking_mode_rejected_before_request(invalid):
    with pytest.raises(ValueError, match="api_enable_thinking"):
        RunConfig(api_enable_thinking=invalid).validate()


def test_missing_usage_is_not_free_inference(server):
    del server.body["usage"]
    with pytest.raises(ModelError, match="usage unknown"):
        model(server).complete([], 17)


def test_invalid_utf8_is_a_provider_error(server):
    server.body = b"\xff"
    with pytest.raises(ModelError, match="UnicodeDecodeError.*usage unknown"):
        model(server).complete([], 17)
    assert len(server.requests) == 1


@pytest.mark.parametrize("name", [None, 123, {}, ""])
def test_malformed_provider_model_name_is_rejected(server, name):
    server.body["model"] = name
    with pytest.raises(ModelError, match="string model name"):
        model(server).complete([], 17)


def test_absent_provider_model_name_uses_requested_version(server):
    del server.body["model"]
    assert model(server).complete([], 17).model == "requested-version"


def test_http_error_no_secret_echo_or_automatic_retry(server):
    server.status, server.body = 429, {"error": "secret-key-should-not-be-logged"}
    with pytest.raises(ModelError) as error:
        model(server).complete([], 17)
    assert "secret-key" not in str(error.value)
    assert len(server.requests) == 1


def patient(server, monkeypatch, retries):
    waits = []
    monkeypatch.setattr("coding_agent_rl.models.time.sleep", waits.append)
    config = RunConfig(model="requested-version", base_url=f"http://127.0.0.1:{server.server_port}/v1", api_max_retries=retries)
    return OpenAICompatibleModel(config), waits


def test_refused_requests_are_resent_after_the_stated_wait(server, monkeypatch):
    server.refusals = [429, 503]
    client, waits = patient(server, monkeypatch, 3)
    assert client.complete([], 17).output_tokens == 6
    assert len(server.requests) == 3 and waits == [7.0, 7.0]


def test_retries_are_bounded_and_reported(server, monkeypatch):
    server.refusals = [429, 429, 429]
    client, waits = patient(server, monkeypatch, 2)
    with pytest.raises(ModelError, match="HTTP 429; sent 3 times"):
        client.complete([], 17)
    assert len(server.requests) == 3 and len(waits) == 2


@pytest.mark.parametrize("failure", ["client error", "lost response"])
def test_a_request_that_may_have_been_billed_is_never_resent(server, monkeypatch, failure):
    if failure == "client error":
        server.status = 400
    else:
        server.body = b"{"
    client, waits = patient(server, monkeypatch, 5)
    with pytest.raises(ModelError):
        client.complete([], 17)
    assert len(server.requests) == 1 and not waits


def test_waits_grow_without_a_header_and_stay_under_a_minute():
    growing = [retry_delay(attempt, None) for attempt in range(12)]
    assert 1.5 <= growing[0] <= 2.5 and max(growing) == 60.0
    assert retry_delay(0, "3600") == 60.0 and retry_delay(0, "Wed, 21 Oct 2026 07:28:00 GMT") <= 2.5


@pytest.mark.parametrize("details,expected", [({"cached_tokens": 12}, 12), ({"cached_tokens": None}, None), (None, None), ("12", None)])
def test_cached_input_is_recorded_only_when_reported(server, details, expected):
    server.body["usage"]["prompt_tokens_details"] = details
    assert model(server).complete([], 17).cached_input_tokens == expected


@pytest.mark.parametrize("field", ["reasoning_content", "reasoning"])
def test_thinking_is_returned_under_either_name(server, field):
    server.body["choices"][0]["message"][field] = "because"
    assert model(server).complete([], 17).reasoning == "because"
    server.body["choices"][0]["message"][field] = ""
    assert model(server).complete([], 17).reasoning is None


def test_credential_url_rejected():
    with pytest.raises(ValueError, match="credentials"):
        OpenAICompatibleModel(RunConfig(model="x", base_url="https://name:secret@example.com/v1"))


@pytest.mark.parametrize("text", ['[]', '{"tool":"delete_everything"}', 'prose {"tool":"finish"}', '{"tool":1}'])
def test_invalid_action_rejected(text):
    with pytest.raises(ValueError):
        parse_action(text)


def test_fenced_json_is_supported():
    assert parse_action('```json\n{"tool":"finish"}\n```') == {"tool": "finish"}


@pytest.mark.parametrize("action", [
    {"tool": "run"},
    {"tool": "write_file", "path": "solution.py", "content": {}},
    {"tool": "read_file", "path": ["solution.py"]},
    {"tool": "read_file", "path": "solution.py", "start_line": None},
    {"tool": "recall", "event_id": "e0001", "limit": True},
    {"tool": "list_files", "path": None},
    {"tool": "list_files", "offset": False},
    {"tool": "search", "query": "def", "limit": "50"},
    {"tool": "search", "query": "def", "path": []},
])
def test_malformed_tool_arguments_are_action_errors(action):
    with pytest.raises(ValueError):
        parse_action(json.dumps(action))


def test_optional_integer_fields_can_be_omitted():
    action = {"tool": "read_file", "path": "solution.py"}
    assert parse_action(json.dumps(action)) == action


@pytest.mark.parametrize("action", [
    {"tool": "list_files", "path": "src", "offset": 100, "limit": 20},
    {"tool": "search", "query": "def", "path": "src/utils.py", "offset": 2, "limit": 5},
])
def test_scoped_paginated_query_arguments_are_preserved(action):
    assert parse_action(json.dumps(action)) == action
