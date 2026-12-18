"""Offline regression: Bob's keyless local client against the REAL hermes-agent 0.19.0 (task-15, ADR D14/D15/D23).

Pattern: nothing about the agent is mocked. The real daemon HTTP handlers, profile
reader, ``run_agent.AIAgent``, OpenAI SDK and transport run against an in-process
OpenAI-compatible Ollama double (``ollama_double.py``) on 127.0.0.1:11434, reached
under the approved hostname ``host.docker.internal`` through /etc/hosts. Run it with
``run.sh`` (see README.md); EXPECT=base shows the cold 503, EXPECT=head the fix.
Only the two failure-injection tests wrap the real class, they never replace it.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import socket
import sys
import tempfile
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
import yaml

EXPECT = os.environ["EXPECT"]  # "base" | "head"
REV_ROOT = os.environ["REV_ROOT"]
HOME = tempfile.mkdtemp(prefix="bob-synthetic-")
os.environ["HERMES_HOME"] = HOME  # synthetic state, no inherited profile
os.environ["PIB_HERMES_PROFILES_DIR"] = os.path.join(HOME, "profiles")
os.environ.pop("LOCAL_API_KEY", None)
# D23: the profile URL must equal the configured root, so name the demo origin.
os.environ["PIB_OLLAMA_BASE_URL"] = "http://host.docker.internal:11434"

sys.path.insert(0, os.path.dirname(__file__))
from ollama_double import OllamaDouble  # noqa: E402

from pib_hermes_config import profile_dir_for  # noqa: E402
from pib_hermes_config.build_assistant import BOB_ID  # noqa: E402
from public_api_client import hermes_daemon  # noqa: E402

GOOD = {"model": "qwen-fast", "provider": "local", "base": "http://host.docker.internal:11434/v1"}
CHOICES = [
    {"id": "sec-a", "section": "Kopf", "excerpt": "synthetic excerpt one"},
    {"id": "sec-b", "section": "Hals", "excerpt": "synthetic excerpt two"},
]
head_only = pytest.mark.skipif(EXPECT != "head", reason="fix is on head only")
VIOLATIONS: list = []


def write_profile(model=GOOD["model"], provider=GOOD["provider"], base=GOOD["base"]):
    """Write Bob's synthetic locked profile; ``base=None`` leaves the endpoint out."""
    directory = profile_dir_for(BOB_ID)
    os.makedirs(directory, exist_ok=True)
    entry = {"base_url": base} if base else {}
    with open(os.path.join(directory, "config.yaml"), "w", encoding="utf-8") as handle:
        yaml.safe_dump(
            {
                "model": model,
                "provider": provider,
                "providers": {provider: entry},
                "platform_toolsets": {"cli": []},
                "mcp_servers": {"pib": {"enabled": False}},
            },
            handle,
        )


@pytest.fixture(scope="session")
def double():
    # Record every connection and lookup that is not loopback or the approved name.
    real_connect, real_lookup = socket.socket.connect, socket.getaddrinfo

    def connect(self, address, *args, **kwargs):
        host = address[0] if isinstance(address, tuple) else None
        if self.family != socket.AF_UNIX and host not in ("127.0.0.1", "::1"):
            VIOLATIONS.append(("connect", host))
        return real_connect(self, address, *args, **kwargs)

    def lookup(host, *args, **kwargs):
        if host not in ("127.0.0.1", "localhost", "::1", "host.docker.internal"):
            VIOLATIONS.append(("lookup", host))
        return real_lookup(host, *args, **kwargs)

    socket.socket.connect, socket.getaddrinfo = connect, lookup
    server = OllamaDouble().start()
    yield server
    server.stop()
    socket.socket.connect, socket.getaddrinfo = real_connect, real_lookup


@pytest.fixture(scope="session")
def daemon(double):
    server = hermes_daemon.create_server(host="127.0.0.1", port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


@pytest.fixture(autouse=True)
def fresh_state(double):
    """Reset double, profile and probe-related state before every case."""
    double.reset()
    write_profile()
    hermes_daemon.clear_agent_cache()
    yield


def call(url, body=None):
    request = Request(url, method="POST" if body is not None else "GET")
    if body is not None:
        request.add_header("Content-Type", "application/json")
        request.data = json.dumps(body).encode()
    try:
        with urlopen(request, timeout=60) as response:
            return response.status, json.loads(response.read())
    except HTTPError as err:
        return err.code, json.loads(err.read() or b"{}")


def assert_nothing_selected(result):
    """Existing contract: classify answers 503, or 200 with no id; never model text."""
    assert result in ((503, {"ok": False}), (200, {"ok": True, "ids": []})), result


def classify(daemon):
    return call(daemon + "/bob/classify", {"question": "synthetic question", "choices": CHOICES})


def test_00_runtime_evidence(daemon):
    """Real package, real imported revision, no key, no network, synthetic home."""
    assert importlib.metadata.version("hermes-agent") == "0.19.0"
    source = hermes_daemon.__file__
    assert source.startswith(REV_ROOT), source
    digest = hashlib.sha256(open(source, "rb").read()).hexdigest()
    import run_agent  # noqa: PLC0415

    print(f"EVIDENCE revision={EXPECT} hermes-agent=0.19.0 daemon_sha256={digest}")
    print(f"EVIDENCE agent_class={run_agent.AIAgent.__module__}.{run_agent.AIAgent.__name__}")
    assert "LOCAL_API_KEY" not in os.environ
    assert os.path.realpath(profile_dir_for(BOB_ID)).startswith(HOME)


def test_01_cold_policy_and_classify(daemon, double):
    """Acceptance 2: the first request in the process, no cached probe."""
    status, body = call(daemon + "/bob/policy")
    if EXPECT == "base":
        assert (status, body) == (503, {"ok": False})
        assert double.requests == []  # refused before any traffic at all, even metadata
        # The reported cause, read from the real constructor without answering HTTP.
        with hermes_daemon.hermes_home_scope(profile_dir_for(BOB_ID)):
            with pytest.raises(Exception) as caught:
                hermes_daemon._toolless_bob_agent()
        assert "LOCAL_API_KEY" in str(caught.value)
        print("EVIDENCE base failure mentions LOCAL_API_KEY, model requests=0")
        assert classify(daemon) == (503, {"ok": False})
        return
    assert (status, body) == (200, {"ok": True})
    assert [r["kind"] for r in double.completions()] == ["probe"]
    # Hermes 0.19.0 also reads model metadata from the same approved endpoint.
    print("EVIDENCE head metadata paths:", sorted({r["path"] for r in double.requests if r["kind"] == "none"}))
    status, body = classify(daemon)
    assert (status, body) == (200, {"ok": True, "ids": ["sec-b"]})  # the id the double chose
    assert [r["kind"] for r in double.completions()] == ["probe", "classify"]
    for request in double.completions():
        assert request["model"] == "qwen-fast" and request["tools"] is False
        assert request["path"] == "/v1/chat/completions" and request["key"] == "placeholder"
    # Everything the double saw is a request to the approved local endpoint, by construction.
    assert VIOLATIONS == []
    print("EVIDENCE head cold policy 200, classify 200 ids=['sec-b'], completions=probe,classify, tools=False, key=placeholder, violations=0")


@head_only
@pytest.mark.parametrize(
    "profile",
    [
        {"provider": "openai"},
        {"model": "other-model"},
        {"base": None},
        {"base": "https://api.example.com/v1"},
        {"base": "http://example.com:11434/v1"},
        {"base": "http://host.docker.internal:80/v1"},
        {"base": "http://user:pw@host.docker.internal:11434/v1"},
    ],
    ids=["wrong-provider", "wrong-model", "missing-endpoint", "foreign-https", "foreign-host", "foreign-port", "credentials-in-url"],
)
def test_route_guard_refuses_before_construction(daemon, double, profile):
    write_profile(**profile)
    assert call(daemon + "/bob/policy") == (503, {"ok": False})
    assert classify(daemon) == (503, {"ok": False})
    assert double.completions() == [] and VIOLATIONS == []


@head_only
def test_dispatch_lock_failure_refuses(daemon, double, monkeypatch):
    monkeypatch.setattr(hermes_daemon, "_DISPATCHERS", ("_execute_tool_calls", "_no_such_dispatch"))
    assert call(daemon + "/bob/policy") == (503, {"ok": False})
    assert double.completions() == [] and VIOLATIONS == []


@head_only
def test_tool_list_not_empty_refuses(daemon, double, monkeypatch):
    import run_agent  # noqa: PLC0415

    class WithTool(run_agent.AIAgent):  # the real class, one tool smuggled in afterwards
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.tools = [{"type": "function", "function": {"name": "x"}}]

    monkeypatch.setattr(run_agent, "AIAgent", WithTool)
    assert call(daemon + "/bob/policy") == (503, {"ok": False})
    assert double.completions() == [] and VIOLATIONS == []


@head_only
def test_invalid_probe_answer_is_503_and_classification_not_trusted(daemon, double):
    double.mode = "not_ok"
    assert call(daemon + "/bob/policy") == (503, {"ok": False})
    assert [r["kind"] for r in double.completions()] == ["probe"]
    double.reset()
    assert call(daemon + "/bob/policy") == (200, {"ok": True})  # state does not stick


@head_only
def test_local_outage_fails_closed_without_leak(daemon, double):
    double.mode = "outage"
    assert call(daemon + "/bob/policy") == (503, {"ok": False})
    assert_nothing_selected(classify(daemon))
    assert all(r["model"] in ("qwen-fast", None) for r in double.requests)
    assert VIOLATIONS == []


@head_only
def test_redirect_off_route_is_not_followed_or_fails_closed(daemon, double):
    from http.server import BaseHTTPRequestHandler, HTTPServer

    hits: list = []

    class Trap(BaseHTTPRequestHandler):  # a "foreign" listener the redirect points at
        def do_POST(self):  # noqa: N802
            hits.append(self.path)
            self.send_response(200)
            self.end_headers()

        do_GET = do_POST

        def log_message(self, *_args):
            return

    trap = HTTPServer(("127.0.0.1", 0), Trap)
    threading.Thread(target=trap.serve_forever, daemon=True).start()
    try:
        double.mode, double.redirect_to = "redirect", f"http://127.0.0.1:{trap.server_address[1]}/v1/chat/completions"
        assert call(daemon + "/bob/policy") == (503, {"ok": False})
        assert_nothing_selected(classify(daemon))
        assert hits == [], "the off-route redirect target was contacted"
    finally:
        trap.shutdown()
        trap.server_close()
