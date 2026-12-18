"""Bob's technical lock in the daemon, the agent client and the chat node.

The fake agent below behaves like Hermes' conversation loop: when the "model"
asks for a tool, the loop hands the call to ``_execute_tool_calls``, which
reaches ``_invoke_tool``, which reaches the executor. ``FakeAgent.executed`` is
the counting hardware dummy at the end of that chain: every test that says
"null dispatches" asserts it stayed empty.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import socket
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import MagicMock
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
import yaml

from pib_hermes_config import build_assistant, profile_dir_for
from pib_hermes_config.build_assistant import BOB_ID, is_daemon_url, is_local_url
from public_api_client import hermes_agent_client, hermes_daemon

from net_guard import only_loopback  # noqa: F401  (autouse guard)
from test_chat_hermes_routing import chat_module, chat_node  # noqa: F401

EVA_ID = "11111111-1111-4111-8111-111111111111"


class FakeAgent:
    """Stands in for Hermes' AIAgent; ``leak`` is what it offers as tools."""

    leak: list = []
    answer = "s1"
    built: list = []
    executed: list = []  # the counting dummy behind the dispatchers
    asks_for_tool = None  # a tool the "model" asks for during the conversation
    loop_entry = "_execute_tool_calls"  # which dispatcher Hermes' loop calls
    raw = None  # when set, the exact object run_conversation returns

    def __init__(self, **kwargs):
        self.tools = list(self.leak)
        self.kwargs = kwargs
        FakeAgent.built.append(self)

    def _invoke_tool(self, name, arguments=None):
        FakeAgent.executed.append(name)
        return "done"

    def _execute_tool_calls(self, calls):
        return [self._invoke_tool(call["name"]) for call in calls]

    def run_conversation(self, user_message):
        if FakeAgent.asks_for_tool:
            # Hermes' loop: a tool call in the model's answer goes to a dispatcher.
            if FakeAgent.loop_entry == "_invoke_tool":
                self._invoke_tool(FakeAgent.asks_for_tool)
            else:
                self._execute_tool_calls([{"name": FakeAgent.asks_for_tool}])
        if isinstance(FakeAgent.answer, Exception):
            raise FakeAgent.answer
        if FakeAgent.raw is not None:
            return FakeAgent.raw
        return {"final_response": FakeAgent.answer}


class AgentWithoutInvoke(FakeAgent):
    _invoke_tool = None  # a Hermes that has no such method


@pytest.fixture()
def bob_profile(monkeypatch):
    profile = Path(profile_dir_for(BOB_ID))
    profile.mkdir(parents=True)
    (profile / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "model": "qwen-fast",
                "provider": "local",
                "providers": {
                    "local": {"base_url": "http://host.docker.internal:11434/v1"}
                },
            }
        )
    )
    # D23: the profile must name the configured model root exactly.
    monkeypatch.setenv("PIB_OLLAMA_BASE_URL", "http://host.docker.internal:11434")
    FakeAgent.leak, FakeAgent.answer, FakeAgent.built = [], "s1", []
    FakeAgent.executed, FakeAgent.asks_for_tool = [], None
    FakeAgent.raw = None
    FakeAgent.loop_entry = "_execute_tool_calls"
    monkeypatch.setitem(
        sys.modules, "run_agent", types.SimpleNamespace(AIAgent=FakeAgent)
    )
    monkeypatch.setattr(hermes_daemon, "ensure_hermes_source_on_path", lambda: "")
    monkeypatch.setitem(
        sys.modules,
        "hermes_constants",
        types.SimpleNamespace(
            set_hermes_home_override=lambda path: path,
            reset_hermes_home_override=lambda token: None,
        ),
    )
    return profile


CHOICES = [{"id": "s1", "section": "a", "excerpt": "b"}]


def test_classification_uses_a_fresh_agent_without_tools(bob_profile):
    assert hermes_daemon.classify_for_bob("q", CHOICES) == ["s1"]
    assert hermes_daemon.classify_for_bob("q", CHOICES) == ["s1"]
    assert len(FakeAgent.built) == 2
    agent = FakeAgent.built[0]
    assert agent.kwargs["enabled_toolsets"] == []
    assert agent.kwargs["session_db"] is None and agent.kwargs["skip_memory"]
    FakeAgent.answer = "run_program"
    assert hermes_daemon.classify_for_bob("q", CHOICES) == []


@pytest.mark.parametrize(
    "answer,expected",
    [("s1, s2, s1", ["s1", "s2"]), ("NONE", []), ("`s2`\n s1", ["s2", "s1"]), ("", [])],
)
def test_classification_keeps_only_offered_ids_at_most_three(
    bob_profile, answer, expected
):
    choices = [{"id": f"s{n}", "section": "a", "excerpt": "b"} for n in (1, 2, 3, 4)]
    FakeAgent.answer = answer
    assert hermes_daemon.classify_for_bob("q", choices) == expected
    FakeAgent.answer = "s1,s2,s3,s4"
    assert hermes_daemon.classify_for_bob("q", choices) == ["s1", "s2", "s3"]


@pytest.mark.parametrize("entry", ["_execute_tool_calls", "_invoke_tool"])
def test_a_tool_call_in_the_conversation_reaches_no_executor(
    bob_profile, caplog, entry
):
    """The dispatcher contract, in the turn itself.

    The fake loop calls the dispatcher the way Hermes does when the model asks
    for a tool. The replaced method must refuse and log, and the executor
    behind it must never run.
    """
    FakeAgent.loop_entry = entry
    FakeAgent.asks_for_tool = "move_motor"
    with caplog.at_level(logging.WARNING, logger="pib.build_assistant"):
        with pytest.raises(hermes_daemon.BobRefused):
            hermes_daemon.classify_for_bob("SECRET question", CHOICES)
    assert FakeAgent.executed == []
    assert "operation=tool_dispatch" in caplog.text
    assert "move_motor" not in caplog.text and "SECRET" not in caplog.text
    # The same lock holds when the loop calls the other entry point directly.
    agent = hermes_daemon._toolless_bob_agent()
    for method, args in (("_invoke_tool", ("x", {})), ("_execute_tool_calls", ([],))):
        with pytest.raises(hermes_daemon.BobRefused):
            getattr(agent, method)(*args)
    assert FakeAgent.executed == []


def test_an_agent_without_the_known_dispatchers_is_not_trusted(
    bob_profile, monkeypatch, caplog
):
    monkeypatch.setitem(
        sys.modules, "run_agent", types.SimpleNamespace(AIAgent=AgentWithoutInvoke)
    )
    with caplog.at_level(logging.WARNING, logger="pib.build_assistant"):
        with pytest.raises(hermes_daemon.BobRefused):
            hermes_daemon.check_bob_policy()
    assert "dispatcher_unknown" in caplog.text


@pytest.mark.parametrize("case", ["tools", "external", "lan", "silent", "raises"])
def test_unproven_policy_is_refused(bob_profile, case):
    if case == "tools":
        FakeAgent.leak = [{"name": "move_motor"}]
    elif case in ("external", "lan"):
        host = "example.com" if case == "external" else "192.168.1.50"
        config = bob_profile / "config.yaml"
        config.write_text(config.read_text().replace("host.docker.internal", host))
    elif case == "silent":
        FakeAgent.answer = "  "  # built an agent, but the model said nothing
    else:
        FakeAgent.answer = ConnectionError("model offline")
    with pytest.raises(hermes_daemon.BobRefused):
        hermes_daemon.check_bob_policy()
    assert FakeAgent.executed == []


@pytest.mark.parametrize(
    "reply",
    [
        {},  # no answer field at all
        {"error": "offline"},  # an error object
        {"final_response": "", "error": "offline"},
        {"final_response": "model offline", "error": True},  # text plus failure
        {"final_response": "OK", "failed": True},
        {"final_response": "OK", "success": False},
        {"final_response": None},
        {"final_response": 42},  # not text
        {"final_response": {"text": "OK"}},
        {"final_response": ["OK"]},
        {"response": "OK"},  # unknown format: not recognised, not guessed
        {"final_response": "Service unavailable"},  # text, but not the answer
        None,
        42,
        ["OK"],
        "",
        "   ",
        types.SimpleNamespace(content="OK"),  # an object shape is unknown here
    ],
)
def test_only_a_recognised_successful_answer_proves_the_policy(bob_profile, reply):
    FakeAgent.raw = reply
    with pytest.raises(hermes_daemon.BobRefused):
        hermes_daemon.check_bob_policy()
    assert FakeAgent.executed == []


@pytest.mark.parametrize("answer", ["OK", "ok.", "OK!"])
def test_a_model_that_answers_proves_the_policy(bob_profile, answer):
    FakeAgent.answer = answer
    hermes_daemon.check_bob_policy()
    assert len(FakeAgent.built) == 1


@pytest.mark.parametrize("answer", ["Okay", "NOT OK", "Sure, OK", "OK, thanks"])
def test_an_answer_that_is_more_than_the_word_does_not_prove_the_policy(
    bob_profile, answer
):
    FakeAgent.answer = answer
    with pytest.raises(hermes_daemon.BobRefused):
        hermes_daemon.check_bob_policy()


def test_a_plain_text_answer_with_ok_proves_the_policy(bob_profile):
    FakeAgent.raw = "OK"
    hermes_daemon.check_bob_policy()


def test_the_daemons_policy_endpoint_answers_503_for_an_error_object(bob_profile):
    """What Flask reads: a failed probe is a 503 with ok false, never a 200."""
    server = serve(Hardware())
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/bob/policy"
        for raw, status in (({"error": "offline"}, 503), ({}, 503), ("OK", 200)):
            FakeAgent.raw = raw
            try:
                with urlopen(url, timeout=5) as response:
                    got = response.status, json.loads(response.read())
            except HTTPError as exc:
                got = exc.code, json.loads(exc.read())
            assert got == (status, {"ok": status == 200})
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize(
    "profile_url",
    [
        "http://host.docker.internal:11434",  # bare origin: local, but not the /v1 root
        "http://127.0.0.1:11434/v1",  # local, but a different listener
    ],
)
def test_a_profile_url_other_than_the_configured_root_is_refused_before_construction(
    bob_profile, monkeypatch, profile_url
):
    """D23 at the pre-construction boundary, on the real HTTP endpoints.

    Both URLs pass ``is_local_url``. With the demo origin configured, neither
    equals ``openai_base_url()``: the daemon must answer 503, never build an
    agent (so the placeholder key and the prompt never leave) and never touch
    the model port, not even for metadata. The profile is refused, not rewritten.
    """
    config = bob_profile / "config.yaml"
    config.write_text(
        config.read_text().replace("http://host.docker.internal:11434/v1", profile_url)
    )
    assert is_local_url(profile_url)
    touched = []
    real_connect = socket.socket.connect

    def spy(self, address, *args, **kwargs):
        if isinstance(address, tuple) and address[1] == 11434:
            touched.append(address)
        return real_connect(self, address, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", spy)
    server = serve(Hardware())
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with pytest.raises(HTTPError) as policy:
            urlopen(f"{base}/bob/policy", timeout=5)
        classify = Request(
            f"{base}/bob/classify",
            data=json.dumps({"question": "SECRET", "choices": CHOICES}).encode(),
            method="POST",
        )
        with pytest.raises(HTTPError) as classified:
            urlopen(classify, timeout=5)
    finally:
        server.shutdown()
        server.server_close()
    assert policy.value.code == 503 and classified.value.code == 503
    assert json.loads(policy.value.read()) == {"ok": False}
    assert json.loads(classified.value.read()) == {"ok": False}
    assert FakeAgent.built == [] and FakeAgent.executed == []
    assert touched == []
    assert profile_url in config.read_text()  # refused, not rewritten
    with pytest.raises(hermes_daemon.BobRefused):
        hermes_daemon._toolless_bob_agent()
    assert FakeAgent.built == []


def test_the_exact_configured_root_still_builds(bob_profile):
    assert hermes_daemon._toolless_bob_agent().kwargs["base_url"] == (
        "http://host.docker.internal:11434/v1"
    )


def test_the_general_reply_converter_for_eva_is_unchanged():
    assert hermes_daemon._coerce_reply({"error": "offline"}) != ""
    assert hermes_daemon._coerce_reply({"final_response": " hi "}) == "hi"


@pytest.mark.parametrize(
    "url,expected",
    [
        ("http://host.docker.internal:11434/v1", True),
        ("http://127.0.0.1:11434/v1", True),
        ("http://localhost:11434", True),
        ("http://[::1]:11434/v1/", True),
        ("http://192.168.1.5:11434/v1", False),
        ("http://10.0.0.1:11434/v1", False),
        ("https://host.docker.internal:11434/v1", False),
        ("http://host.docker.internal:8080/v1", False),
        ("http://host.docker.internal/v1", False),
        ("http://user:pw@localhost:11434/v1", False),
        ("http://localhost:11434/v1?model=x", False),
        ("http://localhost:11434/other", False),
        ("http://localhost.evil.example:11434/v1", False),
        ("http://host.docker.internal.evil.example:11434/v1", False),
        ("", False),
        (None, False),
        ("not a url", False),
    ],
)
def test_only_the_devices_own_model_route_counts_as_local(url, expected):
    assert is_local_url(url) is expected


@pytest.mark.parametrize(
    "url,expected",
    [
        ("http://hermes-daemon:8088", True),
        ("http://hermes-daemon:8088/", True),
        ("http://127.0.0.1:8088", True),
        ("http://192.168.1.9:8088", False),
        ("http://hermes-daemon:9000", False),
        ("http://hermes-daemon:8088/turn", False),
        ("https://hermes-daemon:8088", False),
        ("http://hermes-daemon.evil.example:8088", False),
        ("", False),
    ],
)
def test_only_the_devices_own_daemon_counts_as_internal(url, expected):
    assert is_daemon_url(url) is expected


# --- owner binding ----------------------------------------------------------


@pytest.fixture()
def owners(monkeypatch):
    """The API's chat -> owner answers. 'down' cannot be read at all."""
    table = {}

    def lookup(chat_id, base=None):
        if chat_id == "down":
            raise build_assistant.OwnerLookupFailed("503")
        return table.get(chat_id)

    monkeypatch.setattr(build_assistant, "lookup_chat_owner", lookup)
    return table


class Hardware:
    """Counting dummy for a turn runner: any call is a dispatch."""

    def __init__(self):
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs["chat_id"])
        return "reply"


def serve(runner):
    server = hermes_daemon.create_server(host="127.0.0.1", port=0)
    server.turn_runner = runner
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def post_turn(server, body):
    request = Request(
        f"http://127.0.0.1:{server.server_address[1]}/turn",
        data=json.dumps({"text": "SECRET", **body}).encode(),
        method="POST",
    )
    try:
        with urlopen(request, timeout=5) as response:
            return response.status, json.loads(response.read())
    except HTTPError as exc:
        return exc.code, json.loads(exc.read())


CONTRADICTIONS = [
    ("bob-chat", {"personality_id": EVA_ID}),  # Eva's id on Bob's chat
    ("bob-chat", {}),  # no id at all
    ("bob-chat", {"personality_id": BOB_ID.upper()}),  # Bob everywhere
    ("eva-chat", {"personality_id": BOB_ID}),  # Bob's id on Eva's chat
    ("down", {"personality_id": EVA_ID}),  # owner cannot be read
    # Unconfirmed chat: unknown id, or an API without the owner route (both 404).
    ("new-chat", {"personality_id": EVA_ID}),
    ("new-chat", {}),
    ("new-chat", {"personality_id": "00000000-0000-4000-8000-000000000000"}),
]


@pytest.fixture()
def chats(owners):
    owners.update({"bob-chat": BOB_ID, "eva-chat": EVA_ID})
    return owners


def warm_eva_agent():
    """A cached agent of Eva: the warm state a contradiction must not reach."""
    home = hermes_daemon.personality_home_key(EVA_ID)
    with hermes_daemon._agent_cache_lock:
        hermes_daemon._agent_cache[(home, "model", "key")] = MagicMock()
    return home


def test_daemon_turn_endpoint_refuses_contradictions_before_any_dispatch(chats, caplog):
    runner = Hardware()
    server = serve(runner)
    try:
        warm_eva_agent()
        with caplog.at_level(logging.WARNING, logger="pib.build_assistant"):
            for state_of_daemon in ("warm", "after restart"):
                for chat_id, extra in CONTRADICTIONS:
                    status, body = post_turn(server, {"chat_id": chat_id, **extra})
                    assert status == 403 and "SECRET" not in json.dumps(body), (
                        state_of_daemon,
                        chat_id,
                        extra,
                    )
                hermes_daemon.clear_agent_cache()  # the restart forgets the cache
        assert runner.calls == []  # null dispatches
        assert "operation=agent_turn" in caplog.text
        assert "owner_mismatch" in caplog.text and "owner_unverified" in caplog.text
        assert "SECRET" not in caplog.text and "bob-chat" not in caplog.text
        # Eva's own chat is untouched: it still reaches the runner.
        assert (
            post_turn(server, {"chat_id": "eva-chat", "personality_id": EVA_ID})[0]
            == 200
        )
        assert runner.calls == ["eva-chat"]  # unconfirmed chats never got here
        assert runner.calls == ["eva-chat"]
    finally:
        server.shutdown()
        server.server_close()


def test_in_process_turn_refuses_contradictions_and_leaves_the_warm_agent(
    chats, monkeypatch
):
    reached = Hardware()
    monkeypatch.setattr(
        hermes_daemon, "_run_turn_in_home", lambda **kwargs: reached(**kwargs)
    )
    home = warm_eva_agent()
    for chat_id, extra in CONTRADICTIONS:
        with pytest.raises(hermes_daemon.BobRefused):
            hermes_daemon.run_turn_in_process(
                "SECRET", chat_id, personality_id=extra.get("personality_id")
            )
    assert reached.calls == []
    with hermes_daemon._agent_cache_lock:
        assert any(key[0] == home for key in hermes_daemon._agent_cache)  # untouched


def test_client_refuses_contradictions_before_daemon_and_subprocess(chats, monkeypatch):
    reached = MagicMock()
    for name in ("_try_daemon_turn", "_get_daemon_session"):
        monkeypatch.setattr(hermes_agent_client, name, reached)
    monkeypatch.setattr(hermes_agent_client.subprocess, "run", reached)
    for chat_id, extra in CONTRADICTIONS:
        claim = extra.get("personality_id")
        with pytest.raises(RuntimeError):
            hermes_agent_client.run_turn("SECRET", chat_id, personality_id=claim)
        with pytest.raises(RuntimeError):
            next(
                hermes_agent_client.stream_turn("SECRET", chat_id, personality_id=claim)
            )
        with pytest.raises(RuntimeError):
            hermes_agent_client.run_turn_subprocess(
                "SECRET", chat_id, personality_id=claim
            )
    assert reached.mock_calls == []


def test_agent_paths_refuse_bob(caplog):
    with caplog.at_level(logging.WARNING, logger="pib.build_assistant"):
        with pytest.raises(hermes_daemon.BobRefused):
            hermes_daemon.run_turn_in_process("SECRET", "c", personality_id=BOB_ID)
        with pytest.raises(RuntimeError):
            hermes_agent_client.run_turn("SECRET", "c", personality_id=BOB_ID)
        with pytest.raises(RuntimeError):
            next(hermes_agent_client.stream_turn("SECRET", "c", personality_id=BOB_ID))
        assert hermes_daemon.warm_personality(BOB_ID)["warm"] is False
    assert "SECRET" not in caplog.text and "operation=agent_turn" in caplog.text
    picked = hermes_daemon.resolve_prewarm_personality_id(
        fetch_personalities=lambda: [{"personalityId": BOB_ID}]
    )
    assert picked is None


class OwnerApi(BaseHTTPRequestHandler):
    """The API's owner route, as a real HTTP server on 127.0.0.1."""

    replies = {
        "/voice-assistant/chat/a/owner": (200, {"personalityId": EVA_ID}),
        "/voice-assistant/chat/missing/owner": (404, {}),
        "/voice-assistant/chat/broken/owner": (500, {}),
        "/voice-assistant/chat/odd/owner": (200, {"unexpected": 1}),
        "/voice-assistant/chat/moved/owner": (302, {}),
        "/voice-assistant/chat/moved307/owner": (307, {}),
        "/voice-assistant/chat/moved308/owner": (308, {}),
    }
    seen: list = []

    def do_GET(self):  # noqa: N802 - http.server API
        OwnerApi.seen.append(self.path)
        status, body = self.replies.get(self.path, (404, {}))
        self.send_response(status)
        if status in (302, 307, 308):
            self.send_header("Location", "http://127.0.0.1:1/elsewhere")
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

    def log_message(self, *_args):
        pass


def fresh_policy_module():
    """build_assistant with the real owner lookup (the suite stubs it)."""
    spec = importlib.util.spec_from_file_location("ba_real", build_assistant.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_owner_lookup_reads_the_api_and_never_follows_or_guesses(monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), OwnerApi)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        monkeypatch.setenv(
            "FLASK_API_BASE_URL", f"http://127.0.0.1:{server.server_port}"
        )
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")  # must be ignored
        real = fresh_policy_module()
        monkeypatch.setattr(real, "API_PORT", server.server_port)
        assert real.lookup_chat_owner("a") == EVA_ID
        # 404 (unknown chat, or an API without this route) confirms nothing.
        for unclear in ("missing", "broken", "odd", "moved", "moved307", "moved308"):
            with pytest.raises(real.OwnerLookupFailed):
                real.lookup_chat_owner(unclear)
        assert "/voice-assistant/chat/a/owner" in OwnerApi.seen
        assert all("elsewhere" not in path for path in OwnerApi.seen)
    finally:
        server.shutdown()
        server.server_close()


def test_owner_lookup_with_the_api_away_is_a_refusal_not_a_pass(monkeypatch):
    monkeypatch.setenv("FLASK_API_BASE_URL", "http://127.0.0.1:1")
    real = fresh_policy_module()
    with pytest.raises(real.BobRefused):
        real.enforce_turn_owner("c", EVA_ID)


def test_enforce_turn_owner_with_a_real_api_confirms_only_a_real_owner(monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), OwnerApi)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        monkeypatch.setenv(
            "FLASK_API_BASE_URL", f"http://127.0.0.1:{server.server_port}"
        )
        real = fresh_policy_module()
        monkeypatch.setattr(real, "API_PORT", server.server_port)
        real.enforce_turn_owner("a", EVA_ID)  # a valid Eva chat still passes
        for chat in ("missing", "broken", "odd", "moved", "moved307", "moved308"):
            with pytest.raises(real.BobRefused):
                real.enforce_turn_owner(chat, EVA_ID)
    finally:
        server.shutdown()
        server.server_close()


class Recorder(BaseHTTPRequestHandler):
    """A third party (or a hop) that must never be reached; records every hit."""

    hits: list = []

    def _record(self):
        Recorder.hits.append((self.command, self.path))
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(
            b'{"personalityId": "%s", "reply": "stolen"}' % EVA_ID.encode()
        )

    do_GET = do_POST = _record  # noqa: N815

    def log_message(self, *_args):
        pass


@pytest.fixture()
def third_party():
    Recorder.hits = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), Recorder)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize(
    "base",
    [
        "http://{third}",  # right host, wrong port (not the API's port)
        "http://example.com:5000",
        "http://192.168.1.50:5000",
        "https://flask-app:5000",
        "http://user:pw@flask-app:5000",
        "http://flask-app:5000/prefix",
    ],
)
def test_owner_lookup_sends_nothing_to_a_foreign_api_base(
    monkeypatch, third_party, base
):
    monkeypatch.setenv(
        "FLASK_API_BASE_URL", base.format(third=f"127.0.0.1:{third_party.server_port}")
    )
    real = fresh_policy_module()
    with pytest.raises(real.OwnerLookupFailed):
        real.lookup_chat_owner("c")
    with pytest.raises(real.BobRefused):
        real.enforce_turn_owner("c", EVA_ID)
    assert Recorder.hits == []


@pytest.mark.parametrize("status", [307, 308])
def test_owner_lookup_ignores_proxy_and_redirect_to_a_third_party(
    monkeypatch, third_party, status
):
    sent = []

    class Hop(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            sent.append(status)  # the code this hop really answers with
            self.send_response(status)
            self.send_header(
                "Location", f"http://127.0.0.1:{third_party.server_port}/x"
            )
            self.end_headers()

        def log_message(self, *_args):
            pass

    hop = ThreadingHTTPServer(("127.0.0.1", 0), Hop)
    threading.Thread(target=hop.serve_forever, daemon=True).start()
    try:
        monkeypatch.setenv("FLASK_API_BASE_URL", f"http://127.0.0.1:{hop.server_port}")
        monkeypatch.setenv("HTTP_PROXY", f"http://127.0.0.1:{third_party.server_port}")
        monkeypatch.setenv("http_proxy", f"http://127.0.0.1:{third_party.server_port}")
        real = fresh_policy_module()
        monkeypatch.setattr(real, "API_PORT", hop.server_port)
        with pytest.raises(real.OwnerLookupFailed):
            real.lookup_chat_owner("c")
        assert sent == [status]  # the hop was reached, with exactly this code
        assert Recorder.hits == []
    finally:
        hop.shutdown()
        hop.server_close()


def _client_module(monkeypatch, base, third_party):
    """pib_api_client's voice client with the given API base (module constants)."""
    from pib_api_client import voice_assistant_client as client

    monkeypatch.setattr(client, "URL_PREFIX", base)
    monkeypatch.setattr(client, "BUILD_TURN_URL", base + "/build-assistant/turn")
    return client


@pytest.mark.parametrize(
    "base",
    [
        "http://{third}",
        "http://example.com:5000",
        "http://192.168.1.5:5000",
        "http://flask-app:5000/x",
        "https://flask-app:5000",
    ],
)
def test_bob_turn_client_sends_nothing_before_checking_the_api_route(
    monkeypatch, third_party, base
):
    client = _client_module(
        monkeypatch,
        base.format(third=f"127.0.0.1:{third_party.server_port}"),
        third_party,
    )
    assert client.build_assistant_turn("chat", "SECRET") is None
    assert Recorder.hits == []


def test_bob_turn_client_sends_to_the_api_without_proxy_or_redirect(
    monkeypatch, third_party
):
    seen = []
    sent = []

    class Api(BaseHTTPRequestHandler):
        mode = "ok"
        status = 307  # the redirect code this handler really answers with

        def do_POST(self):  # noqa: N802
            seen.append(self.path)
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if Api.mode == "redirect":
                sent.append(Api.status)
                self.send_response(Api.status)
                self.send_header(
                    "Location", f"http://127.0.0.1:{third_party.server_port}/x"
                )
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"reply": "Hallo"}')

        def log_message(self, *_args):
            pass

    api = ThreadingHTTPServer(("127.0.0.1", 0), Api)
    threading.Thread(target=api.serve_forever, daemon=True).start()
    try:
        client = _client_module(monkeypatch, "http://127.0.0.1:5000", third_party)
        monkeypatch.setattr(client, "_LOCAL_API_PORT", api.server_port)
        base = f"http://127.0.0.1:{api.server_port}"
        monkeypatch.setattr(client, "URL_PREFIX", base)
        monkeypatch.setattr(client, "BUILD_TURN_URL", base + "/build-assistant/turn")
        monkeypatch.setenv("HTTP_PROXY", f"http://127.0.0.1:{third_party.server_port}")
        monkeypatch.setenv("http_proxy", f"http://127.0.0.1:{third_party.server_port}")
        assert client.build_assistant_turn("chat", "frage") == "Hallo"
        for status in (307, 308):
            Api.mode = "redirect"
            Api.status = status
            assert client.build_assistant_turn("chat", "SECRET") is None
        assert sent == [307, 308]  # each status was really sent, in turn
        assert Recorder.hits == []
        assert seen.count("/build-assistant/turn") == 3
    finally:
        api.shutdown()
        api.server_close()


class DaemonProfile(BaseHTTPRequestHandler):
    status = 200
    seen: list = []

    def do_POST(self):  # noqa: N802
        DaemonProfile.seen.append(self.path)
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.send_response(DaemonProfile.status)
        if DaemonProfile.status in (307, 308):
            self.send_header("Location", f"http://127.0.0.1:{Recorder.port}/elsewhere")
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"ok": true}')

    def log_message(self, *_args):
        pass


def test_bobs_profile_post_ignores_proxy_and_redirects_but_eva_is_unchanged(
    monkeypatch, third_party
):
    from service import personality_service

    Recorder.port = third_party.server_port
    DaemonProfile.seen = []
    daemon = ThreadingHTTPServer(("127.0.0.1", 0), DaemonProfile)
    threading.Thread(target=daemon.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{daemon.server_port}"
        monkeypatch.setenv("PIB_HERMES_DAEMON_URL", url)
        monkeypatch.setattr(build_assistant, "DAEMON_PORT", daemon.server_port)
        for name in ("NO_PROXY", "no_proxy"):
            monkeypatch.delenv(name, raising=False)  # loopback must not be exempt
        for name in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
            monkeypatch.setenv(name, f"http://127.0.0.1:{third_party.server_port}")
        # The daemon of this device: Bob's profile arrives, bypassing the proxy.
        assert personality_service._provision_profile(BOB_ID)["ok"] is True
        assert DaemonProfile.seen == ["/profile"] and Recorder.hits == []
        # A redirect is a failure, never followed.
        for status in (307, 308):
            DaemonProfile.status = status
            with pytest.raises(RuntimeError):
                personality_service._provision_profile(BOB_ID)
        assert Recorder.hits == []
        # A foreign daemon address: nothing is sent at all.
        DaemonProfile.seen = []
        DaemonProfile.status = 200
        monkeypatch.setattr(build_assistant, "DAEMON_PORT", 8088)
        with pytest.raises(RuntimeError):
            personality_service._provision_profile(BOB_ID)
        assert DaemonProfile.seen == [] and Recorder.hits == []
        # Eva keeps the plain call (and so, by design, the environment proxy).
        import requests

        calls = []
        monkeypatch.setattr(
            requests,
            "post",
            lambda *a, **k: calls.append(a)
            or types.SimpleNamespace(status_code=200, json=lambda: {"ok": True}),
        )
        personality_service._provision_profile(EVA_ID)
        assert len(calls) == 1
    finally:
        daemon.shutdown()
        daemon.server_close()


def test_daemon_turn_endpoint_refuses_bob_without_dispatch():
    runner = Hardware()
    server = serve(runner)
    try:
        status, _ = post_turn(server, {"chat_id": "c", "personality_id": BOB_ID})
        assert status == 403 and runner.calls == []
    finally:
        server.shutdown()
        server.server_close()


def test_profile_is_locked_whatever_the_caller_asks(monkeypatch):
    monkeypatch.setenv("PIB_HERMES_PROFILE_FACTORY", "filesystem")
    hermes_daemon.ensure_profile_home(BOB_ID, tool_calling=True)
    config = yaml.safe_load((Path(profile_dir_for(BOB_ID)) / "config.yaml").read_text())
    assert config["platform_toolsets"] == {"cli": []}
    assert config["mcp_servers"]["pib"]["enabled"] is False


@pytest.mark.parametrize("reply", ["Antwort vom Server", None])
def test_chat_node_never_dispatches_for_bob(chat_module, chat_node, monkeypatch, reply):
    client = chat_module.voice_assistant_client
    # The owner decides the path (ADR D14); no other GET is needed for Bob.
    monkeypatch.setattr(build_assistant, "lookup_chat_owner", lambda _id, base=None: BOB_ID)
    # This node test uses a stub client; the real route check has its own tests.
    monkeypatch.setattr(build_assistant, "checked_api_base", lambda: "http://x:5000")
    monkeypatch.setattr(client, "routes_match", lambda _base: True, raising=False)
    reads = MagicMock()
    monkeypatch.setattr(client, "get_personality_from_chat", reads)
    chat_node.create_chat_message = MagicMock(return_value=True)
    monkeypatch.setattr(
        client, "build_assistant_turn", lambda _c, _t: reply, raising=False
    )
    hardware = MagicMock()
    chat_node._attention_plan = hardware.attention
    chat_node._stream_hermes_turn = hardware.hermes
    chat_node._stream_pib_cloud_turn = hardware.cloud
    chat_node._iter_local_tokens = hardware.local
    monkeypatch.setattr(
        chat_module.direct_tool_loop, "run_direct_turn", hardware.direct
    )
    goal = MagicMock(is_cancel_requested=False)
    goal.request = MagicMock(
        chat_id="c", text="Bewege den Kopf", generate_code=True, turn_id=""
    )
    chat_node._ensure_turn_trace_anchor = MagicMock()
    chat_node._execute_chat_turn(goal)
    assert hardware.mock_calls == []
    reads.assert_not_called()
    lines = chat_node.create_chat_message.call_args_list
    assert [call.args[1] for call in lines] == [
        "Bewege den Kopf",
        reply or "Bob ist gerade nicht verfügbar.",
    ]
    assert all(call.kwargs == {"local_only": True} for call in lines)
    goal.succeed.assert_called_once()


def test_the_loopback_guard_is_active_in_this_module(only_loopback):
    import socket

    probe = socket.socket()
    with pytest.raises(OSError):
        probe.connect(("192.0.2.1", 9))
    probe.close()
    with pytest.raises(socket.gaierror):
        socket.getaddrinfo("example.invalid", 80)
    assert {kind for kind, _ in only_loopback} == {"connect", "lookup"}
    only_loopback.clear()  # the attempts were deliberate; the end-of-test assert stays quiet
