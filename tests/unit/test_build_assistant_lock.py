"""Bob's technical lock in the daemon, the agent client and the chat node."""

from __future__ import annotations

import json
import logging
import sys
import threading
import types
from pathlib import Path
from unittest.mock import MagicMock
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
import yaml

from pib_hermes_config import profile_dir_for
from pib_hermes_config.build_assistant import BOB_ID
from public_api_client import hermes_agent_client, hermes_daemon

from test_chat_hermes_routing import chat_module, chat_node  # noqa: F401


class FakeAgent:
    """Stands in for Hermes' AIAgent; ``leak`` is what it offers as tools."""

    leak: list = []
    answer = "s1"
    built: list = []

    def __init__(self, **kwargs):
        self.tools = list(self.leak)
        self.kwargs = kwargs
        FakeAgent.built.append(self)

    def run_conversation(self, user_message):
        return {"final_response": self.answer}


@pytest.fixture()
def bob_profile(monkeypatch):
    profile = Path(profile_dir_for(BOB_ID))
    profile.mkdir(parents=True)
    (profile / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "model": "qwen-fast",
                "provider": "custom",
                "providers": {"custom": {"base_url": "http://127.0.0.1:11434/v1"}},
            }
        )
    )
    FakeAgent.leak, FakeAgent.answer, FakeAgent.built = [], "s1", []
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
    assert hermes_daemon.classify_for_bob("q", CHOICES) == "s1"
    assert hermes_daemon.classify_for_bob("q", CHOICES) == "s1"
    assert len(FakeAgent.built) == 2
    agent = FakeAgent.built[0]
    assert agent.kwargs["enabled_toolsets"] == []
    assert agent.kwargs["session_db"] is None and agent.kwargs["skip_memory"]
    with pytest.raises(hermes_daemon.BobRefused):
        agent._execute_tool_calls("move_motor")
    FakeAgent.answer = "run_program"
    assert hermes_daemon.classify_for_bob("q", CHOICES) is None


@pytest.mark.parametrize("case", ["tools", "external"])
def test_unproven_policy_is_refused(bob_profile, case):
    if case == "tools":
        FakeAgent.leak = [{"name": "move_motor"}]
    else:
        config = bob_profile / "config.yaml"
        config.write_text(config.read_text().replace("127.0.0.1", "example.com"))
    with pytest.raises(hermes_daemon.BobRefused):
        hermes_daemon.check_bob_policy()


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


def test_daemon_turn_endpoint_refuses_bob_without_dispatch():
    server = hermes_daemon.create_server(host="127.0.0.1", port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        body = {"text": "move", "chat_id": "c", "personality_id": BOB_ID}
        request = Request(
            f"http://127.0.0.1:{server.server_address[1]}/turn",
            data=json.dumps(body).encode(),
            method="POST",
        )
        with pytest.raises(HTTPError) as refused:
            urlopen(request, timeout=5)
        assert refused.value.code == 500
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
    personality = MagicMock(personality_id=BOB_ID)
    monkeypatch.setattr(
        client, "get_personality_from_chat", lambda _id: (True, personality)
    )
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
    stored = chat_node.create_chat_message.call_args_list[-1].args
    assert stored[1] == (reply or "Bob ist gerade nicht verfügbar.")
    goal.succeed.assert_called_once()
