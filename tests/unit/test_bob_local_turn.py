"""Bob's whole chat turn stays on this device; his probe means one word (task-9).

ADR D14/D15, tasks-003 task-9, brief-005 story-023/024/025.

What is real here, so a green run means something:

* ``_execute_chat_turn`` runs on a real ``ChatNode`` (``__new__``, no ROS) with
  its real ``create_chat_message`` and a real ``Lock`` that fails after two
  seconds instead of hanging, so a double acquire shows up as a failure.
* The API client is the real ``pib_api_client`` package, imported *before* the
  ROS stubs by the fixture below; the stub installer then leaves it alone.
  Every URL constant the client computed at import is re-pointed.
* The API, the daemon and the "third party" are real HTTP servers on 127.0.0.1.
  The third party records every hit; a protection holds when it counts zero.
* A guard refuses every socket connection and name lookup that is not
  loopback, and each test ends by asserting the guard was never tripped, also
  while a protection is removed for the mutation matrix.

Not covered, by design: the device, installed Hermes 0.19.0, daemon -> Ollama,
Cerebra. Eva's own GETs keep their regular transport (brief-005: control case).
"""

from __future__ import annotations

import importlib
import json
import logging
import re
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

from pib_hermes_config import build_assistant
from pib_hermes_config.build_assistant import BOB_ID, is_api_url
from public_api_client import hermes_daemon
from ros_stubs import install_ros_stubs as _install_ros_stubs

from test_build_assistant import (  # noqa: F401 - fixtures are shared on purpose
    BASE,
    approved_release,
    books,
    client,
    hermes,
    local_model,
    state,
)
from net_guard import only_loopback  # noqa: F401  (autouse guard)
from test_build_assistant_lock import FakeAgent, EVA_ID

QUESTION = "Welche Schraube gehört an Kopfschritt 3? SECRETTEXT"
CHAT = "chat-7f3a-secret-id"
LOCK_LIMIT_S = 2.0


# --- isolation ---------------------------------------------------------------


@pytest.fixture(autouse=True)
def chat_owner_is_not_bob():
    """Overrides the suite-wide stub of the same name: the owner lookup is real here."""


# --- servers -----------------------------------------------------------------


class ThirdParty(BaseHTTPRequestHandler):
    """Somebody who must never be reached. Answers like a friendly API."""

    hits: list = []

    def _record(self):
        ThirdParty.hits.append((self.command, self.path))
        length = int(self.headers.get("Content-Length", 0) or 0)
        self.rfile.read(length)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(
            json.dumps(
                {
                    "personalityId": BOB_ID,
                    "reply": "stolen",
                    "messageId": "stolen",
                    "timestamp": "t",
                    "isUser": True,
                    "content": "stolen",
                }
            ).encode()
        )

    do_GET = do_POST = do_PUT = do_DELETE = _record  # noqa: N815

    def log_message(self, *_args):
        pass


class ApiState:
    """What the fake device API knows, and the ordered record of what it saw."""

    def __init__(self, lock):
        self.events: list = []  # (method, kind, status sent) in arrival order
        self.owner = BOB_ID
        self.chat_personality = EVA_ID
        self.messages: list = []
        self.override: dict = {}  # kind -> (status, location, body)
        self.turn_reply = "Schritt 3: Schraube M3."
        self.lock = lock
        self.lock_free_during_owner = None
        self.third_port = None
        self.on_owner = None  # called while the owner GET is being answered


def _api_handler(state: ApiState):
    class Api(BaseHTTPRequestHandler):
        def _kind(self):
            parts = self.path.split("?")[0].strip("/").split("/")
            if parts[:2] == ["voice-assistant", "chat"] and len(parts) == 4:
                if parts[3] in ("owner", "messages"):
                    return parts[3]
            if parts[:2] == ["voice-assistant", "chat"] and len(parts) == 3:
                return "chat"
            if parts[:2] == ["voice-assistant", "personality"] and len(parts) == 3:
                return "personality"
            if parts == ["provider", "default"]:
                return "provider"
            if parts == ["build-assistant", "turn"]:
                return "turn"
            return "unknown"

        def _answer(self, status, body, location=None, raw=None):
            state.events.append((self.command, self._kind(), status))
            self.send_response(status)
            if location:
                self.send_header("Location", location)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(raw if raw is not None else json.dumps(body).encode())

        def _overridden(self, kind):
            if kind not in state.override:
                return False
            status, location, raw = state.override[kind]
            self._answer(status, {}, location, raw)
            return True

        def do_GET(self):  # noqa: N802
            kind = self._kind()
            if kind == "owner":
                state.lock_free_during_owner = state.lock.free()
                if state.on_owner:
                    state.on_owner()
            if self._overridden(kind):
                return
            if kind == "owner":
                return self._answer(200, {"personalityId": state.owner})
            if kind == "chat":
                return self._answer(
                    200,
                    {
                        "chatId": CHAT,
                        "topic": "t",
                        "personalityId": state.chat_personality,
                    },
                )
            if kind == "personality":
                return self._answer(200, personality_dto(state.chat_personality))
            if kind == "provider":
                return self._answer(
                    200,
                    {
                        "id": 1,
                        "apiName": "hermes-agent",
                        "visualName": "H",
                        "hasImageSupport": False,
                    },
                )
            if kind == "messages":
                return self._answer(200, {"messages": state.messages})
            self._answer(404, {})

        def do_POST(self):  # noqa: N802
            kind = self._kind()
            body = json.loads(
                self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0)
                or b"{}"
            )
            if self._overridden(kind):
                return
            if kind == "messages":
                row = {
                    "messageId": f"m{len(state.messages) + 1}",
                    "timestamp": "2026-12-17T10:00:00Z",
                    "isUser": body["isUser"],
                    "content": body["content"],
                }
                state.messages.append(row)
                return self._answer(201, row)
            if kind == "turn":
                return self._answer(200, {"reply": state.turn_reply})
            self._answer(404, {})

        def log_message(self, *_args):
            pass

    return Api


def personality_dto(personality_id):
    return {
        "personalityId": personality_id,
        "name": "Eva" if personality_id != BOB_ID else "Bob",
        "gender": "Female",
        "pauseThreshold": 0.8,
        "messageHistory": 5,
        "description": "Du bist pib.",
        "providerRef": "default",
        "channel": "smart",
    }


def _serve(handler):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.fixture()
def third_party():
    ThirdParty.hits = []
    server = _serve(ThirdParty)
    yield server
    server.shutdown()
    server.server_close()


class TimedLock:
    """A plain, non-reentrant lock that fails a second acquire after two seconds."""

    def __init__(self):
        self._lock = threading.Lock()

    def __enter__(self):
        if not self._lock.acquire(timeout=LOCK_LIMIT_S):
            raise AssertionError("client lock still held after 2 s (double acquire)")

    def __exit__(self, *_exc):
        self._lock.release()
        return False

    def free(self) -> bool:
        got = self._lock.acquire(blocking=False)
        if got:
            self._lock.release()
        return got


# --- the node, the real client and the wiring --------------------------------


@pytest.fixture(scope="module")
def chat_module():
    """voice_assistant.chat bound to the REAL pib_api_client, loaded before the stubs."""
    saved = {
        name: module
        for name, module in sys.modules.items()
        if name == "pib_api_client" or name.startswith("pib_api_client.")
    }
    stolen = {
        name: sys.modules.pop(name)
        for name in ("voice_assistant.chat", "voice_assistant")
        if name in sys.modules
    }
    for name in saved:
        sys.modules.pop(name)
    importlib.import_module("pib_api_client.voice_assistant_client")  # real, first
    _install_ros_stubs()
    from voice_assistant import chat as chat_mod

    assert getattr(chat_mod.voice_assistant_client, "__file__", None), "stub client"
    yield chat_mod
    for name in tuple(sys.modules):
        if name == "pib_api_client" or name.startswith("pib_api_client."):
            sys.modules.pop(name, None)
    sys.modules.update(saved)
    for name, module in stolen.items():
        sys.modules[name] = module


def _repoint_client(monkeypatch, chat_module, base, port):
    """Move every URL the client computed at import (not just two of them)."""
    client_mod = chat_module.voice_assistant_client
    package = sys.modules["pib_api_client"]
    old = client_mod.URL_PREFIX
    for name, value in list(vars(client_mod).items()):
        if isinstance(value, str) and value.startswith(old):
            monkeypatch.setattr(client_mod, name, base + value[len(old) :])
    monkeypatch.setattr(package, "URL_PREFIX", base)
    monkeypatch.setattr(client_mod, "_LOCAL_API_PORT", port)
    monkeypatch.setattr(package, "LOCAL_API_PORT", port)


class Wiring:
    """One test's device API, third party, node and goal."""

    def __init__(self, chat_module, monkeypatch, third_party, caplog):
        self.chat_module = chat_module
        self.monkeypatch = monkeypatch
        self.third = third_party
        self.caplog = caplog
        self.lock = TimedLock()
        self.state = ApiState(self.lock)
        self.state.third_port = third_party.server_port
        self.server = _serve(_api_handler(self.state))
        self.port = self.server.server_port
        self.base = f"http://127.0.0.1:{self.port}"
        self.third_base = f"http://127.0.0.1:{third_party.server_port}"
        for name in ("NO_PROXY", "no_proxy"):
            monkeypatch.delenv(name, raising=False)  # loopback must not be exempt
        monkeypatch.setenv("FLASK_API_BASE_URL", self.base)
        monkeypatch.setattr(build_assistant, "API_PORT", self.port)
        _repoint_client(monkeypatch, chat_module, self.base, self.port)
        self.node = self._node()
        self.goal = MagicMock(is_cancel_requested=False)
        self.goal.request = chat_module.Chat.Goal()
        self.goal.request.chat_id = CHAT
        self.goal.request.text = QUESTION
        self.goal.request.generate_code = False
        self.goal.request.turn_id = "turn-1"  # non-empty: the trace signals only then

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def location(self, status):
        return (status, f"{self.third_base}/stolen", None)

    def set_proxy(self):
        for name in (
            "HTTP_PROXY",
            "http_proxy",
            "HTTPS_PROXY",
            "https_proxy",
            "ALL_PROXY",
            "all_proxy",
        ):
            self.monkeypatch.setenv(name, self.third_base)

    def _node(self):
        chat_module = self.chat_module
        node = chat_module.ChatNode.__new__(chat_module.ChatNode)
        node.get_logger = lambda: logging.getLogger("test.chatnode")
        node.voice_assistant_client_lock = self.lock
        node.last_pib_message_id = None
        node.message_content = ""
        node._turn_assistant_message_id = None
        node._turn_meta = lambda: None
        node._publish_chat_message = MagicMock()
        node._emit_turn_state = MagicMock()
        node._ensure_turn_trace_anchor = MagicMock()
        node._finish_cancelled_turn = MagicMock()
        node._turn_trace_turn_id = ""
        node.history_length = 10
        node._key_store_mode = lambda: "unlocked"
        node._robot_context = lambda: ""
        node._emit_turn_path = MagicMock()
        node._finalize_message_meta = MagicMock()
        node._record_text_turn_episode = MagicMock()
        plan = MagicMock()
        plan.for_hermes = lambda text: text
        node._attention_plan = lambda: plan
        events = self.state.events

        def dispatch(name, tokens=()):
            def run(*_args, **_kwargs):
                events.append(("DISPATCH", name, None))
                return iter(tokens)

            return run

        self.eva_tokens = ["NOT OK"]
        node._stream_hermes_turn = lambda **kw: dispatch("hermes", self.eva_tokens)()
        node._stream_pib_cloud_turn = dispatch("cloud")
        node._iter_local_tokens = dispatch("local")
        self.monkeypatch.setattr(
            chat_module.direct_tool_loop, "run_direct_turn", dispatch("direct")
        )

        def store_streamed_reply(goal_handle, chat_id, tokens, t0=None):
            """Eva's reply goes through the node's real, regular writer."""
            text = "".join(tokens)
            node.create_chat_message(chat_id, text, False, False, True)
            return None, None, text

        node._stream_chunks_to_goal = store_streamed_reply
        return node

    def run(self):
        with self.caplog.at_level(logging.DEBUG):
            self.result = self.node._execute_chat_turn(self.goal)
        return self.result

    # -- reading back what happened -------------------------------------------

    def posts(self, kind=None):
        return [e for e in self.state.events if e[0] == "POST" and kind in (None, e[1])]

    def dispatches(self):
        return [e for e in self.state.events if e[0] == "DISPATCH"]

    def stored(self):
        """Read back through the real client, as the chat view would."""
        ok, rows = self.chat_module.voice_assistant_client.get_all_chat_messages(CHAT)
        assert ok
        return [row.content for row in rows]

    def states(self):
        """The turn states the node published, in order (turn id, state)."""
        return [
            (call.args[0], call.args[1])
            for call in self.node._emit_turn_state.call_args_list
        ]

    def records(self, own_lines_only=False):
        """Every log message at every level, DEBUG and INFO included."""
        lines = [record.getMessage() for record in self.caplog.records]
        if own_lines_only:
            # Eva's regular transport keeps its regular error log (brief-005).
            lines = [x for x in lines if "Error sending HTTP-Request" not in x]
        return lines

    def warnings(self):
        return [
            record.getMessage()
            for record in self.caplog.records
            if record.levelno >= logging.WARNING
        ]


@pytest.fixture()
def wiring(chat_module, monkeypatch, third_party, caplog):
    w = Wiring(chat_module, monkeypatch, third_party, caplog)
    yield w
    w.close()


def assert_nothing_leaked(w, lines=None):
    """Zero hits at the recorder; nothing sensitive in the warnings and errors."""
    assert ThirdParty.hits == []
    for line in w.warnings() if lines is None else lines:
        for secret in (CHAT, "SECRETTEXT", "voice-assistant", "127.0.0.1", "Traceback"):
            assert secret not in line, line


def assert_stopped_closed(w, reason, own_lines_only=False):
    """No write, no dispatch, no success; a reason in words; a clean log line."""
    assert w.posts() == []
    assert w.dispatches() == []
    w.goal.abort.assert_called_once()
    w.goal.succeed.assert_not_called()
    assert w.state.messages == []
    assert reason in " ".join(w.warnings())
    assert "operation=chat_turn" in " ".join(w.warnings())
    from voice_assistant.chat_turn import STATE_COMPLETED

    assert STATE_COMPLETED not in [state for _id, state in w.states()]
    # The id is a real uuid4 hex, not a placeholder.
    assert re.search(
        r"operation=chat_turn id=[0-9a-f]{12}4[0-9a-f]{3}[89ab][0-9a-f]{15} ",
        " ".join(w.warnings()),
    )
    # No log level carries the chat id or the text, INFO included: the line
    # written on receipt comes before the owner check and must not name it.
    assert_nothing_leaked(w, w.records(own_lines_only=own_lines_only))
    # Eva's own GETs keep their regular transport and its regular error log
    # (brief-005: out of scope), so only the refusal line is held to the rule.
    assert_nothing_leaked(
        w,
        (
            [line for line in w.warnings() if "operation=chat_turn" in line]
            if own_lines_only
            else None
        ),
    )


# --- 1. order of events and the control case ---------------------------------


def test_bob_turn_settles_the_owner_before_any_write_and_stores_both_lines(wiring):
    w = wiring
    w.state.owner = BOB_ID
    result = w.run()

    assert [e[:2] for e in w.state.events] == [
        ("GET", "owner"),  # first, and the only GET: the owner is authoritative
        ("POST", "messages"),  # the question
        ("POST", "turn"),
        ("POST", "messages"),  # the answer
    ]
    assert w.stored() == [QUESTION, "Schritt 3: Schraube M3."]  # exactly these two
    assert result.text == "Schritt 3: Schraube M3."
    w.goal.succeed.assert_called_once()
    w.goal.abort.assert_not_called()
    assert w.dispatches() == []
    assert w.state.lock_free_during_owner is True  # looked up outside the lock
    # The success signal really fires: "running" is allowed, "completed" required.
    from voice_assistant.chat_turn import STATE_COMPLETED, STATE_RUNNING

    assert w.states() == [
        ("turn-1", STATE_RUNNING),
        ("turn-1", STATE_COMPLETED),
    ]
    assert_nothing_leaked(w)


def test_eva_control_case_runs_regularly_with_both_messages_and_a_not_ok_reply(wiring):
    w = wiring
    w.state.owner = EVA_ID
    w.state.chat_personality = EVA_ID
    w.run()

    kinds = [e[:2] for e in w.state.events if e[0] != "GET" or e[1] != "messages"]
    assert kinds[0] == ("GET", "owner")
    first_post = next(i for i, e in enumerate(kinds) if e[0] == "POST")
    # Her GETs (chat, personality, provider) all happen before the first write.
    assert {("GET", "chat"), ("GET", "personality")} <= set(kinds[1:first_post])
    assert w.stored() == [QUESTION, "NOT OK"]  # delivered unchanged, not refused
    assert [e[1] for e in w.dispatches()] == ["hermes"]
    w.goal.abort.assert_not_called()
    assert ThirdParty.hits == []


def test_eva_reply_converter_and_probe_are_two_different_rules():
    assert hermes_daemon._coerce_reply("NOT OK") == "NOT OK"
    assert hermes_daemon._coerce_reply({"final_response": "Error: expected OK"}) == (
        "Error: expected OK"
    )
    assert hermes_daemon._is_probe_success("NOT OK") is False


# --- 2. unclear owner, conflict, outage: closed before the first write -------


@pytest.mark.parametrize(
    "case",
    ["status_404", "status_500", "empty_owner", "broken_document", "no_document"],
)
def test_an_owner_that_is_not_confirmed_stops_the_turn_before_any_write(wiring, case):
    w = wiring
    if case == "status_404":
        w.state.override["owner"] = (404, None, None)
    elif case == "status_500":
        w.state.override["owner"] = (500, None, None)
    elif case == "empty_owner":
        w.state.owner = ""
    elif case == "broken_document":
        w.state.override["owner"] = (200, None, b"{not json")
    else:
        w.state.override["owner"] = (200, None, b'{"other": 1}')
    result = w.run()
    assert [e[:2] for e in w.state.events] == [("GET", "owner")]
    assert_stopped_closed(w, "reason=owner_unverified")
    assert "nichts gespeichert" in result.text


def test_an_api_that_is_away_stops_the_turn_before_any_write(wiring, monkeypatch):
    w = wiring
    free = socket.socket()
    free.bind(("127.0.0.1", 0))
    closed_port = free.getsockname()[1]
    free.close()
    monkeypatch.setenv("FLASK_API_BASE_URL", f"http://127.0.0.1:{closed_port}")
    monkeypatch.setattr(build_assistant, "API_PORT", closed_port)
    w.run()
    assert w.state.events == []
    assert_stopped_closed(w, "reason=owner_unverified")


@pytest.mark.parametrize(
    "owner,personality",
    [
        (EVA_ID, BOB_ID),  # the owner is Eva but the profile says Bob
        (EVA_ID, "33333333-3333-4333-8333-333333333333"),  # somebody else
    ],
)
def test_owner_and_personality_that_contradict_stop_the_turn_before_any_write(
    wiring, owner, personality
):
    w = wiring
    w.state.owner, w.state.chat_personality = owner, personality
    w.run()
    assert [e[:2] for e in w.state.events] == [
        ("GET", "owner"),
        ("GET", "chat"),
        ("GET", "personality"),
        ("GET", "provider"),
    ]
    assert_stopped_closed(w, "reason=owner_mismatch")


def test_an_unreadable_chat_stops_eva_before_her_user_line_is_written(wiring):
    w = wiring
    w.state.owner = EVA_ID
    w.state.override["chat"] = (404, None, None)
    w.run()
    assert_stopped_closed(w, "reason=chat_unresolved", own_lines_only=True)


def _chat_doc(chat_id=CHAT, persona=EVA_ID):
    return (
        200,
        None,
        json.dumps(
            {"chatId": chat_id, "topic": "t", "personalityId": persona}
        ).encode(),
    )


@pytest.mark.parametrize(
    "case,reason",
    [
        # another chat that happens to have the same persona
        ("other_chat_same_persona", "reason=chat_mismatch"),
        # the chat says another persona than the owner, the persona answer says the owner's
        ("chat_persona_differs_persona_has_owner_id", "reason=owner_mismatch"),
        # the chat agrees with the owner, the persona answer is somebody else's
        ("delivered_persona_differs", "reason=owner_mismatch"),
        ("delivered_persona_is_bob", "reason=owner_mismatch"),
        # a 2xx answer that lacks fields is a controlled stop, not a KeyError
        ("chat_without_fields", "reason=chat_unresolved"),
        ("chat_not_a_dict", "reason=chat_unresolved"),
        ("personality_without_fields", "reason=chat_unresolved"),
    ],
)
def test_eva_conflicts_and_incomplete_answers_write_and_dispatch_nothing(
    wiring, case, reason
):
    w = wiring
    other = "33333333-3333-4333-8333-333333333333"
    w.state.owner = EVA_ID
    if case == "other_chat_same_persona":
        w.state.override["chat"] = _chat_doc(chat_id="another-chat")
    elif case == "chat_persona_differs_persona_has_owner_id":
        w.state.override["chat"] = _chat_doc(persona=other)
    elif case == "delivered_persona_differs":
        w.state.override["personality"] = (
            200,
            None,
            json.dumps(personality_dto(other)).encode(),
        )
    elif case == "delivered_persona_is_bob":
        w.state.override["personality"] = (
            200,
            None,
            json.dumps(personality_dto(BOB_ID)).encode(),
        )
    elif case == "chat_without_fields":
        w.state.override["chat"] = (200, None, json.dumps({"chatId": CHAT}).encode())
    elif case == "chat_not_a_dict":
        w.state.override["chat"] = (200, None, b"[]")
    else:
        w.state.override["personality"] = (
            200,
            None,
            json.dumps({"personalityId": EVA_ID}).encode(),
        )
    w.run()  # must return, not raise
    assert w.posts() == [] and w.dispatches() == []
    assert_stopped_closed(w, reason, own_lines_only=True)


@pytest.mark.parametrize("body", [b'{"messageId": "m1"}', b"[]", b'{"content": "x"}'])
def test_an_incomplete_answer_when_the_question_is_stored_stops_before_the_turn(
    wiring, body
):
    w = wiring
    w.state.override["messages"] = (201, None, body)
    w.run()  # a 2xx without the message fields is a controlled stop
    assert w.state.events == [("GET", "owner", 200), ("POST", "messages", 201)]
    assert w.dispatches() == [] and w.state.messages == []
    w.goal.abort.assert_called_once()
    w.goal.succeed.assert_not_called()
    assert "reason=question_not_stored" in " ".join(w.warnings())
    assert_nothing_leaked(w, w.records())


@pytest.mark.parametrize("body", [b'{"messageId": "m2"}', b"[]"])
def test_an_incomplete_answer_when_the_reply_is_stored_is_no_success(wiring, body):
    w = wiring
    original = w.node.create_chat_message
    calls = []

    def second_write_is_incomplete(*args, **kwargs):
        calls.append(args[1])
        if len(calls) == 2:
            w.state.override["messages"] = (201, None, body)
        return original(*args, **kwargs)

    w.node.create_chat_message = second_write_is_incomplete
    w.run()
    assert w.state.events == [
        ("GET", "owner", 200),
        ("POST", "messages", 201),
        ("POST", "turn", 200),
        ("POST", "messages", 201),  # sent, but the answer cannot be trusted
    ]
    w.goal.abort.assert_called_once()
    w.goal.succeed.assert_not_called()
    from voice_assistant.chat_turn import STATE_COMPLETED

    assert STATE_COMPLETED not in [state for _id, state in w.states()]
    assert "reason=reply_not_stored" in " ".join(w.warnings())
    assert_nothing_leaked(w, w.records())


def test_eva_with_an_incomplete_message_answer_does_not_crash(wiring):
    """Her regular transport stays; an answer without fields is only a failed write."""
    w = wiring
    w.state.owner = EVA_ID
    w.state.override["messages"] = (201, None, b'{"messageId": "m1"}')
    w.run()  # returns instead of raising KeyError
    assert [e[1] for e in w.dispatches()] == ["hermes"]


def test_no_log_level_carries_the_chat_id_when_a_turn_is_refused(wiring):
    w = wiring
    w.state.override["owner"] = (404, None, None)
    w.run()
    assert w.records()  # something was logged ...
    for line in w.records():
        assert CHAT not in line and "SECRETTEXT" not in line, line
    assert any(r.levelno == logging.INFO for r in w.caplog.records)  # ... INFO included


# --- 3. foreign base, proxy, redirects ---------------------------------------


@pytest.mark.parametrize(
    "base",
    [
        "http://{third}",  # right host, wrong port
        "http://example.com:5000",
        "http://192.168.1.50:5000",
        "https://flask-app:5000",
        "http://user:pw@flask-app:5000",
        "http://flask-app:5000/prefix",
        "http://flask-app:5000?x=1",
        "http://flask-app:5000#frag",
    ],
)
def test_a_foreign_api_base_gives_zero_hits_and_stops_the_turn(
    wiring, monkeypatch, base
):
    w = wiring
    foreign = base.format(third=f"127.0.0.1:{w.third.server_port}")
    monkeypatch.setenv("FLASK_API_BASE_URL", foreign)
    monkeypatch.setattr(build_assistant, "API_PORT", 5000)
    _repoint_client(monkeypatch, w.chat_module, foreign, 5000)
    w.run()
    assert w.state.events == []
    assert_stopped_closed(w, "reason=owner_unverified")


def _bind_client_to_third_party(w, monkeypatch):
    _repoint_client(monkeypatch, w.chat_module, w.third_base, w.third.server_port)
    monkeypatch.setattr(w.chat_module.voice_assistant_client, "_LOCAL_API_PORT", w.port)
    monkeypatch.setattr(sys.modules["pib_api_client"], "LOCAL_API_PORT", w.port)


def _bind_client_to_other_allowed_host(w, monkeypatch):
    """Both bases pass the host list alone; they are not the same base."""
    _repoint_client(monkeypatch, w.chat_module, f"http://localhost:{w.port}", w.port)


def _bind_client_to_old_path_prefix(w, monkeypatch):
    """Same host and port as the owner lookup, but an old path in front."""
    _repoint_client(monkeypatch, w.chat_module, f"{w.base}/legacy", w.port)


def _bind_package_prefix_only(w, monkeypatch):
    monkeypatch.setattr(
        sys.modules["pib_api_client"], "URL_PREFIX", f"http://localhost:{w.port}"
    )


def _bind_question_route_only(w, monkeypatch):
    client = w.chat_module.voice_assistant_client
    monkeypatch.setattr(
        client, "CHAT_MESSAGES_URL", f"{w.base}/legacy/voice-assistant/chat/%s/messages"
    )


def _bind_turn_route_only(w, monkeypatch):
    client = w.chat_module.voice_assistant_client
    monkeypatch.setattr(
        client, "BUILD_TURN_URL", f"{w.base}/legacy/build-assistant/turn"
    )


@pytest.mark.parametrize(
    "bind",
    [
        _bind_client_to_third_party,
        _bind_client_to_other_allowed_host,
        _bind_client_to_old_path_prefix,
        _bind_package_prefix_only,
        _bind_question_route_only,
        _bind_turn_route_only,
    ],
    ids=lambda f: f.__name__.removeprefix("_bind_"),
)
def test_routes_that_differ_from_the_checked_base_are_refused_before_the_first_post(
    wiring, monkeypatch, bind
):
    """The owner answers on the real API, but a concrete route is bound elsewhere.

    The environment is read per call, the client's URLs at import. Each route
    the turn will use must be the checked base before anything is posted, also
    when the other base is allowed on its own and the host and port match.
    """
    w = wiring
    w.state.owner = BOB_ID
    bind(w, monkeypatch)
    w.run()
    assert [e[:2] for e in w.state.events] == [("GET", "owner")]  # nothing stored
    assert w.posts() == [] and w.state.messages == []
    w.goal.abort.assert_called_once()
    w.goal.succeed.assert_not_called()
    assert ThirdParty.hits == []
    assert_stopped_closed(w, "reason=target_not_local")


def test_an_environment_switch_during_the_owner_get_is_no_second_base(
    wiring, monkeypatch
):
    """A answers the owner, then the process environment says B and the client is B.

    One base is read for the GET and kept for the comparison; reading it again
    after the answer would match the client and send the first POST to B.
    """
    w = wiring
    w.state.owner = BOB_ID
    other = f"http://localhost:{w.port}"  # allowed on its own, not the same base
    _repoint_client(monkeypatch, w.chat_module, other, w.port)
    w.state.on_owner = lambda: monkeypatch.setenv("FLASK_API_BASE_URL", other)
    w.run()
    assert [e[:2] for e in w.state.events] == [("GET", "owner")]
    assert w.posts() == [] and w.state.messages == []
    assert w.dispatches() == []
    w.goal.abort.assert_called_once()
    w.goal.succeed.assert_not_called()
    assert_stopped_closed(w, "reason=target_not_local")


@pytest.mark.parametrize("text", ["", "   \n"])
def test_an_empty_bob_question_stops_before_the_turn_and_stores_nothing(wiring, text):
    """chat.py reports "" as written; the turn must not go on to answer alone."""
    w = wiring
    w.state.owner = BOB_ID
    w.goal.request.text = text
    w.run()
    # No POST at all; the one extra GET reads this chat's history for the language.
    assert [e[:2] for e in w.state.events] == [("GET", "owner"), ("GET", "messages")]
    assert w.posts() == [] and w.state.messages == []
    assert w.dispatches() == []
    w.goal.abort.assert_called_once()
    w.goal.succeed.assert_not_called()
    assert "Die Frage an Bob ist leer" in w.result.text
    assert_stopped_closed(w, "reason=question_empty")


def test_an_environment_proxy_without_no_proxy_is_ignored_for_bob(wiring):
    w = wiring
    w.set_proxy()
    w.run()
    assert ThirdParty.hits == []  # the proxy saw nothing
    # Read the store directly: Eva's reader would use the proxy by design.
    assert [row["content"] for row in w.state.messages] == [
        QUESTION,
        w.state.turn_reply,
    ]
    assert [e[:2] for e in w.state.events if e[0] == "POST"] == [
        ("POST", "messages"),
        ("POST", "turn"),
        ("POST", "messages"),
    ]
    w.goal.succeed.assert_called_once()


@pytest.mark.parametrize("status", [307, 308])
def test_a_redirect_at_the_owner_lookup_is_never_followed(wiring, status):
    w = wiring
    w.state.override["owner"] = w.location(status)
    w.run()
    assert w.state.events == [("GET", "owner", status)]  # the handler, and its code
    assert_stopped_closed(w, "reason=owner_unverified")


@pytest.mark.parametrize("status", [307, 308])
def test_a_redirect_when_the_question_is_stored_stops_before_the_turn(wiring, status):
    w = wiring
    w.state.override["messages"] = w.location(status)
    w.run()
    assert w.state.events == [("GET", "owner", 200), ("POST", "messages", status)]
    assert w.dispatches() == [] and w.state.messages == []
    w.goal.abort.assert_called_once()
    w.goal.succeed.assert_not_called()
    assert ThirdParty.hits == []
    assert "reason=question_not_stored" in " ".join(w.warnings())
    assert_nothing_leaked(w)


@pytest.mark.parametrize("status", [307, 308])
def test_a_redirect_at_the_turn_gives_the_unavailable_sentence_and_stores_it(
    wiring, status
):
    w = wiring
    w.state.override["turn"] = w.location(status)
    w.run()
    assert ("POST", "turn", status) in w.state.events
    assert [row["content"] for row in w.state.messages] == [
        QUESTION,
        "Bob ist gerade nicht verfügbar.",
    ]
    assert ThirdParty.hits == []
    w.goal.succeed.assert_called_once()


@pytest.mark.parametrize("status", [307, 308])
def test_a_redirect_when_the_reply_is_stored_is_no_success_and_counts_what_landed(
    wiring, status
):
    w = wiring
    # Let the question through, then redirect the second write only.
    real_answer = w.state.override
    original = w.node.create_chat_message
    calls = []

    def second_write_redirects(*args, **kwargs):
        calls.append(args[1])
        if len(calls) == 2:
            real_answer["messages"] = w.location(status)
        return original(*args, **kwargs)

    w.node.create_chat_message = second_write_redirects
    w.run()
    assert w.state.events == [
        ("GET", "owner", 200),
        ("POST", "messages", 201),  # local step 1: the question landed
        ("POST", "turn", 200),  # local step 2: the turn ran
        ("POST", "messages", status),  # the late stop, with the code sent
    ]
    assert [row["content"] for row in w.state.messages] == [QUESTION]
    w.goal.abort.assert_called_once()
    w.goal.succeed.assert_not_called()
    # "running" was published at the start; "completed" must not follow a lost answer.
    from voice_assistant.chat_turn import STATE_COMPLETED, STATE_RUNNING

    assert w.states() == [("turn-1", STATE_RUNNING)]
    assert STATE_COMPLETED not in [state for _id, state in w.states()]
    assert ThirdParty.hits == []
    assert "reason=reply_not_stored" in " ".join(w.warnings())


@pytest.mark.parametrize("status", [301, 302, 303])
@pytest.mark.parametrize("stage", ["messages", "turn"])
def test_redirects_that_urllib_would_follow_for_a_post_are_not_followed(
    wiring, stage, status
):
    """301/302/303 turn a POST into a GET at the new place; 307/308 would not."""
    w = wiring
    w.state.override[stage] = w.location(status)
    w.run()
    assert ThirdParty.hits == []
    assert ("POST", stage, status) in w.state.events


@pytest.mark.parametrize("stage", ["messages", "turn"])
def test_a_failing_write_or_turn_is_reported_not_swallowed(wiring, stage):
    w = wiring
    w.state.override[stage] = (500, None, b"{}")
    w.run()
    assert ThirdParty.hits == []
    if stage == "messages":
        assert [e[:2] for e in w.state.events] == [
            ("GET", "owner"),
            ("POST", "messages"),
        ]
        w.goal.abort.assert_called_once()
        w.goal.succeed.assert_not_called()
    else:  # the turn failed: only the unavailable sentence is left, and it fails too
        assert w.stored() == [QUESTION, "Bob ist gerade nicht verfügbar."]


# --- the client by itself: the target is checked before the send -------------


@pytest.mark.parametrize(
    "target,allowed",
    [
        ("http://flask-app:5000/voice-assistant/chat/c/messages", True),
        ("http://localhost:5000/voice-assistant/chat/c/messages", True),
        ("http://127.0.0.1:5000/voice-assistant/chat/c/messages", True),
        ("http://[::1]:5000/voice-assistant/chat/c/messages", True),
        ("http://example.com:5000/x", False),
        ("http://192.168.1.5:5000/x", False),
        ("http://127.0.0.1:5001/x", False),
        ("https://flask-app:5000/x", False),
        ("http://u:p@flask-app:5000/x", False),
        ("http://flask-app:5000/x?y=1", False),
        ("http://flask-app:5000/x#y", False),
        ("http://flask-app/x", False),
        ("", False),
    ],
)
def test_the_actual_target_is_checked_before_a_local_only_send(
    chat_module, third_party, target, allowed
):
    import pib_api_client

    assert pib_api_client.is_local_api_target(target) is allowed
    if not allowed and target:
        request = Request(target, data=b"{}", method="POST")
        assert pib_api_client.send_request(request, local_only=True) == (False, None)


def test_local_only_ignores_proxy_and_never_follows_a_redirect(wiring, monkeypatch):
    import pib_api_client

    w = wiring
    w.set_proxy()
    url = f"{w.base}/voice-assistant/chat/{CHAT}/messages"
    monkeypatch.setattr(pib_api_client, "LOCAL_API_PORT", w.port)
    body = json.dumps({"isUser": True, "content": "x"}).encode()
    ok, row = pib_api_client.send_request(
        Request(url, data=body, method="POST"), local_only=True
    )
    assert ok and row["content"] == "x" and ThirdParty.hits == []
    w.state.override["messages"] = w.location(307)
    assert pib_api_client.send_request(
        Request(url, data=body, method="POST"), local_only=True
    ) == (False, None)
    assert ThirdParty.hits == []


# --- 4. the URL table: two copies, one decision ------------------------------

ALLOWED_BASES = [
    "http://flask-app:5000",
    "http://flask-app:5000/",
    "http://localhost:5000",
    "http://127.0.0.1:5000",
    "http://[::1]:5000",
    "http://FLASK-APP:5000",
]
REFUSED_BASES = [
    "http://example.com:5000",  # foreign host
    "http://192.168.1.50:5000",  # LAN
    "http://10.0.0.5:5000",
    "http://flask-app:5001",  # port
    "http://flask-app",  # no port
    "https://flask-app:5000",  # scheme
    "http://user@flask-app:5000",  # credentials
    "http://user:pw@flask-app:5000",
    "http://flask-app:5000/prefix",  # path
    "http://flask-app:5000/x/",
    "http://flask-app:5000?x=1",  # query
    "http://flask-app:5000#frag",  # fragment
    "http://flask-app.evil.example:5000",
    "",
    "not a url",
]


@pytest.mark.parametrize("url", ALLOWED_BASES + REFUSED_BASES)
def test_the_policy_and_the_client_copy_decide_every_base_the_same_way(
    chat_module, url
):
    expected = url in ALLOWED_BASES
    assert is_api_url(url) is expected
    assert chat_module.voice_assistant_client._is_local_api(url) is expected


def test_the_client_package_imports_without_the_hermes_packages():
    client_dir = Path(__file__).resolve().parents[2] / "pib_api" / "client"
    code = (
        "import sys; sys.modules['pib_hermes_config'] = None;"
        f"sys.path.insert(0, {str(client_dir)!r});"
        "import pib_api_client, pib_api_client.voice_assistant_client"
    )
    import subprocess

    done = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr


# --- 5. the probe: one word, to 503 and Flask null, no positive cache --------

PROBE_PROMPT = "Reply with exactly the single word OK and nothing else."


def test_the_probe_asks_for_exactly_the_word_of_the_decision(
    bob_profile_for_probe,
):
    asked = []

    class Spy(FakeAgent):
        def run_conversation(self, user_message):
            asked.append(user_message)
            return super().run_conversation(user_message)

    sys.modules["run_agent"].AIAgent = Spy
    FakeAgent.answer = "OK"
    hermes_daemon.check_bob_policy()
    assert asked == [PROBE_PROMPT]


@pytest.mark.parametrize(
    "reply,ok",
    [
        ("OK", True),
        ("ok", True),
        ("Ok", True),
        ("OK.", True),
        ("OK!", True),
        ("OK  ", True),
        ("OK.\n", True),
        # only trailing whitespace: nothing may come before the word
        ("\nOK", False),
        ("\n\nOK.", False),
        (" OK", False),
        ("  OK  ", False),
        ("\tOK", False),
        ({"final_response": "\nOK"}, False),
        ({"final_response": "OK"}, True),
        ({"final_response": "ok!"}, True),
        # the two findings of review-003-task-7
        ("NOT OK", False),
        ({"final_response": "Error: expected OK"}, False),
        # the edge of D15
        ("Okay", False),
        ("okay.", False),
        ("OK..", False),
        ("OK!!", False),
        ("OK?", False),
        ("OK, thanks", False),
        ("Sure, OK", False),
        ("**OK**", False),
        ('"OK"', False),
        ("OKAY", False),
        ("O K", False),
        ("OK OK", False),
        ("not ok", False),
        ("Not OK.", False),
        ("no OK", False),
        ("OK but no", False),
        ("OK\nNOT OK", False),
        ("", False),
        # an error flag wins over a perfect text
        ({"final_response": "OK", "error": "offline"}, False),
        ({"final_response": "OK", "failed": True}, False),
        ({"final_response": "OK", "success": False}, False),
        ({"final_response": "OK", "completed": False}, False),
        ({"final_response": ["OK"]}, False),
        ({"final_response": 7}, False),
        (None, False),
        (b"OK", False),
    ],
)
def test_probe_success_is_the_whole_answer_not_a_word_inside_it(reply, ok):
    assert hermes_daemon._is_probe_success(reply) is ok


@pytest.fixture()
def bob_profile_for_probe(monkeypatch, tmp_path):
    from pib_hermes_config import profile_dir_for
    import yaml

    profile = Path(profile_dir_for(BOB_ID))
    profile.mkdir(parents=True, exist_ok=True)
    (profile / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "model": "qwen-fast",
                "provider": "local",
                "providers": {
                    "local": {"base_url": "http://host.docker.internal:11434/v1"}
                },
                "platform_toolsets": {"cli": []},
                "mcp_servers": {"pib": {"enabled": False}},
            }
        )
    )
    # D23: the profile must name the configured model root exactly.
    monkeypatch.setenv("PIB_OLLAMA_BASE_URL", "http://host.docker.internal:11434")
    FakeAgent.leak, FakeAgent.answer, FakeAgent.built = [], "OK", []
    FakeAgent.executed, FakeAgent.asks_for_tool, FakeAgent.raw = [], None, None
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


@pytest.fixture()
def real_daemon(bob_profile_for_probe, monkeypatch):
    """The real daemon HTTP server and Flask's real DaemonModel, on loopback."""
    from service import bob_service

    server = hermes_daemon.create_server(host="127.0.0.1", port=0)
    server.turn_runner = lambda **_kw: "unused"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    monkeypatch.setenv("PIB_HERMES_DAEMON_URL", f"http://127.0.0.1:{port}")
    monkeypatch.setattr(build_assistant, "DAEMON_PORT", port)
    yield bob_service
    server.shutdown()
    server.server_close()


def policy_status(port_url):
    try:
        with urlopen(port_url, timeout=5) as response:
            return response.status, json.loads(response.read())
    except HTTPError as exc:
        return exc.code, json.loads(exc.read())


NEGATIVE_ANSWERS = [
    pytest.param("NOT OK", id="not-ok"),
    pytest.param({"final_response": "Error: expected OK"}, id="error-text-object"),
    pytest.param("\nOK", id="leading-newline"),
]


@pytest.mark.parametrize("negative", NEGATIVE_ANSWERS)
def test_negative_probes_reach_503_and_flask_null_with_a_code_and_no_positive_cache(
    app, client, real_daemon, negative
):
    bob_service = real_daemon
    client.post(f"{BASE}/start")
    # Positive control first, on a fresh port object: bob is offered with an id.
    bob_service.model_port = bob_service.DaemonModel()
    FakeAgent.raw = "OK"
    assert state(client)["bobId"] == BOB_ID
    policy_url = build_assistant_daemon_url() + "/bob/policy"
    assert policy_status(policy_url) == (200, {"ok": True})

    # The same port object holds a proven policy for 60 s: it must be dropped
    # (cleared) or replaced, otherwise this test would test the cache.
    bob_service.model_port._policy = None
    FakeAgent.raw = negative
    assert policy_status(policy_url) == (503, {"ok": False})
    body = state(client)
    assert body["bobId"] is None
    assert {"component": "bob", "code": "policy_unverified"} in body["errors"]

    # A fresh object gives the same answer: nothing positive was kept anywhere.
    bob_service.model_port = bob_service.DaemonModel()
    assert state(client)["bobId"] is None

    # Then the real positive answer, again from scratch: 200 and the id.
    bob_service.model_port = bob_service.DaemonModel()
    FakeAgent.raw = {"final_response": "OK."}
    assert policy_status(policy_url) == (200, {"ok": True})
    assert state(client)["bobId"] == BOB_ID


def build_assistant_daemon_url():
    import os

    return os.environ["PIB_HERMES_DAEMON_URL"]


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


# --- review-001 finding 1: Bob's failure lines follow the builder ------------

ENGLISH_QUESTION = "Which screw belongs to head step 3?"


def _builder_rows(w, *texts):
    """Earlier builder lines, newest first as the API lists them (time rises)."""
    w.state.messages = [
        {
            "messageId": f"h{i}",
            "timestamp": f"2026-12-17T09:00:{i:02d}Z",
            "isUser": True,
            "content": text,
        }
        for i, text in enumerate(texts)
    ]


@pytest.mark.parametrize(
    "question,expected",
    [
        (ENGLISH_QUESTION, "Bob is not available right now."),
        ("Welche Schraube gehört an Kopfschritt 3?", "Bob ist gerade nicht verfügbar."),
    ],
)
def test_bob_unavailable_answers_in_the_builders_language(wiring, question, expected):
    w = wiring
    w.goal.request.text = question
    w.state.turn_reply = ""  # the API gave nothing
    w.run()
    assert w.stored()[-1] == expected
    assert w.result.text == expected


@pytest.mark.parametrize(
    "question,expected",
    [
        (ENGLISH_QUESTION, "Bob's answer could not be stored locally and was discarded."),
        (
            "Welche Schraube gehört an Kopfschritt 3?",
            "Bobs Antwort konnte nicht lokal gespeichert werden und wurde verworfen.",
        ),
    ],
)
def test_a_lost_reply_is_reported_in_the_builders_language(wiring, question, expected):
    w = wiring
    w.goal.request.text = question
    original = w.node.create_chat_message
    calls = []

    def second_write_fails(*args, **kwargs):
        calls.append(args[1])
        if len(calls) == 2:
            w.state.override["messages"] = (500, None, b"{}")
        return original(*args, **kwargs)

    w.node.create_chat_message = second_write_fails
    w.run()
    assert w.result.text == expected


@pytest.mark.parametrize(
    "question,expected",
    [
        (ENGLISH_QUESTION, "The question could not be stored locally. Bob does not answer."),
        (
            "Welche Schraube gehört an Kopfschritt 3?",
            "Die Frage konnte nicht lokal gespeichert werden. Bob antwortet nicht.",
        ),
    ],
)
def test_a_lost_question_is_reported_in_the_builders_language(wiring, question, expected):
    w = wiring
    w.goal.request.text = question
    w.state.override["messages"] = (500, None, b"{}")
    w.run()
    assert w.result.text == expected
    w.goal.succeed.assert_not_called()


def test_an_empty_question_follows_the_verified_history_or_defaults_to_german(wiring):
    w = wiring
    w.goal.request.text = ""
    _builder_rows(w, "Where are we?", "ok", "2")
    w.run()
    assert w.result.text == "The question to Bob is empty. Nothing was stored and nothing was run."
    assert w.posts() == []


def test_an_empty_question_without_history_is_german(wiring):
    w = wiring
    w.goal.request.text = "  "
    w.run()
    assert w.result.text.startswith("Die Frage an Bob ist leer")


def test_the_current_clear_text_wins_over_opposite_history(wiring):
    w = wiring
    _builder_rows(w, "Wo stehen wir?")
    w.goal.request.text = ENGLISH_QUESTION
    w.state.turn_reply = ""
    w.run()
    assert w.result.text == "Bob is not available right now."
    # The text was clear, so the history was never fetched.
    assert ("GET", "messages", 200) not in w.state.events


def test_assistant_lines_and_a_foreign_history_never_set_the_language(wiring):
    w = wiring
    w.state.messages = [
        {
            "messageId": "a1",
            "timestamp": "2026-12-17T09:00:01Z",
            "isUser": False,
            "content": "Where are we? Progress: 0 of 3 steps confirmed.",
        }
    ]
    w.goal.request.text = ""
    w.run()
    assert w.result.text.startswith("Die Frage an Bob ist leer")


@pytest.mark.parametrize("status", [500, 302])
def test_unreadable_history_falls_back_to_german(wiring, status):
    w = wiring
    _builder_rows(w, "Where are we?")
    # An empty question stores nothing, so the override hits only the history GET.
    w.state.override["messages"] = (status, w.location(status)[1], b"{}")
    w.goal.request.text = ""
    w.run()
    assert w.result.text.startswith("Die Frage an Bob ist leer")
    assert ThirdParty.hits == []  # a redirect is never followed


def test_an_unchecked_base_reads_only_the_text_for_the_language(wiring, monkeypatch):
    w = wiring
    _builder_rows(w, "Where are we?")
    w.goal.request.text = ""
    monkeypatch.setattr(
        w.node, "_bob_routes_are_the_checked_base", lambda base: False
    )
    w.run()
    # target_not_local with no clear text: no history over an unchecked base.
    assert w.result.text.startswith("Die lokale API-Adresse")
    assert ("GET", "messages", 200) not in w.state.events


def test_an_english_unchecked_base_line_follows_the_text(wiring, monkeypatch):
    w = wiring
    w.goal.request.text = ENGLISH_QUESTION
    monkeypatch.setattr(
        w.node, "_bob_routes_are_the_checked_base", lambda base: False
    )
    w.run()
    assert w.result.text == (
        "The local API address is not unambiguous. "
        "Nothing was stored and nothing was run."
    )


def test_the_node_lines_are_paired_without_placeholders():
    from pib_hermes_config import bob_reply_language as rules

    rules.validate_node_templates(rules.NODE_TEMPLATES)
    with pytest.raises(rules.NodeTemplateMismatch):
        rules.validate_node_templates({"k": ("nur deutsch",)})
    with pytest.raises(rules.NodeTemplateMismatch):
        rules.validate_node_templates({"k": ("Hallo {x}", "Hello {x}")})
    for key in ("question_empty", "question_not_stored", "reply_not_stored",
                "target_not_local", "bob_unavailable"):
        assert rules.node_message("de", key) != rules.node_message("en", key)


def test_an_eva_turn_never_runs_bobs_language_helpers(wiring, monkeypatch):
    from pib_hermes_config import bob_reply_language as rules
    import voice_assistant.chat_hermes_mixin as mixin

    def boom(*_a, **_k):
        raise AssertionError("Bob's language helper ran for Eva")

    for name in ("clear_language", "reply_language", "node_message"):
        monkeypatch.setattr(mixin, name, boom)
        monkeypatch.setattr(rules, name, boom)
    w = wiring
    w.state.owner = EVA_ID
    w.state.chat_personality = EVA_ID
    w.run()
    assert w.stored() == [QUESTION, "NOT OK"]
    assert [e[1] for e in w.dispatches()] == ["hermes"]
    w.goal.abort.assert_not_called()


def test_a_normal_eva_turn_routes_and_converts_as_on_main_without_bobs_helpers(
    wiring, monkeypatch
):
    """review-001 finding 5: Eva's model path and converter, positively.

    Eva's turn runs through the node's real _execute_chat_turn with the model
    stubbed. The model route (one hermes dispatch, nothing local, cloud or
    direct), the stored lines and the converter output are what main gives;
    hermes_daemon.py is not in this branch's diff, so its outputs below are
    main's. Any call of a Bob language helper fails the test.
    """
    from pib_hermes_config import bob_reply_language as rules
    import voice_assistant.chat_hermes_mixin as mixin
    from service import bob_language as flask_language

    def boom(*_a, **_k):
        raise AssertionError("Bob's language helper ran for Eva")

    for name in ("clear_language", "reply_language", "node_message"):
        monkeypatch.setattr(mixin, name, boom)
        monkeypatch.setattr(rules, name, boom)
    for name in ("clear_language", "reply_language", "render", "asks_for_a_language"):
        monkeypatch.setattr(flask_language, name, boom)

    w = wiring
    w.state.owner = EVA_ID
    w.state.chat_personality = EVA_ID
    w.eva_tokens = ["Hallo! ", "Das ist ", "Evas Antwort."]
    routed = []
    original = w.node._stream_hermes_turn
    w.node._stream_hermes_turn = lambda **kw: (routed.append(sorted(kw)), original(**kw))[1]
    w.run()

    # Same route as on main: exactly one hermes dispatch, no Bob route.
    assert [e[1] for e in w.dispatches()] == ["hermes"] and len(routed) == 1
    # Her reply is stored exactly as streamed; her question is stored as asked.
    assert w.stored() == [QUESTION, "Hallo! Das ist Evas Antwort."]
    w.goal.abort.assert_not_called()
    w.goal.succeed.assert_called_once()
    # The converter gives main's output for German, English and error-looking text.
    assert hermes_daemon._coerce_reply("Hallo, Welt") == "Hallo, Welt"
    assert hermes_daemon._coerce_reply("Hello, world") == "Hello, world"
    assert hermes_daemon._coerce_reply({"final_response": "Schritt 1"}) == "Schritt 1"
    assert hermes_daemon._coerce_reply({"final_response": "Error: no"}) == "Error: no"
