"""Bob's text-only ROS services reach the real chat turn and nothing else (task-16).

ADR D24, D14, D19, D21; tasks-005 task-16; review-001-task-12 finding 3.

What is real here: the two service handlers of ``TextChatServiceNode`` and the
real ``ChatNode._execute_chat_turn`` (D14 owner lookup, both writes, the local
API, the real ``pib_api_client``) from ``test_bob_local_turn``. What is not:
rclpy. The action transport is a loopback client that hands the goal the
service built to the real turn and reports the goal status back, so the test
checks one goal, one turn id and one owner lookup before any write. A live DDS
graph needs the generated ``datatypes`` package, which no image on the dev host
can build offline; see docs/bob-text-chat.md for the graph run for a device-side
or CI environment.
"""

from __future__ import annotations

import socket
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from pib_hermes_config import build_assistant
from pib_hermes_config.build_assistant import BOB_ID

from test_bob_local_turn import (  # noqa: F401 - shared fixtures on purpose
    CHAT,
    QUESTION,
    ThirdParty,
    chat_module,
    chat_owner_is_not_bob,
    third_party,
    wiring,
)
from test_build_assistant import (  # noqa: F401
    approved_release,
    books,
    client,
    hermes,
    local_model,
    state,
)
from test_build_assistant_lock import EVA_ID
from net_guard import only_loopback  # noqa: F401  (autouse guard)

REPO_ROOT = Path(__file__).resolve().parents[2]
REPLY = "Schritt 3: Schraube M3."


class FakeFuture:
    """The part of an rclpy future the node uses."""

    def __init__(self):
        self._done = threading.Event()
        self._value = None
        self._callbacks = []

    def set(self, value):
        self._value = value
        self._done.set()
        for callback in list(self._callbacks):
            callback(self)

    def add_done_callback(self, callback):
        self._callbacks.append(callback)
        if self._done.is_set():
            callback(self)

    def result(self):
        return self._value


class Handle:
    def __init__(self, accepted=True):
        self.accepted = accepted
        self.result_future = FakeFuture()
        self.cancelled = 0

    def get_result_async(self):
        return self.result_future

    def cancel_goal_async(self):
        self.cancelled += 1


class Result:
    def __init__(self, status):
        self.status = status


class LoopbackChat:
    """The ``chat`` action: runs the real turn for each goal it is sent."""

    def __init__(self, w, mode="run"):
        self.w = w
        self.mode = mode  # run | reject | hang | block | raise
        self.available = True
        self.goals = []
        self.handles = []
        self.release = threading.Event()
        self.finished = threading.Event()
        self.pending = []

    def wait_for_server(self, timeout_sec=None):
        return self.available

    def send_goal_async(self, goal, *_args):
        self.goals.append(goal)
        if self.mode == "raise":
            raise RuntimeError("transport down")
        future = FakeFuture()
        if self.mode == "hang":
            self.pending.append(future)
            return future
        handle = Handle(accepted=self.mode != "reject")
        self.handles.append(handle)
        future.set(handle)
        if handle.accepted:
            threading.Thread(target=self._run, args=(goal, handle), daemon=True).start()
        return future

    def _run(self, goal, handle):
        if self.mode == "block":
            assert self.release.wait(5)
        self.w.goal.request = goal
        self.w.node._execute_chat_turn(self.w.goal)
        status = 6 if self.w.goal.abort.called else 4
        handle.result_future.set(Result(status))
        self.finished.set()


@pytest.fixture()
def service(chat_module):
    """The real ``text_chat_service`` module, imported after the ROS stubs."""
    from voice_assistant import text_chat_service

    return text_chat_service


def make_node(service_module, loop, **kwargs):
    node = service_module.TextChatServiceNode(**kwargs)
    node.chat_client = loop
    node.get_logger = lambda: __import__("logging").getLogger("test.textchat")
    return node


def send(service_module, node, chat_id=CHAT, content=QUESTION):
    request = service_module.SendChatMessage.Request()
    request.chat_id = chat_id
    request.content = content
    return node.send_chat_message(request, service_module.SendChatMessage.Response())


def kinds(w):
    return [e[:2] for e in w.state.events]


# --- /get_chat_is_listening ---------------------------------------------------


def test_listening_is_false_for_any_chat_with_or_without_a_turn(wiring, service):
    loop = LoopbackChat(wiring)
    node = make_node(service, loop)
    for chat_id in (CHAT, "other", ""):
        request = service.GetChatIsListening.Request()
        request.chat_id = chat_id
        response = node.get_chat_is_listening(
            request, service.GetChatIsListening.Response()
        )
        assert response.listening is False
    assert loop.goals == []  # asking never starts anything


# --- /send_chat_message: the happy path ---------------------------------------


def test_bob_text_reaches_one_goal_and_one_correlated_final_reply(wiring, service):
    w = wiring
    loop = LoopbackChat(w)
    node = make_node(service, loop)
    response = send(service, node)
    assert loop.finished.wait(5)

    assert response.successful is True and response.status_reason == ""
    assert len(loop.goals) == 1
    goal = loop.goals[0]
    assert (goal.chat_id, goal.text, goal.generate_code) == (CHAT, QUESTION, False)
    assert goal.turn_id == response.turn_id != ""  # the one existing correlation id
    # D14: owner first (the only GET), then the question, the turn, the answer.
    assert kinds(w) == [
        ("GET", "owner"),
        ("POST", "messages"),
        ("POST", "turn"),
        ("POST", "messages"),
    ]
    assert w.state.lock_free_during_owner is True
    assert w.stored() == [QUESTION, REPLY]
    assert w.dispatches() == []
    assert w.goal.request.turn_id == response.turn_id
    assert {turn for turn, _ in w.states()} == {response.turn_id}
    assert ThirdParty.hits == []
    # The adapter itself wrote and decided nothing: its request is the only input.
    assert not hasattr(node, "create_chat_message")


def test_the_chat_is_free_again_after_the_turn_ends(wiring, service):
    w = wiring
    loop = LoopbackChat(w)
    node = make_node(service, loop)
    assert send(service, node).successful
    assert loop.finished.wait(5)
    loop.finished.clear()
    again = send(service, node)
    assert again.successful and again.turn_id != ""
    assert loop.finished.wait(5)
    assert len(loop.goals) == 2


# --- /send_chat_message: refusals made by this node --------------------------


@pytest.mark.parametrize(
    "chat_id,content", [("", QUESTION), ("  ", QUESTION), (CHAT, ""), (CHAT, "  \n")]
)
def test_a_request_without_chat_or_text_sends_no_goal(wiring, service, chat_id, content):
    loop = LoopbackChat(wiring)
    node = make_node(service, loop)
    response = send(service, node, chat_id, content)
    assert (response.successful, response.turn_id) == (False, "")
    assert response.status_reason == service.REASON_INVALID_REQUEST
    assert loop.goals == []


def test_a_second_message_while_a_turn_runs_is_busy_and_not_forwarded(wiring, service):
    w = wiring
    loop = LoopbackChat(w, mode="block")
    node = make_node(service, loop)
    first = send(service, node)
    second = send(service, node)
    assert first.successful
    assert (second.successful, second.turn_id) == (False, "")
    assert second.status_reason == "turn_in_progress"
    assert len(loop.goals) == 1
    loop.release.set()
    assert loop.finished.wait(5)


# --- /send_chat_message: the action is not there or does not answer ----------


def test_an_unavailable_action_is_reported_once_without_fallback(wiring, service):
    w = wiring
    loop = LoopbackChat(w)
    loop.available = False
    node = make_node(service, loop)
    response = send(service, node)
    assert (response.successful, response.turn_id) == (False, "")
    assert response.status_reason == service.REASON_ACTION_UNAVAILABLE
    assert loop.goals == [] and w.state.events == []
    # The failed attempt must not keep the chat busy.
    loop.available = True
    assert send(service, node).successful
    assert loop.finished.wait(5)


def test_a_transport_error_while_sending_is_unavailable_and_not_retried(wiring, service):
    loop = LoopbackChat(wiring, mode="raise")
    node = make_node(service, loop)
    response = send(service, node)
    assert response.successful is False
    assert response.status_reason == service.REASON_ACTION_UNAVAILABLE
    assert len(loop.goals) == 1
    assert wiring.state.events == []


def test_a_rejected_goal_is_reported_and_not_retried(wiring, service):
    loop = LoopbackChat(wiring, mode="reject")
    node = make_node(service, loop)
    response = send(service, node)
    assert (response.successful, response.turn_id) == (False, "")
    assert response.status_reason == service.REASON_GOAL_REJECTED
    assert len(loop.goals) == 1
    assert wiring.state.events == []


def test_no_answer_in_time_is_a_bounded_failure_and_a_late_accept_is_cancelled(
    wiring, service
):
    loop = LoopbackChat(wiring, mode="hang")
    node = make_node(service, loop, accept_wait_s=0.05)
    response = send(service, node)
    assert (response.successful, response.turn_id) == (False, "")
    assert response.status_reason == service.REASON_GOAL_TIMEOUT
    assert len(loop.goals) == 1
    # The goal is accepted after we gave up: it is cancelled, not left running.
    late = Handle(accepted=True)
    loop.pending[0].set(late)
    assert late.cancelled == 1
    assert wiring.state.events == []


def test_a_turn_that_never_ends_is_cancelled_by_the_watchdog(wiring, service):
    timers = []

    class FakeTimer:
        def __init__(self, delay, function, args=()):
            self.delay, self.function, self.args = delay, function, args
            self.daemon, self.started, self.cancelled = False, False, False
            timers.append(self)

        def start(self):
            self.started = True

        def cancel(self):
            self.cancelled = True

    loop = LoopbackChat(wiring, mode="block")
    node = make_node(service, loop, turn_watchdog_s=7, timer_factory=FakeTimer)
    assert send(service, node).successful
    (timer,) = timers
    assert timer.started and timer.delay == 7
    timer.function(*timer.args)  # the deadline passes
    assert loop.handles[0].cancelled == 1
    loop.release.set()
    assert loop.finished.wait(5)
    assert send(service, node).successful  # the chat was freed, no retry happened
    assert len(loop.goals) == 2


# --- D14 on the chat node's side, reached through the service -----------------


@pytest.mark.parametrize(
    "case", ["status_404", "status_500", "empty_owner", "broken_document"]
)
def test_an_unconfirmed_owner_gives_no_write_and_no_dispatch(wiring, service, case):
    w = wiring
    if case == "status_404":
        w.state.override["owner"] = (404, None, None)
    elif case == "status_500":
        w.state.override["owner"] = (500, None, None)
    elif case == "empty_owner":
        w.state.owner = ""
    else:
        w.state.override["owner"] = (200, None, b"{not json")
    loop = LoopbackChat(w)
    node = make_node(service, loop)
    response = send(service, node)
    assert loop.finished.wait(5)
    # The action accepted the goal; the refusal is the chat node's, after the lookup.
    assert response.successful is True
    assert kinds(w) == [("GET", "owner")]
    assert w.posts() == [] and w.dispatches() == []
    assert w.state.messages == []
    w.goal.abort.assert_called_once()
    assert loop.handles[0].result_future.result().status == 6
    assert ThirdParty.hits == []


def test_an_unreachable_api_gives_no_write_and_no_dispatch(wiring, service, monkeypatch):
    w = wiring
    free = socket.socket()
    free.bind(("127.0.0.1", 0))
    closed_port = free.getsockname()[1]
    free.close()
    monkeypatch.setenv("FLASK_API_BASE_URL", f"http://127.0.0.1:{closed_port}")
    monkeypatch.setattr(build_assistant, "API_PORT", closed_port)
    loop = LoopbackChat(w)
    node = make_node(service, loop)
    assert send(service, node).successful
    assert loop.finished.wait(5)
    assert w.state.events == []
    w.goal.abort.assert_called_once()


def test_a_conflicting_owner_gives_no_write_and_no_dispatch(wiring, service):
    w = wiring
    w.state.owner, w.state.chat_personality = EVA_ID, BOB_ID
    loop = LoopbackChat(w)
    node = make_node(service, loop)
    assert send(service, node).successful
    assert loop.finished.wait(5)
    assert [e for e in kinds(w) if e[0] == "POST"] == []
    assert w.dispatches() == []
    w.goal.abort.assert_called_once()


def test_an_aborted_turn_does_not_block_the_next_message(wiring, service):
    w = wiring
    w.state.override["owner"] = (500, None, None)
    loop = LoopbackChat(w)
    node = make_node(service, loop)
    assert send(service, node).successful
    assert loop.finished.wait(5)
    loop.finished.clear()
    w.goal.abort.reset_mock()
    w.state.override.clear()
    w.state.events.clear()
    second = send(service, node)
    assert second.successful
    assert loop.finished.wait(5)
    assert w.stored() == [QUESTION, REPLY]


# --- what loads, and what does not -------------------------------------------


def test_importing_the_adapter_loads_no_audio_assistant_and_registers_two_services():
    code = (
        "import sys, json;"
        f"sys.path[:0]=[{str(REPO_ROOT / 'tests' / 'unit')!r},"
        f"{str(REPO_ROOT / 'ros_packages' / 'voice_assistant')!r}];"
        "from ros_stubs import install_ros_stubs; install_ros_stubs();"
        "from voice_assistant import text_chat_service as m;"
        "n=m.TextChatServiceNode();"
        "print(json.dumps(sorted(k for k in sys.modules if k.startswith('voice_assistant'))))"
    )
    out = subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    ).stdout.strip().splitlines()[-1]
    import json

    loaded = json.loads(out)
    forbidden = {
        "voice_assistant.assistant",
        "voice_assistant.audio_loop",
        "voice_assistant.audio_recorder",
        "voice_assistant.audio_player",
        "voice_assistant.chat",
    }
    assert forbidden.isdisjoint(loaded), loaded
    assert "voice_assistant.text_chat_service" in loaded


def test_the_entry_point_and_the_private_launch_exist():
    setup = (REPO_ROOT / "ros_packages/voice_assistant/setup.py").read_text()
    assert '"text_chat_service = voice_assistant.text_chat_service:main"' in setup
    launch = (
        REPO_ROOT / "ros_packages/voice_assistant/launch/bob_text_chat.launch.py"
    ).read_text()
    assert 'executable="text_chat_service"' in launch
    assert 'executable="chat"' in launch
    for audio in ("assistant\"", "audio_recorder", "audio_player", "token_service"):
        assert f'executable="{audio}' not in launch
    # Eva's launch file is unchanged by this task.
    assert "text_chat_service" not in (
        REPO_ROOT / "ros_packages/voice_assistant/launch/launch.py"
    ).read_text()
