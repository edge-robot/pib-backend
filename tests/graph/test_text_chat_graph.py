"""Real service/action graph proof for the text-only chat services (task-16).

Closes review-001 finding 1. Needs rclpy, the built ``datatypes`` package and
a DDS middleware, so it is skipped everywhere else (see docs/bob-text-chat.md
for the docker command). Three DDS participants take part in every test:

* the ``chat`` action server, a separate PROCESS (``fake_chat_server.py``),
* the node under test, wired like ``main()`` (own ack executor thread),
* a service caller on its own rclpy Context, standing in for the browser's
  rosbridge.

Nothing is mocked between them: goals, acks, results, cancels and service
calls travel through the real rmw. The server is scripted, not the real chat
node: it records what it gets and acts on the goal text.
"""

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("datatypes.action")

from datatypes.srv import GetChatIsListening, SendChatMessage  # noqa: E402
from rclpy.context import Context  # noqa: E402
from rclpy.executors import MultiThreadedExecutor, SingleThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402

from voice_assistant.text_chat_service import TextChatServiceNode  # noqa: E402

FAKE = str(Path(__file__).with_name("fake_chat_server.py"))
_domain = [40 + os.getpid() % 40]


class Graph:
    """One isolated DDS domain: fake server process + node under test + caller."""

    def __init__(self, tmp_path, *, start_server=True, workers=1, **node_kwargs):
        _domain[0] = 40 + (_domain[0] - 39) % 60  # new domain per test
        self.domain = _domain[0]
        self.dir = tmp_path
        self.env = {**os.environ, "ROS_DOMAIN_ID": str(self.domain),
                    "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST"}
        self.server = None
        if start_server:
            self.start_server()
        self.ctx = Context()
        rclpy.init(context=self.ctx, domain_id=self.domain)
        self.node = TextChatServiceNode(context=self.ctx, **node_kwargs)
        # Same wiring as main(): service executor (here with `workers`
        # threads, 1 = the starvation case) and a separate ack executor.
        self.service_exec = MultiThreadedExecutor(num_threads=workers, context=self.ctx)
        self.service_exec.add_node(self.node)
        self.ack_exec = SingleThreadedExecutor(context=self.ctx)
        self.ack_exec.add_node(self.node.client_node)
        self.threads = [threading.Thread(target=e.spin, daemon=True)
                        for e in (self.service_exec, self.ack_exec)]
        self.caller_ctx = Context()
        rclpy.init(context=self.caller_ctx, domain_id=self.domain)
        self.caller = Node("browser_stand_in", context=self.caller_ctx)
        self.caller_exec = SingleThreadedExecutor(context=self.caller_ctx)
        self.caller_exec.add_node(self.caller)
        self.threads.append(threading.Thread(target=self.caller_exec.spin, daemon=True))
        for t in self.threads:
            t.start()
        self.send_cli = self.caller.create_client(SendChatMessage, "send_chat_message")
        self.listen_cli = self.caller.create_client(GetChatIsListening, "get_chat_is_listening")
        assert self.send_cli.wait_for_service(timeout_sec=10)
        assert self.listen_cli.wait_for_service(timeout_sec=10)

    def start_server(self):
        self.server = subprocess.Popen([sys.executable, FAKE, str(self.dir)], env=self.env)
        deadline = time.time() + 20
        while not (self.dir / "ready").exists():
            assert time.time() < deadline and self.server.poll() is None, "fake server down"
            time.sleep(0.05)

    def send(self, chat_id, content, timeout=30):
        """Start a send_chat_message call; returns a Future-like waiter."""
        req = SendChatMessage.Request()
        req.chat_id, req.content = chat_id, content
        fut = self.send_cli.call_async(req)
        done = threading.Event()
        fut.add_done_callback(lambda _f: done.set())
        return lambda: (done.wait(timeout) and fut.result()) or pytest.fail("no answer")

    def call(self, chat_id, content, timeout=30):
        return self.send(chat_id, content, timeout)()

    def rows(self, name):
        path = self.dir / name
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines()]

    def release(self):
        (self.dir / "release").touch()

    def wait_for(self, pred, timeout=15):
        end = time.time() + timeout
        while time.time() < end:
            if pred():
                return True
            time.sleep(0.05)
        return False

    def close(self):
        for e in (self.service_exec, self.ack_exec, self.caller_exec):
            e.shutdown(timeout_sec=1)
        self.node.client_node.destroy_node()
        self.node.destroy_node()
        self.caller.destroy_node()
        rclpy.shutdown(context=self.ctx)
        rclpy.shutdown(context=self.caller_ctx)
        if self.server:
            self.server.terminate()
            self.server.wait(10)


@pytest.fixture
def make_graph(tmp_path):
    graphs = []

    def make(**kw):
        g = Graph(tmp_path, **kw)
        graphs.append(g)
        return g

    yield make
    for g in graphs:
        g.close()


def test_listening_is_always_false(make_graph):
    g = make_graph()
    req = GetChatIsListening.Request()
    req.chat_id = "c1"
    fut = g.listen_cli.call_async(req)
    end = time.time() + 10
    while not fut.done() and time.time() < end:
        time.sleep(0.02)
    assert fut.result().listening is False


def test_send_reaches_chat_action_and_frees_chat_after_result(make_graph):
    g = make_graph()
    res = g.call("chat-a", "hello bob")
    assert res.successful and res.turn_id and res.status_reason == ""
    # The goal arrived over the real action protocol with the forwarded fields.
    assert g.rows("goals.jsonl") == [{"text": "hello bob", "chat_id": "chat-a",
                                      "turn_id": res.turn_id, "generate_code": False}]
    # The fake succeeded at once, so the same chat is free again.
    assert g.wait_for(lambda: g.call("chat-a", "again").successful)


def test_second_send_is_busy_until_the_turn_really_ends(make_graph):
    g = make_graph()
    first = g.call("chat-a", "hold 1")
    assert first.successful
    assert g.wait_for(lambda: len(g.rows("goals.jsonl")) == 1)
    busy = g.call("chat-a", "second")
    assert not busy.successful and busy.status_reason == "turn_in_progress"
    assert len(g.rows("goals.jsonl")) == 1  # the refused send made no goal
    other = g.call("chat-b", "other chat")  # a different chat is not blocked
    assert other.successful
    g.release()
    assert g.wait_for(lambda: g.call("chat-a", "after").successful)


def test_action_server_absent_is_unavailable_not_a_hang(make_graph):
    g = make_graph(start_server=False, server_wait_s=0.5)
    res = g.call("chat-a", "hi")
    assert not res.successful and res.status_reason == "chat_action_unavailable"
    # Nothing was left busy: once the server shows up the chat works.
    g.start_server()
    assert g.wait_for(lambda: g.call("chat-a", "hi").successful)


def test_rejected_goal_is_reported_and_frees_the_chat(make_graph):
    g = make_graph()
    res = g.call("chat-a", "reject me")
    assert not res.successful and res.status_reason == "chat_goal_rejected"
    assert g.call("chat-a", "fine now").successful


def test_aborted_goal_frees_the_chat(make_graph):
    g = make_graph()
    assert g.call("chat-a", "fail").successful  # accept precedes the outcome
    assert g.wait_for(lambda: g.call("chat-a", "next").successful)


def test_ack_timeout_keeps_chat_busy_then_late_goal_is_cancelled(make_graph):
    g = make_graph(accept_wait_s=0.5)
    res = g.call("chat-a", "slow:2:x")
    assert not res.successful and res.status_reason == "chat_goal_timeout"
    busy = g.call("chat-a", "overlap")
    assert busy.status_reason == "turn_in_progress"
    # The goal was accepted late: the node cancels it and sees it end.
    assert g.wait_for(lambda: len(g.rows("cancels.jsonl")) == 1, timeout=20)
    assert g.wait_for(lambda: g.call("chat-a", "free").successful, timeout=20)
    assert [r["text"] for r in g.rows("goals.jsonl")][:1] == ["slow:2:x"]


def test_watchdog_cancels_a_stuck_turn_and_a_honoured_cancel_frees_the_chat(make_graph):
    g = make_graph(turn_watchdog_s=0.5)
    assert g.call("chat-a", "hold 2").successful
    assert g.wait_for(lambda: len(g.rows("cancels.jsonl")) == 1)
    assert g.wait_for(lambda: g.call("chat-a", "free").successful)


def test_rejected_cancel_does_not_free_the_chat(make_graph):
    g = make_graph(turn_watchdog_s=0.5)
    assert g.call("chat-a", "stubborn 3").successful
    assert g.wait_for(lambda: len(g.rows("cancels.jsonl")) >= 1)
    time.sleep(1.0)  # the cancel was rejected; the turn is still running
    busy = g.call("chat-a", "overlap")
    assert busy.status_reason == "turn_in_progress"
    assert len(g.rows("goals.jsonl")) == 1
    g.release()  # only the real end frees the chat
    assert g.wait_for(lambda: g.call("chat-a", "free").successful)


def test_one_service_worker_three_chats_acks_still_arrive(make_graph):
    """Finding 3 on a real executor: acks need no service worker."""
    g = make_graph(workers=1, accept_wait_s=20)
    waiters = [g.send(f"chat-{i}", f"slow:0.5:{i}") for i in range(3)]
    results = [w() for w in waiters]
    assert all(r.successful for r in results), [r.status_reason for r in results]
    assert len({r.turn_id for r in results}) == 3
    g.release()


def test_real_entry_point_serves_the_graph(tmp_path):
    """``python -m voice_assistant.text_chat_service`` (the ``main`` wiring)."""
    domain = 40 + (os.getpid() + 7) % 60
    env = {**os.environ, "ROS_DOMAIN_ID": str(domain),
           "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST"}
    server = subprocess.Popen([sys.executable, FAKE, str(tmp_path)], env=env)
    svc = subprocess.Popen([sys.executable, "-m", "voice_assistant.text_chat_service"], env=env)
    ctx = Context()
    rclpy.init(context=ctx, domain_id=domain)
    node = Node("caller", context=ctx)
    ex = SingleThreadedExecutor(context=ctx)
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
    try:
        cli = node.create_client(SendChatMessage, "send_chat_message")
        assert cli.wait_for_service(timeout_sec=30)
        req = SendChatMessage.Request()
        req.chat_id, req.content = "c", "via main"
        deadline = time.time() + 30
        res = None
        while time.time() < deadline:  # the fake server may still be starting
            fut = cli.call_async(req)
            while not fut.done() and time.time() < deadline:
                time.sleep(0.02)
            res = fut.result()
            if res.successful:
                break
            time.sleep(0.3)
        assert res.successful and res.turn_id
        names = {n for n, _ in node.get_node_names_and_namespaces()}
        assert "text_chat_service" in names
        assert not any("assistant" in n or "camera" in n for n in names)
    finally:
        ex.shutdown(timeout_sec=1)
        node.destroy_node()
        rclpy.shutdown(context=ctx)
        svc.terminate()
        server.terminate()
        svc.wait(10)
        server.wait(10)
