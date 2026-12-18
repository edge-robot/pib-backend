"""Production-turn graph proof for Bob's text chat (task-16, review-002 finding 1+2).

Unlike ``test_text_chat_graph.py`` (scripted ``chat`` server for fault timing),
every participant here is production code, each in its own process and DDS
participant:

* the real ``voice_assistant.chat`` node (``ChatNode``, the D14 action server)
  started with ``PIB_CHAT_TEXT_ONLY=1`` exactly as ``bob_text_chat.launch.py``
  sets it,
* the real ``voice_assistant.text_chat_service`` entry point (both services),
* ``fake_local_api.py``: the local API and model on 127.0.0.1:5000 (synthetic
  state, no key, no network),
* the caller, in this process on its own rclpy Context, standing in for the
  browser's rosbridge.

It asserts: one assistant final on ``chat_messages`` matching the returned
chat and turn; the owner lookup comes before both writes and the dispatch;
zero writes and dispatches for missing owner, conflict and lookup failure;
and the graph inventory (one provider per service, no audio or hardware
endpoint, no unrelated traffic). Skipped without rclpy/datatypes.
"""

import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("datatypes.action")

from datatypes.msg import ChatMessage  # noqa: E402
from datatypes.srv import GetChatIsListening, SendChatMessage  # noqa: E402
from rclpy.context import Context  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from std_msgs.msg import String  # noqa: E402

HERE = Path(__file__).parent
REPO = HERE.parents[1]
RUN = str(HERE / "run_module.py")
API = str(HERE / "fake_local_api.py")
REPLY = "Measure twice, cut once."
_domain = [100 + os.getpid() % 40]

#: Endpoint names that would mean audio, camera or head hardware is wired in.
FORBIDDEN = ("audio", "camera", "image", "doa", "face", "speech", "joint",
             "trajectory", "motor", "tts", "stt", "player", "recorder", "detect",
             "servo", "listen_for", "wake")

# What the text-only graph is allowed to expose (besides ROS plumbing).
EXPECTED_SERVICES = {"/send_chat_message", "/get_chat_is_listening",
                     "/create_or_update_chat_message", "/vision_prompt"}
EXPECTED_TOPICS = {"/chat_messages", "/public_api_token", "/voice_turn_trace"}


def _port_free() -> bool:
    with socket.socket() as s:
        # TIME_WAIT from the previous test's API must not read as "busy".
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", 5000))
        except OSError:
            return False
    return True


class Production:
    """API stand-in + chat node + text_chat_service + a caller on one domain."""

    def __init__(self, tmp_path):
        _domain[0] = 100 + (_domain[0] - 99) % 60
        self.domain = _domain[0]
        self.dir = tmp_path
        env = {**os.environ, "ROS_DOMAIN_ID": str(self.domain),
               "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST",
               "FLASK_API_BASE_URL": "http://127.0.0.1:5000",
               # a CLI that is not there: the probe must fail quietly, offline
               "PIB_HERMES_BIN": str(tmp_path / "no-hermes"),
               "HERMES_HOME": str(tmp_path / "hermes-home")}
        env.pop("PIB_CHAT_TEXT_ONLY", None)
        self.procs = []
        self.procs.append(subprocess.Popen([sys.executable, API, str(tmp_path)], env=env))
        self._wait(lambda: (tmp_path / "api_ready").exists(), "api")
        # Same variable the private launch file gives the chat node, nowhere else.
        self.chat = self._start("voice_assistant.chat", "chat.json",
                                {**env, "PIB_CHAT_TEXT_ONLY": "1"})
        self.svc = self._start("voice_assistant.text_chat_service", "svc.json", env)
        self.ctx = Context()
        rclpy.init(context=self.ctx, domain_id=self.domain)
        self.node = Node("browser_stand_in", context=self.ctx)
        self.messages, self.traces = [], []
        self.node.create_subscription(ChatMessage, "chat_messages",
                                      self.messages.append, 50)
        self.node.create_subscription(String, "/voice_turn_trace",
                                      lambda m: self.traces.append(json.loads(m.data)), 50)
        self.executor = SingleThreadedExecutor(context=self.ctx)
        self.executor.add_node(self.node)
        threading.Thread(target=self.executor.spin, daemon=True).start()
        self.send_cli = self.node.create_client(SendChatMessage, "send_chat_message")
        self.listen_cli = self.node.create_client(GetChatIsListening, "get_chat_is_listening")
        assert self.send_cli.wait_for_service(timeout_sec=60)
        assert self.listen_cli.wait_for_service(timeout_sec=60)
        # The send service is up before the chat action server may be; wait
        # for the real node so no test races its start-up.
        self._wait(lambda: "chat" in {n for n, _ in self.node.get_node_names_and_namespaces()},
                   "chat node", 60)
        self._wait(lambda: any(t[0] == "/chat/_action/send_goal"
                               for t in self.node.get_service_names_and_types()),
                   "chat action", 60)

    def _start(self, module, report, env):
        proc = subprocess.Popen([sys.executable, RUN, module, str(self.dir / report)], env=env)
        self.procs.append(proc)
        return proc

    @staticmethod
    def _wait(pred, what, timeout=30):
        end = time.time() + timeout
        while time.time() < end:
            if pred():
                return True
            time.sleep(0.1)
        pytest.fail(f"timed out waiting for {what}")

    def send(self, chat_id, content, timeout=60):
        req = SendChatMessage.Request()
        req.chat_id, req.content = chat_id, content
        fut = self.send_cli.call_async(req)
        self._wait(fut.done, "send_chat_message answer", timeout)
        return fut.result()

    def api(self):
        path = self.dir / "api.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines()]

    def turn_rows(self):
        """API requests of the turns, without the Hermes daemon's start-up list.

        The chat node starts its Hermes daemon in process; its pre-warm reads
        ``GET /voice-assistant/personality`` once at start. That is start-up
        traffic of the existing node, not part of any turn, and it is reported
        in the result rather than hidden.
        """
        return [r for r in self.api() if r["path"] != "/voice-assistant/personality"]

    def settle(self, chat_id):
        """Wait until the service no longer reports this chat busy."""
        def free():
            return self.send(chat_id, "probe").status_reason != "turn_in_progress"
        self._wait(free, "turn end")

    def close(self):
        self.executor.shutdown(timeout_sec=1)
        self.node.destroy_node()
        rclpy.shutdown(context=self.ctx)
        for p in reversed(self.procs):
            p.terminate()
        for p in self.procs:
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()


@pytest.fixture
def prod(tmp_path):
    if not _port_free():
        pytest.skip("127.0.0.1:5000 is busy (the checked API route is fixed)")
    p = Production(tmp_path)
    yield p
    p.close()


def test_loaded_sources_are_the_reviewed_tree(prod):
    """The processes ran this checkout, not a copy baked into the image."""
    for report in ("chat.json", "svc.json"):
        deadline = time.time() + 20
        while not (prod.dir / report).exists() and time.time() < deadline:
            time.sleep(0.1)
        paths = json.loads((prod.dir / report).read_text())
        for name, path in paths.items():
            assert path.startswith(str(REPO.resolve())), (name, path)


def test_real_turn_reaches_chat_messages_with_owner_first(prod):
    res = prod.send("chat-bob", "How deep is a footing?")
    assert res.successful and res.turn_id, res.status_reason
    deadline = time.time() + 30
    while time.time() < deadline and not any(
            m.chat_id == "chat-bob" and not m.is_user for m in prod.messages):
        time.sleep(0.1)
    assistant = [m for m in prod.messages if not m.is_user]
    assert [m.content for m in assistant] == [REPLY]
    assert assistant[0].chat_id == "chat-bob" and assistant[0].message_id
    # The user line was published too, in order, before the answer.
    assert [(m.is_user, m.content) for m in prod.messages] == [
        (True, "How deep is a footing?"), (False, REPLY)]
    # The turn trace names the same chat and the turn id the service returned.
    states = [(t["detail"]["turn_id"], t["detail"]["state"], t.get("chat_id"))
              for t in prod.traces if t.get("stage") == "turn_state"]
    deadline = time.time() + 20
    while ("%s" % res.turn_id, "completed", "chat-bob") not in states and time.time() < deadline:
        time.sleep(0.1)
        states = [(t["detail"]["turn_id"], t["detail"]["state"], t.get("chat_id"))
                  for t in prod.traces if t.get("stage") == "turn_state"]
    assert (res.turn_id, "running", "chat-bob") in states
    assert (res.turn_id, "completed", "chat-bob") in states
    # API trace: owner lookup, then user write, then dispatch, then reply write.
    rows = prod.turn_rows()
    kinds = [(r["method"], r["path"]) for r in rows]
    assert kinds[0] == ("GET", "/voice-assistant/chat/chat-bob/owner")
    posts = [r for r in rows if r["method"] == "POST"]
    assert [p["path"] for p in posts] == [
        "/voice-assistant/chat/chat-bob/messages",
        "/build-assistant/turn",
        "/voice-assistant/chat/chat-bob/messages"]
    assert rows[0]["seq"] < posts[0]["seq"]
    assert posts[0]["body"]["isUser"] is True and posts[2]["body"]["isUser"] is False
    assert posts[2]["body"]["content"] == REPLY
    assert posts[1]["body"] == {"chatId": "chat-bob", "text": "How deep is a footing?"}


@pytest.mark.parametrize("chat_id,reason", [
    ("chat-noowner", "owner 404"),
    ("chat-lookupfail", "owner 500"),
    ("chat-conflict", "owner conflicts with chat record"),
])
def test_refused_owner_means_no_write_and_no_dispatch(prod, chat_id, reason):
    res = prod.send(chat_id, "hello")
    assert res.successful, res.status_reason  # the goal is accepted, the turn refuses
    prod.settle(chat_id)
    rows = prod.turn_rows()
    assert rows and rows[0]["path"] == f"/voice-assistant/chat/{chat_id}/owner", reason
    assert [r for r in rows if r["method"] != "GET"] == [], reason
    assert not any(r["path"] == "/build-assistant/turn" for r in rows)
    assert prod.messages == [], reason


def test_isolation_inventory(prod):
    """One provider per service, no hardware endpoint, no unrelated traffic."""
    prod.send("chat-bob", "inventory")
    deadline = time.time() + 30
    while time.time() < deadline and len(prod.messages) < 2:
        time.sleep(0.1)
    node = prod.node
    nodes = {n for n, _ in node.get_node_names_and_namespaces()}
    assert nodes == {"chat", "text_chat_service", "text_chat_service_client",
                     "browser_stand_in"}, nodes

    def names(fn, n):
        return {name for name, _ in fn(n, "/")}

    inv = {}
    for n in nodes - {"browser_stand_in"}:
        inv[n] = {
            "services": names(node.get_service_names_and_types_by_node, n),
            "clients": names(node.get_client_names_and_types_by_node, n),
            "publishers": names(node.get_publisher_names_and_types_by_node, n),
            "subscribers": names(node.get_subscriber_names_and_types_by_node, n),
        }
    print("INVENTORY", json.dumps({k: {a: sorted(b) for a, b in v.items()}
                                   for k, v in sorted(inv.items())}, indent=1))

    def plumbing(name):
        return (name.startswith("/chat/_action/") or "/parameter" in name
                or name in ("/rosout", "/parameter_events")
                or name.endswith(("/get_type_description", "/get_parameters",
                                  "/set_parameters", "/list_parameters",
                                  "/describe_parameters", "/get_parameter_types",
                                  "/set_parameters_atomically")))

    everything = set()
    for n, kinds in inv.items():
        for kind, found in kinds.items():
            for name in found:
                if plumbing(name):
                    continue
                everything.add(name)
                assert not any(w in name.lower() for w in FORBIDDEN), (n, kind, name)
    # Exactly the named services, one provider each.
    providers = {}
    for n, kinds in inv.items():
        for s in kinds["services"]:
            if not plumbing(s):
                providers.setdefault(s, []).append(n)
    assert {s: len(p) for s, p in providers.items()} == {s: 1 for s in EXPECTED_SERVICES}, providers
    assert {name for n, k in inv.items() for name in k["publishers"] | k["subscribers"]
            if not plumbing(name)} == EXPECTED_TOPICS
    # No camera/attention client and no unexpected client anywhere.
    assert not [c for k in inv.values() for c in k["clients"] if not plumbing(c)]
    # Action: the chat server has one provider, the adapter's client node is its caller.
    assert any(n.startswith("/chat/_action/") for n in
               {name for name, _ in node.get_service_names_and_types()})
    # Traffic: only the three expected topics carried data (user + reply on
    # chat_messages) -- there is no other publisher to carry any.
    assert len(prod.messages) == 2
    live = {name for name, _ in node.get_topic_names_and_types() if not plumbing(name)}
    assert live <= EXPECTED_TOPICS | {"/chat/_action/feedback", "/chat/_action/status"}, live

    # The listening service is the text-only answer.
    req = GetChatIsListening.Request()
    req.chat_id = "chat-bob"
    fut = prod.listen_cli.call_async(req)
    prod._wait(fut.done, "listening answer")
    assert fut.result().listening is False


def test_unset_flag_would_bind_hardware_so_the_flag_matters(tmp_path):
    """Mutation check for finding 2: without PIB_CHAT_TEXT_ONLY the node asks for camera/head."""
    if not _port_free():
        pytest.skip("127.0.0.1:5000 is busy")
    domain = 100 + (os.getpid() + 31) % 60
    env = {**os.environ, "ROS_DOMAIN_ID": str(domain),
           "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST",
           "FLASK_API_BASE_URL": "http://127.0.0.1:5000",
           "PIB_HERMES_BIN": str(tmp_path / "no-hermes"),
           "HERMES_HOME": str(tmp_path / "hermes-home")}
    env.pop("PIB_CHAT_TEXT_ONLY", None)
    proc = subprocess.Popen([sys.executable, RUN, "voice_assistant.chat",
                             str(tmp_path / "c.json")], env=env)
    ctx = Context()
    rclpy.init(context=ctx, domain_id=domain)
    node = Node("probe", context=ctx)
    try:
        end = time.time() + 40
        clients = set()
        while time.time() < end:
            try:
                clients = {n for n, _ in node.get_client_names_and_types_by_node("chat", "/")}
            except Exception:  # node not discovered yet
                clients = set()
            if clients:
                break
            time.sleep(0.2)
        assert "/get_camera_image" in clients, clients
    finally:
        node.destroy_node()
        rclpy.shutdown(context=ctx)
        proc.terminate()
        proc.wait(10)
