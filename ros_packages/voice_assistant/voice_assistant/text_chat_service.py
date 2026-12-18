"""Text-only ROS chat services for the private Bob demo (task-16).

ADR D24 (with D14, D19, D21, D23): the browser needs ``/send_chat_message`` and
``/get_chat_is_listening`` to exist, but the only provider of those services is
the audio assistant (``assistant.py``), which Bob's private graph must never
start. This node is an opt-in, separate executable that offers the same two
services (same types, fields and success/error semantics) with no audio.

Pattern: a thin forwarder. It owns no state that matters beyond "one turn per
chat in flight". Everything that counts stays where it already is:

* ``/send_chat_message`` turns one accepted request into one goal for the
  existing ``chat`` action. The chat node then does D14 itself
  (``_execute_chat_turn`` -> ``lookup_chat_owner`` outside the lock, before
  both writes and before any dispatch, pinned local API for Bob). This node
  never writes a message, never decides an owner and never calls a model.
* ``/get_chat_is_listening`` answers false for every chat: nothing listens.

Failures are returned, not retried: an unavailable server, a rejected goal or a
timeout gives ``successful=False`` plus a short ``status_reason``; there is no
second attempt and no other route. Every wait is bounded.

This module deliberately does not import ``voice_assistant.assistant`` or any
audio module, so starting it never loads the audio assistant.
"""

from __future__ import annotations

import threading
from typing import Any, Callable, Optional

import rclpy
from datatypes.action import Chat
from datatypes.srv import GetChatIsListening, SendChatMessage
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

from voice_assistant.chat_turn import (
    REASON_TURN_IN_PROGRESS,
    TextTurnRegistry,
    TurnBusy,
)

# ``status_reason`` values when ``successful`` is false. The first one is the
# existing assistant's word for a busy chat; the others are new, same style.
REASON_INVALID_REQUEST = "invalid_request"
REASON_ACTION_UNAVAILABLE = "chat_action_unavailable"
REASON_GOAL_REJECTED = "chat_goal_rejected"
REASON_GOAL_TIMEOUT = "chat_goal_timeout"

# Bounds in seconds. The accept wait is short: the chat action accepts a goal
# immediately, the slow part (owner lookup, model) happens after acceptance.
SERVER_WAIT_S = 5.0
ACCEPT_WAIT_S = 10.0
# A turn that has not finished by now is cancelled so the chat is not blocked
# forever. Larger than the chat node's own Hermes timeout.
TURN_WATCHDOG_S = 300.0

# action_msgs/GoalStatus values; kept as plain numbers so this module needs no
# extra message package.
_STATUS_SUCCEEDED = 4
_STATUS_CANCELED = 5
_STATUS_ABORTED = 6


class TextChatServiceNode(Node):
    """Offers ``send_chat_message`` and ``get_chat_is_listening`` without audio."""

    def __init__(
        self,
        *,
        server_wait_s: float = SERVER_WAIT_S,
        accept_wait_s: float = ACCEPT_WAIT_S,
        turn_watchdog_s: float = TURN_WATCHDOG_S,
        timer_factory: Callable[..., Any] = threading.Timer,
    ):
        super().__init__("text_chat_service")
        self._server_wait_s = server_wait_s
        self._accept_wait_s = accept_wait_s
        self._turn_watchdog_s = turn_watchdog_s
        self._timer_factory = timer_factory
        self._turns = TextTurnRegistry()
        self._turns_lock = threading.Lock()

        # Reentrant group: a service callback waits for the goal answer, which
        # is delivered by the same executor (run with MultiThreadedExecutor).
        group = ReentrantCallbackGroup()
        self.chat_client: ActionClient = ActionClient(
            self, Chat, "chat", callback_group=group
        )
        self._listening_service = self.create_service(
            GetChatIsListening,
            "get_chat_is_listening",
            self.get_chat_is_listening,
            callback_group=group,
        )
        self._send_service = self.create_service(
            SendChatMessage,
            "send_chat_message",
            self.send_chat_message,
            callback_group=group,
        )
        self.get_logger().info("Now running TEXT CHAT SERVICES (no audio)")

    # ------------------------------------------------------------------ services

    def get_chat_is_listening(
        self, request: GetChatIsListening.Request, response: GetChatIsListening.Response
    ) -> GetChatIsListening.Response:
        """Always false: there is no audio loop that could be listening."""
        response.listening = False
        return response

    def send_chat_message(
        self, request: SendChatMessage.Request, response: SendChatMessage.Response
    ) -> SendChatMessage.Response:
        """Forward one request as one ``chat`` goal; return its turn id or a reason."""
        response.successful = False
        response.turn_id = ""
        response.status_reason = ""

        chat_id = request.chat_id or ""
        # The text is forwarded untouched; only a request with nothing to
        # send is refused here (the chat node refuses it again for Bob).
        if not chat_id.strip() or not (request.content or "").strip():
            response.status_reason = REASON_INVALID_REQUEST
            return response

        try:
            with self._turns_lock:
                turn_id = self._turns.start(chat_id, stop=lambda: None)
        except TurnBusy as busy:
            response.status_reason = busy.reason or REASON_TURN_IN_PROGRESS
            return response

        goal_handle, reason = self._send_goal(chat_id, request.content, turn_id)
        if goal_handle is None:
            self._finish(turn_id)
            response.status_reason = reason
            return response

        self._watch_result(goal_handle, turn_id)
        response.successful = True
        response.turn_id = turn_id
        return response

    # ------------------------------------------------------------------- helpers

    def _send_goal(
        self, chat_id: str, text: str, turn_id: str
    ) -> tuple[Optional[Any], str]:
        """Send the goal and wait (bounded) for the accept. -> (handle, reason)."""
        try:
            if not self.chat_client.wait_for_server(timeout_sec=self._server_wait_s):
                return None, REASON_ACTION_UNAVAILABLE
            goal = Chat.Goal()
            goal.text = text
            goal.chat_id = chat_id
            goal.generate_code = False
            goal.turn_id = turn_id
            future = self.chat_client.send_goal_async(goal)
        except Exception as exc:  # noqa: BLE001 - any transport fault is "unavailable"
            self.get_logger().warning(f"chat goal not sent: {type(exc).__name__}")
            return None, REASON_ACTION_UNAVAILABLE

        answered = threading.Event()
        future.add_done_callback(lambda _f: answered.set())
        if not answered.wait(self._accept_wait_s):
            # A goal accepted after we gave up must not run unobserved.
            future.add_done_callback(self._cancel_late_goal)
            return None, REASON_GOAL_TIMEOUT
        try:
            goal_handle = future.result()
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warning(f"chat goal failed: {type(exc).__name__}")
            return None, REASON_ACTION_UNAVAILABLE
        if goal_handle is None or not getattr(goal_handle, "accepted", False):
            return None, REASON_GOAL_REJECTED
        return goal_handle, ""

    def _cancel_late_goal(self, future: Any) -> None:
        try:
            handle = future.result()
            if handle is not None and getattr(handle, "accepted", False):
                handle.cancel_goal_async()
        except Exception:  # noqa: BLE001 - nothing left to clean up
            pass

    def _watch_result(self, goal_handle: Any, turn_id: str) -> None:
        """Free the chat when the turn ends; cancel it if it never does."""
        watchdog = self._timer_factory(
            self._turn_watchdog_s, self._expire_turn, args=(goal_handle, turn_id)
        )
        watchdog.daemon = True
        watchdog.start()

        def on_result(result_future: Any) -> None:
            watchdog.cancel()
            try:
                status = result_future.result().status
            except Exception as exc:  # noqa: BLE001
                self.get_logger().warning(f"chat result lost: {type(exc).__name__}")
                status = None
            # Never the chat id or the text: Bob's owner check may have refused it.
            if status not in (_STATUS_SUCCEEDED, None):
                name = {_STATUS_ABORTED: "aborted", _STATUS_CANCELED: "canceled"}.get(
                    status, str(status)
                )
                self.get_logger().warning(f"chat turn {turn_id} ended {name}")
            self._finish(turn_id)

        goal_handle.get_result_async().add_done_callback(on_result)

    def _expire_turn(self, goal_handle: Any, turn_id: str) -> None:
        self.get_logger().warning(f"chat turn {turn_id} timed out; cancelling")
        try:
            goal_handle.cancel_goal_async()
        finally:
            self._finish(turn_id)

    def _finish(self, turn_id: str) -> None:
        with self._turns_lock:
            self._turns.finish(turn_id)


def main(args=None):
    rclpy.init(args=args)
    node = TextChatServiceNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
