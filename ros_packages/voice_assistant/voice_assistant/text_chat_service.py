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
from rclpy.executors import MultiThreadedExecutor, SingleThreadedExecutor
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
REASON_RESULT_UNOBSERVABLE = "chat_result_unobservable"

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
# action_msgs/CancelGoal return codes that prove the goal is not running.
_CANCEL_UNKNOWN_GOAL = 2
_CANCEL_TERMINATED = 3


class TextChatServiceNode(Node):
    """Offers ``send_chat_message`` and ``get_chat_is_listening`` without audio."""

    def __init__(
        self,
        *,
        server_wait_s: float = SERVER_WAIT_S,
        accept_wait_s: float = ACCEPT_WAIT_S,
        turn_watchdog_s: float = TURN_WATCHDOG_S,
        timer_factory: Callable[..., Any] = threading.Timer,
        context: Any = None,
    ):
        # ``context`` is None in production (the default context); the graph
        # test passes its own so several participants can live in one process.
        super().__init__("text_chat_service", context=context)
        self._server_wait_s = server_wait_s
        self._accept_wait_s = accept_wait_s
        self._turn_watchdog_s = turn_watchdog_s
        self._timer_factory = timer_factory
        self._turns = TextTurnRegistry()
        self._turns_lock = threading.Lock()

        # Review-001 finding 3: a service callback waits for the goal answer, so
        # that answer must never need a worker of the service executor. The
        # action client lives on its own node, spun by its own thread
        # (``main``); any number of blocked sends, even with one service
        # worker, cannot starve the acknowledgement.
        group = ReentrantCallbackGroup()
        self.client_node = Node("text_chat_service_client", context=context)
        self.chat_client: ActionClient = ActionClient(
            self.client_node, Chat, "chat"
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
            # A timed-out acknowledgement keeps the chat busy (see _send_goal);
            # every other failure means no goal exists, so the chat is free.
            if reason != REASON_GOAL_TIMEOUT:
                self._finish(turn_id)
            response.status_reason = reason
            return response

        if not self._watch_result(goal_handle, turn_id):
            response.status_reason = REASON_RESULT_UNOBSERVABLE
            return response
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
            # We do not know whether the goal exists. The chat stays busy until
            # the answer arrives: an accepted late goal is cancelled and
            # observed to its end, anything else frees the chat.
            future.add_done_callback(lambda f: self._settle_late_goal(f, turn_id))
            return None, REASON_GOAL_TIMEOUT
        try:
            goal_handle = future.result()
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warning(f"chat goal failed: {type(exc).__name__}")
            return None, REASON_ACTION_UNAVAILABLE
        if goal_handle is None or not getattr(goal_handle, "accepted", False):
            return None, REASON_GOAL_REJECTED
        return goal_handle, ""

    def _settle_late_goal(self, future: Any, turn_id: str) -> None:
        """A goal answered after the accept wait: cancel it and wait for its end."""
        try:
            handle = future.result()
            accepted = handle is not None and getattr(handle, "accepted", False)
        except Exception:  # noqa: BLE001 - the goal never existed
            accepted = False
        if not accepted:
            self._finish(turn_id)
            return
        self._watch_result(handle, turn_id, cancel_now=True)

    def _watch_result(
        self, goal_handle: Any, turn_id: str, cancel_now: bool = False
    ) -> bool:
        """Free the chat only on terminal evidence for this goal.

        A cancel request is not evidence (review-001 finding 4): the chat node
        may still be running the old turn. Returns False when the result can not
        be observed at all; the goal is then cancelled and the chat stays busy
        until the cancel answer says the goal is gone or already finished.
        """
        watchdog = self._timer_factory(
            self._turn_watchdog_s, self._expire_turn, args=(goal_handle, turn_id)
        )
        watchdog.daemon = True

        def on_result(result_future: Any) -> None:
            watchdog.cancel()
            try:
                status = result_future.result().status
            except Exception as exc:  # noqa: BLE001
                # No terminal status was seen, so do not free the chat.
                self.get_logger().warning(f"chat result lost: {type(exc).__name__}")
                self._request_cancel(goal_handle, turn_id)
                return
            # Never the chat id or the text: Bob's owner check may have refused it.
            if status != _STATUS_SUCCEEDED:
                name = {_STATUS_ABORTED: "aborted", _STATUS_CANCELED: "canceled"}.get(
                    status, str(status)
                )
                self.get_logger().warning(f"chat turn {turn_id} ended {name}")
            self._finish(turn_id)

        try:
            goal_handle.get_result_async().add_done_callback(on_result)
        except Exception as exc:  # noqa: BLE001 - observation failed after accept
            self.get_logger().warning(f"chat result not observed: {type(exc).__name__}")
            self._request_cancel(goal_handle, turn_id)
            return False
        watchdog.start()
        if cancel_now:
            self._request_cancel(goal_handle, turn_id)
        return True

    def _expire_turn(self, goal_handle: Any, turn_id: str) -> None:
        """Deadline passed: ask for cancel. The chat stays busy until it ends."""
        self.get_logger().warning(f"chat turn {turn_id} timed out; cancelling")
        self._request_cancel(goal_handle, turn_id)

    def _request_cancel(self, goal_handle: Any, turn_id: str) -> None:
        """Send a cancel; never raises. Frees the chat only if the goal is gone."""
        try:
            future = goal_handle.cancel_goal_async()
            if future is not None:
                future.add_done_callback(lambda f: self._on_cancel_answer(f, turn_id))
        except Exception as exc:  # noqa: BLE001 - denied/failed cancel: stay busy
            self.get_logger().warning(f"chat cancel failed: {type(exc).__name__}")

    def _on_cancel_answer(self, future: Any, turn_id: str) -> None:
        """Unknown goal id or already terminated = terminal evidence; else wait."""
        try:
            code = future.result().return_code
        except Exception:  # noqa: BLE001 - no answer is no evidence
            return
        if code in (_CANCEL_UNKNOWN_GOAL, _CANCEL_TERMINATED):
            self._finish(turn_id)

    def _finish(self, turn_id: str) -> None:
        with self._turns_lock:
            self._turns.finish(turn_id)


def main(args=None):
    rclpy.init(args=args)
    node = TextChatServiceNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    ack_executor = SingleThreadedExecutor()
    ack_executor.add_node(node.client_node)
    threading.Thread(target=ack_executor.spin, daemon=True).start()
    try:
        executor.spin()
    finally:
        ack_executor.shutdown()
        node.client_node.destroy_node()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
