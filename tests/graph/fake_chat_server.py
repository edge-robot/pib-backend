"""Scripted ``chat`` action server for the real-graph proof (task-16, finding 1).

Runs as its own process (its own DDS participant) so the goals, acks, results
and cancels cross a real rmw boundary. It is NOT the chat node: it only
records what it receives and behaves as the goal text tells it to.

  text starts with   behaviour
  ----------------   ---------------------------------------------------------
  reject             goal callback answers REJECT
  slow:<sec>:...     goal callback sleeps <sec> before ACCEPT (late ack)
  hold               executes until <dir>/release exists, or until cancelled
  stubborn           like hold, but cancel requests are REJECTed
  fail               execute aborts at once
  (anything else)    succeeds at once

Every goal is appended to <dir>/goals.jsonl; every cancel request to
<dir>/cancels.jsonl; <dir>/ready appears when the server is up.
"""

import json
import os
import sys
import time

import rclpy
from datatypes.action import Chat
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node


def main() -> None:
    directory = sys.argv[1]
    rclpy.init()
    node = Node("fake_chat_server")

    def log(name: str, row: dict) -> None:
        with open(os.path.join(directory, name), "a") as fh:
            fh.write(json.dumps(row) + "\n")

    def on_goal(goal) -> GoalResponse:
        log("goals.jsonl", {"text": goal.text, "chat_id": goal.chat_id,
                            "turn_id": goal.turn_id, "generate_code": goal.generate_code})
        if goal.text.startswith("reject"):
            return GoalResponse.REJECT
        if goal.text.startswith("slow:"):
            time.sleep(float(goal.text.split(":")[1]))
        return GoalResponse.ACCEPT

    def on_cancel(goal_handle) -> CancelResponse:
        text = goal_handle.request.text
        log("cancels.jsonl", {"text": text})
        return CancelResponse.REJECT if text.startswith("stubborn") else CancelResponse.ACCEPT

    def execute(goal_handle):
        text = goal_handle.request.text
        if text.startswith("fail"):
            goal_handle.abort()
            return Chat.Result()
        if text.startswith(("hold", "stubborn", "slow:")):
            while not os.path.exists(os.path.join(directory, "release")):
                if goal_handle.is_cancel_requested:
                    goal_handle.canceled()
                    return Chat.Result()
                time.sleep(0.02)
        goal_handle.succeed()
        result = Chat.Result()
        result.text = "ok"
        return result

    group = ReentrantCallbackGroup()
    ActionServer(node, Chat, "chat", execute_callback=execute, goal_callback=on_goal,
                 cancel_callback=on_cancel, callback_group=group)
    open(os.path.join(directory, "ready"), "w").close()
    executor = MultiThreadedExecutor(num_threads=8)
    executor.add_node(node)
    executor.spin()


if __name__ == "__main__":
    main()
