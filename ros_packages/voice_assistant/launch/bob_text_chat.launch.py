"""Opt-in private launch for Bob's text-only chat path (task-16, ADR D24).

Starts only the chat node (action server ``chat``) and the text-only service
adapter. It does not start the audio assistant, recorder, player or token
service, so no audio device or installed voice provider is involved.
Eva's ``launch.py`` is untouched; nothing starts this file by default.

Isolation (ROS_DOMAIN_ID, ROS_AUTOMATIC_DISCOVERY_RANGE, private network) is
the caller's job and is inherited from the environment, see
docs/bob-text-chat.md.
"""

import os

from launch_ros.actions import Node

from launch import LaunchDescription


def generate_launch_description() -> LaunchDescription:
    chat_env = {
        name: os.environ[name]
        for name in ("PIB_HERMES_TIMEOUT", "PIB_HERMES_BIN", "PIB_HERMES_PROFILES_DIR")
        if name in os.environ
    }
    # Text-only mode: the chat node skips camera and head-motor bindings.
    chat_env["PIB_CHAT_TEXT_ONLY"] = "1"
    return LaunchDescription(
        [
            Node(package="voice_assistant", executable="chat", additional_env=chat_env),
            Node(package="voice_assistant", executable="text_chat_service"),
        ]
    )
