# Bob text-only chat services (task-16, ADR D24)

`text_chat_service` (`voice_assistant/text_chat_service.py`) offers the two ROS
services the browser needs, without the audio assistant:

| Service | Type | Behaviour |
|---|---|---|
| `/get_chat_is_listening` | `datatypes/srv/GetChatIsListening` (`chat_id` -> `listening`) | always `false` |
| `/send_chat_message` | `datatypes/srv/SendChatMessage` (`chat_id`, `content` -> `successful`, `turn_id`, `status_reason`) | forwards one `datatypes/action/Chat` goal to the `chat` action |

`successful=false` carries a `status_reason`: `invalid_request`,
`turn_in_progress` (existing word), `chat_action_unavailable`,
`chat_goal_rejected`, `chat_goal_timeout`. No retry, no fallback. The chat node
does the D14 owner lookup before any write or dispatch; a refusal there ends
the goal as aborted and no reply is stored.

## Isolated launch (opt-in; nothing starts it by default)

Run inside the private Bob ROS network, never on the installed robot graph:

```bash
export ROS_DOMAIN_ID=<run-private id> ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export PIB_OLLAMA_BASE_URL=http://host.docker.internal:11434   # Bob's pinned local model
ros2 launch voice_assistant bob_text_chat.launch.py
# or, one process each: ros2 run voice_assistant chat ; ros2 run voice_assistant text_chat_service
```

This starts only `chat` and `text_chat_service`: no `assistant`, recorder,
player or token service, no audio device. Eva's `launch.py` is unchanged.

## Tests

```bash
python -m pytest -c tests/pytest.ini --rootdir=. tests/unit/test_text_chat_service.py
```
The action transport is a loopback to the real `ChatNode._execute_chat_turn`
(rclpy is stubbed as in the other node tests). A live DDS run needs the built
`datatypes` package and is the deployment proof of task-12.
