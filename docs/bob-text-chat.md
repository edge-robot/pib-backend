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
```

Use the launch file. It is the only supported start: it sets
`PIB_CHAT_TEXT_ONLY=1` on the `chat` node. A bare `ros2 run voice_assistant chat`
does NOT set it and brings back the camera client and the head/attention
bindings, so it must not be used for Bob. If you need two processes by hand,
start each in its own shell or as a background job, with the flag on the chat
node only:

```bash
PIB_CHAT_TEXT_ONLY=1 ros2 run voice_assistant chat &      # process 1
ros2 run voice_assistant text_chat_service &              # process 2
```

This starts only `chat` and `text_chat_service`: no `assistant`, recorder,
player or token service, no audio device. Eva's `launch.py` is unchanged.

The launch sets `PIB_CHAT_TEXT_ONLY=1` for the `chat` node only. With it the
node creates no `get_camera_image` client and binds no attention (no
`apply_joint_trajectory` client, no `/doa_angle`, `face_center`,
`/speech_detected` or detection subscriptions). Unset, `chat` is unchanged for
Eva. The action server and D14 code path are the same in both modes.

The service adapter runs its action client on a second node
(`text_chat_service_client`) spun by its own thread, so goal acknowledgements
never wait for a service worker. A chat stays busy until the turn's result, or
a cancel answer saying the goal is gone or finished; a cancel request alone
does not free it. If the result cannot be observed, the send answers
`chat_result_unobservable` and the goal is cancelled.

## Tests

```bash
python -m pytest -c tests/pytest.ini --rootdir=. tests/unit/test_text_chat_service.py
```
The unit file is a loopback to the real `ChatNode._execute_chat_turn` (rclpy is
stubbed as in the other node tests).

Real graph proof (`tests/graph`, skipped without rclpy and `datatypes`). It runs
offline in the approved test image `bob-test-ros`. The image carries its own
installed `voice_assistant`, `pib_hermes_config` and `pib_api_client` and puts
them first on `PYTHONPATH`, so `run_in_image.sh` links THIS checkout in front
and `test_real_chat_graph.py` asserts the loaded file paths:

```bash
docker run --rm --network none -v "$PWD":/src:ro --entrypoint bash \
  bob-test-ros:<tag> /src/tests/graph/run_in_image.sh
```

Two suites:

* `test_text_chat_graph.py`: a scripted `chat` server (own process) for fault
  timing: late ack, refused cancel, one-worker starvation. Not the real node.
* `test_real_chat_graph.py`: the production turn. The real `voice_assistant.chat`
  node (`PIB_CHAT_TEXT_ONLY=1`), the real `text_chat_service` entry point, a
  local API stand-in on 127.0.0.1:5000 (`fake_local_api.py`, synthetic state;
  it also plays the model behind `/build-assistant/turn`) and a caller on its
  own rclpy context. It checks the assistant final on `chat_messages` against
  the returned chat and turn id, the owner lookup before both writes and the
  dispatch, zero writes and dispatch for missing owner, conflict and lookup
  failure, and the graph inventory (one provider per service, no audio or
  hardware endpoint, no extra publisher or client).

The unit file is the loopback to `ChatNode._execute_chat_turn` with rclpy stubbed.
