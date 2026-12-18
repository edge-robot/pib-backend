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
offline in the approved test image `bob-test-ros` (built datatypes, rclpy,
Fast DDS), with the sources mounted over the image's `voice_assistant`:

```bash
docker run --rm --network none -v "$PWD":/src:ro \
  -e PYTHONPATH=/src/ros_packages/voice_assistant:$PYTHONPATH \
  bob-test-ros:<tag> bash -c 'cd /tmp && python3 -m pytest -p no:cacheprovider -c /dev/null --rootdir=/tmp /src/tests/graph -v'
```
It starts a scripted `chat` action server as its own process, the service node
(wired like `main`) and a caller on a separate rclpy context, and drives real
services, goals, acks, results and cancels over DDS. The scripted server is not
the real chat node; D14 behaviour is proven by the unit file.
