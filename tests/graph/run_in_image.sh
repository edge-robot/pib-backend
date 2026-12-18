#!/usr/bin/env bash
# Run the graph proofs offline in the approved test image (task-16).
#   docker run --rm --network none -v "$PWD":/src:ro --entrypoint bash \
#     bob-test-ros:<tag> /src/tests/graph/run_in_image.sh [pytest args]
#
# Why an overlay: the image ships its own installed copies of voice_assistant,
# pib_hermes_config and pib_api_client, and its entrypoint puts them first on
# PYTHONPATH. A plain "-e PYTHONPATH=/src/..." therefore tests the image's
# copy. The links below put THIS checkout first; test_real_chat_graph.py
# asserts the loaded file paths.
set -e
set +u
source /opt/ros/jazzy/setup.bash
source /app/ros2_ws/install/setup.bash
OV=/tmp/overlay
mkdir -p "$OV" /tmp/run
ln -sfn /src/ros_packages/voice_assistant/voice_assistant "$OV/voice_assistant"
ln -sfn /src/pib_hermes_config/pib_hermes_config "$OV/pib_hermes_config"
ln -sfn /src/pib_api/client/pib_api_client "$OV/pib_api_client"
ln -sfn /src/public_api_client/public_api_client "$OV/public_api_client"
ln -sfn /src/pib_api/flask/provider_registry.py "$OV/provider_registry.py"
export PYTHONPATH="$OV:$PYTHONPATH"
export PYTHONDONTWRITEBYTECODE=1
cd /tmp/run
exec python3 -m pytest -p no:cacheprovider -c /dev/null --rootdir=/tmp/run \
  /src/tests/graph "${@:--v -s}"
