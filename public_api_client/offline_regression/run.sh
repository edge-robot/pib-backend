#!/usr/bin/env bash
# Run the offline Bob regression for one git revision in the pinned local image.
# Usage: run.sh <git-rev> <base|head>
# Pattern: clean `git archive` export mounted read-only ahead of the baked code
# (PYTHONPATH), no network, approved hostname mapped to loopback, no keys.
set -euo pipefail
REV="${1:?git revision}"; EXPECT="${2:?base|head}"
IMAGE="sha256:70da8d0a57f6f9a315daaa6290ccf41cd11f3a770f9db1efd2435f1b7d5245ba"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(git -C "$HERE" rev-parse --show-toplevel)"
EXPORT="$(mktemp -d)"; trap 'rm -rf "$EXPORT"' EXIT
git -C "$REPO" archive "$REV" pib_hermes_config public_api_client | tar -x -C "$EXPORT"
# The harness itself always comes from the working tree, not the revision.
cp -r "$HERE" "$EXPORT/harness"
docker run --rm --network none --add-host host.docker.internal:127.0.0.1 \
  -e EXPECT="$EXPECT" -e REV_ROOT=/opt/rev \
  -e PYTHONPATH=/opt/rev/public_api_client:/opt/rev/pib_hermes_config -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$EXPORT:/opt/rev:ro" --entrypoint python3 "$IMAGE" \
  -I -c "import sys,os;sys.path[:0]=os.environ['PYTHONPATH'].split(':');import pytest;sys.exit(pytest.main(['-q','-s','-p','no:logging','--tb=short','-p','no:cacheprovider','--rootdir=/tmp','-c','/dev/null','/opt/rev/harness/test_bob_hermes_0_19.py']))"
