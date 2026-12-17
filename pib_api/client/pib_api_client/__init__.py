"""HTTP transport of the pib API client.

``send_request`` is the one place every client call goes through. Bob's chat
lines (ADR D10/D14) need a stricter transport than Eva's: ``local_only=True``
checks the real target before sending, ignores proxy settings and never
follows a redirect. It is a per-call opt-in so Eva keeps her plain ``urlopen``.

Pattern: transport adapter. The local-route table is mirrored from
``pib_hermes_config.build_assistant`` on purpose: this package must stay
importable without the Hermes packages (the motor and button nodes import it).
A shared URL table in the tests keeps the two copies from drifting.
"""

import os
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlparse
from urllib.request import (
    HTTPRedirectHandler,
    ProxyHandler,
    Request,
    build_opener,
    urlopen,
)
import json
import logging

logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] [%(asctime)s] [%(process)d] [%(filename)s:%(lineno)s]: %(message)s",
)

URL_PREFIX = os.getenv("FLASK_API_BASE_URL", "http://localhost:5000")


#: The device's own Flask API: compose name or loopback, fixed port, plain http.
LOCAL_API_HOSTS = ("flask-app", "localhost", "127.0.0.1", "::1")
LOCAL_API_PORT = 5000
#: Every local-only write goes to a chat route; nothing else may carry Bob's text.
LOCAL_API_CHAT_PATH = "/voice-assistant/chat/"
#: Bound for one local-only call; the API is on this device, so no long wait.
LOCAL_ONLY_TIMEOUT = 10


class _NoRedirect(HTTPRedirectHandler):
    """Turn every 3xx into an HTTPError: a verified route cannot hand the text on."""

    def redirect_request(self, *_args, **_kwargs):
        return None


def is_local_api_target(url: str) -> bool:
    """True when ``url`` (a full request URL) really points at this device's API.

    Checked on the URL that is about to be sent, not on a configured base:
    scheme http, an allowed host, the API port, no credentials, no query,
    no fragment and the chat route path.
    """
    try:
        parts = urlparse(str(url or ""))
        return (
            parts.scheme == "http"
            and (parts.hostname or "").lower() in LOCAL_API_HOSTS
            and parts.port == LOCAL_API_PORT
            and not parts.username
            and not parts.password
            and not parts.query
            and not parts.fragment
            # No path prefix in front of the API: an old "/legacy" route on the
            # same host and port is not this device's chat API.
            and parts.path.startswith(LOCAL_API_CHAT_PATH)
        )
    except (ValueError, TypeError):
        return False


def _send_local_only(request: Request) -> (bool, dict[str, Any]):
    """One call to the device's own API: target checked, no proxy, no redirect.

    Failures are reported to the caller as ``(False, None)`` and logged with a
    reason only: the URL carries the chat id and the body carries the text.
    """
    if not is_local_api_target(request.full_url):
        logging.error("local-only request refused reason=target_not_local")
        return False, None
    opener = build_opener(ProxyHandler({}), _NoRedirect())
    try:
        with opener.open(request, timeout=LOCAL_ONLY_TIMEOUT) as response:
            return True, json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        logging.error(f"local-only request failed reason=status_{error.code}")
    except Exception as error:  # noqa: BLE001 - reported as a failed write
        logging.error(f"local-only request failed reason={type(error).__name__}")
    return False, None


def send_request(
    request: Request, *, local_only: bool = False
) -> (bool, dict[str, Any]):
    """Send ``request``; ``(ok, parsed JSON)`` and never raises.

    ``local_only=True`` is the per-call transport contract for Bob's lines.
    """
    if local_only:
        return _send_local_only(request)
    try:
        with urlopen(request) as response:
            response_data = response.read().decode("utf-8")
            response_json = json.loads(response_data)
        return True, response_json

    except HTTPError as error:
        response_body = error.fp.read().decode() if error.fp is not None else ""
        payload_bytes = len(request.data) if request.data is not None else 0
        response_snippet = response_body[:300]

        logging.error(
            f"Error sending HTTP-Request, received following response from server: \n"
            + f"\tstatus: {error.code},\n"
            + f"\treason: {error.reason},\n"
            + f"\tresponse-body: {response_snippet}\n"
            + f"Request that caused the error:\n"
            + f"\turl: {request.full_url},\n"
            + f"\tmethod: {request.method},\n"
            + f"\tpayload-bytes: {payload_bytes},\n"
        )

    except Exception as error:
        logging.error(f"Error communicating with pib API: {error}")

    return False, None
