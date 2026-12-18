"""Bob's fixed identity and safety rules (ADR D10).

Shared by the Flask API, the Hermes daemon, the agent client and the voice
node, so that all of them decide "is this Bob?" from the same reserved UUID and
never from a name, a model flag or a profile file that could be edited.

Three rules live here because every caller must apply them the same way:

* ``enforce_turn_owner``: the chat's owner is read from the API for every agent
  turn. A caller-supplied personality id is a claim, never the proof.
* ``is_local_url`` / ``is_daemon_url``: only fixed, named routes count as
  "this device". A private IP address proves nothing about which machine
  answers, so addresses are not accepted.
* ``local_opener``: requests to those routes ignore proxy settings and never
  follow a redirect, so a verified route cannot hand the question elsewhere.

Pattern: policy module; its only I/O is the refusal log and the owner lookup.
"""

import json
import logging
import os
import urllib.error
import urllib.request
import uuid
from typing import Callable, Optional
from urllib.parse import quote, urlparse

#: Reserved personality id. Changing it would orphan the protected profile.
BOB_ID = "b0bb0000-0000-4000-8000-00000000b0bb"
BOB_NAME = "Bob the Builder"
BOB_DESCRIPTION = (
    "Bauhilfe für den pib-Kopf (EDU): zeigt Schritte aus den lokal geladenen "
    "EDU-Büchern und merkt sich den Baufortschritt. Bewegt keine Hardware."
)

#: Compose names of this device's model host (Ollama) and of the daemon, and
#: their fixed ports. Anything else is "not local" for Bob.
MODEL_HOSTS = ("localhost", "127.0.0.1", "::1", "host.docker.internal")
MODEL_PORT = 11434
DAEMON_HOSTS = ("hermes-daemon", "localhost", "127.0.0.1", "::1")
DAEMON_PORT = 8088
#: The device's own Flask API (compose name, fixed port). Owner lookups and the
#: Bob turn send chat ids and text there, so they go nowhere else.
API_HOSTS = ("flask-app", "localhost", "127.0.0.1", "::1")
API_PORT = 5000

_LOGGER = logging.getLogger("pib.build_assistant")


class BobRefused(RuntimeError):
    """A tool-capable path was asked to serve Bob, or the policy is unproven."""

    def __init__(self):
        super().__init__("not available for Bob the Builder")


def is_bob(personality_id) -> bool:
    """True for the reserved id, however the caller spelled its case or padding."""
    return str(personality_id or "").strip().lower() == BOB_ID


def log_refusal(operation: str, reason: str) -> str:
    """Log one refusal (time, operation id, reason); returns the operation id.

    Takes no user text, tool name from a model or argument on purpose: the log
    must stay free of builder data. ``operation`` and ``reason`` are code
    constants of the caller.
    """
    operation_id = uuid.uuid4().hex
    # The log record itself carries the time.
    _LOGGER.warning(
        "bob refused operation=%s id=%s reason=%s", operation, operation_id, reason
    )
    return operation_id


def _fixed_route(url, hosts: tuple, port: int, paths: tuple) -> bool:
    try:
        parts = urlparse(str(url or ""))
        host = (parts.hostname or "").lower()
        return (
            parts.scheme == "http"
            and host in hosts
            and parts.port == port
            and not parts.username
            and not parts.password
            and not parts.query
            and not parts.fragment
            and parts.path.rstrip("/") in paths
        )
    except ValueError:
        return False


def is_local_url(url) -> bool:
    """True only for the device's own model route (compose host name, Ollama port)."""
    return _fixed_route(url, MODEL_HOSTS, MODEL_PORT, ("", "/v1"))


def is_daemon_url(url) -> bool:
    """True only for the device's own Hermes daemon (compose name, daemon port)."""
    return _fixed_route(url, DAEMON_HOSTS, DAEMON_PORT, ("",))


def is_api_url(url) -> bool:
    """True only for the device's own Flask API (compose name, API port)."""
    return _fixed_route(url, API_HOSTS, API_PORT, ("",))


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        return None


def local_opener() -> urllib.request.OpenerDirector:
    """An opener without proxies and without redirects, for verified routes only."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


class OwnerLookupFailed(Exception):
    """The API could not say who owns a chat; the answer is not "nobody"."""


def checked_api_base() -> Optional[str]:
    """The configured API base without a trailing slash, or None if not local.

    The one place that reads ``FLASK_API_BASE_URL`` for the owner lookup; the
    Bob turn compares the client's own routes against this value (ADR D14).
    """
    base = os.environ.get("FLASK_API_BASE_URL", "http://flask-app:5000").rstrip("/")
    return base if is_api_url(base) else None


def lookup_chat_owner(chat_id: str, base: Optional[str] = None) -> Optional[str]:
    """The personality id that owns ``chat_id``.

    ``base`` is a base already read by ``checked_api_base()``; a caller that
    compares other routes with it passes it so the GET and the comparison use
    one value even if the environment changes meanwhile (ADR D14). It is
    checked again here. Without it the base is read now.

    Raises OwnerLookupFailed for every outcome that is not a confirmed owner:
    a foreign API address (nothing is sent), API away, error status, redirect,
    bad document, and 404 (an unknown chat, or an API without this route, is
    not proof that the chat is not Bob's). An unclear owner never reads as
    "not Bob".
    """
    if base is None:
        base = checked_api_base()
    base = base.rstrip("/") if isinstance(base, str) else None
    if base is None or not is_api_url(base):
        raise OwnerLookupFailed("api_not_local")
    url = f"{base}/voice-assistant/chat/{quote(str(chat_id), safe='')}/owner"
    try:
        with local_opener().open(url, timeout=3) as response:
            owner = json.loads(response.read().decode("utf-8")).get("personalityId")
    except urllib.error.HTTPError as exc:
        raise OwnerLookupFailed(str(exc.code)) from exc
    except (OSError, ValueError, AttributeError) as exc:
        raise OwnerLookupFailed(type(exc).__name__) from exc
    if not isinstance(owner, str) or not owner:
        raise OwnerLookupFailed("bad_document")
    return owner


def lookup_builder_history(chat_id: str, base: Optional[str] = None) -> list:
    """The builder's own texts of ``chat_id``, newest first; ``[]`` on any doubt.

    Used only to pick the language of a Bob failure line (ADR D17), and only
    after the owner is verified as Bob. Same checked local opener and base as
    the owner lookup; a foreign base, redirect, error or bad document gives no
    history, and the caller then falls back to German. Assistant lines are
    dropped here.
    """
    if base is None:
        base = checked_api_base()
    base = base.rstrip("/") if isinstance(base, str) else None
    if base is None or not is_api_url(base):
        return []
    url = f"{base}/voice-assistant/chat/{quote(str(chat_id), safe='')}/messages"
    try:
        with local_opener().open(url, timeout=3) as response:
            rows = json.loads(response.read().decode("utf-8")).get("messages")
        found = [
            (row.get("timestamp") or "", row["content"])
            for row in rows
            if isinstance(row, dict)
            and row.get("isUser") is True
            and isinstance(row.get("content"), str)
        ]
    except (OSError, ValueError, AttributeError, TypeError, KeyError):
        return []
    found.sort(key=lambda item: item[0], reverse=True)
    return [text for _, text in found]


def enforce_turn_owner(
    chat_id,
    personality_id,
    lookup: Optional[Callable[[str], str]] = None,
) -> None:
    """Raise BobRefused unless this agent turn may run (ADR D10).

    Every agent turn is bound to the chat's owner, read fresh from the API:
    a missing or different ``personality_id`` cannot hide a Bob chat, and a
    Bob claim cannot borrow somebody else's chat. Agent turns never serve Bob,
    so an owner or claim of Bob is refused whatever the other side says. An
    owner that cannot be read is refused too (fail closed). The log line has a
    reason code and an operation id, no chat id and no text.
    """
    if is_bob(personality_id):
        log_refusal("agent_turn", "toolfree_personality")
        raise BobRefused()
    try:
        owner = (lookup or lookup_chat_owner)(str(chat_id))
    except Exception:  # noqa: BLE001 - any doubt about the owner means closed
        log_refusal("agent_turn", "owner_unverified")
        raise BobRefused() from None
    if not isinstance(owner, str) or not owner.strip():
        # Only a confirmed owner opens the agent path (no "nobody's chat").
        log_refusal("agent_turn", "owner_unverified")
        raise BobRefused()
    if is_bob(owner):
        log_refusal(
            "agent_turn",
            "owner_mismatch" if personality_id else "owner_missing_claim",
        )
        raise BobRefused()
