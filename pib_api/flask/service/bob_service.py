"""Creates Bob once and decides whether Bob may answer (ADR D10).

Pattern: fail closed. ``bob_status`` returns an error code unless the stored
values, the model route, the registry row, the profile and the daemon's tool
policy all agree. Nothing here repairs a changed protection value, and nothing
here writes the model registry: the row is made by the normal model listing,
Bob only reads it. Every request leaves the process through ``local_opener``
(no proxy, no redirect) and only to the fixed routes of this device.
"""

import json
import os
import time
import urllib.error
import urllib.request
from typing import Optional

import yaml

from app.app import db
from model.personality_model import Personality
from model.provider_model import RegistryModel
from pib_hermes_config import profile_dir_for
from pib_hermes_config.build_assistant import (
    BOB_DESCRIPTION,
    BOB_ID,
    BOB_NAME,
    is_daemon_url,
    is_local_url,
    local_opener,
    log_refusal,
)
from pib_hermes_config.channel import CHANNEL_SMART, smart_chats_enabled
from pib_hermes_config.local_model import (
    API_NAME,
    OFFLINE_CAPABILITY,
    PROVIDER_NAME,
    openai_base_url,
    tags_include_local_model,
    tags_url,
)
from service import personality_service
from provider_registry import has_capability

DEFAULT_DAEMON_URL = "http://hermes-daemon:8088"
#: A proven policy is trusted this long; a failed probe is retried sooner, so a
#: dead model does not make every state read wait for the full timeout.
_POLICY_TTL_OK = 60.0
_POLICY_TTL_FAILED = 10.0
_POLICY_TIMEOUT = 90


class BobUnavailable(Exception):
    """Bob cannot be offered. The message is a fixed code."""


def daemon_base_url() -> str:
    """The daemon route from the environment, only when it is this device's own."""
    base = os.environ.get("PIB_HERMES_DAEMON_URL") or DEFAULT_DAEMON_URL
    if not is_daemon_url(base):
        raise BobUnavailable("daemon_not_local")
    return base.rstrip("/")


class DaemonModel:
    """Port to the Hermes daemon's tool-free Bob endpoints.

    ``opener`` is the transport (tests pass a fake). The default refuses
    proxies and redirects, and the URL is checked before anything is sent.
    """

    def __init__(self, opener=None, clock=time.monotonic):
        self._opener = opener
        self._clock = clock
        self._policy = None  # (expires_at, ok)

    def _call(self, method: str, path: str, body: Optional[dict], timeout: int):
        request = urllib.request.Request(
            daemon_base_url() + path,
            data=None if body is None else json.dumps(body).encode("utf-8"),
            method=method,
            headers={"Content-Type": "application/json"},
        )
        opener = self._opener or local_opener()
        with opener.open(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def policy_ok(self) -> bool:
        """True when the daemon's tool-free local agent answered a probe recently."""
        route = daemon_base_url()  # a changed, foreign route is never "remembered"
        now = self._clock()
        if self._policy and self._policy[2] == route and now < self._policy[0]:
            return self._policy[1]
        try:
            ok = (
                self._call("GET", "/bob/policy", None, _POLICY_TIMEOUT).get("ok")
                is True
            )
        except (OSError, ValueError, AttributeError, urllib.error.URLError):
            ok = False
        self._policy = (now + (_POLICY_TTL_OK if ok else _POLICY_TTL_FAILED), ok, route)
        return ok

    def classify(self, question: str, choices: list) -> list:
        """The catalogue ids the local model picked (0..3). Raises when offline."""
        answer = self._call(
            "POST", "/bob/classify", {"question": question, "choices": choices}, 120
        )
        ids = answer.get("ids")
        if not isinstance(ids, list):
            raise ValueError("bad classify answer")
        return [item for item in ids if isinstance(item, str)]


model_port = DaemonModel()


def _fetch_tags() -> dict:
    """Ollama's tag list through the verified route only. Raises on any doubt."""
    with local_opener().open(tags_url(), timeout=2.0) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("ollama tags response is not an object")
    return payload


def _local_row() -> RegistryModel:
    """The installed on-device model row, read only, when the whole route is local.

    No row is created or rewritten here (the listing does that for Eva), so a
    foreign or changed provider shows up as an error instead of being repaired.
    """
    route = openai_base_url()
    if not is_local_url(route):
        raise BobUnavailable("model_not_local")
    try:
        listed = tags_include_local_model(_fetch_tags())
    except Exception:  # noqa: BLE001 - unreachable, redirected or malformed
        listed = False
    if not listed:
        raise BobUnavailable("model_offline")
    row = RegistryModel.query.filter_by(api_name=API_NAME).one_or_none()
    if row is None or row.provider is None:
        raise BobUnavailable("model_missing")
    provider = row.provider
    if not is_local_url(provider.endpoint_base):
        raise BobUnavailable("model_not_local")
    if (
        provider.name != PROVIDER_NAME
        or provider.endpoint_base != route
        or provider.credential_ref is not None
    ):
        raise BobUnavailable("model_provider_mismatch")
    if not has_capability(row.capabilities, OFFLINE_CAPABILITY) or has_capability(
        row.capabilities, "tools"
    ):
        raise BobUnavailable("model_not_text_only")
    return row


def _profile_locked(profile_dir: str, row: RegistryModel) -> None:
    """The effective profile must be tool-free and match the registry row."""
    try:
        with open(os.path.join(profile_dir, "config.yaml"), encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
    except (OSError, yaml.YAMLError) as exc:
        raise BobUnavailable("profile_missing") from exc
    try:
        route = config["providers"][config["provider"]]["base_url"]
        locked = (
            config["model"] == row.api_name
            and route == row.provider.endpoint_base
            and is_local_url(route)
            and config["platform_toolsets"]["cli"] == []
            and config["mcp_servers"]["pib"]["enabled"] is False
        )
    except (KeyError, TypeError):
        locked = False
    if not locked:
        raise BobUnavailable("profile_policy_changed")


def _verify(bob: Personality) -> None:
    row = _local_row()
    if (
        bob.name != BOB_NAME
        or bob.channel != CHANNEL_SMART
        or bob.tool_calling
        or bob.provider_ref != str(row.id)
    ):
        raise BobUnavailable("policy_changed")
    _profile_locked(profile_dir_for(BOB_ID), row)
    if not model_port.policy_ok():
        raise BobUnavailable("policy_unverified")


def bob_status() -> tuple:
    """``(BOB_ID, None)`` when Bob may answer, else ``(None, error code)``."""
    bob = Personality.query.filter_by(personality_id=BOB_ID).one_or_none()
    if bob is None:
        return None, "not_created"
    try:
        _verify(bob)
    except BobUnavailable as exc:
        return None, str(exc)
    return BOB_ID, None


def _check_can_provision() -> RegistryModel:
    """Everything that can be known before a row is written.

    Smart text with the local model is the only configuration Bob accepts: with
    Smart off the general default would store Direct, so that is refused here
    instead of being stored and found out afterwards.
    """
    if not smart_chats_enabled():
        raise BobUnavailable("smart_unavailable")
    if not is_daemon_url(personality_service._daemon_profile_url()):
        raise BobUnavailable("daemon_not_local")
    return _local_row()


def ensure_bob() -> tuple:
    """Create Bob if absent (or reprovision a missing profile); returns bob_status().

    An incompatible configuration is refused before anything is created. The
    result is checked once more before the commit; a mismatch rolls back.
    """
    bob = Personality.query.filter_by(personality_id=BOB_ID).one_or_none()
    namesakes = Personality.query.filter(
        Personality.name == BOB_NAME, Personality.personality_id != BOB_ID
    ).count()
    if namesakes or (bob is not None and bob.name != BOB_NAME):
        log_refusal("ensure_bob", "name_or_id_collision")
        return None, "collision"
    try:
        row = _check_can_provision()
    except BobUnavailable as exc:
        log_refusal("ensure_bob", str(exc))
        return None, str(exc)
    if bob is None:
        # The channel is left out on purpose: an explicit Smart request is
        # refused for an offline model by the general rules (context window).
        # The result below must still be Smart text with no tools.
        created = personality_service.create_personality(
            {
                "name": BOB_NAME,
                "description": BOB_DESCRIPTION,
                "model_ref": f"model:{row.id}",
                "tool_calling": False,
            },
            personality_id=BOB_ID,
        )
        if (
            created.channel != CHANNEL_SMART
            or created.tool_calling
            or created.provider_ref != str(row.id)
        ):
            db.session.rollback()
            log_refusal("ensure_bob", "policy_changed")
            return None, "policy_changed"
        db.session.commit()
    else:
        try:
            _profile_locked(profile_dir_for(BOB_ID), row)
        except BobUnavailable:
            # A create answered 201 although the daemon was away: try again.
            personality_service.provision_personality(bob)
            db.session.commit()
    return bob_status()
