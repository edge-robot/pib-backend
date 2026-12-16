"""Creates Bob once and decides whether Bob may answer (ADR D10).

Pattern: fail closed. ``bob_status`` returns an error code unless the stored
values, the model route, the profile and the daemon's tool policy all match.
Nothing here repairs a changed protection value.
"""

import os
from typing import Optional

import requests
import yaml

from app.app import db
from model.personality_model import Personality
from model.provider_model import RegistryModel
from pib_hermes_config import profile_dir_for
from pib_hermes_config.build_assistant import (
    BOB_ID,
    BOB_NAME,
    is_local_url,
    log_refusal,
)
from pib_hermes_config.channel import CHANNEL_SMART
from pib_hermes_config.local_model import API_NAME, openai_base_url
from service import local_model_service, personality_service


class BobUnavailable(Exception):
    """Bob cannot be offered. The message is a fixed code."""


class DaemonModel:
    """Port to the Hermes daemon's tool-free Bob endpoints."""

    def policy_ok(self) -> bool:
        """True when the daemon can build Bob with an empty tool list."""
        try:
            response = requests.get(self._url("/bob/policy"), timeout=30)
            return response.status_code == 200 and response.json().get("ok") is True
        except (requests.RequestException, ValueError, AttributeError):
            return False

    def classify(self, question: str, choices: list) -> Optional[str]:
        """The catalogue id the local model picked, or None. Raises when offline."""
        response = requests.post(
            self._url("/bob/classify"),
            json={"question": question, "choices": choices},
            timeout=120,
        )
        response.raise_for_status()
        answer = response.json().get("id")
        return answer if isinstance(answer, str) else None

    @staticmethod
    def _url(path: str) -> str:
        base = os.environ.get("PIB_HERMES_DAEMON_URL") or "http://hermes-daemon:8088"
        return base.rstrip("/") + path


model_port = DaemonModel()


def _local_row() -> RegistryModel:
    """The installed on-device model row, only when its whole route is local."""
    if not is_local_url(openai_base_url()):
        raise BobUnavailable("model_not_local")
    if not local_model_service.local_model_present():
        raise BobUnavailable("model_offline")
    row = RegistryModel.query.filter_by(api_name=API_NAME).one_or_none()
    if row is None or row.provider is None:
        raise BobUnavailable("model_missing")
    if not is_local_url(row.provider.endpoint_base):
        raise BobUnavailable("model_not_local")
    return row


def _profile_locked(profile_dir: str) -> None:
    try:
        with open(os.path.join(profile_dir, "config.yaml"), encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
    except (OSError, yaml.YAMLError) as exc:
        raise BobUnavailable("profile_missing") from exc
    try:
        route = config["providers"][config["provider"]]["base_url"]
        locked = (
            config["model"] == API_NAME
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
    _profile_locked(profile_dir_for(BOB_ID))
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


def ensure_bob() -> tuple:
    """Create Bob if absent (or reprovision a missing profile); returns bob_status()."""
    bob = Personality.query.filter_by(personality_id=BOB_ID).one_or_none()
    namesakes = Personality.query.filter(
        Personality.name == BOB_NAME, Personality.personality_id != BOB_ID
    ).count()
    if namesakes or (bob is not None and bob.name != BOB_NAME):
        log_refusal("ensure_bob", "name_or_id_collision")
        return None, "collision"
    try:
        row = _local_row()
    except BobUnavailable as exc:
        return None, str(exc)
    if bob is None:
        personality_service.create_personality(
            {"name": BOB_NAME, "model_ref": f"model:{row.id}", "tool_calling": False},
            personality_id=BOB_ID,
        )
        db.session.commit()
    else:
        try:
            _profile_locked(profile_dir_for(BOB_ID))
        except BobUnavailable:
            # A create answered 201 although the daemon was away: try again.
            personality_service.provision_personality(bob)
            db.session.commit()
    return bob_status()
