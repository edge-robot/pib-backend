"""Bob's fixed identity and safety rules (ADR D10).

Shared by the Flask API, the Hermes daemon and the voice node, so that all of
them decide "is this Bob?" from the same reserved UUID and never from a name,
a model flag or a profile file that could be edited.

Pattern: policy module without I/O apart from the refusal log.
"""

import ipaddress
import logging
import uuid
from urllib.parse import urlparse

#: Reserved personality id. Changing it would orphan the protected profile.
BOB_ID = "b0bb0000-0000-4000-8000-00000000b0bb"
BOB_NAME = "Bob the Builder"

_LOGGER = logging.getLogger("pib.build_assistant")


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


def is_local_url(url) -> bool:
    """True when ``url`` stays on this device or a private address."""
    host = (urlparse(str(url or "")).hostname or "").lower()
    if host in ("localhost", "host.docker.internal"):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return address.is_loopback or address.is_private
