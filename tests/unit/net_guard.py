"""Shared network guard for the Bob lock tests (ADR D14: nothing leaves the machine).

Pattern: an autouse pytest fixture that is imported into each test module that
needs it. Pytest only applies a fixture to the module it is visible in, so both
``test_bob_local_turn`` and ``test_build_assistant_lock`` import it explicitly.
"""

from __future__ import annotations

import socket

import pytest

LOOPBACK_NAMES = ("localhost", "127.0.0.1", "::1")


@pytest.fixture(autouse=True)
def only_loopback(monkeypatch):
    """Refuse every connection and name lookup that leaves this machine.

    Violations are collected and asserted at the end of each test, so a code
    path that swallows the exception cannot hide an outbound attempt.
    """
    violations = []
    real_connect = socket.socket.connect
    real_getaddrinfo = socket.getaddrinfo

    def connect(self, address, *args, **kwargs):
        host = address[0] if isinstance(address, tuple) else None
        if self.family != socket.AF_UNIX and host not in LOOPBACK_NAMES:
            violations.append(("connect", host))
            raise OSError("outbound network is blocked in this test")
        return real_connect(self, address, *args, **kwargs)

    def getaddrinfo(host, *args, **kwargs):
        if host not in LOOPBACK_NAMES:
            violations.append(("lookup", host))
            raise socket.gaierror("name lookup is blocked in this test")
        return real_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    yield violations
    assert violations == [], f"outbound attempts: {violations}"
