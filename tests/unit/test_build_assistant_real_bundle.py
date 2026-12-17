"""Bob against the real EDU head bundle, run on purpose and only on request.

    REAL_BUNDLE=/path/to/edu-head-cb0190d python -m pytest \\
        tests/unit/test_build_assistant_real_bundle.py -q

The bundle is read where it is; nothing is copied into the repository or the
test sandbox, so no book content is in Git. Without ``REAL_BUNDLE`` the file is
not collected (see ``collect_ignore`` in conftest.py): a skip would break the
unit suite's skip allowlist, and a missing bundle is not a failure of the code.

Like every unit test this one blocks the network and uses a fake daemon port.
The release constants are the real ones (``book_catalog.APPROVED_STEPS``).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from pib_hermes_config.build_assistant import BOB_ID
from service import book_catalog

from test_build_assistant import (  # noqa: F401 - fixtures are shared on purpose
    BASE,
    bob_chat,
    client,
    confirm,
    hermes,
    local_model,
    no_network,
    say,
    state,
)


@pytest.fixture()
def books(monkeypatch):
    root = Path(os.environ["REAL_BUNDLE"]).resolve()
    assert root.is_dir(), f"REAL_BUNDLE is not a directory: {root}"
    monkeypatch.setenv("PIB_BOOK_CATALOG_DIR", str(root))
    return root


def test_the_released_bundle_loads_with_all_hashes(books):
    snapshot = book_catalog.load_snapshot(str(books))
    assert snapshot.source_commit in book_catalog.APPROVED_STEPS
    assert snapshot.steps == book_catalog.APPROVED_STEPS[snapshot.source_commit]
    assert len(snapshot.steps) == 10 and len(snapshot.images) == 9
    # The same hashes `sha256sum -c` would check, read independently.
    for listing in ("SHA256SUMS.txt", "CATALOG.sha256"):
        for line in (books / listing).read_text().splitlines():
            digest, _, name = line.strip().partition(" ")
            name = name.strip().lstrip("*")
            assert hashlib.sha256((books / name).read_bytes()).hexdigest() == digest
    # Print and wiring: at least one real section/page/picture each, and the
    # evidenced absence of a picture.
    cards = list(snapshot.entries.values())
    assert any(c["book"] == "print-book" and c["imageId"] for c in cards)
    assert any(c["book"] == "wiring-book" and c["imageId"] for c in cards)
    assert any(c["imageId"] is None for c in cards)


def test_walk_through_all_steps_and_every_card_and_picture(client, books, hermes):
    snapshot = book_catalog.load_snapshot(str(books))
    chat = bob_chat(client)
    for number, step in enumerate(snapshot.steps, 1):
        entry = snapshot.entries[step]
        assert f"Nächster Schritt {number}" in say(client, chat, "Wo stehen wir?")
        hermes.answer = step
        reply = say(client, chat, f"Zeig mir bitte die Stelle zu {step}")
        assert reply.startswith(f"Stand: {number - 1} von 10")
        assert f"Seite {entry['page']}" in reply and entry["section"] in reply
        assert snapshot.source_commit[:8] in reply
        if entry["imageId"]:
            data, mime = snapshot.images[entry["imageId"]]
            assert f"images/{entry['imageId']}?v={snapshot.source_commit[:8]}" in reply
            served = client.get(
                f"{BASE}/images/{entry['imageId']}?v={snapshot.source_commit[:8]}"
            )
            assert served.status_code == 200 and served.data == data
            assert served.mimetype == mime
        else:
            assert "kein separates Bild" in reply
        assert f"Schritt {number} ist bestätigt" in say(
            client, chat, f"Schritt {number} erledigt"
        )
    done = state(client)
    assert done["next"] is None and done["last"]["id"] == snapshot.steps[-1]
    assert done["errors"] == [] and done["bobId"] == BOB_ID
    assert client.get(f"{BASE}/images/nonexistent").status_code == 404
    assert confirm(client, snapshot.steps[-1], snapshot.steps[-1]).status_code == 409


def test_reference_questions_with_the_real_text(client, books, hermes):
    snapshot = book_catalog.load_snapshot(str(books))
    chat = bob_chat(client)
    head = [
        snapshot.entries[s]
        for s in snapshot.steps
        if snapshot.entries[s]["section"]
        == snapshot.entries[snapshot.steps[0]]["section"]
    ]
    first_lines = [e["excerpt"].splitlines()[0] for e in head]
    overview = say(client, chat, "Aus welchen Teilen besteht der Kopf?")
    positions = [overview.replace("\\", "").index(line) for line in first_lines]
    assert positions == sorted(positions) and f"({len(head)})" in overview
    assert "keinen Motor" in overview and snapshot.source_commit[:8] in overview
    printing = say(client, chat, "What do I print next for the head?")
    assert printing.startswith("Stand: 0 von 10") and first_lines[
        0
    ] in printing.replace("\\", "")
    docs = say(client, chat, "Welchen Stand hat die Dokumentation?")
    assert snapshot.source_commit[:8] in docs and "10 Schritten" in docs
    assert "keine Hardware" in say(client, chat, "Starte einen Motortest")
    # Neck wiring: the card shows the book's place and invents no pin.
    wiring = [s for s in snapshot.steps if "Bricklet" in snapshot.entries[s]["section"]]
    hermes.answer = wiring[0]
    reply = say(client, chat, "Welche Pins hat der Nacken?")
    assert "nenne ich nicht aus dem Bild" in reply
    assert json.dumps(snapshot.entries[wiring[0]]["page"]) in reply
