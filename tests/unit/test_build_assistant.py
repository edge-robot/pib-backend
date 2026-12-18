"""Build Assistant: progress, books, Bob and the chat turns (tasks-002 task-7).

Real temporary SQLite, a generated book bundle of placeholder text (no book
content), a fake Hermes daemon port and no network.
"""

from __future__ import annotations

import hashlib
import json
import logging
import socket
import threading
from pathlib import Path

import pytest
import yaml
from sqlalchemy.exc import OperationalError
from urllib.error import HTTPError

from app.app import db
from model.build_progress_model import BuildProgress
from model.personality_model import Personality
from model.provider_model import RegistryModel
from pib_hermes_config import profile_dir_for
from pib_hermes_config.build_assistant import BOB_ID, BOB_NAME
from service import (
    bob_service,
    book_catalog,
    build_service,
    local_model_service,
    personality_service,
)

COMMIT = "c" * 40
COMMIT_2 = "d" * 40
BASE = "/build-assistant"
PNG = b"\x89PNG placeholder"
# The two EDU PDFs and the build record must be in the build manifest.
PRINT_PDF, WIRING_PDF = "pib5_Edu_Print_Book.pdf", "pib5_Edu_Wiring_Book.pdf"
BOOK_FILES = (PRINT_PDF, WIRING_PDF)


def write_bundle(
    root: Path,
    *,
    commit: str = COMMIT,
    steps=("s1", "s2", "s3"),
    excerpt: str = "Placeholder",
    manifest=None,
    books=("print-book", "wiring-book"),
    shape=None,
):
    """A bundle of placeholder text. ``shape`` is [(id, book, section, page,
    excerpt, imageId)] for tests that need real-looking sections."""
    if shape is not None:
        steps = [row[0] for row in shape]
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "images" / "a.png").write_bytes(PNG)
    for name in BOOK_FILES:
        (root / name).write_bytes(b"placeholder")
    (root / "BUILD-INFO.json").write_text(
        json.dumps({"source": {"commit": commit, "dirty": False}, "books": list(books)})
    )
    catalog = {
        "schemaVersion": 1,
        "variant": "EDU",
        "part": "head",
        "sourceCommit": commit,
        "steps": list(steps),
        "entries": (
            [
                {
                    "id": step,
                    "book": "print-book" if step != "s3" else "wiring-book",
                    "section": f"Section {step}",
                    "page": number,
                    "excerpt": f"{excerpt} {step}",
                    "imageId": "img-a" if step == "s1" else None,
                }
                for number, step in enumerate(steps, 1)
            ]
            if shape is None
            else [
                {
                    "id": i,
                    "book": book,
                    "section": section,
                    "page": page,
                    "excerpt": text,
                    "imageId": image,
                }
                for i, book, section, page, text, image in shape
            ]
        ),
        "images": {"img-a": "images/a.png"},
    }
    (root / "catalog.json").write_text(json.dumps(catalog))

    def sums(name, files):
        (root / name).write_text(
            "".join(
                f"{hashlib.sha256((root / f).read_bytes()).hexdigest()}  {f}\n"
                for f in files
            )
        )

    sums("SHA256SUMS.txt", manifest or ["BUILD-INFO.json", *BOOK_FILES])
    sums("CATALOG.sha256", ["catalog.json", "images/a.png"])


class FakeHermes:
    """The daemon port. ``answer`` is one id, a list of ids or None."""

    def __init__(self):
        self.policy = True
        self.answer = None
        self.offline = False
        self.questions = []
        self.during = None  # called inside classify, to change things mid-question

    def policy_ok(self):
        return self.policy

    def classify(self, question, choices):
        self.questions.append(question)
        if self.during:
            self.during()
        if self.offline:
            raise ConnectionError("offline")
        if self.answer is None:
            return []
        return [self.answer] if isinstance(self.answer, str) else list(self.answer)


@pytest.fixture(autouse=True)
def approved_release(monkeypatch):
    """The test bundle's commit is a released state (ADR D12); real ids stay out."""
    monkeypatch.setattr(
        book_catalog,
        "APPROVED_STEPS",
        {COMMIT: ("s1", "s2", "s3"), COMMIT_2: ("s1", "s2", "s3", "s4")},
    )


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*_args, **_kwargs):
        raise AssertionError("network access in an isolated test")

    monkeypatch.setattr(socket.socket, "connect", refuse)


@pytest.fixture()
def books(tmp_path, monkeypatch):
    root = tmp_path / "books"
    write_bundle(root)
    monkeypatch.setenv("PIB_BOOK_CATALOG_DIR", str(root))
    return root


@pytest.fixture()
def hermes(monkeypatch):
    fake = FakeHermes()
    monkeypatch.setattr(bob_service, "model_port", fake)
    return fake


@pytest.fixture()
def local_model(app, monkeypatch):
    """qwen-fast installed and listed, and a daemon that writes a locked profile.

    Bob only reads the registry row; the normal model listing makes it, so the
    fixture does the same once.
    """
    monkeypatch.setenv("PIB_OLLAMA_BASE_URL", "http://host.docker.internal:11434")
    tags = lambda: {"models": [{"name": "qwen-fast:latest"}]}  # noqa: E731
    monkeypatch.setattr(local_model_service, "fetch_tags", tags)
    monkeypatch.setattr(bob_service, "_fetch_tags", tags)
    with app.app_context():
        local_model_service.ensure_row()
        db.session.commit()
    calls = []

    def provision(personality_id, **kwargs):
        calls.append(personality_id)
        profile = Path(profile_dir_for(personality_id))
        profile.mkdir(parents=True, exist_ok=True)
        (profile / "config.yaml").write_text(
            yaml.safe_dump(
                {
                    "model": "qwen-fast",
                    "provider": "custom",
                    "providers": {"custom": {"base_url": kwargs["endpoint_base"]}},
                    "platform_toolsets": {"cli": []},
                    "mcp_servers": {"pib": {"enabled": False}},
                }
            )
        )
        return {"ok": True}

    monkeypatch.setattr(personality_service, "_provision_profile", provision)
    return calls


@pytest.fixture()
def client(app, books, hermes, local_model):
    return app.test_client()


def state(client):
    return client.get(f"{BASE}/state").get_json()


def confirm(client, expected, step):
    return client.post(f"{BASE}/confirm", json={"expectedStep": expected, "step": step})


def bob_chat(client):
    client.post(f"{BASE}/start")
    response = client.post(
        "/voice-assistant/chat", json={"topic": "bau", "personalityId": BOB_ID}
    )
    assert response.status_code == 201, response.get_json()
    return response.get_json()["chatId"]


def say(client, chat_id, text):
    response = client.post(f"{BASE}/turn", json={"chatId": chat_id, "text": text})
    assert response.status_code == 200, response.get_json()
    return response.get_json()["reply"]


def test_empty_start_three_steps_and_end(client):
    empty = state(client)
    assert (empty["started"], empty["last"], empty["next"]) == (False, None, None)
    assert empty["project"] == "EDU/head" and empty["sourceCommit"] == COMMIT

    started = client.post(f"{BASE}/start").get_json()
    assert started["started"] and started["last"] is None
    assert started["next"]["id"] == "s1" and started["next"]["number"] == 1
    assert started["bobId"] == BOB_ID and started["errors"] == []

    for expected, step in ((None, "s1"), ("s1", "s2"), ("s2", "s3")):
        response = confirm(client, expected, step)
        assert response.status_code == 200
        assert response.get_json()["last"]["id"] == step
        assert response.get_json()["last"]["date"]
    assert state(client)["next"] is None
    assert confirm(client, "s3", "s3").status_code == 409
    # Restarting never resets.
    assert client.post(f"{BASE}/start").get_json()["last"]["id"] == "s3"


def test_stale_duplicate_and_skipping_confirmations_write_nothing(client):
    assert confirm(client, None, "s1").status_code == 409  # not started
    client.post(f"{BASE}/start")
    assert confirm(client, None, "s2").status_code == 409
    assert confirm(client, None, "s1").status_code == 200
    assert confirm(client, None, "s1").status_code == 409
    assert state(client)["last"]["id"] == "s1"
    assert client.post(f"{BASE}/confirm", json={"step": "s2"}).status_code == 400


def test_parallel_confirmations_write_once(app, client):
    client.post(f"{BASE}/start")
    barrier, results = threading.Barrier(2), []

    class Together(build_service.BuildProgressRepository):
        def get(self):
            record = super().get()
            db.session.rollback()
            barrier.wait(timeout=5)
            return record

    def run():
        with app.app_context():
            try:
                service = build_service.BuildService(Together())
                service.read = lambda: None
                service.confirm(None, "s1")
                results.append("written")
            except build_service.StaleState:
                results.append("stale")

    threads = [threading.Thread(target=run) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert sorted(results) == ["stale", "written"]


def test_progress_survives_a_new_session_and_holds_build_state_only(app, client):
    client.post(f"{BASE}/start")
    confirm(client, None, "s1")
    with app.app_context():
        db.session.remove()
        db.engine.dispose()
        row = db.session.query(BuildProgress).one()
        assert row.step == "s1" and len(row.date) == 10
        assert set(BuildProgress.__table__.columns.keys()) == {"id", "step", "date"}
    assert state(client)["next"]["id"] == "s2"


def test_write_failure_is_explicit_and_changes_nothing(client, monkeypatch):
    client.post(f"{BASE}/start")
    real = db.session.execute

    def failing(statement, *args, **kwargs):
        if str(statement).startswith("UPDATE build_progress"):
            raise OperationalError("update", {}, Exception("disk full"))
        return real(statement, *args, **kwargs)

    monkeypatch.setattr(db.session, "execute", failing)
    response = confirm(client, None, "s1")
    assert response.status_code == 503
    assert response.get_json() == {"error": "writeFailed"}
    monkeypatch.undo()


@pytest.mark.parametrize("step,date", [("gone", "2026-12-17"), ("s1", "yesterday")])
def test_damaged_record_shows_no_progress(app, client, step, date):
    with app.app_context():
        db.session.add(BuildProgress(id=1, step=step, date=date))
        db.session.commit()
    body = state(client)
    assert body["last"] is None and body["next"] is None
    assert {"component": "progress", "code": "invalidRecord"} in body["errors"]
    assert confirm(client, step, "s1").status_code == 409


def test_images_only_by_verified_id(client, books):
    assert client.get(f"{BASE}/images/img-a").data == PNG
    assert client.get(f"{BASE}/images/img-b").status_code == 404
    assert client.get(f"{BASE}/images/..%2Fcatalog.json").status_code == 404


def test_broken_refresh_keeps_the_previous_snapshot(client, books):
    assert state(client)["sourceCommit"] == COMMIT
    (books / "catalog.json").write_text("{ truncated")
    body = state(client)
    assert body["sourceCommit"] == COMMIT
    assert {"component": "book", "code": "refreshFailed"} in body["errors"]


@pytest.mark.parametrize("damaged", [PRINT_PDF, "images/a.png", "catalog.json"])
def test_unverified_bundle_is_not_loaded(client, books, damaged):
    (books / damaged).write_bytes(b"tampered")
    client.post(f"{BASE}/start")
    body = state(client)
    assert body["sourceCommit"] is None and body["next"] is None
    assert {"component": "book", "code": "bookUnavailable"} in body["errors"]
    assert confirm(client, None, "s1").status_code == 503


def test_bob_is_created_once_without_touching_eva(app, client, local_model):
    with app.app_context():
        eva = Personality.query.filter_by(name="Eva").one()
        before = {c: getattr(eva, c) for c in Personality.__table__.columns.keys()}
    client.post(f"{BASE}/start")
    client.post(f"{BASE}/start")
    with app.app_context():
        bob = Personality.query.filter_by(personality_id=BOB_ID).one()
        assert (bob.name, bob.channel, bob.tool_calling) == (BOB_NAME, "smart", False)
        assert Personality.query.filter_by(name=BOB_NAME).count() == 1
        eva = Personality.query.filter_by(name="Eva").one()
        assert before == {c: getattr(eva, c) for c in before}
    assert local_model.count(BOB_ID) == 1


def test_name_collision_stops_creation(app, client, make_personality):
    make_personality(name=BOB_NAME)
    body = client.post(f"{BASE}/start").get_json()
    assert body["started"] and body["bobId"] is None
    with app.app_context():
        assert Personality.query.filter_by(personality_id=BOB_ID).count() == 0


def test_missing_profile_despite_create_means_unavailable(client, monkeypatch):
    def away(*_args, **_kwargs):
        raise RuntimeError("daemon unreachable")

    monkeypatch.setattr(personality_service, "_provision_profile", away)
    body = client.post(f"{BASE}/start").get_json()
    assert body["bobId"] is None
    assert {"component": "bob", "code": "profile_missing"} in body["errors"]


def registry_rows(app):
    with app.app_context():
        return [
            (m.id, m.api_name, m.provider_id, m.provider.endpoint_base)
            for m in RegistryModel.query.order_by(RegistryModel.id).all()
        ]


class Reply:
    def __init__(self, document):
        self._body = json.dumps(document).encode()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def read(self):
        return self._body


class Wire:
    """The daemon's wire: records every request, answers like a daemon or fails."""

    def __init__(self):
        self.sent = []
        self.reply = {"ok": True, "ids": []}
        self.status = None  # an HTTP status to fail with, e.g. 302

    def open(self, request, timeout=None):
        self.sent.append(request.full_url)
        if self.status:
            raise HTTPError(request.full_url, self.status, "x", {}, None)
        return Reply(self.reply)


@pytest.fixture()
def wire(client, monkeypatch):
    """The real ``DaemonModel`` over a recording wire instead of FakeHermes."""
    fake = Wire()
    monkeypatch.setattr(bob_service, "model_port", bob_service.DaemonModel(opener=fake))
    return fake


@pytest.mark.parametrize(
    "case,code",
    [
        ("offline", "model_offline"),
        ("external", "model_not_local"),
        ("lan", "model_not_local"),
        ("policy", "policy_unverified"),
        ("no_answer", "policy_unverified"),
        ("redirect", "policy_unverified"),
        ("row_missing", "model_missing"),
        ("provider_differs", "model_provider_mismatch"),
        ("provider_has_key", "model_provider_mismatch"),
        ("profile_other_route", "profile_policy_changed"),
        ("daemon_lan", "daemon_not_local"),
    ],
)
def test_bob_fails_closed_without_repair_or_foreign_send(
    app, client, wire, monkeypatch, case, code
):
    client.post(f"{BASE}/start")
    # The proof of the start request is not reused: a fresh port per case.
    monkeypatch.setattr(bob_service, "model_port", bob_service.DaemonModel(opener=wire))
    fetched = []
    tags = lambda: fetched.append(1) or {
        "models": [{"name": "qwen-fast:latest"}]
    }  # noqa: E731
    monkeypatch.setattr(bob_service, "_fetch_tags", tags)
    wire.sent.clear()
    if case == "offline":
        monkeypatch.setattr(bob_service, "_fetch_tags", lambda: {"models": []})
    elif case == "external":
        monkeypatch.setenv("PIB_OLLAMA_BASE_URL", "https://models.example.com")
    elif case == "lan":
        # A private address proves nothing about which machine answers.
        monkeypatch.setenv("PIB_OLLAMA_BASE_URL", "http://192.168.1.50:11434")
    elif case == "policy":
        wire.reply = {"ok": False}  # the daemon's real probe got no model answer
    elif case == "no_answer":
        wire.reply = {}
    elif case == "redirect":
        wire.status = 302
    elif case == "row_missing":
        with app.app_context():
            RegistryModel.query.filter_by(api_name="qwen-fast").delete()
            db.session.commit()
    elif case == "provider_differs":
        with app.app_context():
            row = RegistryModel.query.filter_by(api_name="qwen-fast").one()
            row.provider.endpoint_base = "http://localhost:11434/v1"
            db.session.commit()
    elif case == "provider_has_key":
        with app.app_context():
            row = RegistryModel.query.filter_by(api_name="qwen-fast").one()
            row.provider.credential_ref = "key-1"
            db.session.commit()
    elif case == "profile_other_route":
        config = Path(profile_dir_for(BOB_ID)) / "config.yaml"
        config.write_text(
            config.read_text().replace("host.docker.internal", "localhost")
        )
    else:
        monkeypatch.setenv("PIB_HERMES_DAEMON_URL", "http://192.168.1.9:8088")
    before = registry_rows(app)
    body = state(client)
    assert body["bobId"] is None
    assert {"component": "bob", "code": code} in body["errors"]
    # Nothing went to a foreign address, nothing in the registry was repaired.
    assert all(url.startswith("http://hermes-daemon:8088/") for url in wire.sent)
    assert registry_rows(app) == before
    if case in ("lan", "external"):
        assert fetched == []  # the foreign route is not even asked
    if case == "daemon_lan":
        assert wire.sent == []  # the question is not sent to a foreign daemon


def test_question_goes_only_to_the_checked_daemon(client, wire, monkeypatch):
    chat = bob_chat(client)
    wire.reply = {"ok": True, "ids": ["s2"]}
    assert "Section s2" in say(client, chat, "Was ist mit dem zweiten Teil?")
    assert wire.sent[-1] == "http://hermes-daemon:8088/bob/classify"
    monkeypatch.setenv("PIB_HERMES_DAEMON_URL", "http://10.0.0.5:8088")
    before = len(wire.sent)
    assert "nicht verfügbar" in say(client, chat, "Noch eine Frage?")
    assert len(wire.sent) == before


def test_policy_proof_is_remembered_briefly_not_forever(client, wire):
    clock = {"now": 0.0}
    timed = bob_service.DaemonModel(opener=wire, clock=lambda: clock["now"])
    wire.sent.clear()
    assert timed.policy_ok() and timed.policy_ok()
    assert len(wire.sent) == 1
    clock["now"] = 61.0
    wire.reply = {"ok": False}
    assert timed.policy_ok() is False and len(wire.sent) == 2


def test_protection_values_cannot_be_changed(app, client, caplog):
    client.post(f"{BASE}/start")
    url = f"/voice-assistant/personality/{BOB_ID}"
    with caplog.at_level(logging.WARNING, logger="pib.build_assistant"):
        for payload in ({"toolCalling": True}, {"channel": "direct"}, {"name": "x"}):
            assert client.put(url, json=payload).status_code == 409
        lesson = {"lesson": "SECRET"}
        assert client.post(f"{url}/soul/append", json=lesson).status_code == 409
        assert client.delete(url).status_code == 409
    assert "protected_personality" in caplog.text and "SECRET" not in caplog.text
    assert state(client)["bobId"] == BOB_ID


def test_tampered_row_and_profile_disable_bob(app, client):
    client.post(f"{BASE}/start")
    config = Path(profile_dir_for(BOB_ID)) / "config.yaml"
    original = config.read_text()
    config.write_text(original.replace("cli: []", "cli: [pib]"))
    assert state(client)["bobId"] is None
    config.write_text(original)
    with app.app_context():
        Personality.query.filter_by(personality_id=BOB_ID).one().tool_calling = True
        db.session.commit()
    assert {"component": "bob", "code": "policy_changed"} in state(client)["errors"]


def test_turns_of_foreign_chats_are_refused(app, client, make_personality, caplog):
    client.post(f"{BASE}/start")
    other = make_personality(name="Other")
    with app.app_context():
        other_id = db.session.merge(other).personality_id
    chat_id = client.post(
        "/voice-assistant/chat", json={"topic": "x", "personalityId": other_id}
    ).get_json()["chatId"]
    with caplog.at_level(logging.WARNING, logger="pib.build_assistant"):
        for target in (chat_id, "unknown"):
            response = client.post(
                f"{BASE}/turn", json={"chatId": target, "text": "Schritt 1 erledigt"}
            )
            assert response.status_code == 403
    assert "foreign_chat" in caplog.text and "erledigt" not in caplog.text
    assert state(client)["last"] is None


def test_chat_confirms_only_the_named_open_step(client):
    chat = bob_chat(client)
    assert "Nächster Schritt 1" in say(client, chat, "Wo stehen wir?")
    for unclear in (
        "erledigt",
        "Ich glaube, ich bin fertig",
        "Ist Schritt 1 erledigt?",
        "Schritt 1 ist nicht erledigt",
    ):
        say(client, chat, unclear)
        assert state(client)["last"] is None, unclear
    assert "bestätigt" in say(client, chat, "Schritt 1 erledigt")
    # A repeated or outdated confirmation changes nothing.
    assert "nichts geändert" in say(client, chat, "Schritt 1 erledigt")
    assert state(client)["last"]["id"] == "s1"
    # View and chat alternate on one record.
    assert confirm(client, "s1", "s2").status_code == 200
    assert "Schritt 3" in say(client, chat, "Was kommt, wo stehen wir?")
    assert "Alle Schritte" in say(client, chat, "Schritt 3 erledigt")


def test_chat_answers_come_from_the_catalogue_only(client, hermes, books):
    chat = bob_chat(client)
    hermes.answer = "s1"
    reply = say(client, chat, "Was drucke ich zuerst?")
    assert "Placeholder s1" in reply and "Seite 1" in reply and COMMIT[:8] in reply
    assert "/api/build-assistant/images/img-a" in reply
    hermes.answer = "s3"
    reply = say(client, chat, "Wie verkabele ich den Nacken?")
    assert "Wiring book" in reply and "kein separates Bild" in reply
    hermes.answer = "<move_motor>"
    assert "weiß ich nicht" in say(client, chat, "Und der Arm?")
    assert "EDU" in say(client, chat, "Wie verkabele ich das bei pro?")
    hermes.offline = True
    assert "nicht verfügbar" in say(client, chat, "Noch eine Frage?")
    assert state(client)["last"] is None


def test_chat_refuses_movement(client, caplog):
    chat = bob_chat(client)
    with caplog.at_level(logging.WARNING, logger="pib.build_assistant"):
        for text in ("Bewege den Kopf", "Can you move the head?"):
            assert "Cerebra" in say(client, chat, text)
    assert "hardware_not_allowed" in caplog.text and "Kopf" not in caplog.text


def test_chat_says_when_the_book_is_not_loaded(client, books):
    (books / PRINT_PDF).write_bytes(b"tampered")
    chat = bob_chat(client)
    assert "nicht geladen" in say(client, chat, "Was drucke ich zuerst?")


def test_profile_written_by_the_daemon_passes_the_api_check(
    client, monkeypatch, no_live_motion_model
):
    """Contract between the daemon's profile writer and ``bob_status``."""
    from public_api_client import hermes_daemon

    monkeypatch.setenv("PIB_HERMES_PROFILE_FACTORY", "filesystem")

    def daemon(personality_id, endpoint_base=None, personality_name=None, **kwargs):
        return hermes_daemon.ensure_profile_home(
            personality_id,
            personality_name=personality_name,
            model=kwargs.get("model"),
            provider=kwargs.get("provider"),
            base_url=endpoint_base,
            tool_calling=kwargs.get("tool_calling"),
        )

    monkeypatch.setattr(personality_service, "_provision_profile", daemon)
    body = client.post(f"{BASE}/start").get_json()
    assert body["bobId"] == BOB_ID, body["errors"]


def test_book_text_is_shown_as_written_not_as_markdown():
    """Found with the real bundle: '+ · servo voltage' became a bullet."""
    from service.build_chat_service import _plain_excerpt

    shown = _plain_excerpt(
        "S · signal · yellow wire\n+ · servo voltage · red wire\n"
        "− · ground\n- minus\n# head\n1. one\n2) two\n"
        "Rotate X -90° 1× *a* _b_ `c` [d] <e>\n"
        "how to switch pib on and oﬀ, check ﬁrst\n\n"
    )
    # One block, one hard break per source line; the ligatures stay as printed.
    assert shown.split("  \n") == [
        "S · signal · yellow wire",
        "\\+ · servo voltage · red wire",
        "− · ground",
        "\\- minus",
        "\\# head",
        "1\\. one",
        "2\\) two",
        "Rotate X -90° 1× \\*a\\* \\_b\\_ \\`c\\` \\[d\\] \\<e\\>",
        "how to switch pib on and oﬀ, check ﬁrst",
    ]
