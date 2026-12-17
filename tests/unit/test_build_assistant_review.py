"""Regressions for review-001-task-7 (round 1): provisioning, advice, book swaps.

Same isolation as test_build_assistant.py: temporary SQLite, a bundle of
placeholder text shaped like the real one (sections, pages, an image), a fake
daemon port and no network. No book content is in this file.
"""

from __future__ import annotations

import logging

import pytest

from app.app import db
from model.build_progress_model import BuildProgress
from model.personality_model import Personality
from model.provider_model import RegistryModel
from pib_hermes_config.build_assistant import BOB_ID, BOB_NAME
from service import book_catalog

from test_build_assistant import (  # noqa: F401 - fixtures are shared on purpose
    BASE,
    COMMIT,
    COMMIT_2,
    approved_release,
    bob_chat,
    books,
    client,
    confirm,
    hermes,
    local_model,
    no_network,
    say,
    state,
    write_bundle,
)

HEAD = "1b Head"
SHAPE = [
    ("h1", "print-book", HEAD, 8, "A01 Face 1×\nRotate X -90°\n10.6 h 309 g", "img-a"),
    ("h2", "print-book", HEAD, 8, "A03 Face Plate 1×\nRotate X 0°", None),
    ("h3", "print-book", HEAD, 8, "A06 Mic array knob 1×\n+ · tiny", None),
    ("n1", "print-book", "1d Neck", 9, "A02 Face neck clamp 1×", None),
    (
        "w1",
        "wiring-book",
        "Which motor goes to which Bricklet",
        1,
        "Neck · Bricklet 2\n+ · servo voltage · red wire",
        None,
    ),
]
STEPS = tuple(row[0] for row in SHAPE)


@pytest.fixture()
def shaped(books, monkeypatch):
    """The bundle with a head section, a neck section and a wiring page."""
    monkeypatch.setattr(book_catalog, "APPROVED_STEPS", {COMMIT: STEPS})
    write_bundle(books, shape=SHAPE)
    return books


def personalities(client):
    return client.get("/voice-assistant/personality").get_json()[
        "voiceAssistantPersonalities"
    ]


def bob_rows(app):
    with app.app_context():
        return Personality.query.filter_by(personality_id=BOB_ID).count()


# --- 3. provisioning -------------------------------------------------------


def test_cli_provisions_twice_and_lists_bob_without_starting_the_project(
    app, client, local_model
):
    runner = app.test_cli_runner()
    for _ in range(2):
        result = runner.invoke(args=["ensure_bob"])
        assert result.exit_code == 0 and BOB_ID in result.output
    listed = [p for p in personalities(client) if p["personalityId"] == BOB_ID]
    assert len(listed) == 1 and listed[0]["name"] == BOB_NAME
    assert "Bauhilfe" in listed[0]["description"]
    assert local_model.count(BOB_ID) == 1  # one profile write, not two
    body = state(client)
    assert body["started"] is False and body["bobId"] == BOB_ID
    with app.app_context():
        assert db.session.query(BuildProgress).count() == 0


@pytest.mark.parametrize(
    "case,code",
    [
        ("smart_off", "smart_unavailable"),
        ("daemon_foreign", "daemon_not_local"),
        ("model_with_tools", "model_not_text_only"),
        ("model_missing", "model_missing"),
        ("collision", "collision"),
    ],
)
def test_incompatible_configuration_creates_nothing_and_says_why(
    app, client, local_model, monkeypatch, make_personality, case, code
):
    if case == "smart_off":
        # With Smart off the general default would have stored Direct.
        monkeypatch.setenv("PIB_SMART_CHATS", "0")
    elif case == "daemon_foreign":
        monkeypatch.setenv("PIB_HERMES_DAEMON_URL", "http://10.1.1.1:8088")
    elif case == "model_with_tools":
        with app.app_context():
            row = RegistryModel.query.filter_by(api_name="qwen-fast").one()
            row.capabilities = {**row.capabilities, "tools": True}
            db.session.commit()
    elif case == "model_missing":
        with app.app_context():
            RegistryModel.query.filter_by(api_name="qwen-fast").delete()
            db.session.commit()
    else:
        make_personality(name=BOB_NAME)
    result = app.test_cli_runner().invoke(args=["ensure_bob"])
    assert result.exit_code == 1 and code in result.output
    assert (
        bob_rows(app) == 0 and BOB_ID not in local_model
    )  # nothing stored, no profile
    started = client.post(f"{BASE}/start").get_json()
    assert started["started"] is True and started["bobId"] is None
    assert {"component": "bob", "code": code} in started["errors"]
    assert bob_rows(app) == 0 and BOB_ID not in local_model


# --- 1. owner binding of the Flask turn ------------------------------------


def restart_flask_side():
    """What a restart forgets: the cached book snapshot."""
    book_catalog.catalog._snapshot = None
    book_catalog.catalog._stamp = None


def test_flask_turn_refuses_contradicting_owner_before_any_dispatch(
    app, client, hermes, make_personality, caplog
):
    chat = bob_chat(client)
    eva = make_personality(name="Other")
    with app.app_context():
        eva_id = db.session.merge(eva).personality_id
    eva_chat = client.post(
        "/voice-assistant/chat", json={"topic": "x", "personalityId": eva_id}
    ).get_json()["chatId"]
    hermes.answer = "h1"
    attempts = [
        {"chatId": eva_chat, "text": "Wo stehen wir?"},  # Eva's chat
        {"chatId": eva_chat, "text": "Wo stehen wir?", "personalityId": BOB_ID},
        {"chatId": chat, "text": "Was ist das?", "personalityId": eva_id},
        {"chatId": chat, "text": "Was ist das?", "personalityId": 7},
    ]
    with caplog.at_level(logging.WARNING, logger="pib.build_assistant"):
        for _round in ("warm", "after restart"):
            for body in attempts:
                assert client.post(f"{BASE}/turn", json=body).status_code == 403
            restart_flask_side()
    assert hermes.questions == []  # null dispatches to the model port
    assert "foreign_chat" in caplog.text and "owner_mismatch" in caplog.text
    assert "Wo stehen" not in caplog.text and eva_chat not in caplog.text
    assert state(client)["last"] is None
    # The legitimate chat is unchanged, with or without the right claim.
    assert "Nächster Schritt 1" in say(client, chat, "Wo stehen wir?")
    ok = client.post(
        f"{BASE}/turn",
        json={"chatId": chat, "text": "Wo stehen wir?", "personalityId": BOB_ID},
    )
    assert ok.status_code == 200


# --- 4. advice -------------------------------------------------------------


def test_first_reference_question_asks_for_progress_or_lists_parts_in_order(
    client, shaped, hermes
):
    chat = bob_chat(client)  # starts the project: nothing confirmed yet
    reply = say(client, chat, "What do I print next for the head?")
    assert reply.startswith("Progress: 0 of 5") and "the next step is step 1" in reply
    # D17: an English question is answered in English; the excerpt is the book's.
    assert "A01 Face 1×" in reply and "page 8" in reply and COMMIT[:8] in reply
    assert hermes.questions == []  # answered from progress and catalogue, no model


def test_not_started_lists_head_parts_in_book_order_and_never_a_motor(
    app, client, shaped, hermes
):
    chat = bob_chat(client)
    # Take the project start away again: a builder who has not begun.
    with app.app_context():
        db.session.query(BuildProgress).delete()
        db.session.commit()
    reply = say(client, chat, "Was drucke ich als Nächstes?")
    assert "noch nicht begonnen" in reply and "Bau starten" in reply
    order = [reply.index(label) for label in ("A01 Face", "A03 Face Plate", "A06 Mic")]
    assert order == sorted(order) and "Motor" not in reply
    assert "A02 Face neck clamp" not in reply  # the neck part is not a head part
    assert state(client)["started"] is False  # asking changes nothing


def test_next_print_follows_the_stored_progress(client, shaped):
    chat = bob_chat(client)
    assert confirm(client, None, "h1").status_code == 200
    reply = say(client, chat, "Was drucke ich als Nächstes?")
    assert reply.startswith("Stand: 1 von 5") and "A03 Face Plate" in reply
    for step, expected in (("h2", "h1"), ("h3", "h2"), ("n1", "h3")):
        confirm(client, expected, step)
    after_prints = say(client, chat, "Was drucke ich als Nächstes?")
    assert "kein Druckteil mehr" in after_prints and "Bricklet 2" in after_prints


def test_head_summary_names_parts_neck_source_and_reference(client, shaped, hermes):
    chat = bob_chat(client)
    reply = say(client, chat, "Aus welchen Teilen besteht der Kopf?")
    for label in ("A01 Face 1×", "A03 Face Plate 1×", "A06 Mic array knob 1×"):
        assert label in reply
    assert "(3)" in reply and COMMIT[:8] in reply and HEAD in reply
    assert "keinen Motor" in reply and "dev/task-4" in reply
    assert "1d Neck" in reply and "Which motor goes to which Bricklet" in reply
    assert hermes.questions == []


def test_documentation_state_names_source_books_and_limits(client, shaped, books):
    chat = bob_chat(client)
    reply = say(client, chat, "Welchen Stand hat die Dokumentation?")
    assert COMMIT[:8] in reply and "5 Schritten" in reply
    assert "Druckbuch" in reply and "Verkabelungsbuch" in reply
    assert "Pro oder Expert" in reply and "Montageschritte" in reply
    (books / "catalog.json").write_text("{ truncated")
    assert "vorherigen Stand" in say(
        client, chat, "Welchen Stand hat die Dokumentation?"
    )


def test_free_question_states_progress_before_advice(client, shaped, hermes):
    chat = bob_chat(client)
    hermes.answer = "w1"
    reply = say(client, chat, "Wie verkabele ich den Nacken?")
    assert reply.startswith("Stand: 0 von 5")
    assert "Bricklet 2" in reply and "Seite 1" in reply
    assert "kein separates Bild" in reply


def test_ambiguous_question_asks_back_and_changes_nothing(client, shaped, hermes):
    chat = bob_chat(client)
    hermes.answer = ["h1", "n1"]
    reply = say(client, chat, "Was ist mit der Klemme?")
    assert "Welche meinst du?" in reply and HEAD in reply and "1d Neck" in reply
    assert "A01 Face" not in reply  # no card until the builder chose
    assert state(client)["last"] is None


def test_unknown_question_and_typos_end_with_the_next_action(client, shaped, hermes):
    chat = bob_chat(client)
    unknown = say(client, chat, "Wie viel kostet das?")
    assert "weiß ich nicht" in unknown and "schreibe „Schritt 1 erledigt“" in unknown
    for typo in ("Schrit 1 erlediegt", "schritt eins erledigd"):
        reply = say(client, chat, typo)
        assert "nichts" in reply and "Schritt 1" in reply, typo
        assert state(client)["last"] is None
    assert "bestätigt" in say(client, chat, "Schritt 1 erledigt")


GERMAN_REQUESTS = {
    "Bewege den Kopf",
    "Starte einen Motortest",
    "Teste die Motoren",
    "Kannst du den Motor testen?",
    "Führe das Programm aus",
}


@pytest.mark.parametrize(
    "text",
    [
        "Bewege den Kopf",
        "Can you move the head?",
        "Starte einen Motortest",
        "Start a motor test",
        "Teste die Motoren",
        "Kannst du den Motor testen?",
        "Please run the calibration",
        "Führe das Programm aus",
    ],
)
def test_hardware_requests_are_refused_with_the_manual_way(
    client, shaped, hermes, caplog, text
):
    chat = bob_chat(client)
    with caplog.at_level(logging.WARNING, logger="pib.build_assistant"):
        reply = say(client, chat, text)
    # D17: the refusal follows the builder's language.
    german = "keine Hardware" in reply
    assert "Cerebra" in reply and (german or "any hardware" in reply)
    assert german == (text in GERMAN_REQUESTS)
    assert hermes.questions == [] and "hardware_not_allowed" in caplog.text
    assert text not in caplog.text


def test_questions_about_a_motor_are_not_mistaken_for_commands(client, shaped, hermes):
    chat = bob_chat(client)
    hermes.answer = "w1"
    for text in (
        "How do I wire a motor?",
        "Was prüfe ich, wenn ein Motor sich nicht bewegt?",
        "Wie drehe ich A01 beim Druck?",
    ):
        assert "keine Hardware" not in say(client, chat, text), text
    assert len(hermes.questions) == 3


def test_pin_questions_get_the_book_place_but_no_pin_from_the_picture(
    client, shaped, hermes
):
    chat = bob_chat(client)
    hermes.answer = "w1"
    reply = say(client, chat, "Welche Pins hat der Nacken?")
    assert "nenne ich nicht aus dem Bild" in reply and "Seite 1" in reply


def test_chat_link_names_the_quoted_state_and_goes_stale_with_a_new_bundle(
    client, shaped, hermes, books, monkeypatch
):
    chat = bob_chat(client)
    link = f"/api/build-assistant/images/img-a?v={COMMIT[:8]}"
    assert link in say(client, chat, "Wo stehen wir?")
    assert client.get(f"{BASE}/images/img-a?v={COMMIT[:8]}").status_code == 200
    assert client.get(f"{BASE}/images/img-a?v=deadbeef").status_code == 404
    assert client.get(f"{BASE}/images/img-a").status_code == 200


# --- 5. catalogue swaps ----------------------------------------------------


def load(root, previous=None):
    return book_catalog.load_snapshot(str(root), previous)


@pytest.mark.parametrize(
    "build,code",
    [
        (dict(commit="e" * 40), "commit_not_approved"),
        (dict(manifest=["BUILD-INFO.json"]), "manifest_incomplete"),
        (
            dict(manifest=["pib5_Edu_Print_Book.pdf", "pib5_Edu_Wiring_Book.pdf"]),
            "manifest_incomplete",
        ),
        (
            dict(manifest=["BUILD-INFO.json", "pib5_Edu_Print_Book.pdf"]),
            "manifest_incomplete",
        ),
        (dict(books=("print-book",)), "books_not_built"),
        (dict(steps=("s3", "s2", "s1")), "steps_not_approved"),
        (dict(steps=("s1", "s2")), "steps_not_approved"),
        (
            dict(
                shape=[
                    ("s1", "novel", "x", 1, "t", None),
                    ("s2", "print-book", "x", 1, "t", None),
                    ("s3", "print-book", "x", 1, "t", None),
                ]
            ),
            "entry_book",
        ),
    ],
)
def test_bundle_must_be_bound_to_a_released_state(tmp_path, build, code):
    write_bundle(tmp_path, **build)
    with pytest.raises(book_catalog.CatalogError, match=code):
        load(tmp_path)


def test_manifest_hash_of_the_build_record_is_checked(tmp_path):
    write_bundle(tmp_path)
    (tmp_path / "BUILD-INFO.json").write_text(
        (tmp_path / "BUILD-INFO.json").read_text().replace("dirty", "dirty ")
    )
    with pytest.raises(book_catalog.CatalogError, match="checksum_mismatch"):
        load(tmp_path)


def swap_to(root, monkeypatch, approved, **build):
    monkeypatch.setattr(book_catalog, "APPROVED_STEPS", approved)
    write_bundle(root, **build)


def test_a_release_that_only_appends_replaces_the_snapshot(client, books, monkeypatch):
    client.post(f"{BASE}/start")
    confirm(client, None, "s1")
    confirm(client, "s1", "s2")
    approved = {COMMIT: ("s1", "s2", "s3"), COMMIT_2: ("s1", "s2", "s3", "s4")}
    swap_to(
        books, monkeypatch, approved, commit=COMMIT_2, steps=("s1", "s2", "s3", "s4")
    )
    body = state(client)
    assert body["sourceCommit"] == COMMIT_2 and body["errors"] == []
    assert body["last"]["id"] == "s2" and body["next"]["id"] == "s3"


@pytest.mark.parametrize(
    "steps,why",
    [
        (("s1", "s3", "s4"), "a confirmed step was removed"),
        (("s2", "s1", "s3", "s4"), "the order changed"),
        (("s1", "s2", "sx", "s4"), "a later step was replaced"),
    ],
)
def test_removal_or_reorder_keeps_the_old_snapshot(
    client, books, monkeypatch, steps, why
):
    client.post(f"{BASE}/start")
    confirm(client, None, "s1")
    # Even when the new release is (wrongly) approved, the steps must stay a prefix.
    approved = {COMMIT: ("s1", "s2", "s3"), COMMIT_2: steps}
    swap_to(books, monkeypatch, approved, commit=COMMIT_2, steps=steps)
    body = state(client)
    assert body["sourceCommit"] == COMMIT, why
    assert {"component": "book", "code": "refreshFailed"} in body["errors"]
    assert body["last"]["id"] == "s1" and body["next"]["id"] == "s2"
    assert confirm(client, "s1", "s2").status_code == 200  # progress still works


def test_a_swap_during_a_question_never_mixes_old_commit_and_new_text(
    client, books, hermes, monkeypatch
):
    chat = bob_chat(client)
    hermes.answer = "s1"

    def swap():
        approved = {COMMIT: ("s1", "s2", "s3"), COMMIT_2: ("s1", "s2", "s3", "s4")}
        swap_to(
            books,
            monkeypatch,
            approved,
            commit=COMMIT_2,
            steps=("s1", "s2", "s3", "s4"),
            excerpt="NEWTEXT",
        )

    hermes.during = swap
    reply = say(client, chat, "Was ist das erste Teil?")
    assert "Placeholder s1" in reply and COMMIT[:8] in reply
    assert "NEWTEXT" not in reply and COMMIT_2[:8] not in reply
    assert f"?v={COMMIT[:8]}" in reply
    # The next turn already quotes the new state, as a whole.
    hermes.during = None
    later = say(client, chat, "Was ist das erste Teil?")
    assert "NEWTEXT s1" in later and COMMIT_2[:8] in later
    assert client.get(f"{BASE}/images/img-a?v={COMMIT[:8]}").status_code == 404
