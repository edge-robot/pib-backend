"""Bob answers in the builder's language, German or English (ADR D17, task-10).

tasks-004 task-10, story-026. Offline: synthetic chats, a bundle of placeholder
book text, a fake model port, no network. Tests of the pure helpers need no app.
The service tests drive the real ``/build-assistant/turn`` route, the real
parser and the real progress record.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta

import pytest

from app.app import db
from model.build_progress_model import BuildProgress
from model.chat_message_model import ChatMessage
from net_guard import only_loopback  # noqa: F401  (autouse guard)
from pib_hermes_config import bob_reply_language as bob_language_rules
from service import bob_language, bob_service, build_chat_service, build_service
from service.bob_language import (
    RenderError,
    TemplateMismatch,
    clear_language,
    render,
    reply_language,
    validate_templates,
)

from test_build_assistant import (  # noqa: F401 - fixtures are shared on purpose
    BASE,
    COMMIT,
    PRINT_PDF,
    approved_release,
    books,
    bob_chat,
    client,
    confirm,
    hermes,
    local_model,
    say,
    state,
)

# --- pure helpers ---------------------------------------------------------


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Was drucke ich zuerst?", "de"),
        ("What do I print first?", "en"),
        ("Wo stehen wir?", "de"),
        ("Where are we?", "en"),
        ("Welche Bücher sind geladen?", "de"),
        ("Which books are loaded?", "en"),
        ("Größe", "de"),
        ("Bau starten", "de"),
        ("Start build", "en"),
        ("Schritt 2 erledigt", "de"),
        ("Step 2 done", "en"),
        ("  STEP   2   IS   COMPLETE. ", "en"),
        ("Ja, ich habe Schritt 2 ist erledigt!", "de"),
        # No decision: no cue, neutral words only, or both languages.
        ("ok", None),
        ("OK!", None),
        ("2", None),
        ("👍", None),
        ("", None),
        ("pib EDU servo", None),
        ("Erledigt", "de"),
        ("done", "en"),
        ("Was drucke ich first?", None),
        ("Step 2 erledigt", None),
        ("Print den Kopf", None),
    ],
)
def test_clear_language_rules(text, expected):
    assert clear_language(text) == expected


def test_unrelated_text_and_shared_technical_terms_are_not_a_choice():
    for text in ("servo", "pib 5 edu commit", "pro", "expert", "status", "123 456"):
        assert clear_language(text) is None, text


def test_reply_language_current_wins_then_newest_clear_then_german():
    assert reply_language("What is next?", ["Wo stehen wir?"]) == "en"
    assert reply_language("Wo stehen wir?", ["Where are we?"]) == "de"
    # Unclear current text: newest clear earlier turn, skipping unclear ones.
    assert reply_language("ok", ["👍", "42", "Where are we?", "Wo stehen wir?"]) == "en"
    assert reply_language("ok", ["Wo stehen wir?", "Where are we?"]) == "de"
    assert reply_language("ok", ["ok", "2"]) == "de"
    assert reply_language("ok", []) == "de"


def test_history_is_read_lazily_and_only_when_needed():
    def explode():
        raise AssertionError("history read although the text was clear")
        yield  # pragma: no cover

    assert reply_language("Where are we?", explode()) == "en"
    seen = []

    def history():
        for text in ("Where are we?", "Wo stehen wir?"):
            seen.append(text)
            yield text

    assert reply_language("ok", history()) == "en"
    assert seen == ["Where are we?"]  # stopped at the first clear turn


def test_render_has_two_templates_per_key_with_equal_placeholders():
    validate_templates(bob_language._TEMPLATES)
    assert bob_language.KEYS == set(bob_language._TEMPLATES)
    for key, (german, english) in bob_language._TEMPLATES.items():
        assert german != english, key


def test_template_validation_rejects_broken_tables():
    with pytest.raises(TemplateMismatch):
        validate_templates({"k": ("Hallo {name}", "Hello")})
    with pytest.raises(TemplateMismatch):
        validate_templates({"k": ("Hallo {name}", "Hello {other}")})
    with pytest.raises(TemplateMismatch):
        validate_templates({"k": ("Hallo",)})
    with pytest.raises(TemplateMismatch):
        validate_templates({"k": ("Hallo {0}", "Hello {0}")})
    with pytest.raises(TemplateMismatch):
        validate_templates({"k": ("Hallo {a.b}", "Hello {a.b}")})
    with pytest.raises(TemplateMismatch):
        validate_templates({"k": ("Hallo", "")})


def test_render_rejects_missing_keys_values_and_languages_without_fallback():
    assert render("de", "action_confirm", number=2).startswith("Nächster")
    assert render("en", "action_confirm", number=2).startswith("Next action")
    for call in (
        lambda: render("de", "no_such_key"),
        lambda: render("fr", "motion_refused"),
        lambda: render("en", "action_confirm"),  # missing value
        lambda: render("en", "action_confirm", number=1, extra=2),
    ):
        with pytest.raises(RenderError) as caught:
            call()
        assert caught.value.__cause__ is None
        assert "Traceback" not in str(caught.value)
    # A key missing in one language only is never answered from the other one.
    table = {"only_de": ("Nur deutsch",)}
    with pytest.raises(RenderError):
        render("en", "only_de", _templates=table)


def test_a_failed_render_is_answered_in_the_same_language(client, monkeypatch):
    chat = bob_chat(client)
    real = bob_language.render

    def broken(language, key, **values):
        if key == "status_next":
            raise RenderError("boom")
        return real(language, key, **values)

    monkeypatch.setattr(build_chat_service, "render", broken)
    assert "nichts geändert" in say(client, chat, "Wo stehen wir?")
    assert "I changed nothing" in say(client, chat, "Where are we?")
    assert state(client)["last"] is None


# --- service: complete answers in both languages --------------------------


def remember(app, chat_id, *texts, is_user=True, start=0):
    """Earlier messages of a chat, oldest first, with strictly rising times."""
    base = datetime(2026, 1, 1, 12, 0, 0)
    with app.app_context():
        for index, text in enumerate(texts, start):
            db.session.add(
                ChatMessage(
                    chat_id=chat_id,
                    is_user=is_user,
                    content=text,
                    timestamp=base + timedelta(seconds=index),
                )
            )
        db.session.commit()


SOURCE = re.compile(
    r"(?:Quelle|Source): (.+?), (?:Abschnitt|section) (.+?), (?:Seite|page) (\d+) "
    r"\((?:Stand|state) ([0-9a-f]{8})\)"
)
IMAGE = re.compile(r"!\[(.*?)\]\((/api/build-assistant/images/.*?)\)")


def facts(reply):
    """What must be identical in both languages: source fields and picture link."""
    source = SOURCE.findall(reply)
    return {
        "source": [(s, p, c) for _, s, p, c in source],
        "labels": [b for b, *_ in source],
        "images": [m[1] for m in IMAGE.findall(reply)],
        "captions": [m[0] for m in IMAGE.findall(reply)],
        "excerpts": re.findall(r"^Placeholder s\d$", reply, re.M),
    }


def ask(client, chat, text):
    return say(client, chat, text)


def test_one_question_in_both_languages_quotes_the_same_page(client, hermes):
    chat = bob_chat(client)
    hermes.answer = "s1"
    de = ask(client, chat, "Was drucke ich zuerst?")
    en = ask(client, chat, "What do I print first?")
    f_de, f_en = facts(de), facts(en)
    assert f_de["source"] == f_en["source"] == [("Section s1", "1", COMMIT[:8])]
    assert (
        f_de["images"]
        == f_en["images"]
        == [f"/api/build-assistant/images/img-a?v={COMMIT[:8]}"]
    )
    # One stable designation: the citation names the same book in both languages.
    assert f_de["labels"] == f_en["labels"] == ["Print book"]
    assert f_de["captions"] == ["Bild zu Seite 1"]
    assert f_en["captions"] == ["Picture for page 1"]
    # The excerpt is the book's text, character for character, in both.
    assert f_de["excerpts"] == f_en["excerpts"] == ["Placeholder s1"]
    # Progress line first, then the excerpt, the original-English note, the source.
    assert de.startswith("Stand: ") and en.startswith("Progress: ")
    assert "englischen Original" in de and "original English" in en
    assert "englischen Original" not in en and "original English" not in de
    assert (
        de.index("Placeholder") < de.index("englischen Original") < de.index("Quelle")
    )
    assert en.index("Placeholder") < en.index("original English") < en.index("Source")
    # Only one language per answer: no German words in the English one.
    for word in ("Stand:", "Schritt", "Quelle", "Hinweis", "Bild zu"):
        assert word not in en, word


def test_missing_picture_note_and_wiring_label_in_both_languages(client, hermes):
    chat = bob_chat(client)
    hermes.answer = "s3"
    de = ask(client, chat, "Wie verkabele ich den Nacken?")
    en = ask(client, chat, "How do I wire the neck?")
    assert "Wiring book" in de and "kein separates Bild" in de
    assert "Verkabelungsbuch" not in de
    assert "Wiring book" in en and "no separate picture" in en
    assert facts(de)["source"] == facts(en)["source"]
    assert facts(de)["images"] == facts(en)["images"] == []


def test_print_overview_status_and_documentation_turns_match_in_both(client):
    pairs = [
        ("Was drucke ich zuerst?", "What do I print first?"),
        ("Welche Teile gehören zum Kopf?", "What parts does the head consist of?"),
        ("Wo stehen wir?", "Where are we?"),
        (
            "Welche Bücher und welchen Stand nutzt du? Dokumentation",
            "Which books? documentation",
        ),
    ]
    chat = bob_chat(client)
    for step, (de_text, en_text) in enumerate(pairs):
        de, en = ask(client, chat, de_text), ask(client, chat, en_text)
        # Same paragraph count, same source facts, same step numbers and commit.
        assert de.count("\n\n") == en.count("\n\n"), (de, en)
        assert re.findall(r"\d+", de) == re.findall(r"\d+", en), (de, en)
        assert re.findall(r"[0-9a-f]{8}", de) == re.findall(r"[0-9a-f]{8}", en)
        assert state(client)["last"] is None and state(client)["next"]["id"] == "s1"
    docs_en = ask(client, chat, "Which books? documentation")
    assert "Documentation state" in docs_en and "Print book" in docs_en
    assert "Wiring book" in docs_en and "Druckbuch" not in docs_en
    docs_de = ask(client, chat, "Dokumentation der Bücher")
    assert "Dokumentationsstand" in docs_de and "Print book" in docs_de
    assert "Druckbuch" not in docs_de


def test_progress_comes_first_then_one_entry_then_guidance(client, hermes):
    chat = bob_chat(client)
    hermes.answer = "s1"
    for text, head in (
        ("Was drucke ich zuerst?", "Stand: "),
        ("What do I print first?", "Progress: "),
    ):
        reply = ask(client, chat, text)
        assert reply.startswith(head) and len(IMAGE.findall(reply)) == 1
    hermes.answer = []
    de = ask(client, chat, "Warum ist der Himmel blau?")
    en = ask(client, chat, "Why is the sky blue?")
    assert "weiß ich nicht" in de and de.index("Stand:") < de.index(
        "Nächster Handlungsschritt"
    )
    assert "do not know" in en and en.index("Progress:") < en.index("Next action")


def test_ambiguous_model_choice_is_asked_back_in_both_languages(client, hermes):
    chat = bob_chat(client)
    hermes.answer = ["s1", "s3"]
    assert "Welche meinst du?" in ask(client, chat, "Wie ist das mit dem Kabel?")
    en = ask(client, chat, "How is that with the cable?")
    assert (
        "Which one do you mean?" in en
        and "- Print book, section Section s1, page 1" in en
    )


# --- language switching ---------------------------------------------------


def test_language_follows_the_builder_inside_one_chat(app, client):
    chat = bob_chat(client)
    assert "Nächster Schritt 1" in ask(client, chat, "Wo stehen wir?")
    assert "Next step 1" in ask(client, chat, "Where are we?")
    assert "Nächster Schritt 1" in ask(client, chat, "Wo stehen wir?")
    assert state(client)["last"] is None


def test_unclear_turns_use_the_last_clear_builder_turn_of_this_chat(app, client):
    chat, other = bob_chat(client), bob_chat(client)
    remember(app, chat, "Where are we?", "Wo stehen wir?", "ok", "2", "👍", start=0)
    # The newest clear turn is the German one; unclear ones in between are skipped.
    assert "Stand:" in ask(client, chat, "ok")
    remember(app, chat, "What is next?", start=10)
    assert "Progress:" in ask(client, chat, "ok")
    assert "Progress:" in ask(client, chat, "2")
    assert "Progress:" in ask(client, chat, "👍")
    # Another chat's English history and assistant lines never count.
    remember(app, other, "Where are we?", start=20)
    remember(app, chat, "Next step 1: Placeholder", is_user=False, start=30)
    chat_three = bob_chat(client)
    remember(app, chat_three, "Wo stehen wir?", start=0)
    remember(
        app, chat_three, "Progress: 0 of 3 steps confirmed", is_user=False, start=40
    )
    assert "Stand:" in ask(client, chat_three, "ok")
    # No history at all: German.
    assert "Stand:" in ask(client, bob_chat(client), "ok")
    assert state(client)["last"] is None


def test_bare_ok_numbers_emoji_and_mixed_sentences_change_nothing(app, client):
    chat = bob_chat(client)
    for text in ("ok", "OK", "1", "👍", "Print den Kopf", "done done"):
        ask(client, chat, text)
        assert state(client)["last"] is None, text
    # With and without a clear English turn before them.
    remember(app, chat, "Where are we?")
    for text in ("ok", "1", "👍", "erledigt"):
        reply = ask(client, chat, text)
        assert state(client)["last"] is None, text
    assert "I confirmed nothing" in ask(client, chat, "done")
    assert "Ich habe nichts bestätigt" in ask(client, chat, "erledigt")


def test_language_request_explains_the_two_languages_in_the_resolved_language(
    app, client
):
    chat = bob_chat(client)
    de = ask(client, chat, "Sprich bitte Französisch")
    en = ask(client, chat, "Please speak French")
    assert "Deutsch oder Englisch" in de and "Andere Sprachen" in de
    assert "German or in English" in en and "other languages" in en
    # A request in an unclear form uses the chat's last clear language.
    remember(app, chat, "Where are we?")
    assert "German or in English" in ask(client, chat, "Spanish, please")
    assert "Deutsch oder Englisch" in ask(client, chat, "auf Spanisch")
    assert "German or in English" in ask(client, chat, "Speak English")
    assert "Deutsch oder Englisch" in ask(client, chat, "Sprich Englisch")
    started = state(client)
    assert started["last"] is None and started["next"]["id"] == "s1"


# --- commands ---------------------------------------------------------------

ADVERTISED = {
    "de": ("Bau starten", "Schritt {n} erledigt"),
    "en": ("Start build", "Step {n} done"),
}


def advertised(reply, language):
    """The phrases Bob offered in this reply, taken from his own words."""
    if language == "de":
        return re.findall(r"„(.+?)“", reply)
    return re.findall(r"“(.+?)”", reply)


@pytest.mark.parametrize("opposite", ["de", "en"])
@pytest.mark.parametrize("language", ["de", "en"])
def test_advertised_phrases_go_through_the_real_parser(app, client, language, opposite):
    chat = bob_chat(client)  # already started: use a fresh record for the start phrase
    with app.app_context():
        db.session.query(BuildProgress).delete()
        db.session.commit()
    history = {"de": "Wo stehen wir?", "en": "Where are we?"}[opposite]
    remember(app, chat, history)
    ask_status = {"de": "Wo stehen wir?", "en": "Where are we?"}[language]
    reply = ask(client, chat, ask_status)
    phrases = advertised(reply, language)
    assert phrases == [ADVERTISED[language][0]], reply
    assert state(client)["started"] is False
    # The phrase itself sets the language, whatever the history says.
    reply = ask(client, chat, phrases[0])
    assert state(client)["started"] is True
    marker = {"de": "Nächster Schritt 1", "en": "Next step 1"}[language]
    assert marker in reply
    offered = advertised(reply, language)
    assert offered == [ADVERTISED[language][1].format(n=1)]
    reply = ask(client, chat, offered[0])
    assert state(client)["last"]["id"] == "s1"
    assert (
        "Schritt 1 ist bestätigt" if language == "de" else "Step 1 is confirmed"
    ) in reply
    # Next one offered in the same language.
    assert advertised(reply, language) == [ADVERTISED[language][1].format(n=2)]


def test_stale_duplicate_and_ambiguous_input_cannot_advance_the_record(client):
    chat = bob_chat(client)
    assert "Step 2 is not the open step" in ask(client, chat, "Step 2 done")
    assert "Schritt 2 ist nicht der offene Schritt" in ask(
        client, chat, "Schritt 2 erledigt"
    )
    assert state(client)["last"] is None
    assert "Step 1 is confirmed" in ask(client, chat, "Step 1 done")
    for repeated in ("Step 1 done", "Schritt 1 erledigt", "Step 3 done"):
        assert "nothing changed" in ask(
            client, chat, repeated
        ) or "nichts geändert" in ask(client, chat, repeated)
        assert state(client)["last"]["id"] == "s1"
    for unclear in (
        "done",
        "erledigt",
        "ok",
        "Step one done",
        "Is step 2 done?",
        "Step 2 not done",
    ):
        ask(client, chat, unclear)
        assert state(client)["last"]["id"] == "s1", unclear
    # One record: view and chat alternate on it.
    assert confirm(client, "s1", "s2").status_code == 200
    assert "Step 2 is not the open step" in ask(client, chat, "Step 2 done")


def test_a_stale_confirmation_is_reported_in_the_builders_language(client, monkeypatch):
    chat = bob_chat(client)

    def stale(*args, **kwargs):
        raise build_service.StaleState()

    monkeypatch.setattr(build_service.build_service, "confirm", stale)
    assert "The progress has changed." in ask(client, chat, "Step 1 done")
    assert "Der Stand hat sich geändert." in ask(client, chat, "Schritt 1 erledigt")


# --- refusals and recovery, both languages ---------------------------------


@pytest.mark.parametrize(
    "de_text,en_text,de_part,en_part",
    [
        (
            "Bewege den Kopf",
            "Move the head",
            "bewege keine Hardware",
            "do not move any hardware",
        ),
        (
            "Starte den Motortest",
            "Run the motor test",
            "bewege keine Hardware",
            "do not move any hardware",
        ),
        (
            "Wie ist das bei Pro?",
            "How is that for pro?",
            "nur den Kopf in der EDU",
            "only know the head in the EDU",
        ),
        (
            "Ist das bei Expert anders?",
            "Is expert different?",
            "nur den Kopf",
            "only know the head",
        ),
    ],
)
def test_hardware_and_other_variants_are_refused_in_both_languages(
    client, hermes, de_text, en_text, de_part, en_part
):
    chat = bob_chat(client)
    before = list(hermes.questions)
    assert de_part in ask(client, chat, de_text)
    assert en_part in ask(client, chat, en_text)
    assert hermes.questions == before  # no model call, no dispatch
    assert state(client)["last"] is None


def test_unknown_question_gives_recovery_guidance_without_an_invented_answer(
    client, hermes
):
    chat = bob_chat(client)
    hermes.answer = "<move_motor>"  # not a catalogue id
    de = ask(client, chat, "Wie viel wiegt der Roboter?")
    en = ask(client, chat, "How much does the robot weigh?")
    assert "weiß ich nicht" in de and "„Schritt 1 erledigt“" in de
    assert "do not know" in en and "“Step 1 done”" in en
    assert not IMAGE.search(de) and not IMAGE.search(en)


def test_model_unavailable_in_both_languages(client, hermes):
    chat = bob_chat(client)
    hermes.offline = True
    assert (
        ask(client, chat, "Wie viel wiegt der Roboter?")
        == "Das lokale Modell ist nicht verfügbar."
    )
    assert (
        ask(client, chat, "How much does the robot weigh?")
        == "The local model is not available."
    )


def test_bob_unavailable_is_answered_in_the_builders_language(client, monkeypatch):
    chat = bob_chat(client)
    monkeypatch.setattr(bob_service, "bob_status", lambda: (None, "model_offline"))
    assert (
        ask(client, chat, "Wo stehen wir?")
        == "Bob ist nicht verfügbar (model_offline)."
    )
    assert ask(client, chat, "Where are we?") == "Bob is not available (model_offline)."
    assert (
        ask(client, chat, "Bewege den Kopf")
        == "Bob ist nicht verfügbar (model_offline)."
    )


def test_unloaded_books_in_both_languages(client, books):
    (books / PRINT_PDF).write_bytes(b"tampered")
    chat = bob_chat(client)
    assert "Das Buch ist nicht geladen" in ask(client, chat, "Was drucke ich zuerst?")
    assert "The book is not loaded" in ask(client, chat, "What do I print first?")
    assert "Ich habe nichts bestätigt. Das Buch" in ask(client, chat, "erledigt")
    assert "I confirmed nothing. The book is not loaded." == ask(client, chat, "done")


def test_unreadable_progress_in_both_languages(app, client):
    chat = bob_chat(client)
    with app.app_context():
        db.session.query(BuildProgress).delete()
        db.session.add(BuildProgress(id=1, step="gone", date="2026-12-17"))
        db.session.commit()
    de = ask(client, chat, "Wo stehen wir?")
    en = ask(client, chat, "Where are we?")
    assert "nicht lesbar" in de and "cannot be read" in en
    assert "Step 1" not in en and "Schritt 1" not in de
    en = ask(client, chat, "Step 1 done")
    assert "cannot be read" in en or "not the open step" in en
    assert state(client)["last"] is None


def test_failed_save_and_failed_start_never_claim_success(client, monkeypatch):
    chat = bob_chat(client)

    def fail(*args, **kwargs):
        raise build_service.WriteFailed()

    monkeypatch.setattr(build_service.build_service, "confirm", fail)
    monkeypatch.setattr(build_service.build_service, "start", fail)
    assert (
        ask(client, chat, "Schritt 1 erledigt")
        == "Die Bestätigung konnte nicht gespeichert werden."
    )
    assert ask(client, chat, "Step 1 done") == "The confirmation could not be saved."
    assert ask(client, chat, "Bau starten") == "Der Bau konnte nicht gestartet werden."
    assert ask(client, chat, "Start build") == "The build could not be started."
    assert state(client)["last"] is None


# --- Eva stays untouched -----------------------------------------------------


def test_eva_turns_never_reach_bobs_language_helpers(
    app, client, make_personality, monkeypatch
):
    def forbidden(*args, **kwargs):
        raise AssertionError("Bob's language helper ran for a non-Bob chat")

    for name in ("clear_language", "reply_language", "render", "asks_for_a_language"):
        monkeypatch.setattr(bob_language, name, forbidden)
    monkeypatch.setattr(build_chat_service, "reply_language", forbidden)
    monkeypatch.setattr(build_chat_service, "render", forbidden)
    monkeypatch.setattr(build_chat_service, "asks_for_a_language", forbidden)
    eva = make_personality(name="Eva")
    response = client.post(
        "/voice-assistant/chat",
        json={"topic": "x", "personalityId": eva.personality_id},
    )
    chat_id = response.get_json()["chatId"]
    refused = client.post(
        f"{BASE}/turn", json={"chatId": chat_id, "text": "Where are we?"}
    )
    assert refused.status_code == 403 and refused.get_json() == {"error": "notBobsChat"}
    claimed = client.post(
        f"{BASE}/turn",
        json={
            "chatId": bob_chat(client),
            "text": "Hi",
            "personalityId": eva.personality_id,
        },
    )
    assert claimed.status_code == 403


def test_only_bobs_modules_import_the_language_helpers():
    """Eva's code path (chat service, converter, ROS nodes) has no reference to them."""
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[2]
    # Bob's Flask reply service and the Bob branch of the chat node (his failure
    # lines, ADR D17). The node's Eva branch is proved separately in
    # test_bob_local_turn: helpers patched to fail never fire for an Eva turn.
    allowed = {
        "pib_api/flask/service/bob_language.py",
        "pib_api/flask/service/build_chat_service.py",
        "ros_packages/voice_assistant/voice_assistant/chat_hermes_mixin.py",
    }
    users = set()
    for path in root.rglob("*.py"):
        relative = path.relative_to(root).as_posix()
        if relative.startswith("tests/") or "/." in relative or ".venv" in relative:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if "bob_language" in text or "bob_reply_language" in text:
            users.add(relative)
    assert users == allowed, users


# --- review-001 finding 2: history beyond the first page -------------------


def test_history_is_paged_until_a_clear_turn_beyond_twenty_unclear_rows(app, client):
    chat = bob_chat(client)
    # One clear English turn, then 45 unclear ones, newest last. The current
    # "ok" is stored too (the chat node stores the question before the turn).
    remember(app, chat, "Where are we?", *["ok"] * 45, "ok", start=0)
    assert "Progress:" in ask(client, chat, "ok")
    assert state(client)["last"] is None


def test_history_walk_is_lazy_and_ends_when_the_rows_are_exhausted(app, client):
    from controller import build_assistant_controller as controller

    chat = bob_chat(client)
    remember(app, chat, *["ok"] * 45, start=0)
    with app.app_context():
        rows = list(controller._builder_history(chat))
        assert len(rows) == 45  # every row, however many pages
        # A clear newest turn stops the walk after the first row.
    remember(app, chat, "Wo stehen wir?", start=100)
    with app.app_context():
        walk = controller._builder_history(chat)
        assert next(walk) == "Wo stehen wir?"
    assert "Stand:" in ask(client, chat, "ok")  # no clear turn at all: German


# --- review-001 finding 3: shared words are neutral ------------------------


def test_no_word_counts_for_both_languages_and_an_is_neutral():
    assert not (bob_language_rules._DE_WORDS & bob_language_rules._EN_WORDS)
    assert "an" not in bob_language_rules._EN_WORDS
    assert "an" in bob_language_rules._NEUTRAL


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Wie schließe ich den Servo an?", "de"),
        ("Wie schliesse ich den Servo an?", "de"),
        ("Hänge ich das an den Kopf an?", "de"),
        ("Connect an servo to the head", "en"),
        ("This is an overview", "en"),
        ("an", None),
        # A genuinely mixed sentence stays unclear.
        ("Wie do I print den Kopf?", None),
    ],
)
def test_shared_words_do_not_decide_the_language(text, expected):
    assert clear_language(text) == expected


def test_a_clear_german_question_after_an_english_turn_is_answered_in_german(
    app, client
):
    chat = bob_chat(client)
    assert "Next step 1" in ask(client, chat, "Where are we?")
    assert "Stand:" in ask(client, chat, "Wie schließe ich den Servo an?")
    # A truly mixed question inherits the last clear turn (German here).
    assert "Stand:" in ask(client, chat, "Wie do I print den Kopf?")
    assert state(client)["last"] is None


# --- review-002 finding 1: part ids are not words ---------------------------


@pytest.mark.parametrize(
    "text,expected",
    [
        ("A01", None),
        ("a01", None),
        ("A-01", None),
        ("Wie drucke ich A01?", "de"),
        ("How do I print A01?", "en"),
        ("A01 B02 C03", None),
        ("servo_a", None),
        ("Where is a servo?", "en"),
    ],
)
def test_part_identifiers_yield_no_language_cue(text, expected):
    assert clear_language(text) == expected


def test_part_id_never_overrides_the_history_or_the_clear_part():
    assert reply_language("A01", ["Wie ist der Stand?"]) == "de"
    assert reply_language("A01", ["Where are we?"]) == "en"
    assert reply_language("Wie drucke ich A01?", ["Where are we?"]) == "de"
    assert reply_language("How do I print A01?", ["Wie ist der Stand?"]) == "en"


# --- review-002 finding 2: explicit requests for any language ---------------


@pytest.mark.parametrize(
    "text,marker",
    [
        ("Please reply in Korean", "German or in English"),
        ("Bitte antworte auf Japanisch", "Deutsch oder Englisch"),
        ("Could you answer in Swahili?", "German or in English"),
        ("Kannst du auf Türkisch antworten?", "Deutsch oder Englisch"),
        ("Please change the language", "German or in English"),
    ],
)
def test_explicit_language_requests_get_help_without_model_or_progress(
    client, hermes, text, marker
):
    chat = bob_chat(client)
    before = list(hermes.questions)
    assert marker in ask(client, chat, text)
    assert hermes.questions == before
    started = state(client)
    assert started["last"] is None and started["next"]["id"] == "s1"


@pytest.mark.parametrize(
    "text",
    [
        "Answer in detail how to print the head",
        "Wie spreche ich den Servo an?",
        "How do I write to the servo?",
        "Where are we?",
        "Wie drucke ich A01?",
    ],
)
def test_ordinary_questions_are_not_language_requests(text):
    from pib_hermes_config.bob_reply_language import asks_for_a_language

    assert not asks_for_a_language(text)


# --- review-001 finding 4: stable designation, exact excerpt ----------------


def _visible(block: str) -> str:
    """What a Markdown reader shows for the block: undo the escapes and breaks."""
    out = ""
    for paragraph in block.split("\n\n"):
        if paragraph == "&nbsp;":  # one extra blank line of the page
            out += "\n"
            continue
        text = re.sub(r"\\([\\`*_\[\]<>~|&+\-#.)])", r"\1", paragraph)
        out += ("\n\n" if out else "") + text.replace("  \n", "\n")
    return out


PAGE_TEXT = (
    "S · signal · yellow wire\n"
    "+ · servo voltage · red wire\n"
    "- minus\n"
    "# not a heading\n"
    "1. not a list\n"
    "\n"
    "\n"
    "\n"
    "Switch pib on and oﬀ, check ﬁrst, ﬂat ﬃ ﬄ\n"
    "*bold* _it_ `code` [x](y) <b> a&amp;b | c ~d~\n"
    "Line with U+2028 inside still the same line\n"
)


def test_excerpt_shows_exact_page_text_multiline_ligatures_and_markdown():
    from service.build_chat_service import _plain_excerpt

    shown = _plain_excerpt(PAGE_TEXT)
    # Two paragraphs, as the page has; lines inside stay lines (hard breaks).
    first, marker, marker2, second = shown.split("\n\n")
    assert marker == marker2 == "&nbsp;"  # the page's 2 extra blank lines
    assert first.count("  \n") == 4 and second.count("  \n") == 2
    # Safe escaping kept: no unescaped Markdown-sensitive start or character.
    assert "\\+ · servo" in first and "\\- minus" in first
    assert "\\# not a heading" in first and "1\\. not a list" in first
    assert "\\*bold\\*" in second and "a\\&amp;b" in second
    # Exact text: every character of the page, ligatures and U+2028 untouched.
    assert "oﬀ" in second and "ﬁrst" in second and "ﬂat ﬃ ﬄ" in second
    assert "inside still" in second
    assert _visible(shown) == PAGE_TEXT.strip("\n")


def test_excerpt_line_endings_and_blank_runs_do_not_change_the_text():
    from service.build_chat_service import _plain_excerpt

    unix = "a\nb\n\n\nc"
    assert _plain_excerpt("a\r\nb\r\n\r\n   \r\nc") == _plain_excerpt(unix)
    assert _plain_excerpt("a\rb\r\r\rc") == _plain_excerpt(unix)
    # The two blank lines of the page stay: one break plus one visible blank.
    assert _plain_excerpt(unix) == "a  \nb\n\n&nbsp;\n\nc"
    assert _visible(_plain_excerpt(unix)) == unix
    assert _plain_excerpt("") == "" and _plain_excerpt("\n \n") == ""
    # Leading and trailing blank lines are not part of the quote.
    assert _visible(_plain_excerpt("\n\na\n\n\n\nb\n\n")) == "a\n\n\n\nb"


def test_card_quotes_the_same_excerpt_and_book_designation_in_both_languages():
    from service.build_chat_service import _card_text, _plain_excerpt

    card = {
        "book": "wiring-book",
        "section": "Servo",
        "page": 7,
        "imageId": None,
        "excerpt": PAGE_TEXT,
    }
    de = _card_text("de", card, COMMIT)
    en = _card_text("en", card, COMMIT)
    quoted = _plain_excerpt(PAGE_TEXT)
    # The quoted block is identical; only the labels around it are localized.
    assert de.startswith(quoted) and en.startswith(quoted)
    # Decoded, the visible quote is the original multiline fixture in both languages.
    for text in (de, en):
        assert _visible(text[: len(quoted)]) == PAGE_TEXT.strip("\n")
    assert "\n\n\n" not in quoted
    assert "Wiring book" in de and "Wiring book" in en
    assert "Verkabelungsbuch" not in de
    assert "Quelle:" in de and "Source:" in en


def test_book_designation_is_stable_for_known_and_unknown_books():
    from service.build_chat_service import _book

    assert _book("print-book") == "Print book"
    assert _book("wiring-book") == "Wiring book"
    assert _book("other-book") == "other-book"
