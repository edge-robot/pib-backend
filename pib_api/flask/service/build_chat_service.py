"""Answers one of Bob's chat turns (ADR D10-D12).

The server decides what the builder meant. The model is asked only which
catalogue entry a question belongs to; its text is never shown and never
triggers anything. Progress is changed only by ``build_service``.

Pattern: deterministic intent router. Writes need a whole-message match.
"""

import logging
import re

from pib_hermes_config.build_assistant import log_refusal
from service import bob_service, build_service
from service.book_catalog import catalog

BOOKS = {"print-book": "Druckbuch", "wiring-book": "Verkabelungsbuch"}

_END = r"\s*[.!]*"
# The number names the step the builder means, so an old "done" cannot confirm a
# step that was offered later.
_CONFIRM = re.compile(
    r"(?:ja,?\s+)?(?:ich habe\s+)?(?:schritt|step)\s+(\d+)\s+(?:ist\s+|is\s+)?"
    r"(?:erledigt|fertig|abgeschlossen|bestätigt|done|complete)" + _END
)
_MAYBE_CONFIRM = re.compile(r"\b(erledigt|fertig|abgeschlossen|done|bestätig\w*)\b")
_START = re.compile(
    r"(?:bau|aufbau|build)\s+(?:starten|beginnen)" + _END + r"|start build" + _END
)
_STATUS = re.compile(
    r"\b(wo stehen wir|wo bin ich|nächste[rn]? schritt|wie geht es weiter|"
    r"where are we|next step|what'?s next)\b"
)
_MOTION = re.compile(
    r"^(?:bitte\s+|please\s+)?(beweg\w*|dreh\w*|neige|nicke|move|turn|tilt|rotate)\b|"
    r"\b(kannst du|can you|could you)\b.*\b(bewegen|drehen|neigen|move|turn|tilt)\b"
)
_OTHER_VARIANT = re.compile(r"\b(pro|expert|advanced)\b")

MOTION_REPLY = (
    "Ich bewege keine Hardware. Bitte bediene den Roboter selbst in Cerebra über "
    "die Gelenksteuerung."
)


_LIGATURES = str.maketrans({"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl"})
_INLINE_MARKDOWN = re.compile(r"([\\`*_\[\]<>~|])")
_LINE_START_MARKDOWN = re.compile(r"^(?:([+\-#])|(\d+)([.)]))")


def _plain_excerpt(excerpt: str) -> str:
    """Book text as a chat message that shows exactly what the page says.

    The excerpt is plain page text, but the chat renders Markdown: a line like
    "+ · servo voltage" would turn into a bullet and single line breaks would
    collapse. So every line becomes its own paragraph with Markdown characters
    escaped. PDF ligatures (U+FB00..FB04) become letters; wording is untouched.
    """
    lines = []
    for line in excerpt.translate(_LIGATURES).splitlines():
        line = _INLINE_MARKDOWN.sub(r"\\\1", line.strip())
        line = _LINE_START_MARKDOWN.sub(
            lambda m: (
                f"\\{m.group(1)}" if m.group(1) else f"{m.group(2)}\\{m.group(3)}"
            ),
            line,
        )
        if line:
            lines.append(line)
    return "\n\n".join(lines)


def _card_text(card: dict, commit: str) -> str:
    lines = [
        _plain_excerpt(card["excerpt"]),
        f"Quelle: {BOOKS.get(card['book'], card['book'])}, Abschnitt "
        f"{card['section']}, Seite {card['page']} (Stand {commit[:8]})",
    ]
    if card["imageId"] is None:
        lines.append("Zu dieser Stelle gibt es kein Bild.")
    else:
        lines.append(
            f"![Bild zu Seite {card['page']}]"
            f"(/api/build-assistant/images/{card['imageId']})"
        )
    return "\n\n".join(lines)


def _status_text(state: dict) -> str:
    if any(error["component"] == "progress" for error in state["errors"]):
        return "Dein Baustand ist gerade nicht lesbar. Ich habe nichts geändert."
    if not state["started"]:
        return "Der Bau ist noch nicht begonnen. Schreibe „Bau starten“."
    following = state["next"]
    if following is None:
        if state["last"] is None:
            return "Das Buch ist nicht geladen."
        return "Alle Schritte am Kopf (EDU) sind bestätigt."
    number = following["number"]
    return (
        f"Nächster Schritt {number}:\n\n"
        f"{_card_text(following, state['sourceCommit'])}\n\n"
        f"Wenn er fertig ist, schreibe „Schritt {number} erledigt“."
    )


def _confirm(number: int) -> str:
    state = build_service.build_service.read()
    following = state["next"]
    if following is None or following["number"] != number:
        return (
            f"Schritt {number} ist nicht der offene Schritt; nichts geändert.\n\n"
            + _status_text(state)
        )
    expected = state["last"]["id"] if state["last"] else None
    try:
        state = build_service.build_service.confirm(expected, following["id"])
    except build_service.StaleState:
        state = build_service.build_service.read()
        return "Der Stand hat sich geändert.\n\n" + _status_text(state)
    except (build_service.WriteFailed, build_service.BookMissing):
        return "Die Bestätigung konnte nicht gespeichert werden."
    return f"Schritt {number} ist bestätigt.\n\n" + _status_text(state)


def _answer(question: str) -> str:
    snapshot, _ = catalog.current()
    if snapshot is None:
        return "Das Buch ist nicht geladen, deshalb kann ich nicht antworten."
    choices = [
        {key: entry[key] for key in ("id", "section", "excerpt")}
        for entry in snapshot.entries.values()
    ]
    try:
        picked = bob_service.model_port.classify(question, choices)
    except Exception as exc:  # noqa: BLE001 - offline, refused or malformed
        logging.warning("bob model unavailable: %s", type(exc).__name__)
        return "Das lokale Modell ist nicht verfügbar."
    status, entry = catalog.lookup(picked) if picked else ("unknown", None)
    if status != "found":
        return "Das weiß ich nicht: dazu finde ich keine Stelle in den EDU-Kopfbüchern."
    return _card_text(entry, snapshot.source_commit)


def reply_to(message: str) -> str:
    """Bob's reply to one user message."""
    _, unavailable = bob_service.bob_status()
    if unavailable:
        return f"Bob ist nicht verfügbar ({unavailable})."
    words = " ".join(message.lower().split())
    if _MOTION.search(words):
        log_refusal("chat_motion", "hardware_not_allowed")
        return MOTION_REPLY
    confirmation = _CONFIRM.fullmatch(words)
    if confirmation:
        return _confirm(int(confirmation.group(1)))
    if _START.fullmatch(words):
        try:
            return _status_text(build_service.build_service.start())
        except build_service.WriteFailed:
            return "Der Bau konnte nicht gestartet werden."
    if _OTHER_VARIANT.search(words):
        return (
            "Ich kenne nur den Kopf in der EDU-Variante. Seine Angaben gelten nicht "
            "für Pro oder Expert."
        )
    if _STATUS.search(words):
        return _status_text(build_service.build_service.read())
    if _MAYBE_CONFIRM.search(words):
        return (
            "Ich habe nichts bestätigt. Welchen Schritt meinst du?\n\n"
            + _status_text(build_service.build_service.read())
        )
    return _answer(message)
