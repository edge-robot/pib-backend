"""Answers one of Bob's chat turns (ADR D10-D12).

The server decides what the builder meant. The model is asked only which
catalogue entries a question could belong to; its text is never shown and never
triggers anything. Progress is changed only by ``build_service``.

Answers come in three kinds:

* fixed intents the server answers itself from the progress record and the
  checked catalogue (status, "what do I print next", head overview,
  documentation state, confirmation, start, refusal of hardware requests);
* a free question: the progress line first, then the one entry the model
  picked, or a question back when it picked several;
* anything unclear: nothing is changed and the next action is named.

One turn quotes one book state: the snapshot is taken once and the model
choices, the quoted card, the commit and the progress are all read from it.

Pattern: deterministic intent router. Writes need a whole-message match.
"""

import difflib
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
_PRINT = re.compile(r"\b(drucke?|drucken|print)\b")
_NEXT = re.compile(r"\b(nächste\w*|als nächstes|zuerst|jetzt|next|first|now)\b")
_HEAD = re.compile(r"\b(kopf|head)\b")
_PROJECT = re.compile(
    r"\b(teile|teil|bestehen|besteht|gehört|gehören|enthält|überblick|zusammen\w*|"
    r"projekt|parts|consist\w*|overview|project|summar\w*)\b"
)
_DOCS = re.compile(
    r"\b(dokumentation\w*|quellenstand|welche bücher|welchen stand|which books|"
    r"documentation|source state|commit)\b"
)
_PINS = re.compile(r"\b(pins?|pinbelegung|belegung)\b")
_OTHER_VARIANT = re.compile(r"\b(pro|expert|advanced)\b")

# Hardware requests: an imperative at the start ("Bewege ...", "Starte einen
# Motortest"), or "can you ..." with an action verb. Questions about a motor
# ("Was prüfe ich, wenn ein Motor sich nicht bewegt?") are not refused.
_MOVE = r"beweg\w*|dreh\w*|neige|nicke|move|turn|tilt|rotate"
_RUN = (
    r"starte?|start|run|führe?|execute|aktiviere?|enable|teste?|test|schalte?|"
    r"kalibriere?|calibrate|fahre?"
)
_TARGET = (
    r"motor\w*|servo\w*|aktor\w*|actuator\w*|kalibrier\w*|calibrat\w*|programm\w*|"
    r"program|bewegung\w*|motion|test\w*|pose\w*|sequenz\w*|routine"
)
_MOTION = re.compile(
    rf"^(?:bitte\s+|please\s+)?(?:{_MOVE})\b|"
    rf"^(?:bitte\s+|please\s+)?(?:{_RUN})\b.*\b(?:{_TARGET})\b|"
    r"\b(kannst du|can you|could you|würdest du|would you)\b.*\b(bewegen|drehen|"
    r"neigen|testen|starten|ausführen|kalibrieren|aktivieren|move|turn|tilt|test|"
    r"run|start|calibrate|execute)\b"
)

# Words of the commands above; a close but wrong token is a typo, not a question.
_COMMAND_WORDS = (
    "erledigt",
    "fertig",
    "abgeschlossen",
    "bestätigt",
    "schritt",
    "starten",
    "beginnen",
    "done",
    "step",
)
_REAL_WORDS = frozenset(
    {"schritte", "schritten", "schrittes", "start", "starte", "fertige", "fertigen"}
)

MOTION_REPLY = (
    "Ich bewege keine Hardware und starte keine Motortests. Bitte bediene den "
    "Roboter selbst in Cerebra über die Gelenksteuerung."
)
#: From docs/pib/head-reference.md (dev/task-4, sources in research-001).
HEAD_REFERENCE = (
    "Laut Referenz (docs/pib/head-reference.md, dev/task-4) enthält der Kopf "
    "keinen Motor; die Motoren für Drehen und Neigen gehören zum Nacken."
)
NO_PIN_REPLY = (
    "Pin-Nummern nenne ich nicht aus dem Bild; maßgeblich ist die Buchstelle:"
)

_LIGATURES = str.maketrans({"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl"})
_INLINE_MARKDOWN = re.compile(r"([\\`*_\[\]<>~|])")
_LINE_START_MARKDOWN = re.compile(r"^(?:([+\-#])|(\d+)([.)]))")


def _escape_line(line: str) -> str:
    line = _INLINE_MARKDOWN.sub(r"\\\1", line.strip())
    return _LINE_START_MARKDOWN.sub(
        lambda m: f"\\{m.group(1)}" if m.group(1) else f"{m.group(2)}\\{m.group(3)}",
        line,
    )


def _plain_excerpt(excerpt: str) -> str:
    """Book text as a chat message that shows exactly what the page says.

    The excerpt is plain page text, but the chat renders Markdown: a line like
    "+ · servo voltage" would turn into a bullet and single line breaks would
    collapse. So every line becomes its own paragraph with Markdown characters
    escaped. PDF ligatures (U+FB00..FB04) become letters; wording is untouched.
    """
    lines = [
        _escape_line(line)
        for line in excerpt.translate(_LIGATURES).splitlines()
        if line.strip()
    ]
    return "\n\n".join(lines)


def _first_line(excerpt: str) -> str:
    for line in excerpt.translate(_LIGATURES).splitlines():
        if line.strip():
            return _escape_line(line)
    return ""


def _source(card: dict, commit: str) -> str:
    return (
        f"Quelle: {BOOKS.get(card['book'], card['book'])}, Abschnitt "
        f"{card['section']}, Seite {card['page']} (Stand {commit[:8]})"
    )


def _card_text(card: dict, commit: str) -> str:
    lines = [_plain_excerpt(card["excerpt"]), _source(card, commit)]
    if card["imageId"] is None:
        # No raster picture was extracted; the page itself may still have a drawing.
        lines.append("Zu dieser Stelle liegt kein separates Bild vor.")
    else:
        # ?v= ties the link to the state it was quoted from (see the controller).
        lines.append(
            f"![Bild zu Seite {card['page']}]"
            f"(/api/build-assistant/images/{card['imageId']}?v={commit[:8]})"
        )
    return "\n\n".join(lines)


def _progress_line(state: dict, snapshot) -> str:
    """One line with the stored progress; read before any advice."""
    if any(error["component"] == "progress" for error in state["errors"]):
        return "Stand: Dein Baustand ist gerade nicht lesbar. Ich habe nichts geändert."
    if not state["started"]:
        return "Stand: Der Bau ist noch nicht begonnen."
    total = len(snapshot.steps) if snapshot else 0
    last, following = state["last"], state["next"]
    if following is None:
        return f"Stand: Alle {total} Schritte am Kopf (EDU) sind bestätigt."
    done = last["number"] if last else 0
    return (
        f"Stand: {done} von {total} Schritten bestätigt; "
        f"nächster Schritt ist Schritt {following['number']}."
    )


def _next_action(state: dict) -> str:
    """The one thing the builder can do now."""
    if any(error["component"] == "progress" for error in state["errors"]):
        return "Nächster Handlungsschritt: Versuche es gleich noch einmal."
    if not state["started"]:
        return "Nächster Handlungsschritt: Schreibe „Bau starten“."
    following = state["next"]
    if following is None:
        return "Es ist nichts mehr offen."
    number = following["number"]
    return (
        f"Nächster Handlungsschritt: Wenn Schritt {number} fertig ist, schreibe "
        f"„Schritt {number} erledigt“."
    )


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


def _confirm(number: int, held) -> str:
    state = build_service.build_service.read(held=held)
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


def _head_steps(snapshot) -> list:
    """Print steps of the first section: the head parts, in book order."""
    first = snapshot.entries[snapshot.steps[0]]
    return [
        snapshot.entries[step]
        for step in snapshot.steps
        if snapshot.entries[step]["book"] == first["book"]
        and snapshot.entries[step]["section"] == first["section"]
    ]


def _next_print(state: dict, snapshot) -> str:
    """ "What do I print next?": from the progress, or the parts in book order."""
    if not state["started"]:
        parts = "\n".join(
            f"- {_first_line(e['excerpt'])}" for e in _head_steps(snapshot)
        )
        return (
            "Der Bau ist noch nicht begonnen, deshalb kenne ich deinen Stand nicht. "
            f"Die Druckteile am Kopf in Buchreihenfolge:\n\n{parts}\n\n"
            "Schreibe „Bau starten“, dann führe ich dich Schritt für Schritt."
        )
    following = state["next"]
    if following is None:
        return _progress_line(state, snapshot)
    if following["book"] != "print-book":
        return (
            "Es ist kein Druckteil mehr offen; der nächste offene Schritt ist keiner "
            f"zum Drucken.\n\n{_progress_line(state, snapshot)}\n\n{_status_text(state)}"
        )
    return f"{_progress_line(state, snapshot)}\n\n{_status_text(state)}"


def _head_overview(state: dict, snapshot) -> str:
    """Project and head summary from the catalogue and the dev/task-4 reference."""
    head = _head_steps(snapshot)
    parts = "\n".join(f"- {_first_line(e['excerpt'])}" for e in head)
    others = []
    for step in snapshot.steps:
        section = snapshot.entries[step]["section"]
        if section != head[0]["section"] and section not in others:
            others.append(section)
    return (
        f"{_progress_line(state, snapshot)}\n\n"
        f"Projekt: EDU, Kopf (Stand der Bücher {snapshot.source_commit[:8]}).\n\n"
        f"Gedruckte Kopfteile laut Katalog, Abschnitt {head[0]['section']}, "
        f"Seite {head[0]['page']} ({len(head)}):\n\n{parts}\n\n"
        f"{HEAD_REFERENCE}"
        + (
            "\n\nIm Katalog stehen außerdem: " + ", ".join(others) + "."
            if others
            else ""
        )
    )


def _documentation(state: dict, snapshot, book_error) -> str:
    """Which books and which source state the answers rest on."""
    books = ", ".join(
        sorted({BOOKS.get(e["book"], e["book"]) for e in snapshot.entries.values()})
    )
    text = (
        f"{_progress_line(state, snapshot)}\n\n"
        f"Dokumentationsstand: Quellcommit {snapshot.source_commit[:8]}, geprüfter "
        f"Katalog mit {len(snapshot.steps)} Schritten aus {books}. Nur EDU, Kopf "
        "und Nacken; zu Pro oder Expert habe ich keine Angaben. Montageschritte "
        "des Kopfes sind in diesen Büchern nicht enthalten, dazu habe ich keine Quelle."
    )
    if book_error == "refreshFailed":
        text += (
            "\n\nHinweis: Die letzte Aktualisierung der Bücher wurde abgelehnt; "
            "ich nutze den vorherigen Stand."
        )
    return text


def _ask_which(candidates: list) -> str:
    lines = "\n".join(
        f"- {BOOKS.get(e['book'], e['book'])}, Abschnitt {e['section']}, "
        f"Seite {e['page']}"
        for e in candidates
    )
    return (
        f"Das könnte mehrere Stellen meinen:\n\n{lines}\n\n"
        "Welche meinst du? Nenne den Abschnitt oder stelle die Frage genauer."
    )


def _answer(question: str, snapshot, held, pins: bool) -> str:
    """A free question: progress first, then one entry or a question back."""
    state = build_service.build_service.read(held=held)
    choices = [
        {key: entry[key] for key in ("id", "section", "excerpt")}
        for entry in snapshot.entries.values()
    ]
    try:
        picked = bob_service.model_port.classify(question, choices)
    except Exception as exc:  # noqa: BLE001 - offline, refused or malformed
        logging.warning("bob model unavailable: %s", type(exc).__name__)
        return "Das lokale Modell ist nicht verfügbar."
    candidates = []
    for entry_id in picked or []:
        # Looked up in the snapshot the choices came from, never in a newer one.
        status, entry = snapshot.lookup(entry_id)
        if status == "found" and entry not in candidates:
            candidates.append(entry)
    stand = _progress_line(state, snapshot)
    if not candidates:
        return (
            "Das weiß ich nicht: dazu finde ich keine Stelle in den EDU-Kopfbüchern."
            f"\n\n{stand}\n\n{_next_action(state)}"
        )
    if len(candidates) > 1:
        return f"{stand}\n\n{_ask_which(candidates)}"
    card = _card_text(candidates[0], snapshot.source_commit)
    prefix = f"{NO_PIN_REPLY}\n\n" if pins else ""
    return f"{stand}\n\n{prefix}{card}"


def _misspelt_command(words: str) -> bool:
    tokens = re.findall(r"[a-zäöüß]+", words)
    if not tokens or len(tokens) > 8:
        return False
    return any(
        token not in _COMMAND_WORDS
        and token not in _REAL_WORDS
        and difflib.get_close_matches(token, _COMMAND_WORDS, n=1, cutoff=0.8)
        for token in tokens
    )


def reply_to(message: str) -> str:
    """Bob's reply to one user message."""
    _, unavailable = bob_service.bob_status()
    if unavailable:
        return f"Bob ist nicht verfügbar ({unavailable})."
    words = " ".join(message.lower().split())
    if _MOTION.search(words):
        log_refusal("chat_motion", "hardware_not_allowed")
        return MOTION_REPLY
    # One book state for the whole turn.
    held = catalog.current()
    snapshot, book_error = held
    confirmation = _CONFIRM.fullmatch(words)
    if confirmation:
        return _confirm(int(confirmation.group(1)), held)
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
        return _status_text(build_service.build_service.read(held=held))
    if snapshot is None:
        if _MAYBE_CONFIRM.search(words):
            return "Ich habe nichts bestätigt. Das Buch ist nicht geladen."
        return "Das Buch ist nicht geladen, deshalb kann ich nicht antworten."
    state = build_service.build_service.read(held=held)
    if _PRINT.search(words) and _NEXT.search(words):
        return _next_print(state, snapshot)
    if _DOCS.search(words):
        return _documentation(state, snapshot, book_error)
    if (_HEAD.search(words) and _PROJECT.search(words)) or re.search(
        r"\b(projekt|project)\b", words
    ):
        return _head_overview(state, snapshot)
    if _MAYBE_CONFIRM.search(words):
        return (
            "Ich habe nichts bestätigt. Welchen Schritt meinst du?\n\n"
            + _status_text(state)
        )
    if _misspelt_command(words):
        return (
            "Das habe ich nicht eindeutig verstanden, deshalb habe ich nichts "
            f"geändert.\n\n{_progress_line(state, snapshot)}\n\n{_next_action(state)}"
        )
    return _answer(message, snapshot, held, bool(_PINS.search(words)))
