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

Language (ADR D17): every sentence Bob authors follows the builder's language,
German or English (``bob_language``). Book excerpts stay in the books' English.
Which intent applies is decided by the same regexes as before, never by the
language, so choosing a language can not write anything.

Pattern: deterministic intent router. Writes need a whole-message match.
"""

import difflib
import logging
import re

from pib_hermes_config.build_assistant import log_refusal
from service import bob_service, build_service
from service.bob_language import (
    CONFIRM as _CONFIRM,
    START as _START,
    Language,
    RenderError,
    asks_for_a_language,
    render,
    reply_language,
)
from service.book_catalog import catalog

# Book id -> its one designation. The books are English, so the name is not
# translated: a citation must name the same book in both languages. Unknown ids
# are shown as they are. Only the labels around it ("Quelle"/"Source") change.
BOOK_DESIGNATIONS = {"print-book": "Print book", "wiring-book": "Wiring book"}

# Only these break lines (not U+2028, U+000B, U+000C ... which splitlines would add).
_LINE_BREAK = re.compile(r"\r\n|\r|\n")

_MAYBE_CONFIRM = re.compile(r"\b(erledigt|fertig|abgeschlossen|done|bestätig\w*)\b")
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

_INLINE_MARKDOWN = re.compile(r"([\\`*_\[\]<>~|&])")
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
    collapse. So Markdown characters are escaped, a single line break becomes a
    hard break (two spaces), and a blank line stays a paragraph break. Nothing
    else changes: ligatures (U+FB00..FB04) and every word stay as the page has
    them, so a quote can be compared with the book character for character.
    """
    blocks, current, blanks = [], [], 0
    for line in _LINE_BREAK.split(excerpt):
        if line.strip():
            if current:
                current.append(_escape_line(line))
                continue
            if blocks:
                # Markdown folds a run of blank lines into one paragraph break,
                # so each blank line after the first is its own "&nbsp;"
                # paragraph (a literal "&" in the page is escaped, so the
                # marker is unambiguous). Internal blank lines stay visible.
                blocks.extend(["&nbsp;"] * (blanks - 1))
            current = [_escape_line(line)]
            blanks = 0
        else:
            if current:
                blocks.append("  \n".join(current))
                current = []
            blanks += 1
    if current:
        blocks.append("  \n".join(current))
    return "\n\n".join(blocks)


def _first_line(excerpt: str) -> str:
    for line in _LINE_BREAK.split(excerpt):
        if line.strip():
            return _escape_line(line)
    return ""


def _book(book_id: str) -> str:
    """One designation per book, the same in German and English (citation identity)."""
    return BOOK_DESIGNATIONS.get(book_id, book_id)


def _source(lang: Language, card: dict, commit: str) -> str:
    # Book, section, page and commit are source fields: passed on unchanged.
    return render(
        lang,
        "source",
        book=_book(card["book"]),
        section=card["section"],
        page=card["page"],
        commit=commit[:8],
    )


def _card_text(lang: Language, card: dict, commit: str) -> str:
    lines = [
        _plain_excerpt(card["excerpt"]),
        render(lang, "card_notice"),
        _source(lang, card, commit),
    ]
    if card["imageId"] is None:
        # No raster picture was extracted; the page itself may still have a drawing.
        lines.append(render(lang, "card_no_picture"))
    else:
        # ?v= ties the link to the state it was quoted from (see the controller).
        # Only the caption is localized; the link is the same in both languages.
        caption = render(lang, "card_picture_alt", page=card["page"])
        lines.append(
            f"![{caption}](/api/build-assistant/images/{card['imageId']}"
            f"?v={commit[:8]})"
        )
    return "\n\n".join(lines)


def _unreadable(state: dict) -> bool:
    return any(error["component"] == "progress" for error in state["errors"])


def _progress_line(lang: Language, state: dict, snapshot) -> str:
    """One line with the stored progress; read before any advice."""
    if _unreadable(state):
        return render(lang, "progress_unreadable")
    if not state["started"]:
        return render(lang, "progress_not_started")
    total = len(snapshot.steps) if snapshot else 0
    last, following = state["last"], state["next"]
    if following is None:
        return render(lang, "progress_all_done", total=total)
    done = last["number"] if last else 0
    return render(
        lang, "progress_count", done=done, total=total, next=following["number"]
    )


def _next_action(lang: Language, state: dict) -> str:
    """The one thing the builder can do now."""
    if _unreadable(state):
        return render(lang, "action_retry")
    if not state["started"]:
        return render(lang, "action_start")
    following = state["next"]
    if following is None:
        return render(lang, "action_nothing_open")
    return render(lang, "action_confirm", number=following["number"])


def _status_text(lang: Language, state: dict) -> str:
    if _unreadable(state):
        return render(lang, "status_unreadable")
    if not state["started"]:
        return render(lang, "status_not_started")
    following = state["next"]
    if following is None:
        if state["last"] is None:
            return render(lang, "status_book_missing")
        return render(lang, "status_all_done")
    return render(
        lang,
        "status_next",
        number=following["number"],
        card=_card_text(lang, following, state["sourceCommit"]),
    )


def _confirm(lang: Language, number: int, held) -> str:
    state = build_service.build_service.read(held=held)
    following = state["next"]
    if following is None or following["number"] != number:
        return render(
            lang, "confirm_not_open", number=number, status=_status_text(lang, state)
        )
    expected = state["last"]["id"] if state["last"] else None
    try:
        state = build_service.build_service.confirm(expected, following["id"])
    except build_service.StaleState:
        state = build_service.build_service.read()
        return render(lang, "confirm_stale", status=_status_text(lang, state))
    except (build_service.WriteFailed, build_service.BookMissing):
        return render(lang, "confirm_not_saved")
    return render(lang, "confirm_done", number=number, status=_status_text(lang, state))


def _head_steps(snapshot) -> list:
    """Print steps of the first section: the head parts, in book order."""
    first = snapshot.entries[snapshot.steps[0]]
    return [
        snapshot.entries[step]
        for step in snapshot.steps
        if snapshot.entries[step]["book"] == first["book"]
        and snapshot.entries[step]["section"] == first["section"]
    ]


def _next_print(lang: Language, state: dict, snapshot) -> str:
    """ "What do I print next?": from the progress, or the parts in book order."""
    if not state["started"]:
        parts = "\n".join(
            f"- {_first_line(e['excerpt'])}" for e in _head_steps(snapshot)
        )
        return render(lang, "print_not_started", parts=parts)
    following = state["next"]
    if following is None:
        return _progress_line(lang, state, snapshot)
    if following["book"] != "print-book":
        return render(
            lang,
            "print_none_left",
            progress=_progress_line(lang, state, snapshot),
            status=_status_text(lang, state),
        )
    return f"{_progress_line(lang, state, snapshot)}\n\n{_status_text(lang, state)}"


def _head_overview(lang: Language, state: dict, snapshot) -> str:
    """Project and head summary from the catalogue and the dev/task-4 reference."""
    head = _head_steps(snapshot)
    parts = "\n".join(f"- {_first_line(e['excerpt'])}" for e in head)
    others = []
    for step in snapshot.steps:
        section = snapshot.entries[step]["section"]
        if section != head[0]["section"] and section not in others:
            others.append(section)
    text = render(
        lang,
        "overview_project",
        commit=snapshot.source_commit[:8],
        section=head[0]["section"],
        page=head[0]["page"],
        count=len(head),
        parts=parts,
        reference=render(lang, "head_reference"),
    )
    if others:
        text += render(lang, "overview_others", others=", ".join(others))
    return f"{_progress_line(lang, state, snapshot)}\n\n{text}"


def _documentation(lang: Language, state: dict, snapshot, book_error) -> str:
    """Which books and which source state the answers rest on."""
    books = ", ".join(
        sorted({_book(e["book"]) for e in snapshot.entries.values()})
    )
    text = f"{_progress_line(lang, state, snapshot)}\n\n" + render(
        lang,
        "docs",
        commit=snapshot.source_commit[:8],
        count=len(snapshot.steps),
        books=books,
    )
    if book_error == "refreshFailed":
        text += render(lang, "docs_refresh_failed")
    return text


def _ask_which(lang: Language, candidates: list) -> str:
    lines = "\n".join(
        render(
            lang,
            "ask_which_item",
            book=_book(e["book"]),
            section=e["section"],
            page=e["page"],
        )
        for e in candidates
    )
    return render(lang, "ask_which", lines=lines)


def _answer(lang: Language, question: str, snapshot, held, pins: bool) -> str:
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
        return render(lang, "model_unavailable")
    candidates = []
    for entry_id in picked or []:
        # Looked up in the snapshot the choices came from, never in a newer one.
        status, entry = snapshot.lookup(entry_id)
        if status == "found" and entry not in candidates:
            candidates.append(entry)
    stand = _progress_line(lang, state, snapshot)
    if not candidates:
        return render(
            lang,
            "unknown_answer",
            progress=stand,
            action=_next_action(lang, state),
        )
    if len(candidates) > 1:
        return f"{stand}\n\n{_ask_which(lang, candidates)}"
    card = _card_text(lang, candidates[0], snapshot.source_commit)
    prefix = f"{render(lang, 'no_pin')}\n\n" if pins else ""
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


def reply_to(message: str, prior_builder_messages=()) -> str:
    """Bob's reply to one user message, in the builder's language.

    ``prior_builder_messages``: the builder's earlier texts of this verified
    chat, newest first (possibly lazy). The caller has already checked that the
    chat is Bob's; nothing here looks up any other chat.
    """
    lang = reply_language(message, prior_builder_messages)
    try:
        return _reply(lang, message)
    except RenderError:
        # The same language, from a template without placeholders (validated at
        # import); never the other language, never the raw error.
        logging.warning("bob template failed")
        return render(lang, "internal_error")


def _reply(lang: Language, message: str) -> str:
    _, unavailable = bob_service.bob_status()
    if unavailable:
        return render(lang, "bob_unavailable", reason=unavailable)
    words = " ".join(message.lower().split())
    if _MOTION.search(words):
        log_refusal("chat_motion", "hardware_not_allowed")
        return render(lang, "motion_refused")
    if asks_for_a_language(message):
        # Explained in the resolved language; nothing is read or written.
        return render(lang, "language_help")
    # One book state for the whole turn.
    held = catalog.current()
    snapshot, book_error = held
    confirmation = _CONFIRM.fullmatch(words)
    if confirmation:
        return _confirm(lang, int(confirmation.group(1)), held)
    if _START.fullmatch(words):
        try:
            return _status_text(lang, build_service.build_service.start())
        except build_service.WriteFailed:
            return render(lang, "start_failed")
    if _OTHER_VARIANT.search(words):
        return render(lang, "other_variant")
    if _STATUS.search(words):
        return _status_text(lang, build_service.build_service.read(held=held))
    if snapshot is None:
        if _MAYBE_CONFIRM.search(words):
            return render(lang, "nothing_confirmed_no_book")
        return render(lang, "book_not_loaded")
    state = build_service.build_service.read(held=held)
    if _PRINT.search(words) and _NEXT.search(words):
        return _next_print(lang, state, snapshot)
    if _DOCS.search(words):
        return _documentation(lang, state, snapshot, book_error)
    if (_HEAD.search(words) and _PROJECT.search(words)) or re.search(
        r"\b(projekt|project)\b", words
    ):
        return _head_overview(lang, state, snapshot)
    if _MAYBE_CONFIRM.search(words):
        return render(lang, "nothing_confirmed", status=_status_text(lang, state))
    if _misspelt_command(words):
        return render(
            lang,
            "unclear",
            progress=_progress_line(lang, state, snapshot),
            action=_next_action(lang, state),
        )
    return _answer(lang, message, snapshot, held, bool(_PINS.search(words)))
