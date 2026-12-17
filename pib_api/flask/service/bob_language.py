"""Which language Bob answers in, and every sentence he authors (ADR D17).

Bob-only: Eva never imports or calls this module. Every sentence Bob writes
follows the builder's language (German or English); the book text he quotes is
English and is never translated.

Three pure parts, no I/O, no model, no setting, no persistence:

* ``clear_language``: deterministic whole-word rules, one text at a time;
* ``reply_language``: the current text wins, else the newest clear earlier
  builder text of the same verified chat, else German;
* ``render``: one set of semantic keys with one authored template per language.

Pattern: rule table + template table with import-time parity validation.
"""

from __future__ import annotations

import re
import string
from typing import Iterable, Literal, Mapping, Optional

Language = Literal["de", "en"]
MessageKey = str
DEFAULT_LANGUAGE: Language = "de"
LANGUAGES: tuple = ("de", "en")


class RenderError(Exception):
    """A template could not be rendered. The text never carries the raw cause."""


# --- language rules -------------------------------------------------------

# Whole-word cues only. Words that are the same or valid in both languages
# (pib, edu, pro, expert, motor, servo, ok, status, start, test, commit, bin,
# was, die, also, pins) are deliberately in neither set: they are neutral.
_DE_WORDS = frozenset(
    """ja nein bitte ich du dir mich mein meine meinen wir uns wo wie welche
    welcher welchen welches wann warum wer wieso und oder nicht kein keine
    das der den dem des ein eine einen einem mit von für auf zu zum zur
    ist sind habe hast hat kannst kann könntest würdest soll muss
    drucke drucken druck bewege bewegen dreh drehe drehen neige nicke
    schritt schritte erledigt fertig abgeschlossen bestätigt bestätigen
    nächster nächsten nächste nächstes zuerst jetzt als dann danach
    bau aufbau starten beginnen kopf nacken teile teil besteht bestehen
    gehört gehören enthält überblick zusammen projekt dokumentation
    quellenstand bücher buch stehen weiter geht es verkabeln verkabelung
    verkabele belegung pinbelegung schraube englisch deutsch französisch
    spanisch italienisch sprich sprechen antworte antworten schreib
    schreibe sprache danke""".split()
)
_EN_WORDS = frozenset(
    """yes no please i you your me my we us where how which what when why who
    and or not the a an of to on at with from for is are have has can
    could would should must do does it this that
    print printing move turn tilt rotate
    step steps done complete completed confirm confirmed next first now then
    build begin head neck part parts consists consist overview project
    documentation books book source wiring wire cable check thanks
    english german french spanish italian speak talk answer reply respond
    write language""".split()
)
# Words that look like cues but exist in both languages as different things.
_NEUTRAL = frozenset(
    "pib edu pro expert advanced motor servo ok okay status start test commit "
    "bin was die also pins pin cerebra".split()
)

_TOKEN = re.compile(r"[a-zäöüß]+")
_UMLAUT = re.compile(r"[äöüß]")

# Complete localized commands (the phrases Bob advertises and the parser
# accepts). A command names its language only when every keyword is from one
# language; "step 3 erledigt" is a mix and decides nothing by itself.
_CMD_DE = frozenset(
    "ja ich habe schritt ist erledigt fertig abgeschlossen bestätigt".split()
)
_CMD_EN = frozenset("yes step is done complete".split())
_END = r"\s*[.!]*"
# The number names the step the builder means, so an old "done" cannot confirm a
# step that was offered later. One definition: the service parses with these.
CONFIRM = re.compile(
    r"(?:ja,?\s+)?(?:ich habe\s+)?(?:schritt|step)\s+(\d+)\s+(?:ist\s+|is\s+)?"
    r"(?:erledigt|fertig|abgeschlossen|bestätigt|done|complete)" + _END
)
START = re.compile(
    r"(?:bau|aufbau|build)\s+(?:starten|beginnen)" + _END + r"|start build" + _END
)


def _normal(text: str) -> str:
    return " ".join(text.lower().split())


def _command_language(words: str) -> Optional[Language]:
    if START.fullmatch(words):
        return "en" if words.startswith("start") else "de"
    if CONFIRM.fullmatch(words):
        tokens = set(_TOKEN.findall(words))
        de, en = tokens & _CMD_DE, tokens & _CMD_EN
        # "ist" and "is" are each language's own word; "ja" and "yes" likewise.
        if de and not en:
            return "de"
        if en and not de:
            return "en"
    return None


def clear_language(text: str) -> Optional[Language]:
    """German or English when the text clearly is one; None when unclear.

    Unclear means no cue at all (``ok``, numbers, emoji) or cues of both
    languages. A complete localized start or confirmation command is decided
    first, because its keywords are exactly the advertised phrase.
    """
    words = _normal(text)
    command = _command_language(words)
    if command:
        return command
    tokens = [t for t in _TOKEN.findall(words) if t not in _NEUTRAL]
    de = sum(1 for t in tokens if t in _DE_WORDS) + len(_UMLAUT.findall(words))
    en = sum(1 for t in tokens if t in _EN_WORDS)
    # A single umlaut inside an unknown word is still a German letter, but a
    # text with English cues next to it is a mix and stays unclear.
    if de and not en:
        return "de"
    if en and not de:
        return "en"
    return None


def reply_language(text: str, prior_builder_messages: Iterable[str]) -> Language:
    """Language of Bob's answer: now, else newest clear builder turn, else German.

    ``prior_builder_messages`` is newest first and holds only the builder's own
    texts of the one verified chat. It may be lazy: it is read only when the
    current text is unclear, and only until the first clear turn.
    """
    current = clear_language(text)
    if current:
        return current
    for earlier in prior_builder_messages:
        found = clear_language(earlier)
        if found:
            return found
    return DEFAULT_LANGUAGE


# "Speak French", "Sprich Englisch", "auf Englisch bitte": a request about the
# language itself. It never changes progress; Bob explains what he supports.
_LANGUAGE_NAMES = (
    r"englisch\w*|deutsch\w*|französisch\w*|spanisch\w*|italienisch\w*|"
    r"english|german|french|spanish|italian|dutch|polish|turkish|russian|"
    r"chinese|japanese|portuguese|niederländisch\w*|polnisch\w*|türkisch\w*"
)
_LANGUAGE_REQUEST = re.compile(
    rf"\b(?:sprich\w*|sprechen|antwort\w*|schreib\w*|rede\w*|wechsle\w*|speak\w*|"
    rf"answer|reply|respond|write|talk|switch|change|auf|in|to)\s+"
    rf"(?:(?:bitte|please|auf|in|to|nach|zu|the|das)\s+)*(?:{_LANGUAGE_NAMES})\b|"
    rf"\b(?:{_LANGUAGE_NAMES})\s*,?\s*(?:bitte|please)\b"
)


def asks_for_a_language(text: str) -> bool:
    """True when the text asks Bob to use some language."""
    return bool(_LANGUAGE_REQUEST.search(_normal(text)))


# --- templates ------------------------------------------------------------

# Source fields (book id, section, page, commit) are passed as values and
# never translated; only the labels around them live here.
_TEMPLATES: dict = {
    "bob_unavailable": (
        "Bob ist nicht verfügbar ({reason}).",
        "Bob is not available ({reason}).",
    ),
    "motion_refused": (
        "Ich bewege keine Hardware und starte keine Motortests. Bitte bediene den "
        "Roboter selbst in Cerebra über die Gelenksteuerung.",
        "I do not move any hardware and I do not start motor tests. Please operate "
        "the robot yourself in Cerebra with the joint controls.",
    ),
    "head_reference": (
        "Laut Referenz (docs/pib/head-reference.md, dev/task-4) enthält der Kopf "
        "keinen Motor; die Motoren für Drehen und Neigen gehören zum Nacken.",
        "According to the reference (docs/pib/head-reference.md, dev/task-4) the "
        "head contains no motor; the motors for turning and tilting belong to "
        "the neck.",
    ),
    "no_pin": (
        "Pin-Nummern nenne ich nicht aus dem Bild; maßgeblich ist die Buchstelle:",
        "I do not read pin numbers from the picture; the book passage is "
        "authoritative:",
    ),
    "book_print": ("Druckbuch", "Print book"),
    "book_wiring": ("Verkabelungsbuch", "Wiring book"),
    "source": (
        "Quelle: {book}, Abschnitt {section}, Seite {page} (Stand {commit})",
        "Source: {book}, section {section}, page {page} (state {commit})",
    ),
    "card_notice": (
        "Hinweis: Der Auszug steht im englischen Original des Buches.",
        "Note: the excerpt is quoted in the book's original English.",
    ),
    "card_no_picture": (
        "Zu dieser Stelle liegt kein separates Bild vor.",
        "There is no separate picture for this passage.",
    ),
    "card_picture_alt": ("Bild zu Seite {page}", "Picture for page {page}"),
    "progress_unreadable": (
        "Stand: Dein Baustand ist gerade nicht lesbar. Ich habe nichts geändert.",
        "Progress: your build progress cannot be read right now. I changed nothing.",
    ),
    "progress_not_started": (
        "Stand: Der Bau ist noch nicht begonnen.",
        "Progress: the build has not been started yet.",
    ),
    "progress_all_done": (
        "Stand: Alle {total} Schritte am Kopf (EDU) sind bestätigt.",
        "Progress: all {total} head (EDU) steps are confirmed.",
    ),
    "progress_count": (
        "Stand: {done} von {total} Schritten bestätigt; nächster Schritt ist "
        "Schritt {next}.",
        "Progress: {done} of {total} steps confirmed; the next step is step {next}.",
    ),
    "action_retry": (
        "Nächster Handlungsschritt: Versuche es gleich noch einmal.",
        "Next action: try again in a moment.",
    ),
    "action_start": (
        "Nächster Handlungsschritt: Schreibe „Bau starten“.",
        "Next action: write “Start build”.",
    ),
    "action_nothing_open": ("Es ist nichts mehr offen.", "Nothing is open any more."),
    "action_confirm": (
        "Nächster Handlungsschritt: Wenn Schritt {number} fertig ist, schreibe "
        "„Schritt {number} erledigt“.",
        "Next action: when step {number} is finished, write “Step {number} done”.",
    ),
    "status_unreadable": (
        "Dein Baustand ist gerade nicht lesbar. Ich habe nichts geändert.",
        "Your build progress cannot be read right now. I changed nothing.",
    ),
    "status_not_started": (
        "Der Bau ist noch nicht begonnen. Schreibe „Bau starten“.",
        "The build has not been started yet. Write “Start build”.",
    ),
    "status_book_missing": ("Das Buch ist nicht geladen.", "The book is not loaded."),
    "status_all_done": (
        "Alle Schritte am Kopf (EDU) sind bestätigt.",
        "All head (EDU) steps are confirmed.",
    ),
    "status_next": (
        "Nächster Schritt {number}:\n\n{card}\n\nWenn er fertig ist, schreibe "
        "„Schritt {number} erledigt“.",
        "Next step {number}:\n\n{card}\n\nWhen it is finished, write "
        "“Step {number} done”.",
    ),
    "confirm_not_open": (
        "Schritt {number} ist nicht der offene Schritt; nichts geändert.\n\n{status}",
        "Step {number} is not the open step; nothing changed.\n\n{status}",
    ),
    "confirm_stale": (
        "Der Stand hat sich geändert.\n\n{status}",
        "The progress has changed.\n\n{status}",
    ),
    "confirm_not_saved": (
        "Die Bestätigung konnte nicht gespeichert werden.",
        "The confirmation could not be saved.",
    ),
    "confirm_done": (
        "Schritt {number} ist bestätigt.\n\n{status}",
        "Step {number} is confirmed.\n\n{status}",
    ),
    "start_failed": (
        "Der Bau konnte nicht gestartet werden.",
        "The build could not be started.",
    ),
    "other_variant": (
        "Ich kenne nur den Kopf in der EDU-Variante. Seine Angaben gelten nicht "
        "für Pro oder Expert.",
        "I only know the head in the EDU variant. Its details do not apply to "
        "Pro or Expert.",
    ),
    "print_not_started": (
        "Der Bau ist noch nicht begonnen, deshalb kenne ich deinen Stand nicht. "
        "Die Druckteile am Kopf in Buchreihenfolge:\n\n{parts}\n\n"
        "Schreibe „Bau starten“, dann führe ich dich Schritt für Schritt.",
        "The build has not been started yet, so I do not know your progress. "
        "The print parts of the head in book order:\n\n{parts}\n\n"
        "Write “Start build” and I will guide you step by step.",
    ),
    "print_none_left": (
        "Es ist kein Druckteil mehr offen; der nächste offene Schritt ist keiner "
        "zum Drucken.\n\n{progress}\n\n{status}",
        "No print part is left; the next open step is not a printing step."
        "\n\n{progress}\n\n{status}",
    ),
    "overview_project": (
        "Projekt: EDU, Kopf (Stand der Bücher {commit}).\n\n"
        "Gedruckte Kopfteile laut Katalog, Abschnitt {section}, Seite {page} "
        "({count}):\n\n{parts}\n\n{reference}",
        "Project: EDU, head (books state {commit}).\n\n"
        "Printed head parts according to the catalogue, section {section}, "
        "page {page} ({count}):\n\n{parts}\n\n{reference}",
    ),
    "overview_others": (
        "\n\nIm Katalog stehen außerdem: {others}.",
        "\n\nThe catalogue also lists: {others}.",
    ),
    "docs": (
        "Dokumentationsstand: Quellcommit {commit}, geprüfter Katalog mit {count} "
        "Schritten aus {books}. Nur EDU, Kopf und Nacken; zu Pro oder Expert habe "
        "ich keine Angaben. Montageschritte des Kopfes sind in diesen Büchern "
        "nicht enthalten, dazu habe ich keine Quelle.",
        "Documentation state: source commit {commit}, checked catalogue with "
        "{count} steps from {books}. EDU, head and neck only; I have no details "
        "on Pro or Expert. Assembly steps of the head are not part of these "
        "books, so I have no source for them.",
    ),
    "docs_refresh_failed": (
        "\n\nHinweis: Die letzte Aktualisierung der Bücher wurde abgelehnt; ich "
        "nutze den vorherigen Stand.",
        "\n\nNote: the last update of the books was rejected; I am using the "
        "previous state.",
    ),
    "ask_which": (
        "Das könnte mehrere Stellen meinen:\n\n{lines}\n\n"
        "Welche meinst du? Nenne den Abschnitt oder stelle die Frage genauer.",
        "This could mean several passages:\n\n{lines}\n\n"
        "Which one do you mean? Name the section or ask the question more "
        "precisely.",
    ),
    "ask_which_item": (
        "- {book}, Abschnitt {section}, Seite {page}",
        "- {book}, section {section}, page {page}",
    ),
    "model_unavailable": (
        "Das lokale Modell ist nicht verfügbar.",
        "The local model is not available.",
    ),
    "unknown_answer": (
        "Das weiß ich nicht: dazu finde ich keine Stelle in den EDU-Kopfbüchern."
        "\n\n{progress}\n\n{action}",
        "I do not know that: I find no passage for it in the EDU head books."
        "\n\n{progress}\n\n{action}",
    ),
    "book_not_loaded": (
        "Das Buch ist nicht geladen, deshalb kann ich nicht antworten.",
        "The book is not loaded, so I cannot answer.",
    ),
    "nothing_confirmed_no_book": (
        "Ich habe nichts bestätigt. Das Buch ist nicht geladen.",
        "I confirmed nothing. The book is not loaded.",
    ),
    "nothing_confirmed": (
        "Ich habe nichts bestätigt. Welchen Schritt meinst du?\n\n{status}",
        "I confirmed nothing. Which step do you mean?\n\n{status}",
    ),
    "unclear": (
        "Das habe ich nicht eindeutig verstanden, deshalb habe ich nichts "
        "geändert.\n\n{progress}\n\n{action}",
        "I did not understand that clearly, so I changed nothing."
        "\n\n{progress}\n\n{action}",
    ),
    "language_help": (
        "Ich antworte auf Deutsch oder Englisch, je nachdem, wie du schreibst. "
        "Andere Sprachen kann ich nicht. Schreibe auf Deutsch oder auf Englisch, "
        "dann antworte ich ebenso. Am Stand ändert das nichts.",
        "I answer in German or in English, following the language you write in. "
        "I cannot use other languages. Write in German or in English and I will "
        "answer the same way. This changes nothing in your progress.",
    ),
    "internal_error": (
        "Ich konnte diese Antwort gerade nicht bilden. Ich habe nichts geändert.",
        "I could not put this answer together just now. I changed nothing.",
    ),
}

#: All keys, for callers and tests.
KEYS = frozenset(_TEMPLATES)


class TemplateMismatch(ValueError):
    """The two languages do not carry the same keys or placeholders."""


def _fields(template: str) -> frozenset:
    names = set()
    for _, name, spec, conv in string.Formatter().parse(template):
        if name is None:
            continue
        # Only plain named fields: no positional, attribute, index or format spec.
        if not name.isidentifier() or spec or conv:
            raise TemplateMismatch("unsupported placeholder")
        names.add(name)
    return frozenset(names)


def validate_templates(
    templates: Mapping[str, tuple],
) -> None:
    """Raise TemplateMismatch unless every key has a (de, en) pair with equal fields."""
    for key, pair in templates.items():
        if not (isinstance(pair, tuple) and len(pair) == len(LANGUAGES)):
            raise TemplateMismatch(f"{key}: needs one template per language")
        if not all(isinstance(t, str) and t for t in pair):
            raise TemplateMismatch(f"{key}: empty template")
        try:
            german, english = (_fields(t) for t in pair)
        except ValueError as exc:
            raise TemplateMismatch(f"{key}: unusable template") from exc
        if german != english:
            raise TemplateMismatch(f"{key}: placeholders differ between languages")


# A broken table must stop the service at import, not show up in a chat.
validate_templates(_TEMPLATES)


def render(
    language: Language,
    key: MessageKey,
    *,
    _templates: Optional[Mapping[str, tuple]] = None,
    **values,
) -> str:
    """Fill the template of ``key`` in ``language``; RenderError on any problem.

    Never falls back to the other language and never lets a raw KeyError or
    ValueError out. ``_templates`` exists for tests only.
    """
    table = _TEMPLATES if _templates is None else _templates
    if language not in LANGUAGES:
        raise RenderError("unknown language")
    pair = table.get(key)
    if pair is None:
        raise RenderError("unknown message")
    try:
        template = pair[LANGUAGES.index(language)]
        if _fields(template) != frozenset(values):
            raise RenderError("values do not match the template")
        return template.format(**{name: str(v) for name, v in values.items()})
    except RenderError:
        raise
    except Exception as exc:  # noqa: BLE001 - never expose the raw cause
        raise RenderError("template could not be rendered") from None
