"""Language rules shared by Bob's Flask replies and his ROS chat node (ADR D17).

Pure functions, no I/O, no model, no setting, no persistence. They live in the
shared ``pib_hermes_config`` package because both the Flask service and the
chat node must pick the same language for the same builder text; Eva never
imports this module. Pattern: deterministic whole-word rule tables, plus a
small paired table for the node's own failure lines with import-time parity
validation.
"""

from __future__ import annotations

import re
import string
from typing import Iterable, Literal, Optional

Language = Literal["de", "en"]
MessageKey = str
DEFAULT_LANGUAGE: Language = "de"
LANGUAGES: tuple = ("de", "en")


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
    and or not the a of to on at with from for is are have has can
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
    "bin was die also pins pin cerebra an".split()
)

# Whole words only: letters not glued to a digit, underscore or an "A-01" style
# number, so a part id such as A01 or A-01 never yields the cue "a".
_TOKEN = re.compile(r"(?<![\w])(?<!\d-)[a-zäöüß]+(?![\w])(?!-\d)")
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
    # Umlauts count only inside whole words, never inside identifiers.
    umlauts = sum(len(_UMLAUT.findall(t)) for t in tokens if t not in _DE_WORDS)
    de = sum(1 for t in tokens if t in _DE_WORDS) + umlauts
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


# Explicit request forms for any language, listed or not: "reply in Korean",
# "Bitte antworte auf Japanisch". The verb must be a speaking verb and the word
# after the preposition must not be an ordinary word, so "answer in short" or
# "Wie spreche ich den Servo an" stay build questions.
_REQUEST_VERB = (
    r"(?:reply|respond|answer|speak|talk|switch|translate|antwort\w*|sprich\w*|"
    r"sprech\w*|rede\w*|wechsle\w*|übersetz\w*|schreib\w*|write)"
)
_ORDINARY_AFTER_PREPOSITION = frozenset(
    "detail details short brief full steps step order total german english "
    "kurz kürze ausführlich einfach einfachen simple simply words sätzen "
    "stichpunkten bullets list liste ruhe ordnung reihenfolge zukunft".split()
)
_GENERIC_REQUEST = re.compile(
    rf"\b{_REQUEST_VERB}\b(?:\s+\w+){{0,3}}?\s+(?:in|auf|to|into|nach|ins)\s+"
    rf"(?:(?:the|das|die)\s+)?([^\W\d_]+)\b(?:\s+(?:language|sprache))?(?!\s*[-\d])"
    rf"|\b(?:change|switch|wechsel\w*|änder\w*|stell\w*)\b[^.!?]*\b(?:language|sprache)\b"
    rf"|\b(?:in|auf)\s+([^\W\d_]+)\s+(?:language|sprache)\b"
)


def _generic_language_request(words: str) -> bool:
    for match in _GENERIC_REQUEST.finditer(words):
        target = match.group(1)
        if target is None:  # the "language"/"sprache" noun forms name no word
            return True
        if (
            target not in _ORDINARY_AFTER_PREPOSITION
            and target not in _DE_WORDS
            and target not in _EN_WORDS
            and target not in _NEUTRAL
        ):
            return True
    return False


def asks_for_a_language(text: str) -> bool:
    """True when the text asks Bob to use some language."""
    words = _normal(text)
    return bool(_LANGUAGE_REQUEST.search(words)) or _generic_language_request(words)


# --- the chat node's own lines ------------------------------------------

# Lines the ROS node writes when a Bob turn stops outside Flask (ADR D17). Same
# rule as the Flask templates: one German and one English text per key, equal
# placeholders (none here), and never the other language as a fallback.
NODE_TEMPLATES: dict = {
    "question_empty": (
        "Die Frage an Bob ist leer. "
        "Es wurde nichts gespeichert und nichts ausgeführt.",
        "The question to Bob is empty. Nothing was stored and nothing was run.",
    ),
    "target_not_local": (
        "Die lokale API-Adresse ist nicht eindeutig. "
        "Es wurde nichts gespeichert und nichts ausgeführt.",
        "The local API address is not unambiguous. "
        "Nothing was stored and nothing was run.",
    ),
    "question_not_stored": (
        "Die Frage konnte nicht lokal gespeichert werden. Bob antwortet nicht.",
        "The question could not be stored locally. Bob does not answer.",
    ),
    "reply_not_stored": (
        "Bobs Antwort konnte nicht lokal gespeichert werden und wurde verworfen.",
        "Bob's answer could not be stored locally and was discarded.",
    ),
    "bob_unavailable": (
        "Bob ist gerade nicht verfügbar.",
        "Bob is not available right now.",
    ),
}


class NodeTemplateMismatch(ValueError):
    """A node line lacks one of the two languages."""


def validate_node_templates(table: dict) -> None:
    """Raise NodeTemplateMismatch unless every key has two non-empty, plain texts."""
    for key, pair in table.items():
        if not (isinstance(pair, tuple) and len(pair) == len(LANGUAGES)):
            raise NodeTemplateMismatch(f"{key}: needs one text per language")
        for text in pair:
            if not isinstance(text, str) or not text:
                raise NodeTemplateMismatch(f"{key}: empty text")
            if any(n for _, n, _, _ in string.Formatter().parse(text) if n):
                raise NodeTemplateMismatch(f"{key}: node lines have no placeholders")


validate_node_templates(NODE_TEMPLATES)


def node_message(language: Language, key: str) -> str:
    """The node line ``key`` in ``language``; KeyError/ValueError for a bad call."""
    pair = NODE_TEMPLATES[key]
    return pair[LANGUAGES.index(language)]
