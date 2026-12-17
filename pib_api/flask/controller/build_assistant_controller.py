"""HTTP contract of the Build Assistant (ADR D11-D13).

Mounted at ``/build-assistant``; the browser reaches it as
``/api/build-assistant``. Pattern: thin adapter over ``build_service``.
"""

from flask import Blueprint, Response, jsonify, request

from app.app import db
from model.chat_message_model import ChatMessage
from model.chat_model import Chat
from pib_hermes_config.build_assistant import is_bob, log_refusal
from service import bob_service, build_chat_service, build_service
from service.book_catalog import catalog

bp = Blueprint("build_assistant_controller", __name__)

MAX_TURN_TEXT = 2000


def _fail(code: str, status: int):
    return jsonify({"error": code}), status


@bp.route("/state", methods=["GET"])
def get_state():
    return jsonify(build_service.build_service.read())


@bp.route("/start", methods=["POST"])
def start():
    try:
        build_service.build_service.start()
    except build_service.WriteFailed:
        return _fail("writeFailed", 503)
    provisioning_error = None
    try:
        _, provisioning_error = bob_service.ensure_bob()
    except Exception as exc:  # noqa: BLE001 - the build is started either way
        db.session.rollback()
        log_refusal("ensure_bob", type(exc).__name__)
        provisioning_error = "provisioning_failed"
    # The build is started either way; the reason Bob is missing is passed on
    # as it is (collision, smart_unavailable, model_missing, ...).
    return jsonify(build_service.build_service.read(provisioning_error))


@bp.route("/confirm", methods=["POST"])
def confirm():
    body = request.get_json(silent=True)
    if (
        not isinstance(body, dict)
        or "expectedStep" not in body
        or not isinstance(body["expectedStep"], (str, type(None)))
        or not isinstance(body.get("step"), str)
    ):
        return _fail("badRequest", 400)
    try:
        state = build_service.build_service.confirm(body["expectedStep"], body["step"])
    except build_service.StaleState:
        return _fail("staleState", 409)
    except build_service.WriteFailed:
        return _fail("writeFailed", 503)
    except build_service.BookMissing:
        return _fail("bookUnavailable", 503)
    return jsonify(state)


# Rows read per query. The history is paged, never cut off: a clear turn is
# found however many unclear ones came after it (the walk stops at the first
# clear turn, so a normal chat reads one page at most).
HISTORY_PAGE = 20


def _builder_history(chat_id: str):
    """The builder's earlier texts of this one chat, newest first, read lazily.

    Only called with the id of a chat whose owner was just checked as Bob. Reads
    nothing when the current text is already clear, and never an assistant line
    or another chat. Pages through the chat's builder rows until the caller
    stops or the rows are exhausted.
    """
    offset = 0
    while True:
        try:
            rows = (
                ChatMessage.query.filter_by(chat_id=chat_id, is_user=True)
                .order_by(ChatMessage.timestamp.desc(), ChatMessage.id.desc())
                .offset(offset)
                .limit(HISTORY_PAGE)
                .all()
            )
        except Exception:  # noqa: BLE001 - history is optional; German is the default
            db.session.rollback()
            return
        for row in rows:
            yield row.content
        if len(rows) < HISTORY_PAGE:
            return
        offset += HISTORY_PAGE


@bp.route("/turn", methods=["POST"])
def turn():
    """Used by the chat node: one user message of one of Bob's chats."""
    body = request.get_json(silent=True)
    if (
        not isinstance(body, dict)
        or not isinstance(body.get("chatId"), str)
        or not isinstance(body.get("text"), str)
        or len(body["text"]) > MAX_TURN_TEXT
    ):
        return _fail("badRequest", 400)
    chat = Chat.query.filter_by(chat_id=body["chatId"]).one_or_none()
    if chat is None or not is_bob(chat.personality_id):
        log_refusal("chat_turn", "foreign_chat")
        return _fail("notBobsChat", 403)
    # A caller that names a personality must name the chat's owner. The stored
    # owner decides; a different claim is a contradiction and is refused before
    # the model or the book is touched.
    claimed = body.get("personalityId")
    if claimed is not None and not (isinstance(claimed, str) and is_bob(claimed)):
        log_refusal("chat_turn", "owner_mismatch")
        return _fail("notBobsChat", 403)
    history = _builder_history(chat.chat_id)
    return jsonify({"reply": build_chat_service.reply_to(body["text"], history)})


@bp.route("/images/<string:image_id>", methods=["GET"])
def get_image(image_id: str):
    snapshot, _ = catalog.current()
    image = snapshot.images.get(image_id) if snapshot else None
    if image is None:
        return _fail("unknownImage", 404)
    # Chat links carry the source state they were quoted from (?v=<commit[:8]>).
    # After a bundle change an old link must not show the new bundle's picture.
    version = request.args.get("v")
    if version is not None and version != snapshot.source_commit[:8]:
        return _fail("staleImage", 404)
    # Bytes come from the verified snapshot, never from a path in the request.
    return Response(image[0], mimetype=image[1])
