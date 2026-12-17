import json
import urllib.request
from urllib.parse import urlparse
from typing import Any, Optional, Tuple, List
from urllib.request import Request, urlopen

import pib_api_client
from pib_api_client import send_request, URL_PREFIX

ASSISTANT_MODEL_URL = URL_PREFIX + "/assistant-model/%s"
PROVIDER_DEFAULT_URL = URL_PREFIX + "/provider/default"
PERSONALITY_LIST_URL = URL_PREFIX + "/voice-assistant/personality"
PERSONALITY_URL = URL_PREFIX + "/voice-assistant/personality/%s"
CHAT_URL = URL_PREFIX + "/voice-assistant/chat/%s"
CHAT_MESSAGES_URL = URL_PREFIX + "/voice-assistant/chat/%s/messages"
CHAT_MESSAGE_IMAGES_URL = CHAT_MESSAGES_URL + "/%s/images"


class AssistantModel:
    def __init__(self, assistant_dto: dict[str, Any]):
        self.model_id = assistant_dto["id"]
        self.api_name = assistant_dto["apiName"]
        self.visual_name = assistant_dto["visualName"]
        self.has_image_support = assistant_dto["hasImageSupport"]


class Personality:
    def __init__(self, personality_dto: dict[str, Any]):
        self.personality_id = personality_dto.get("personalityId")
        self.name = personality_dto.get("name") or ""
        self.soul_path = personality_dto.get("soulPath")
        self.gender = personality_dto["gender"]
        self.language = "German"  # TODO: language should be stored as part of a personality -> personality_dto["language"]
        self.pause_threshold = personality_dto["pauseThreshold"]
        raw_filler = personality_dto.get("thinkingFiller")
        if isinstance(raw_filler, str):
            raw_filler = raw_filler.strip()
            self.thinking_filler = raw_filler or None
        else:
            self.thinking_filler = None
        self.message_history = personality_dto["messageHistory"]
        self.description = personality_dto.get("description")
        self.stt_engine = personality_dto.get("sttEngine", "local_whisper")
        self.tts_engine = personality_dto.get("ttsEngine", "supertone")
        self.voice_id = personality_dto.get("voiceId") or ""
        applies = personality_dto.get("localVoiceApplies", True)
        self.local_voice_applies = True if applies is None else bool(applies)
        self.live_voice_note = personality_dto.get("liveVoiceNote")
        self.provider_ref = personality_dto.get("providerRef")
        self.channel = personality_dto.get("channel") or "smart"
        # Absent means on. Only an explicit false disables tools and images.
        raw_tools = personality_dto.get("toolCalling", True)
        self.tool_calling = True if raw_tools is None else bool(raw_tools)
        self.voice_mode = personality_dto.get("voiceMode") or "live"
        self.live_model = personality_dto.get("liveModel")
        self.voice_start_mode = personality_dto.get("voiceStartMode") or "turn_based"
        raw_idle = personality_dto.get("liveIdleTimeout", 60)
        try:
            self.live_idle_timeout = int(raw_idle)
        except (TypeError, ValueError):
            self.live_idle_timeout = 60
        reported = personality_dto.get("effectiveChannel")
        self.effective_channel = (
            reported if reported in ("smart", "direct") else self.channel
        )
        self.use_wake_word = bool(personality_dto.get("useWakeWord", False))
        raw_wake_up = personality_dto.get("wakeUpProgram")
        self.wake_up_program = (
            raw_wake_up.strip()
            if isinstance(raw_wake_up, str) and raw_wake_up.strip()
            else None
        )
        raw_go_sleep = personality_dto.get("goSleepProgram")
        self.go_sleep_program = (
            raw_go_sleep.strip()
            if isinstance(raw_go_sleep, str) and raw_go_sleep.strip()
            else None
        )
        self.assistant_model = self._resolve_assistant_model(personality_dto)

    def _resolve_assistant_model(
        self, personality_dto: dict[str, Any]
    ) -> AssistantModel:
        kind, model_id = model_endpoint_for(personality_dto)
        if kind == "default":
            successful, model = get_default_provider()
        else:
            successful, model = get_assistant_model(model_id)
        if not successful:
            raise Exception("Could not find the assistant model")
        return model


class Chat:

    def __init__(self, chat_dto: dict[str, Any]):
        self.chatId = chat_dto["chatId"]
        self.topic = chat_dto["topic"]
        self.personality_id = chat_dto["personalityId"]


class ChatMessage:

    def __init__(self, chat_message_dto: dict[str, Any]):
        self.message_id = chat_message_dto["messageId"]
        self.timestamp = chat_message_dto["timestamp"]
        self.is_user = chat_message_dto["isUser"]
        self.content = chat_message_dto["content"]


def model_endpoint_for(
    personality_dto: dict[str, Any],
) -> Tuple[str, Optional[int]]:
    """Decide which registry read resolves this personality.

    A stored providerRef of 'default' stays a pointer: the caller asks for the
    current default instead of an id copied onto the personality. An explicit
    reference is that provider's id.
    """
    provider_ref = personality_dto.get("providerRef")
    model_id = personality_dto.get("assistantModelId")
    if provider_ref == "default" or (provider_ref in (None, "") and model_id is None):
        return "default", None
    if provider_ref not in (None, "") and str(provider_ref).isdigit():
        return "id", int(provider_ref)
    return "id", int(model_id)


def get_assistant_model(assistant_model_id: int) -> Tuple[bool, AssistantModel]:
    request = Request(ASSISTANT_MODEL_URL % assistant_model_id, method="GET")
    successful, assistant_model_dto = send_request(request)
    if not successful or not isinstance(assistant_model_dto, dict):
        return False, None
    return True, AssistantModel(assistant_model_dto)


def get_default_provider() -> Tuple[bool, AssistantModel]:
    request = Request(PROVIDER_DEFAULT_URL, method="GET")
    successful, provider_dto = send_request(request)
    if not successful or not isinstance(provider_dto, dict):
        return False, None
    return True, AssistantModel(provider_dto)


BUILD_TURN_URL = URL_PREFIX + "/build-assistant/turn"

# Bob's chat id and text may only go to the device's own API (ADR D10). The
# check is kept here (not imported) because this client must stay importable
# without the Hermes packages; it mirrors build_assistant.is_api_url, and the
# tests run both over one URL table (ADR D14).
_LOCAL_API_HOSTS = ("flask-app", "localhost", "127.0.0.1", "::1")
_LOCAL_API_PORT = 5000


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        return None


def _is_local_api(url: str) -> bool:
    try:
        parts = urlparse(url)
        return (
            parts.scheme == "http"
            and (parts.hostname or "").lower() in _LOCAL_API_HOSTS
            and parts.port == _LOCAL_API_PORT
            and not parts.username
            and not parts.password
            and not parts.query
            and not parts.fragment
            and parts.path.rstrip("/") == ""
        )
    except ValueError:
        return False


def routes_match(base: str) -> bool:
    """True when every route of Bob's turn is exactly ``base`` plus its fixed path.

    ``base`` is the checked local API base (no trailing slash). The client's
    URLs are bound at import and the owner lookup reads the environment per
    call, so they can differ; two individually allowed bases or an old path
    prefix must not reach the first POST (ADR D14). Compared as whole strings.
    """
    return (
        _is_local_api(base)
        and URL_PREFIX.rstrip("/") == base
        and pib_api_client.URL_PREFIX.rstrip("/") == base
        and CHAT_MESSAGES_URL == base + "/voice-assistant/chat/%s/messages"
        and BUILD_TURN_URL == base + "/build-assistant/turn"
    )


def build_assistant_turn(chat_id: str, text: str) -> Optional[str]:
    """Bob's server-side reply to one message, or None when it is unavailable.

    Nothing is sent unless FLASK_API_BASE_URL is the device's own API; the
    request ignores proxy settings and never follows a redirect.
    """
    if not _is_local_api(URL_PREFIX):
        return None
    request = Request(
        BUILD_TURN_URL,
        method="POST",
        headers={"Content-Type": "application/json"},
        data=json.dumps({"chatId": chat_id, "text": text}).encode("utf-8"),
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    try:
        with opener.open(request, timeout=180) as response:
            reply = json.loads(response.read().decode("utf-8")).get("reply")
    except Exception:  # noqa: BLE001 - the chat shows "unavailable"
        return None
    return reply if isinstance(reply, str) and reply else None


def get_personality(personality_id: str) -> Tuple[bool, Personality]:
    request = Request(PERSONALITY_URL % personality_id, method="GET")
    successful, personality_dto = send_request(request)
    try:
        personality = Personality(personality_dto)
    except Exception:
        successful = False
        personality = None
    return successful, personality


def get_all_personalities() -> Tuple[bool, List[Personality]]:
    request = Request(PERSONALITY_LIST_URL, method="GET")
    successful, body = send_request(request)
    if not successful or not isinstance(body, dict):
        return False, []
    raw_list = body.get("voiceAssistantPersonalities")
    if not isinstance(raw_list, list):
        return False, []
    personalities: List[Personality] = []
    for personality_dto in raw_list:
        if not isinstance(personality_dto, dict):
            return False, []
        try:
            personalities.append(Personality(personality_dto))
        except Exception:
            return False, []
    return True, personalities


def record_first_token_latency(chat_id: str, latency_ms: float) -> bool:
    """Store one measurement. A missing API must not stall the turn."""
    data = json.dumps({"latencyMs": latency_ms}).encode("utf-8")
    request = Request(
        CHAT_URL % chat_id + "/first-token-latency",
        method="PUT",
        headers={"Content-Type": "application/json"},
        data=data,
    )
    try:
        with urlopen(request, timeout=0.25) as response:
            response.read()
        return True
    except Exception:
        return False


def get_chat(chat_id: str) -> Tuple[bool, Optional[Chat]]:
    request = Request(CHAT_URL % chat_id, method="GET")
    successful, chat_dto = send_request(request)
    if not successful or not isinstance(chat_dto, dict):
        return False, None
    try:
        return True, Chat(chat_dto)
    except (KeyError, TypeError):
        # A 2xx answer without the chat fields is no chat: report, do not raise.
        return False, None


def get_chat_and_personality(
    chat_id: str,
) -> Tuple[bool, Optional[Chat], Optional[Personality]]:
    """The chat as read and the persona delivered for it, for an identity check.

    ``get_personality_from_chat`` hands back only the persona and drops the
    chat that was read; a caller that must compare the chat id and the chat's
    persona with what it asked for (ADR D14) needs both.
    """
    successful, chat = get_chat(chat_id)
    if not successful or chat is None:
        return False, None, None
    successful, personality = get_personality(chat.personality_id)
    if not successful or personality is None:
        return False, chat, None
    return True, chat, personality


def get_personality_from_chat(chat_id: str) -> Tuple[bool, Optional[Personality]]:
    successful, chat, personality = get_chat_and_personality(chat_id)
    return successful, personality


def create_chat_message(
    chat_id: str,
    message_content: str,
    is_user: bool,
    meta: Optional[dict] = None,
    *,
    local_only: bool = False,
) -> Tuple[bool, ChatMessage]:
    """Store one chat line. ``local_only`` is Bob's checked, proxy-free transport."""
    payload: dict = {"isUser": is_user, "content": message_content}
    if meta is not None:
        payload["meta"] = meta
    data = json.dumps(payload).encode("UTF-8")
    request = Request(
        CHAT_MESSAGES_URL % chat_id,
        method="POST",
        headers={"Content-Type": "application/json"},
        data=data,
    )
    successful, chat_message_dto = send_request(request, local_only=local_only)
    if not successful or not isinstance(chat_message_dto, dict):
        return False, None
    try:
        return True, ChatMessage(chat_message_dto)
    except (KeyError, TypeError):
        # Stored or not, an answer without the message fields cannot be trusted.
        return False, None


def delete_chat_message(chat_id: str, message_id: str) -> bool:
    """Remove one message row. Used when a cancelled turn must leave no assistant line."""
    request = Request(
        CHAT_MESSAGES_URL % chat_id + "/" + message_id,
        method="DELETE",
    )
    successful, _ = send_request(request)
    return bool(successful)


def update_chat_message(
    chat_id: str,
    message_content: str,
    is_user: bool,
    message_id: str,
    meta: Optional[dict] = None,
) -> Tuple[bool, ChatMessage]:
    payload: dict = {"isUser": is_user, "content": message_content}
    if meta is not None:
        payload["meta"] = meta
    data = json.dumps(payload).encode("UTF-8")
    request = Request(
        CHAT_MESSAGES_URL % chat_id + "/" + message_id,
        method="PUT",
        headers={"Content-Type": "application/json"},
        data=data,
    )
    successful, chat_message_dto = send_request(request)
    if not successful or not isinstance(chat_message_dto, dict):
        return False, None
    return True, ChatMessage(chat_message_dto)


def add_chat_message_image(
    chat_id: str,
    message_id: str,
    image_base64: str,
) -> Optional[dict]:
    """Attach one captured image to a stored message (PC-119).

    Answers the reference the message meta carries - id, mime type, size, and the
    server-relative URL - or None when the API refused it. A refused image is not
    an error to the caller: the answer stays readable without the picture.
    """
    payload = json.dumps({"imageBase64": image_base64}).encode("UTF-8")
    request = Request(
        CHAT_MESSAGE_IMAGES_URL % (chat_id, message_id),
        method="POST",
        headers={"Content-Type": "application/json"},
        data=payload,
    )
    successful, reference = send_request(request)
    if not successful or not isinstance(reference, dict):
        return None
    return reference


def get_all_chat_messages(chat_id: str) -> List[ChatMessage]:
    request = Request(CHAT_MESSAGES_URL % chat_id, method="GET")
    successful, chat_messages_dto = send_request(request)
    if not successful:
        return successful, None
    chat_message_dtos = chat_messages_dto["messages"]
    chat_messages = [
        ChatMessage(chat_message_dto) for chat_message_dto in chat_message_dtos
    ]
    return successful, chat_messages


def get_chat_history(chat_id: str, history_length: int) -> List[ChatMessage]:
    request = Request(
        CHAT_MESSAGES_URL % chat_id + f"/{history_length}",
        method="GET",
    )
    successful, chat_messages_dto = send_request(request)
    if not successful:
        return successful, None
    chat_message_dtos = chat_messages_dto["messages"]
    chat_messages = [
        ChatMessage(chat_message_dto) for chat_message_dto in chat_message_dtos
    ]
    return successful, chat_messages
