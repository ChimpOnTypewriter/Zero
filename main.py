import asyncio


from .behavior.eyes_serial import EyesSerial
from .perception.attention import AttentionState, attention_loop
from .behavior.dialogue import dialogue_loop
from .core.event_bus import EventBus
from .core.gateway import websocket_gateway
from .behavior.eye_policy import eye_policy_loop
from .audio.audio_policy import audio_policy_loop
from .core.conversation_manager import ConversationManager
from .perception.perception import PerceptionState, perception_loop
from .core.event_logger import EventLogger
from .config import get, path

async def main() -> None:
    logger = EventLogger(path("paths.events"))
    bus = EventBus(logger=logger)
    attention_state = AttentionState()
    perception_state = PerceptionState()
    eyes = EyesSerial(port=get("hardware.eyes_serial_port"))
    conversations = ConversationManager(
        max_turns_per_session=16,
        session_ttl_s=60 * 60 * 6,
    )
    await asyncio.gather(
        websocket_gateway(bus, attention_state=attention_state, host=get("services.gateway.host"), port=get("services.gateway.port"), conversations=conversations, perception_state = perception_state),
        attention_loop(bus, attention_state, perception_state),
        eye_policy_loop(attention_state, eyes),
        dialogue_loop(bus, conversations=conversations, vision_url=get("services.vision.base_url"), llm_url=get("services.llm.chat_url"), model=get("services.llm.model")),
        # perception.updated publication is intentionally disabled.
        perception_loop(bus, state=perception_state),
        audio_policy_loop(bus,attention_state=attention_state,perception_state=perception_state),
        logger.run(),
    )


if __name__ == "__main__":
    asyncio.run(main())
