"""Event and gateway operation names for Zero.

Keeping names centralized prevents typo-goblins from breeding in the walls.
"""

# Internal dialogue events
DIALOGUE_USER_UTTERANCE_FINAL = "dialogue.user_utterance_final"
DIALOGUE_CANCEL_REQUESTED = "dialogue.cancel_requested"

DIALOGUE_ZERO_RESPONSE_STARTED = "dialogue.zero_response_started"
DIALOGUE_ZERO_TOKEN = "dialogue.zero_token"
DIALOGUE_ZERO_RESPONSE_CHUNK = "dialogue.zero_response_chunk"
DIALOGUE_ZERO_RESPONSE_FINAL = "dialogue.zero_response_final"
DIALOGUE_ZERO_RESPONSE_ERROR = "dialogue.zero_response_error"
DIALOGUE_ZERO_RESPONSE_CANCELLED = "dialogue.zero_response_cancelled"

# Legacy/simple mode events used by attention/policy layers
DIALOGUE_ZERO_THINKING = "dialogue.zero_thinking"
DIALOGUE_ZERO_STARTED_SPEAKING = "dialogue.zero_started_speaking"
DIALOGUE_ZERO_FINISHED_SPEAKING = "dialogue.zero_finished_speaking"



# Gateway ops
OP_CONVERSATION_TURN = "conversation.turn"
OP_CONVERSATION_CANCEL = "conversation.cancel"
OP_CONVERSATION_STARTED = "conversation.started"
OP_CONVERSATION_DELTA = "conversation.delta"
OP_CONVERSATION_CHUNK = "conversation.chunk"
OP_CONVERSATION_DONE = "conversation.done"
OP_CONVERSATION_ERROR = "conversation.error"
OP_CONVERSATION_CANCELLED = "conversation.cancelled"

# Vision/perception events
VISION_FRAME_CAPTURED = "vision.frame_captured"
VISION_FACE_DETECTED = "vision.face_detected"
VISION_FACE_LOST = "vision.face_lost"
VISION_OBJECT_DETECTED = "vision.object_detected"
VISION_OBJECT_LOST = "vision.object_lost"
VISION_SCENE_DESCRIBED = "vision.scene_described"

# Optional future perception/control events
PERCEPTION_UPDATED = "perception.updated"
CONTROL_SLEEP = "control.sleep"
CONTROL_WAKE = "control.wake"

# Audio events
AUDIO_USER_STARTED_SPEAKING = "audio.user_started_speaking"
AUDIO_USER_STOPPED_SPEAKING = "audio.user_stopped_speaking"
AUDIO_USER_UTTERANCE_FINAL = "audio.user_utterance_final"
AUDIO_SERVICE_ERROR = "audio.service_error"
AUDIO_UTTERANCE_ACCEPTED = "audio.utterance_accepted"
AUDIO_UTTERANCE_REJECTED = "audio.utterance_rejected"

AUDIO_PLAY_REQUEST = "audio.play_request"
AUDIO_PLAYBACK_STARTED = "audio.playback_started"
AUDIO_PLAYBACK_FINISHED = "audio.playback_finished"
AUDIO_PLAYBACK_CANCELLED = "audio.playback_cancelled"
AUDIO_BARGE_IN_DETECTED = "audio.barge_in_detected"

# Memory events
MEMORY_BACKFILL_REQUESTED = "memory.backfill_requested"
MEMORY_REBUILD_FTS_REQUESTED = "memory.rebuild_fts_requested"
MEMORY_PROMOTE_REQUESTED = "memory.promote_requested"
MEMORY_DEFER_REQUESTED = "memory.defer_requested"
MEMORY_INSERT_REQUESTED = "memory.insert_requested"
MEMORY_ENCODING_REQUESTED = "memory.encoding_requested"
MEMORY_BACKFILL_FINISHED = "memory.backfill_finished"
MEMORY_REBUILD_FTS_FINISHED = "memory.rebuild_fts_finished"
MEMORY_PROMOTE_FINISHED = "memory.promote_finished"
MEMORY_DEFER_FINISHED = "memory.defer_finished"
MEMORY_INSERT_FINISHED = "memory.insert_finished"
MEMORY_ENCODING_STARTED = "memory.encoding_started"
MEMORY_ENCODING_FINISHED = "memory.encoding_finished"
MEMORY_ENCODING_FAILED = "memory.encoding_failed"
MEMORY_SERVICE_ERROR = "memory.service_error"

#TTS events
TTS_SAY = "tts.say"
TTS_SYNTHESIS_STARTED = "tts.synthesis_started"
TTS_SYNTHESIS_FINISHED = "tts.synthesis_finished"
TTS_SYNTHESIS_ERROR = "tts.synthesis_error"
