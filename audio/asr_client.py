from __future__ import annotations

from typing import Any

import httpx


class WhisperCppClient:
    def __init__(self, base_url: str, *, timeout_s: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.client = httpx.AsyncClient(timeout=timeout_s)

    async def close(self) -> None:
        await self.client.aclose()

    async def transcribe_wav_bytes(
        self,
        wav_bytes: bytes,
        *,
        filename: str,
        language: str | None = None,
        prompt: str | None = None,
    ) -> dict[str, Any]:
        files = {"file": (filename, wav_bytes, "audio/wav")}
        data: dict[str, str] = {}
        if language:
            data["language"] = language
        if prompt:
            data["prompt"] = prompt

        response = await self.client.post(
            f"{self.base_url}/inference",
            files=files,
            data=data,
        )
        response.raise_for_status()

        try:
            obj = response.json()
        except Exception:
            text = response.text.strip()
            return {"text": text, "raw": response.text}

        obj.setdefault("text", extract_text_from_asr_response(obj))
        return obj


def extract_text_from_asr_response(obj: Any) -> str:
    if not isinstance(obj, dict):
        return ""

    for key in ("text", "transcription", "result"):
        value = obj.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    segments = obj.get("segments")
    if isinstance(segments, list):
        parts = []
        for seg in segments:
            if isinstance(seg, dict):
                text = seg.get("text")
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
        if parts:
            return " ".join(parts).strip()

    choices = obj.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            message = first.get("message")
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                return message["content"].strip()
            if isinstance(first.get("text"), str):
                return first["text"].strip()

    return ""


def sanitize_asr_metadata(result: dict[str, Any]) -> dict[str, Any]:
    keep: dict[str, Any] = {}
    for key in ("language", "duration", "duration_ms", "processing_time", "model"):
        if key in result:
            keep[key] = result[key]
    if isinstance(result.get("segments"), list):
        keep["segments_count"] = len(result["segments"])
    return keep
