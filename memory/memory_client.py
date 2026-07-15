"""Async HTTP client for the Zero memory service."""

from __future__ import annotations

from typing import Any

import httpx
from ..config import get


class MemoryClient:
    def __init__(
        self,
        base_url: str = get("services.memory.base_url"),
        timeout_s: float = 5.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.client = httpx.AsyncClient(timeout=timeout_s)

    async def __aenter__(self) -> "MemoryClient":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self.client.aclose()

    async def health(self) -> dict[str, Any]:
        response = await self.client.get(f"{self.base_url}/health")
        response.raise_for_status()
        return response.json()

    async def stats(self) -> dict[str, Any]:
        response = await self.client.get(f"{self.base_url}/stats")
        response.raise_for_status()
        return response.json()

    async def search(self, query: str | None = None, **filters: Any) -> dict[str, Any]:
        payload = {"query": query}
        payload.update(filters)
        response = await self.client.post(f"{self.base_url}/search", json=payload)
        response.raise_for_status()
        return response.json()

    async def get_memory(
        self,
        memory_id: str,
        include_raw: bool = False,
    ) -> dict[str, Any]:
        response = await self.client.get(
            f"{self.base_url}/memories/{memory_id}",
            params={"include_raw": include_raw},
        )
        response.raise_for_status()
        return response.json()

    async def insert_memory(self, **fields: Any) -> dict[str, Any]:
        response = await self.client.post(f"{self.base_url}/memories", json=fields)
        response.raise_for_status()
        return response.json()

    async def promote(self, memory_id: str) -> dict[str, Any]:
        response = await self.client.post(f"{self.base_url}/memories/{memory_id}/promote")
        response.raise_for_status()
        return response.json()

    async def defer(self, memory_id: str) -> dict[str, Any]:
        response = await self.client.post(f"{self.base_url}/memories/{memory_id}/defer")
        response.raise_for_status()
        return response.json()

    async def record_access(
        self,
        memory_id: str,
        query: str | None = None,
        score: float | None = None,
    ) -> dict[str, Any]:
        response = await self.client.post(
            f"{self.base_url}/memories/{memory_id}/access",
            json={"query": query, "score": score},
        )
        response.raise_for_status()
        return response.json()

    async def format_search_for_prompt(
        self,
        query: str | None,
        top_k: int = 5,
        **filters: Any,
    ) -> str:
        payload = {
            "query": query,
            "top_k": top_k,
            "prompt_format": True,
        }
        payload.update(filters)
        response = await self.search(**payload)
        return str(response.get("prompt") or "")
