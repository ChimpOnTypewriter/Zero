#!/usr/bin/env python3
"""
embedding_client.py

Small OpenAI-compatible embedding client for Zero.

Primary target:
    llama.cpp server /v1/embeddings

This module knows how to turn text into vectors.
It does not know what memories are.
"""

from __future__ import annotations

import argparse
from ..config import get
import array
import json
import math
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Iterable


class EmbeddingError(RuntimeError):
    pass


@dataclass(slots=True)
class EmbeddingResult:
    text: str
    embedding: list[float]
    model: str
    dims: int
    raw: dict[str, Any] | None = None


class EmbeddingClient:
    """
    Minimal OpenAI-compatible embeddings client.

    llama.cpp server usually accepts:
        POST /v1/embeddings
        {"model": "...", "input": "text"}

    and returns:
        {"data": [{"embedding": [...]}]}
    """

    def __init__(
        self,
        *,
        url: str = get("services.embedding.url"),
        model: str = get("services.embedding.model"),
        timeout_s: float = 30.0,
        normalize: bool = False,
    ):
        self.url = url
        self.model = model
        self.timeout_s = timeout_s
        self.normalize = normalize

    def embed(self, text: str) -> EmbeddingResult:
        results = self.embed_many([text])
        if not results:
            raise EmbeddingError("embedding endpoint returned no embeddings")
        return results[0]

    def embed_vector(self, text: str) -> list[float]:
        return self.embed(text).embedding

    def embed_many(self, texts: Iterable[str]) -> list[EmbeddingResult]:
        text_list = [str(t) for t in texts]
        if not text_list:
            return []

        payload = {
            "model": self.model,
            "input": text_list[0] if len(text_list) == 1 else text_list,
        }

        response = self._post_json(payload)
        data = response.get("data")

        if not isinstance(data, list):
            raise EmbeddingError("embedding response missing data list")

        results: list[EmbeddingResult] = []

        for idx, item in enumerate(data):
            if not isinstance(item, dict):
                raise EmbeddingError(f"embedding response item {idx} is not an object")

            embedding = item.get("embedding")
            if not isinstance(embedding, list):
                raise EmbeddingError(f"embedding response item {idx} missing embedding list")

            vector = [float(x) for x in embedding]
            if self.normalize:
                vector = normalize_vector(vector)

            text = text_list[idx] if idx < len(text_list) else ""

            results.append(EmbeddingResult(
                text=text,
                embedding=vector,
                model=str(response.get("model") or self.model),
                dims=len(vector),
                raw=item,
            ))

        return results

    def _post_json(self, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.url,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )

        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise EmbeddingError(f"embedding HTTP error {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise EmbeddingError(f"embedding connection error: {exc}") from exc
        except TimeoutError as exc:
            raise EmbeddingError("embedding request timed out") from exc

        try:
            decoded = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise EmbeddingError("embedding endpoint returned invalid JSON") from exc

        if not isinstance(decoded, dict):
            raise EmbeddingError("embedding endpoint returned non-object JSON")

        return decoded


def floats_to_blob(values: Iterable[float]) -> bytes:
    arr = array.array("f", [float(v) for v in values])
    if arr.itemsize != 4:
        raise RuntimeError("array('f') is not 32-bit on this platform")
    if is_big_endian():
        arr.byteswap()
    return arr.tobytes()


def blob_to_floats(blob: bytes) -> list[float]:
    arr = array.array("f")
    arr.frombytes(blob)
    if is_big_endian():
        arr.byteswap()
    return [float(x) for x in arr]


def is_big_endian() -> bool:
    import sys
    return sys.byteorder == "big"


def dot(a: Iterable[float], b: Iterable[float]) -> float:
    return sum(float(x) * float(y) for x, y in zip(a, b))


def vector_norm(v: Iterable[float]) -> float:
    return math.sqrt(sum(float(x) * float(x) for x in v))


def normalize_vector(v: Iterable[float], *, eps: float = 1e-12) -> list[float]:
    values = [float(x) for x in v]
    norm = vector_norm(values)
    if norm < eps:
        return values
    return [x / norm for x in values]


def cosine_similarity(a: Iterable[float], b: Iterable[float], *, eps: float = 1e-12) -> float:
    av = [float(x) for x in a]
    bv = [float(x) for x in b]

    if len(av) != len(bv):
        raise ValueError(f"dimension mismatch: {len(av)} != {len(bv)}")

    denom = vector_norm(av) * vector_norm(bv)
    if denom < eps:
        return 0.0

    return dot(av, bv) / denom


def embedding_dims(blob: bytes) -> int:
    if len(blob) % 4 != 0:
        raise ValueError("embedding blob length is not divisible by 4")
    return len(blob) // 4


def retry_embed(
    client: EmbeddingClient,
    text: str,
    *,
    attempts: int = 3,
    delay_s: float = 0.5,
) -> EmbeddingResult:
    last_exc: Exception | None = None

    for attempt in range(max(1, attempts)):
        try:
            return client.embed(text)
        except Exception as exc:
            last_exc = exc
            if attempt < attempts - 1:
                time.sleep(delay_s)

    raise EmbeddingError(f"embedding failed after {attempts} attempts: {last_exc}") from last_exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=get("services.embedding.url"))
    parser.add_argument("--model", default=get("services.embedding.model"))
    parser.add_argument("--text", required=True)
    parser.add_argument("--timeout-s", type=float, default=get("services.embedding.timeout_s"))
    parser.add_argument("--normalize", action="store_true", default=False)
    parser.add_argument("--print-vector", action="store_true", default=False)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    client = EmbeddingClient(
        url=args.url,
        model=args.model,
        timeout_s=args.timeout_s,
        normalize=args.normalize,
    )

    result = client.embed(args.text)

    print(json.dumps({
        "model": result.model,
        "dims": result.dims,
        "norm": vector_norm(result.embedding),
        "preview": result.embedding[:8],
        "vector": result.embedding if args.print_vector else None,
    }, indent=2))


if __name__ == "__main__":
    main()
