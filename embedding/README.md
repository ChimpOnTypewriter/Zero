# Embedding Submodule

`embedding/` contains a small OpenAI-compatible embedding client and vector utility functions. It knows how to turn text into vectors, but it does not know what memories are.

## Configuration

The endpoint, API model name, and timeout come from `services.embedding` in `config.json`; the server GGUF is recorded as `models.embedding.model`. CLI options `--url`, `--model`, and `--timeout-s` override those defaults. `ZERO_CONFIG` selects another file.

## Files

| File | Responsibility |
| --- | --- |
| `embedding_client.py` | Synchronous embedding HTTP client, vector normalization/similarity helpers, binary blob conversion helpers, retry helper, and CLI. |

## Runtime Behavior

`EmbeddingClient` posts JSON to an OpenAI-compatible embeddings endpoint:

```json
{"model":"local-embedding","input":"text or list of text"}
```

Expected response shape:

```json
{"data":[{"embedding":[0.0]}],"model":"optional-model-name"}
```

Behavior:

| Feature | Behavior |
| --- | --- |
| Single input | `embed(text)` returns one `EmbeddingResult`. |
| Batch input | `embed_many(texts)` sends `input` as a string for one text or as a list for many texts. |
| Normalization | If `normalize=True`, each vector is L2-normalized client-side. |
| Errors | Raises `EmbeddingError` on HTTP errors, connection errors, timeout, invalid JSON, or malformed embedding data. |
| Binary storage | `floats_to_blob()` stores float32 little-endian bytes; `blob_to_floats()` reverses it. |
| Similarity | `cosine_similarity(a, b)` checks dimensions and returns cosine score. |
| Retry | `retry_embed()` retries a single text with configurable attempts/delay. |

## Command-Line Arguments

Run:

```bash
python -m zero.embedding.embedding_client --text "hello"
```

| Argument | Values/default | Behavior |
| --- | --- | --- |
| `--url` | URL, default `http://localhost:8082/v1/embeddings` | Embedding endpoint. |
| `--model` | string, default `local-embedding` | Model name sent in JSON payload. |
| `--text` | required string | Text to embed. |
| `--timeout-s` | float seconds, default `30.0` | HTTP timeout. |
| `--normalize` | flag, default off | L2-normalize the returned vector before printing/storing. |
| `--print-vector` | flag, default off | Include the complete vector in CLI output. Otherwise `vector` is `null`. |

CLI output:

```json
{
  "model": "local-embedding",
  "dims": 768,
  "norm": 1.0,
  "preview": [0.0],
  "vector": null
}
```

## Endpoints

`embedding/` exposes no endpoints.

It consumes:

| Method/path | Request | Response |
| --- | --- | --- |
| `POST /v1/embeddings` | JSON `{"model": str, "input": str | list[str]}` | JSON with `data[*].embedding`. |

The systemd deployment runs `llama-server --embedding` on port `8082`; see `services/README.md`.

## Emitted Events

None. The embedding client performs direct HTTP calls and returns values to its caller.

## Subscribed Events

None.

## Used By

| Caller | Behavior |
| --- | --- |
| `memory.memory_store` | Embeds memory retrieval text for vector search and backfills missing embeddings. |
| `memory.memory_service` | Supplies embedding configuration to store/import/backfill operations. |
| CLI users | Can test the embedding service independently. |
