# Memory Submodule

`memory/` turns the append-only event ledger and sensory artifacts into durable memory records. It includes offline/daemon JSONL pipeline stages, a SQLite memory store, a FastAPI memory service, an async HTTP client, and artifact retention/cleanup utilities.

## Configuration

Storage locations come from `paths`; the HTTP service uses `services.memory`; embeddings use `services.embedding`; and timing, scoring, retention, and retrieval defaults use the nested `memory` section of `config.json`. CLI options override configured defaults. Relative paths resolve from `installation.project_root`, and `ZERO_CONFIG` selects another file.

## Files

| File | Responsibility |
| --- | --- |
| `sense_store.py` | Generic TTL/retention artifact store plus `VisionSenseStore` and `AudioSenseStore`. |
| `episode_builder.py` | Segments `events.jsonl` into attentional episodes. |
| `episode_consolidator.py` | Converts episodes and event evidence into deterministic memory candidates. |
| `memory_selector.py` | Scores candidates into selected, deferred, and discarded JSONL outputs. |
| `memory_store.py` | SQLite schema, import, retrieval, FTS, embedding, promotion/defer, and CLI. |
| `memory_service.py` | FastAPI daemon and optional gateway listener/encoding loop. |
| `memory_models.py` | Pydantic request models for the HTTP API. |
| `memory_client.py` | Async HTTP client for the memory service. |
| `memory_selection_metrics.py` | Reporting for candidate/selection output quality. |
| `artifact_retention_sync.py` | Copies selected/deferred memory references into sense-store retention metadata. |
| `artifact_cleanup.py` | Deletes expired, unretained, unreferenced artifacts from sense stores. |

## Runtime Pipeline

The full encoding pipeline is:

```text
data/logs/events.jsonl
  -> episode_builder.py
data/logs/episodes.jsonl
  -> episode_consolidator.py
data/memory/memory_candidates.jsonl
  -> memory_selector.py
data/memory/selected_memories.jsonl
data/memory/deferred_memories.jsonl
data/memory/discarded_memories.jsonl
data/memory/memory_selection_decisions.jsonl
  -> memory_store.py import
data/memory/memory.sqlite3
  -> artifact_retention_sync.py
data/senses/index.sqlite3 retention metadata
  -> artifact_cleanup.py
expired artifact files/rows removed
```

`memory_service.py` can run that pipeline manually through HTTP, on startup, on an interval, or in response to gateway `memory.encoding_requested` events. Pipeline stages are checkpointed with input signatures so unchanged stages can be skipped when incremental encoding is enabled.

## Sense Store Runtime Behavior

`SenseStore` stores sensory evidence as files plus indexes. Audio and vision services use it for utterance clips, transcripts, and face crops.

| Path | Purpose |
| --- | --- |
| `data/senses/<modality>/YYYY/MM/DD/<artifact_id>.<suffix>` | Stored artifact file. |
| `data/senses/index.sqlite3` | Current artifact index, retention columns, and snapshots. |
| `data/senses/manifest.jsonl` | Append-only artifact mutation ledger. |
| `data/senses/index.json` | Periodically compacted JSON index. |

Retention behavior:

| Method/tool | Behavior |
| --- | --- |
| `mark_retained(artifact_id, reference_id=...)` | Sets `retain=True`, clears `expires_at`, and records reference id. |
| `release_reference(...)` | Removes a reference and restores TTL expiration if no references remain. |
| `artifact_retention_sync.py` | Marks artifacts referenced by selected memories as retained and deferred memories as retained until a TTL. |
| `artifact_cleanup.py` | Deletes expired artifacts only when not retained and not referenced. |

## Memory Service HTTP Endpoints

Default service:

```text
http://localhost:9200
```

Run:

```bash
python -m zero.memory.memory_service [options]
```

| Method/path | Request | Response behavior |
| --- | --- | --- |
| `GET /health` | none | `ok`, `service`, `db_path`, `embedding_model`. |
| `GET /stats` | none | `MemoryStore.stats()` JSON. |
| `POST /search` | `SearchRequest` | Search results plus optional prompt-formatted text. |
| `GET /memories/{memory_id}` | query `include_raw: bool=false` | Full memory inspection, tags, entities, artifacts, conversations, event ids, claims, access, embedding metadata. |
| `POST /memories` | `MemoryInsertRequest` | Inserts a manual memory when manual insert is enabled. |
| `POST /memories/{memory_id}/promote` | none | Moves deferred memory to selected when possible. |
| `POST /memories/{memory_id}/defer` | none | Moves selected memory to deferred when possible. |
| `POST /memories/{memory_id}/access` | `AccessRequest` | Records query/score access metadata. |
| `POST /maintenance/backfill_embeddings` | `BackfillEmbeddingsRequest` | Embeds memories missing embeddings. |
| `POST /maintenance/rebuild_fts` | none | Rebuilds FTS rows. |
| `POST /maintenance/import_selector_outputs` | `ImportSelectorOutputsRequest` | Imports selected/deferred outputs when `--allow-import-endpoint` is set and paths stay under `--memory-root`. |
| `POST /maintenance/run_encoding_pass` | `RunEncodingPassRequest` | Runs the full encoding pipeline and returns stage results. |
| `GET /maintenance/encoding_status` | none | Current/last encoding run status and checkpoint state. |
| `GET /maintenance/pipeline_status` | none | Alias of encoding status. |

### Request Models

`SearchRequest` fields:

| Field | Type/default | Behavior |
| --- | --- | --- |
| `query` | `str | null = null` | Search text. Empty query disables embedding search. |
| `top_k` | `int = 5` | Number of results. |
| `include_deferred` | `bool = false` | Include deferred memories. |
| `statuses` | `list[str] | null = null` | Explicit status filter. |
| `after`, `before` | `str | null = null` | Time filters. |
| `tags` | `list[str] = []` | Required tags. |
| `entity_ids` | `list[str] = []` | Required entity ids. |
| `conversation_ids` | `list[str] = []` | Conversation filter. |
| `min_salience` | `float | null = null` | Minimum salience. |
| `source_episode_id` | `str | null = null` | Episode filter. |
| `bm25_limit` | `int = 100` | FTS candidate limit. |
| `fallback_limit` | `int = 200` | Fallback candidate limit. |
| `record_access` | `bool = true` | Record memory access metadata. |
| `prompt_format` | `bool = false` | Also return prompt-formatted memory text. |
| `max_prompt_chars` | `int = 1200` | Max prompt text length. |

`MemoryInsertRequest` fields:

| Field | Type/default | Behavior |
| --- | --- | --- |
| `memory_id` | `str | null = null` | Generated if missing. |
| `summary` | required `str` | Memory text. |
| `memory_type` | `str = manual_note` | Memory type. |
| `status` | `selected` or `deferred`, default `selected` | Initial status. |
| `salience` | `float = 0.0` | Salience score. |
| `tags` | `list[str] = []` | Tags; `manual` and `external_insert` are added. |
| `entities` | list of `{entity_id, entity_type?, display_name?, confidence?}` | Entity links. |
| `claim_candidates` | `list[dict] = []` | Structured claim evidence. |
| `conversation_ids` | `list[str] = []` | Conversation links. |
| `artifact_ids` | `list[str] = []` | Sense artifact links. |
| `event_ids` | `list[str] = []` | Event evidence links. |
| `source_episode_id` | `str | null = null` | Episode link. |
| `created_by` | `str | null = external_api` | Creator metadata. |
| `confidence` | `float | null = 1.0` | Manual confidence metadata. |
| `canonical` | `bool = true` | Canonical memory flag. |
| `started_at`, `ended_at`, `created_at` | `str | null = null` | Optional timestamps. |

Other request models:

| Model | Fields |
| --- | --- |
| `AccessRequest` | `query: str | null = null`, `score: float | null = null`. |
| `BackfillEmbeddingsRequest` | `batch_limit: int = 100`, `embedding_model: str | null = null`, `embed_url: str | null = null`. |
| `ImportSelectorOutputsRequest` | `selected_path`, `deferred_path`, `decisions_path`, `skip_embeddings: bool = false`. |
| `RunEncodingPassRequest` | `reason: str = manual`, `skip_artifact_cleanup: bool = false`, `skip_embeddings: bool = false`, `force_full: bool = false`, `dry_run: bool = false`. |

## Memory Service CLI

| Argument | Values/default | Behavior |
| --- | --- | --- |
| `--host` | string, default `127.0.0.1` | HTTP bind host. |
| `--port` | int, default `9200` | HTTP bind port. |
| `--db` | path, default `data/memory/memory.sqlite3` | Primary memory SQLite DB. |
| `--embed-url` | URL, default `http://localhost:8082/v1/embeddings` | Embedding endpoint. |
| `--embedding-model` | string, default `local-embedding` | Embedding model name sent to endpoint. |
| `--disable-embeddings` | flag, default off | Disables embedding calls. |
| `--allow-manual-insert`, `--no-allow-manual-insert` | bool, default true | Enables/disables `POST /memories`. |
| `--allow-import-endpoint` | flag, default off | Enables `POST /maintenance/import_selector_outputs`. |
| `--gateway` | URL, default `ws://localhost:9000` | Gateway for memory event listener/emitter. |
| `--listen-gateway-events` | flag, default off | Subscribes to `memory.*` gateway events. |
| `--gateway-source` | string, default `memory_service` | Source name for emitted memory events. |
| `--enable-encoding-loop` | flag, default off | Runs scheduled encoding passes. |
| `--encoding-interval-s` | float, default `300.0` | Interval for scheduled encoding passes. |
| `--run-encoding-on-startup` | flag, default off | Starts one encoding pass during service startup. |
| `--events-path` | path, default `data/logs/events.jsonl` | Event log input. |
| `--episodes-path` | path, default `data/logs/episodes.jsonl` | Episode output/input. |
| `--memory-candidates-path` | path, default `data/memory/memory_candidates.jsonl` | Candidate output/input. |
| `--selected-path` | path, default `data/memory/selected_memories.jsonl` | Selected memories JSONL. |
| `--deferred-path` | path, default `data/memory/deferred_memories.jsonl` | Deferred memories JSONL. |
| `--discarded-path` | path, default `data/memory/discarded_memories.jsonl` | Discarded memories JSONL. |
| `--decisions-path` | path, default `data/memory/memory_selection_decisions.jsonl` | Selection decision JSONL. |
| `--memory-db` | path or `None`, default `None` | Effective DB for encoding/import stages; falls back to `--db`. |
| `--vision-sense-db` | path, default `data/senses/index.sqlite3` | Vision artifact DB. |
| `--audio-sense-db` | path, default `data/senses/index.sqlite3` | Audio artifact DB. |
| `--memory-root` | path, default `data/memory` | Root allowed for import endpoint file paths. |
| `--deferred-artifact-ttl-s` | float, default `604800.0` | Retention TTL for artifacts referenced only by deferred memories. |
| `--incremental-encoding`, `--no-incremental-encoding` | bool, default true | Enables stage checkpoint skipping. |
| `--force-full-encoding` | flag, default off | Forces pipeline stages to run despite unchanged signatures. |
| `--cleanup-interval-s` | float, default `3600.0` | Bucket interval used by cleanup checkpointing. |
| `--benchmark-encoding-pass` | flag, default off | Runs a dry-run benchmark-style encoding pass and exits instead of serving HTTP. |

## Gateway Memory Events

When `--listen-gateway-events` is enabled, `MemoryGatewayBridge` subscribes to `memory.*`, ignores events from its own `--gateway-source`, and handles request events.

| Request event | Payload | Result event |
| --- | --- | --- |
| `memory.backfill_requested` | `BackfillEmbeddingsRequest` fields | `memory.backfill_finished` with `ok`, `count`. |
| `memory.rebuild_fts_requested` | none | `memory.rebuild_fts_finished` with `ok`, `count`. |
| `memory.promote_requested` | `memory_id` | `memory.promote_finished` with `ok`, `memory_id`, `promoted`. |
| `memory.defer_requested` | `memory_id` | `memory.defer_finished` with `ok`, `memory_id`, `deferred`. |
| `memory.insert_requested` | `MemoryInsertRequest` fields | `memory.insert_finished` with insertion result. |
| `memory.encoding_requested` | `RunEncodingPassRequest` fields | `memory.encoding_started`, then `memory.encoding_finished` or `memory.encoding_failed`. |

On handler errors, it emits `memory.service_error` with `ok=false`, `event_type`, and `error`.

## Offline CLI Tools

### `episode_builder.py`

Run:

```bash
python -m zero.memory.episode_builder [options]
```

| Argument | Default | Behavior |
| --- | --- | --- |
| `--events` | `data/logs/events.jsonl` | Event log input. |
| `--episodes` | `data/logs/episodes.jsonl` | Episode JSONL output. |
| `--daemon` | false | Rebuilds periodically instead of once. |
| `--poll-s` | `5.0` | Daemon poll interval. |
| `--max-gap-s` | `12.0` | Time gap that creates an episode boundary. |
| `--prelude-s` | `6.0` | Prelude context window before an episode. |
| `--min-events` | `1` | Minimum events required to write an episode. |
| `--min-duration-s` | `0.0` | Minimum episode duration. |
| `--min-salience` | `0.0` | Minimum salience. |
| `--include-perception-updated` | false | Includes `perception.updated` as episode events instead of prelude-only. |
| `--append` | false | Append output instead of rewriting. |

Episode boundaries occur on time gaps, attention shifts, `control.sleep`, `control.wake`, response final/cancel/error, and end-of-log flush.

### `episode_consolidator.py`

| Argument | Default | Behavior |
| --- | --- | --- |
| `--episodes` | `data/logs/episodes.jsonl` | Episode input. |
| `--events` | `data/logs/events.jsonl` | Optional evidence lookup. |
| `--output` | `data/memory/memory_candidates.jsonl` | Candidate output. |
| `--daemon` | false | Rebuilds periodically. |
| `--poll-s` | `10.0` | Daemon poll interval. |
| `--min-salience` | `0.0` | Candidate salience floor. |
| `--drop-low-salience` | false | Drops low-salience candidates instead of including them. |
| `--max-quote-chars` | `220` | Max characters for extracted quote snippets. |
| `--max-text-events` | `4` | Max text events included as evidence. |
| `--max-entities` | `12` | Max entities per candidate. |
| `--append` | false | Append output instead of rewriting. |

### `memory_selector.py`

| Argument | Default | Behavior |
| --- | --- | --- |
| `--candidates` | `data/memory/memory_candidates.jsonl` | Candidate input. |
| `--decisions` | `data/memory/memory_selection_decisions.jsonl` | Decision output. |
| `--selected` | `data/memory/selected_memories.jsonl` | Stored memory output. |
| `--deferred` | `data/memory/deferred_memories.jsonl` | Deferred memory output. |
| `--discarded` | `data/memory/discarded_memories.jsonl` | Discarded memory output. |
| `--daemon` | false | Rebuilds periodically. |
| `--poll-s` | `15.0` | Daemon poll interval. |
| `--append` | false | Append outputs instead of rewriting. |
| `--store-threshold` | `0.58` | Score threshold for `store`. |
| `--defer-threshold` | `0.32` | Score threshold for `defer`. |
| `--salience-weight` | `0.35` | Salience score weight. |
| `--speech-bonus` | `0.20` | Speech evidence bonus. |
| `--person-bonus` | `0.15` | Entity/person evidence bonus. |
| `--artifact-bonus` | `0.10` | Artifact evidence bonus. |
| `--conversation-bonus` | `0.10` | Conversation evidence bonus. |
| `--structured-memory-bonus` | `0.10` | Claim/entity structure bonus. |
| `--explicit-teaching-bonus` | `0.45` | Bonus for teaching/remember patterns. |
| `--correction-bonus` | `0.35` | Bonus for correction patterns. |
| `--error-penalty` | `0.30` | Penalty for error/debug content. |
| `--debug-penalty` | `0.25` | Penalty for debug content. |
| `--empty-summary-penalty` | `0.40` | Penalty when summary is empty. |
| `--existing-memory-relevance-weight` | `0.0` | Reserved relevance weight. |

### `memory_store.py`

| Argument | Default | Behavior |
| --- | --- | --- |
| `--db` | `data/memory/memory.sqlite3` | SQLite memory DB. |
| `--selected` | `data/memory/selected_memories.jsonl` | Selected JSONL input. |
| `--deferred` | `data/memory/deferred_memories.jsonl` | Deferred JSONL input. |
| `--decisions` | `data/memory/memory_selection_decisions.jsonl` | Decision JSONL input. |
| `--import-selector-outputs` | false | Imports selected/deferred JSONL into SQLite. |
| `--stats` | false | Prints DB stats. Also default action when no other action is selected. |
| `--promote` | `None` | Promote memory id from deferred to selected. |
| `--defer` | `None` | Defer memory id from selected to deferred. |
| `--embed-url` | `http://localhost:8082/v1/embeddings` | Embedding endpoint. |
| `--embedding-model` | `local-embedding` | Embedding model name. |
| `--skip-embeddings` | false | Skips embedding calls. |
| `--backfill-embeddings` | false | Backfills missing embeddings. |
| `--embedding-batch-limit` | `0` | Backfill limit; `0` means no explicit limit. |
| `--rebuild-fts` | false | Rebuilds full-text index rows. |
| `--retrieve` | `None` | Search query. Empty string can retrieve without embedding query text. |
| `--top-k` | `5` | Retrieval result count. |
| `--include-deferred` | false | Include deferred memories. |
| `--after`, `--before` | `None` | Time filters. |
| `--tag` | repeatable | Tag filter. |
| `--entity-id` | repeatable | Entity id filter. |
| `--conversation-id` | repeatable | Conversation id filter. |
| `--min-salience` | `None` | Salience filter. |
| `--source-episode-id` | `None` | Episode filter. |
| `--bm25-limit` | `100` | FTS candidate limit. |
| `--fallback-limit` | `200` | Fallback candidate limit. |
| `--prompt-format` | false | Print prompt-formatted retrieval text. |
| `--no-record-access` | false | Do not update access metadata for retrieval. |

### Retention, Cleanup, and Metrics

`artifact_retention_sync.py`:

| Argument | Default | Behavior |
| --- | --- | --- |
| `--memory-db` | `paths.memory_db` (`data/memory/memory.sqlite3`) | Memory DB to inspect. |
| `--vision-db` | `paths.sense_db` (`data/senses/index.sqlite3`) | Vision sense DB. |
| `--audio-db` | `paths.sense_db` (`data/senses/index.sqlite3`) | Audio sense DB. |
| `--deferred-ttl-s` | `604800.0` | Deferred-artifact expiration. |
| `--dry-run` | false | Report without writing. |

`artifact_cleanup.py`:

| Argument | Default | Behavior |
| --- | --- | --- |
| `--vision-db` | `data/senses/index.sqlite3` | Vision sense DB. |
| `--audio-db` | `data/senses/index.sqlite3` | Audio sense DB. |
| `--db` | repeatable, default `[]` | Additional sense DBs. |
| `--table` | `None` | Artifact table override; auto-detected if omitted. |
| `--dry-run` | false | Report without deleting. |
| `--vacuum` | false | Vacuum DB after deletes. |
| `--keep-missing-file-rows` | false | Keep expired rows whose files are already missing. |
| `--json` | false | Emit JSON summary. |

`memory_selection_metrics.py`:

| Argument | Default | Behavior |
| --- | --- | --- |
| `--candidates` | `data/memory/memory_candidates.jsonl` | Candidate input. |
| `--selected` | `data/memory/selected_memories.jsonl` | Selected input. |
| `--deferred` | `data/memory/deferred_memories.jsonl` | Deferred input. |
| `--discarded` | `data/memory/discarded_memories.jsonl` | Discarded input. |
| `--decisions` | `data/memory/memory_selection_decisions.jsonl` | Decision input. |
| `--json-out` | `None` | Optional JSON metrics output path. |
| `--top-n` | `10` | Top tag/entity/reason count in report. |

## Endpoints Consumed

| Endpoint | Used by | Behavior |
| --- | --- | --- |
| `POST http://localhost:8082/v1/embeddings` | `memory_store.py`, `memory_service.py` | OpenAI-compatible embedding call. Disabled with `--disable-embeddings` or `--skip-embeddings`. |
| `ws://localhost:9000` | `memory_service.py` with `--listen-gateway-events` | Subscribes to `memory.*` and emits memory result events. |

## Emitted Events

Only `memory_service.py` emits gateway events, and only when the gateway bridge is enabled or handling memory requests.

| Event | When emitted |
| --- | --- |
| `memory.backfill_finished` | After `memory.backfill_requested`. |
| `memory.rebuild_fts_finished` | After `memory.rebuild_fts_requested`. |
| `memory.promote_finished` | After `memory.promote_requested`. |
| `memory.defer_finished` | After `memory.defer_requested`. |
| `memory.insert_finished` | After `memory.insert_requested`. |
| `memory.encoding_started` | Immediately before handling `memory.encoding_requested`. |
| `memory.encoding_finished` | Encoding request completed with `ok=true`. |
| `memory.encoding_failed` | Encoding request completed with `ok=false`. |
| `memory.service_error` | Gateway memory request failed during handling. |

## Subscribed Events

| Component | Pattern | Behavior |
| --- | --- | --- |
| `MemoryGatewayBridge` | `memory.*` | Handles request event types only; ignores events emitted by its own `gateway_source`. |

Offline pipeline tools do not subscribe to the runtime event bus. They read JSONL files from disk.
