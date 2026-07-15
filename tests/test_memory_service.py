import asyncio
import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from zero.core.event_types import MEMORY_ENCODING_REQUESTED
from zero.core.gateway import event_allowed_from_external
from zero.memory.memory_models import RunEncodingPassRequest
from zero.memory.memory_service import (
    MemoryServiceConfig,
    MemoryServiceState,
    create_app,
)


def make_config(tmp_path, **overrides):
    memory_root = tmp_path / "memory"
    sense_db = tmp_path / "senses" / "index.sqlite3"
    config = MemoryServiceConfig(
        db_path=memory_root / "memory.sqlite3",
        disable_embeddings=True,
        embed_url=None,
        events_path=tmp_path / "logs" / "events.jsonl",
        episodes_path=tmp_path / "logs" / "episodes.jsonl",
        memory_candidates_path=memory_root / "memory_candidates.jsonl",
        selected_path=memory_root / "selected_memories.jsonl",
        deferred_path=memory_root / "deferred_memories.jsonl",
        discarded_path=memory_root / "discarded_memories.jsonl",
        decisions_path=memory_root / "memory_selection_decisions.jsonl",
        vision_sense_db=sense_db,
        audio_sense_db=sense_db,
        memory_root=memory_root,
    )
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


def test_health_stats_manual_insert_and_inspect(tmp_path):
    app = create_app(make_config(tmp_path))
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["ok"] is True
        assert health["service"] == "memory"

        inserted = client.post(
            "/memories",
            json={
                "summary": "Manual test memory from API.",
                "tags": ["test"],
                "status": "deferred",
                "entities": [
                    {
                        "entity_id": "person:gustavo",
                        "entity_type": "person",
                        "display_name": "Gustavo",
                        "confidence": 1.0,
                    }
                ],
            },
        )
        assert inserted.status_code == 200
        body = inserted.json()
        memory_id = body["memory_id"]
        assert memory_id.startswith("mem_manual_")

        inspected = client.get(
            f"/memories/{memory_id}",
            params={"include_raw": True},
        ).json()
        assert inspected["memory"]["status"] == "deferred"
        assert set(inspected["tags"]) >= {"manual", "external_insert", "test"}
        assert inspected["raw"]["manual"] is True
        assert inspected["raw"]["source"] == "manual"
        assert inspected["embedding"]["has_embedding"] is False
        assert "embedding" not in inspected["embedding"]

        stats = client.get("/stats").json()
        assert stats["memories"]["total"] == 1
        assert stats["memories"]["deferred"] == 1


def test_search_prompt_promote_defer_and_access(tmp_path):
    config = make_config(tmp_path, disable_embeddings=False, embed_url="http://127.0.0.1:9/v1/embeddings")
    app = create_app(config)
    with TestClient(app) as client:
        memory_id = client.post(
            "/memories",
            json={"summary": "The blue door was closed.", "tags": ["door"]},
        ).json()["memory_id"]

        empty_search = client.post(
            "/search",
            json={"query": "", "top_k": 10, "record_access": False},
        )
        assert empty_search.status_code == 200
        assert empty_search.json()["count"] == 1

        prompt_search = client.post(
            "/search",
            json={
                "query": "door",
                "top_k": 5,
                "prompt_format": True,
                "max_prompt_chars": 1200,
                "record_access": False,
            },
        ).json()
        assert prompt_search["ok"] is True
        assert "Relevant memories:" in prompt_search["prompt"]

        deferred = client.post(f"/memories/{memory_id}/defer").json()
        assert deferred["deferred"] is True
        promoted = client.post(f"/memories/{memory_id}/promote").json()
        assert promoted["promoted"] is True

        access = client.post(
            f"/memories/{memory_id}/access",
            json={"query": "door", "score": 0.77},
        )
        assert access.status_code == 200
        inspected = client.get(f"/memories/{memory_id}").json()
        assert inspected["access"]["access_count"] >= 1
        assert inspected["access"]["last_query"] == "door"


def test_import_endpoint_disabled_and_restricted(tmp_path):
    app = create_app(make_config(tmp_path))
    with TestClient(app) as client:
        disabled = client.post("/maintenance/import_selector_outputs", json={})
        assert disabled.status_code == 403

    app = create_app(make_config(tmp_path, allow_import_endpoint=True))
    with TestClient(app) as client:
        restricted = client.post(
            "/maintenance/import_selector_outputs",
            json={"selected_path": "/tmp/selected.jsonl"},
        )
        assert restricted.status_code == 403


def test_encoding_lock_and_stage_report(tmp_path, monkeypatch):
    async def run_lock_check():
        state = MemoryServiceState(make_config(tmp_path))
        await state.encoding_lock.acquire()
        try:
            result = await state.run_encoding_pass(RunEncodingPassRequest())
        finally:
            state.encoding_lock.release()
            state.close()
        assert result == {"ok": False, "error": "encoding_pass_already_running"}

    asyncio.run(run_lock_check())

    async def run_stage_report():
        state = MemoryServiceState(make_config(tmp_path))

        async def fake_run_stage(name, func, result_key=None):
            return {"ok": True, result_key or "result": {"stage": name}}

        monkeypatch.setattr(state, "_run_stage", fake_run_stage)
        result = await state.run_encoding_pass(
            RunEncodingPassRequest(reason="test", skip_artifact_cleanup=True)
        )
        state.close()
        return result

    result = asyncio.run(run_stage_report())
    assert result["ok"] is True
    assert result["stages"]["episode_builder"]["episodes"] == {"stage": "episode_builder"}
    assert result["stages"]["artifact_cleanup"]["skipped"] is True
    promotion_stage = result["stages"]["memory_promotion_forgetting"]
    assert promotion_stage["ok"] is True
    assert promotion_stage["skipped"] is True
    assert promotion_stage["reason"] == "not_implemented"


def test_gateway_allows_memory_events():
    assert MEMORY_ENCODING_REQUESTED == "memory.encoding_requested"
    assert event_allowed_from_external(MEMORY_ENCODING_REQUESTED)


def test_import_selector_outputs_counts_unchanged_memories(tmp_path):
    from zero.memory.memory_store import MemoryStore
    import json

    selected = tmp_path / "selected.jsonl"
    deferred = tmp_path / "deferred.jsonl"
    decisions = tmp_path / "decisions.jsonl"
    memory = {
        "memory_id": "mem_test_1",
        "summary": "A stable memory.",
        "tags": ["stable"],
        "entities": [],
        "claim_candidates": [],
    }
    selected.write_text(json.dumps(memory) + "\n", encoding="utf-8")
    deferred.write_text("", encoding="utf-8")
    decisions.write_text("", encoding="utf-8")

    store = MemoryStore(tmp_path / "memory.sqlite3")
    try:
        first = store.import_selector_outputs(
            selected_path=selected,
            deferred_path=deferred,
            decisions_path=decisions,
            skip_embeddings=True,
        ).snapshot()
        second = store.import_selector_outputs(
            selected_path=selected,
            deferred_path=deferred,
            decisions_path=decisions,
            skip_embeddings=True,
        ).snapshot()

        assert first["memory_inserted"] == 1
        assert second["memory_unchanged"] == 1
        assert second["memory_inserted"] == 0
        assert second["memory_updated"] == 0
    finally:
        store.close()


def test_encoding_pass_skips_unchanged_checkpointed_stages(tmp_path, monkeypatch):
    async def run_check():
        state = MemoryServiceState(make_config(tmp_path))
        calls = []

        async def fake_run_stage(name, func, result_key=None):
            calls.append(name)
            return {"ok": True, result_key or "result": {"stage": name}}

        monkeypatch.setattr(state, "_run_stage", fake_run_stage)
        first = await state.run_encoding_pass(
            RunEncodingPassRequest(reason="first", skip_artifact_cleanup=True)
        )
        first_calls = list(calls)
        second = await state.run_encoding_pass(
            RunEncodingPassRequest(reason="second", skip_artifact_cleanup=True)
        )
        state.close()
        return first, first_calls, second, calls

    first, first_calls, second, calls = asyncio.run(run_check())
    assert first["ok"] is True
    assert first_calls == [
        "episode_builder",
        "episode_consolidator",
        "memory_selector",
        "memory_store_import",
        "artifact_retention_sync",
    ]
    assert calls == first_calls
    assert second["stages"]["episode_builder"]["skipped"] is True
    assert second["stages"]["episode_builder"]["skip_reason"] == "input_signature_unchanged"


def test_pipeline_status_includes_stage_states(tmp_path, monkeypatch):
    async def run_seed():
        state = MemoryServiceState(make_config(tmp_path))

        async def fake_run_stage(name, func, result_key=None):
            return {"ok": True, result_key or "result": {"stage": name}}

        monkeypatch.setattr(state, "_run_stage", fake_run_stage)
        await state.run_encoding_pass(
            RunEncodingPassRequest(reason="seed", skip_artifact_cleanup=True)
        )
        state.close()

    asyncio.run(run_seed())

    app = create_app(make_config(tmp_path))
    with TestClient(app) as client:
        status = client.get("/maintenance/pipeline_status").json()
        assert "stage_states" in status
        assert "episode_builder" in status["stage_states"]
