"""
sense_store.py

Temporary sensory artifact storage for Zero.

Design rule:
    Sense stores preserve evidence.
    Central memory preserves meaning.

This module provides:
- SenseArtifact: metadata record for one stored sensory artifact
- SenseStore: generic byte/file artifact store with TTL + retention
- VisionSenseStore: convenience methods for frames and face crops
- AudioSenseStore: convenience methods for clips and utterances

Central memory should store artifact IDs/pointers, not raw bytes.
"""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import sqlite3
import threading
import uuid
from dataclasses import asdict, dataclass, field
from ..config import path as config_path
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_now_iso() -> str:
    return utc_now().isoformat()


def parse_iso_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except Exception:
        return None


def timestamp_slug(dt: datetime | None = None) -> str:
    dt = dt or utc_now()
    return dt.strftime("%Y%m%d_%H%M%S_%f")[:-3]


def safe_suffix(filename_or_suffix: str) -> str:
    value = filename_or_suffix.strip()
    if not value:
        return ".bin"
    if not value.startswith("."):
        value = "." + value
    return "".join(ch for ch in value if ch.isalnum() or ch in {".", "_", "-"})


def quote_ident(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


@dataclass(slots=True)
class SenseArtifact:
    artifact_id: str
    modality: str
    kind: str
    path: str
    created_at: str
    expires_at: str | None = None
    retain: bool = False
    referenced_by: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def snapshot(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SenseArtifact":
        return cls(
            artifact_id=str(data["artifact_id"]),
            modality=str(data["modality"]),
            kind=str(data["kind"]),
            path=str(data["path"]),
            created_at=str(data["created_at"]),
            expires_at=data.get("expires_at"),
            retain=bool(data.get("retain", False)),
            referenced_by=list(data.get("referenced_by") or []),
            metadata=dict(data.get("metadata") or {}),
        )


class SenseStore:
    """
    Generic local sensory artifact store.

    Files are written under:
        root/modality/YYYY/MM/DD/<artifact_id>.<suffix>

    Manifest is JSONL:
        root/manifest.jsonl

    A compact current index is also maintained:
        root/index.json
    """

    def __init__(
        self,
        root: str | Path = config_path("paths.sense_root"),
        *,
        modality: str,
        default_ttl_s: float = 600.0,
        manifest_name: str = "manifest.jsonl",
        index_name: str = "index.json",
        compaction_interval_s: float = 30.0,
        compaction_mutations: int = 256,
    ):
        self.root = Path(root)
        self.modality = modality
        self.default_ttl_s = default_ttl_s

        self.root.mkdir(parents=True, exist_ok=True)
        self.modality_dir.mkdir(parents=True, exist_ok=True)

        self.manifest_path = self.root / manifest_name
        self.index_path = self.root / index_name
        self.database_path = self.root / "index.sqlite3"
        self.compaction_interval_s = max(1.0, compaction_interval_s)
        self.compaction_mutations = max(1, compaction_mutations)
        self._lock = threading.RLock()
        self._mutation_generation = 0
        self._compacted_generation = 0
        self._closed = False
        self._compaction_event = threading.Event()
        self._db = sqlite3.connect(
            self.database_path,
            timeout=30.0,
            check_same_thread=False,
        )
        self._initialize_database()

        self.index: dict[str, SenseArtifact] = {}
        self.load_index()
        self._compactor = threading.Thread(
            target=self._compaction_loop,
            name=f"sense-index-{self.modality}",
            daemon=True,
        )
        self._compactor.start()

    @property
    def modality_dir(self) -> Path:
        return self.root / self.modality

    def put_bytes(
        self,
        data: bytes,
        *,
        kind: str,
        suffix: str = ".bin",
        ttl_s: float | None = None,
        metadata: dict[str, Any] | None = None,
        artifact_id: str | None = None,
        retain: bool = False,
    ) -> SenseArtifact:
        now = utc_now()
        ttl = self.default_ttl_s if ttl_s is None else ttl_s

        artifact_id = artifact_id or self._new_artifact_id(kind, now)
        suffix = safe_suffix(suffix)

        path = self._artifact_path(artifact_id, suffix, now)
        path.parent.mkdir(parents=True, exist_ok=True)

        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        self._fsync_directory(path.parent)

        expires_at = None
        if ttl is not None and ttl > 0 and not retain:
            expires_at = (now + timedelta(seconds=ttl)).isoformat()

        artifact = SenseArtifact(
            artifact_id=artifact_id,
            modality=self.modality,
            kind=kind,
            path=str(path),
            created_at=now.isoformat(),
            expires_at=expires_at,
            retain=retain,
            referenced_by=[],
            metadata=metadata or {},
        )

        self._commit_artifact(artifact, action="put")
        return artifact

    def put_file(
        self,
        source_path: str | Path,
        *,
        kind: str,
        suffix: str | None = None,
        ttl_s: float | None = None,
        metadata: dict[str, Any] | None = None,
        artifact_id: str | None = None,
        retain: bool = False,
        move: bool = False,
    ) -> SenseArtifact:
        source = Path(source_path)
        if not source.exists():
            raise FileNotFoundError(source)

        now = utc_now()
        artifact_id = artifact_id or self._new_artifact_id(kind, now)
        suffix = safe_suffix(suffix or source.suffix or ".bin")

        dest = self._artifact_path(artifact_id, suffix, now)
        dest.parent.mkdir(parents=True, exist_ok=True)

        if move:
            shutil.move(str(source), str(dest))
        else:
            shutil.copy2(source, dest)
        with dest.open("rb") as f:
            os.fsync(f.fileno())
        self._fsync_directory(dest.parent)

        ttl = self.default_ttl_s if ttl_s is None else ttl_s
        expires_at = None
        if ttl is not None and ttl > 0 and not retain:
            expires_at = (now + timedelta(seconds=ttl)).isoformat()

        artifact = SenseArtifact(
            artifact_id=artifact_id,
            modality=self.modality,
            kind=kind,
            path=str(dest),
            created_at=now.isoformat(),
            expires_at=expires_at,
            retain=retain,
            referenced_by=[],
            metadata=metadata or {},
        )

        self._commit_artifact(artifact, action="put")
        return artifact

    def get(self, artifact_id: str) -> SenseArtifact | None:
        return self.index.get(artifact_id)

    def get_bytes(self, artifact_id: str) -> bytes | None:
        artifact = self.get(artifact_id)
        if artifact is None:
            return None
        path = Path(artifact.path)
        if not path.exists():
            return None
        return path.read_bytes()

    def mark_retained(
        self,
        artifact_id: str,
        *,
        reference_id: str | None = None,
    ) -> SenseArtifact | None:
        artifact = self.index.get(artifact_id)
        if artifact is None:
            return None

        artifact.retain = True
        artifact.expires_at = None

        if reference_id and reference_id not in artifact.referenced_by:
            artifact.referenced_by.append(reference_id)

        self._commit_artifact(artifact, action="retain")
        return artifact

    def release_reference(
        self,
        artifact_id: str,
        *,
        reference_id: str,
        ttl_s: float | None = None,
    ) -> SenseArtifact | None:
        artifact = self.index.get(artifact_id)
        if artifact is None:
            return None

        artifact.referenced_by = [
            ref for ref in artifact.referenced_by if ref != reference_id
        ]

        if not artifact.referenced_by:
            artifact.retain = False
            ttl = self.default_ttl_s if ttl_s is None else ttl_s
            if ttl is not None and ttl > 0:
                artifact.expires_at = (utc_now() + timedelta(seconds=ttl)).isoformat()

        self._commit_artifact(artifact, action="release")
        return artifact

    def query_recent(
        self,
        *,
        seconds: float = 600.0,
        kind: str | None = None,
        limit: int | None = None,
    ) -> list[SenseArtifact]:
        cutoff = utc_now() - timedelta(seconds=seconds)
        results: list[SenseArtifact] = []

        for artifact in self.index.values():
            if kind is not None and artifact.kind != kind:
                continue

            created_at = parse_iso_datetime(artifact.created_at)
            if created_at is None or created_at < cutoff:
                continue

            results.append(artifact)

        results.sort(key=lambda a: a.created_at, reverse=True)

        if limit is not None:
            results = results[:limit]

        return results

    def cleanup_expired(self) -> int:
        now = utc_now()
        deleted = 0

        for artifact_id, artifact in list(self.index.items()):
            if artifact.retain or artifact.referenced_by:
                continue

            expires_at = parse_iso_datetime(artifact.expires_at)
            if expires_at is None or expires_at > now:
                continue

            path = Path(artifact.path)
            try:
                if path.exists():
                    path.unlink()
            except Exception as exc:
                print(f"[sense_store] failed to delete {path}: {exc!r}")
                continue

            with self._lock:
                self.index.pop(artifact_id, None)
                with self._db:
                    self._db.execute(
                        "DELETE FROM artifacts WHERE artifact_id = ?",
                        (artifact_id,),
                    )
                self._record_mutation_locked()
            self._append_manifest(artifact, action="delete")
            deleted += 1

        return deleted

    def load_index(self) -> None:
        loaded: dict[str, SenseArtifact] = {}
        with self._lock:
            rows = self._db.execute(
                "SELECT artifact_id, snapshot FROM artifacts WHERE modality = ?",
                (self.modality,),
            ).fetchall()
        for artifact_id, snapshot in rows:
            try:
                artifact = SenseArtifact.from_dict(json.loads(snapshot))
            except Exception:
                continue
            loaded[str(artifact_id)] = artifact
        self.index = loaded

    def save_index(self) -> None:
        with self._lock:
            generation = self._mutation_generation
            rows = self._db.execute(
                "SELECT artifact_id, snapshot FROM artifacts"
            ).fetchall()
        artifacts: dict[str, Any] = {}
        for artifact_id, snapshot in rows:
            try:
                artifacts[str(artifact_id)] = json.loads(snapshot)
            except Exception:
                continue
        data = {
            "artifacts": artifacts,
            "updated_at": utc_now_iso(),
        }
        tmp = self.index_path.with_name(
            f"{self.index_path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
        )
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.index_path)
        self._fsync_directory(self.root)
        with self._lock:
            self._compacted_generation = max(
                self._compacted_generation, generation
            )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._compaction_event.set()
        self._compactor.join(timeout=max(2.0, self.compaction_interval_s + 1.0))
        with self._lock:
            dirty = self._mutation_generation > self._compacted_generation
        if dirty:
            self.save_index()
        with self._lock:
            self._db.close()

    def _initialize_database(self) -> None:
        with self._lock:
            self._db.execute("PRAGMA busy_timeout=30000")
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA synchronous=FULL")
            self._db.execute(
                """
                CREATE TABLE IF NOT EXISTS artifacts (
                    artifact_id TEXT PRIMARY KEY,
                    modality TEXT NOT NULL,
                    snapshot TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    retain INTEGER DEFAULT 0,
                    expires_at TEXT,
                    retention_status TEXT,
                    retention_reason TEXT,
                    referenced_by_json TEXT
                )
                """
            )
            self._ensure_column("artifacts", "retain", "INTEGER DEFAULT 0")
            self._ensure_column("artifacts", "expires_at", "TEXT")
            self._ensure_column("artifacts", "retention_status", "TEXT")
            self._ensure_column("artifacts", "retention_reason", "TEXT")
            self._ensure_column("artifacts", "referenced_by_json", "TEXT")
            count = int(
                self._db.execute("SELECT COUNT(*) FROM artifacts").fetchone()[0]
            )
            if count or not self.index_path.exists():
                return
            try:
                data = json.loads(self.index_path.read_text(encoding="utf-8"))
            except Exception:
                return
            artifacts = data.get("artifacts", {}) if isinstance(data, dict) else {}
            with self._db:
                for artifact_id, snapshot in artifacts.items():
                    if not isinstance(snapshot, dict):
                        continue
                    modality = snapshot.get("modality")
                    if not modality:
                        continue
                    self._db.execute(
                        """
                        INSERT OR IGNORE INTO artifacts
                            (artifact_id, modality, snapshot, updated_at)
                        VALUES (?, ?, ?, ?)
                        """,
                        (
                            str(artifact_id),
                            str(modality),
                            json.dumps(
                                snapshot,
                                ensure_ascii=False,
                                separators=(",", ":"),
                            ),
                            utc_now_iso(),
                        ),
                    )

    def _ensure_column(self, table: str, column: str, declaration: str) -> None:
        columns = {
            str(row[1])
            for row in self._db.execute(f"PRAGMA table_info({quote_ident(table)})")
        }
        if column not in columns:
            self._db.execute(
                f"ALTER TABLE {quote_ident(table)} ADD COLUMN {quote_ident(column)} {declaration}"
            )

    def _commit_artifact(
        self,
        artifact: SenseArtifact,
        *,
        action: str,
    ) -> None:
        snapshot = artifact.snapshot()
        encoded = json.dumps(
            snapshot, ensure_ascii=False, separators=(",", ":")
        )
        with self._lock:
            self.index[artifact.artifact_id] = artifact
            with self._db:
                retained = 1 if artifact.retain else 0
                references_json = json.dumps(
                    sorted(set(artifact.referenced_by)),
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                self._db.execute(
                    """
                    INSERT INTO artifacts
                        (
                            artifact_id, modality, snapshot, updated_at,
                            retain, expires_at, retention_status,
                            retention_reason, referenced_by_json
                        )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(artifact_id) DO UPDATE SET
                        modality = excluded.modality,
                        snapshot = excluded.snapshot,
                        updated_at = excluded.updated_at,
                        retain = excluded.retain,
                        expires_at = excluded.expires_at,
                        retention_status = excluded.retention_status,
                        retention_reason = excluded.retention_reason,
                        referenced_by_json = excluded.referenced_by_json
                    """,
                    (
                        artifact.artifact_id,
                        artifact.modality,
                        encoded,
                        utc_now_iso(),
                        retained,
                        artifact.expires_at,
                        "retained" if artifact.retain else None,
                        "sense_store" if artifact.retain else None,
                        references_json,
                    ),
                )
            self._record_mutation_locked()
        self._append_manifest(artifact, action=action)

    def _record_mutation_locked(self) -> None:
        self._mutation_generation += 1
        if (
            self._mutation_generation - self._compacted_generation
            >= self.compaction_mutations
        ):
            self._compaction_event.set()

    def _compaction_loop(self) -> None:
        while True:
            self._compaction_event.wait(self.compaction_interval_s)
            self._compaction_event.clear()
            with self._lock:
                if self._closed:
                    return
                dirty = self._mutation_generation > self._compacted_generation
            if not dirty:
                continue
            try:
                self.save_index()
            except Exception as exc:
                print(f"[sense_store] failed to compact index: {exc!r}")

    @staticmethod
    def _fsync_directory(path: Path) -> None:
        try:
            fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        except OSError:
            return
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def _new_artifact_id(self, kind: str, now: datetime) -> str:
        safe_kind = "".join(ch for ch in kind if ch.isalnum() or ch in {"_", "-"}).strip("_")
        safe_kind = safe_kind or "artifact"
        return f"{self.modality}_{safe_kind}_{timestamp_slug(now)}_{uuid.uuid4().hex[:8]}"

    def _artifact_path(self, artifact_id: str, suffix: str, now: datetime) -> Path:
        return (
            self.modality_dir
            / now.strftime("%Y")
            / now.strftime("%m")
            / now.strftime("%d")
            / f"{artifact_id}{suffix}"
        )

    def _append_manifest(
        self,
        artifact: SenseArtifact,
        *,
        action: str = "put",
    ) -> None:
        record = {
            "manifest_at": utc_now_iso(),
            "action": action,
            "artifact": artifact.snapshot(),
        }

        encoded = (
            json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        ).encode("utf-8")
        fd = os.open(
            self.manifest_path,
            os.O_WRONLY | os.O_CREAT | os.O_APPEND,
            0o664,
        )
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            os.write(fd, encoded)
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)


class VisionSenseStore(SenseStore):
    def __init__(
        self,
        root: str | Path = config_path("paths.sense_root"),
        *,
        default_ttl_s: float = 300.0,
    ):
        super().__init__(
            root,
            modality="vision",
            default_ttl_s=default_ttl_s,
        )

    def put_frame_jpeg(
        self,
        jpeg: bytes,
        *,
        frame_id: str | None = None,
        camera_id: str | None = None,
        width: int | None = None,
        height: int | None = None,
        timestamp: float | None = None,
        ttl_s: float | None = None,
        metadata: dict[str, Any] | None = None,
        retain: bool = False,
    ) -> SenseArtifact:
        meta = dict(metadata or {})
        meta.update({
            "frame_id": frame_id,
            "camera_id": camera_id,
            "width": width,
            "height": height,
            "timestamp": timestamp,
        })

        return self.put_bytes(
            jpeg,
            kind="frame",
            suffix=".jpg",
            ttl_s=ttl_s,
            metadata={k: v for k, v in meta.items() if v is not None},
            retain=retain,
        )

    def put_face_crop_jpeg(
        self,
        jpeg: bytes,
        *,
        track_id: str | None = None,
        frame_id: str | None = None,
        camera_id: str | None = None,
        bbox: list[float] | tuple[float, ...] | None = None,
        recognized_id: str | None = None,
        recognized_name: str | None = None,
        gaze_at_camera: bool | None = None,
        gaze_confidence: float | None = None,
        ttl_s: float | None = None,
        metadata: dict[str, Any] | None = None,
        retain: bool = False,
    ) -> SenseArtifact:
        meta = dict(metadata or {})
        meta.update({
            "track_id": track_id,
            "frame_id": frame_id,
            "camera_id": camera_id,
            "bbox": list(bbox) if bbox is not None else None,
            "recognized_id": recognized_id,
            "recognized_name": recognized_name,
            "gaze_at_camera": gaze_at_camera,
            "gaze_confidence": gaze_confidence,
        })

        return self.put_bytes(
            jpeg,
            kind="face_crop",
            suffix=".jpg",
            ttl_s=ttl_s,
            metadata={k: v for k, v in meta.items() if v is not None},
            retain=retain,
        )


class AudioSenseStore(SenseStore):
    def __init__(
        self,
        root: str | Path = config_path("paths.sense_root"),
        *,
        default_ttl_s: float = 600.0,
    ):
        super().__init__(
            root,
            modality="audio",
            default_ttl_s=default_ttl_s,
        )

    def put_wav_clip(
        self,
        wav_bytes: bytes,
        *,
        utterance_id: str | None = None,
        request_id: str | None = None,
        text: str | None = None,
        audio_start: float | None = None,
        audio_end: float | None = None,
        duration: float | None = None,
        sample_rate: int | None = None,
        speaker_track_id: str | None = None,
        speaker_recognized_id: str | None = None,
        speaker_recognized_name: str | None = None,
        ttl_s: float | None = None,
        metadata: dict[str, Any] | None = None,
        retain: bool = False,
    ) -> SenseArtifact:
        meta = dict(metadata or {})
        meta.update({
            "utterance_id": utterance_id,
            "request_id": request_id,
            "text": text,
            "audio_start": audio_start,
            "audio_end": audio_end,
            "duration": duration,
            "sample_rate": sample_rate,
            "speaker_track_id": speaker_track_id,
            "speaker_recognized_id": speaker_recognized_id,
            "speaker_recognized_name": speaker_recognized_name,
        })

        return self.put_bytes(
            wav_bytes,
            kind="utterance_wav",
            suffix=".wav",
            ttl_s=ttl_s,
            metadata={k: v for k, v in meta.items() if v is not None},
            retain=retain,
        )

    def put_transcript(
        self,
        text: str,
        *,
        utterance_id: str | None = None,
        request_id: str | None = None,
        audio_artifact_id: str | None = None,
        ttl_s: float | None = None,
        metadata: dict[str, Any] | None = None,
        retain: bool = False,
    ) -> SenseArtifact:
        meta = dict(metadata or {})
        meta.update({
            "utterance_id": utterance_id,
            "request_id": request_id,
            "audio_artifact_id": audio_artifact_id,
        })

        return self.put_bytes(
            text.encode("utf-8"),
            kind="transcript",
            suffix=".txt",
            ttl_s=ttl_s,
            metadata={k: v for k, v in meta.items() if v is not None},
            retain=retain,
        )
