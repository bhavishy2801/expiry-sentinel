"""Small storage helpers for hive-partitioned parquet and manifest bookkeeping."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl

_MANIFEST_LOCK = threading.Lock()


def _replace_with_retry(tmp_name: str, path: Path, *, attempts: int = 8) -> None:
    """Windows-tolerant replacement; antivirus/indexers can transiently lock destination files."""

    last_error: OSError | None = None
    for attempt in range(attempts):
        try:
            os.replace(tmp_name, path)
            return
        except PermissionError as exc:
            last_error = exc
            time.sleep(0.1 * (attempt + 1))
    if last_error is not None:
        raise last_error


def sha256_text_crlf(path: Path) -> str:
    """Hash a text file as if it had Windows line endings.

    The protocol was frozen from a Windows checkout, so its recorded hash covers CRLF bytes. Git stores LF.
    Normalizing makes the same text match the recorded hash on every platform.
    """

    data = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name, dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True, default=str)
            fh.write("\n")
        _replace_with_retry(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def hive_path(root: Path, partitions: dict[str, str | int], filename: str = "part.parquet") -> Path:
    path = root
    for key, value in partitions.items():
        path /= f"{key}={value}"
    return path / filename


def write_parquet_partition(
    df: pl.DataFrame,
    root: Path,
    partitions: dict[str, str | int],
    filename: str = "part.parquet",
) -> Path:
    """Write one immutable partition, replacing it atomically enough for local rebuilds."""

    path = hive_path(root, partitions, filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.parquet")
    df.write_parquet(tmp, compression="zstd")
    _replace_with_retry(str(tmp), path)
    return path


def load_manifest(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"schema_version": 1, "artifacts": []}
    return json.loads(path.read_text(encoding="utf-8"))


def record_manifest(
    manifest_path: Path,
    *,
    path: Path,
    source_url: str,
    row_count: int,
    artifact_type: str,
) -> None:
    """Append or replace a manifest entry for a generated artifact."""

    digest = sha256_file(path) if path.exists() and path.is_file() else None
    base = manifest_path.parent
    rel = path.relative_to(base).as_posix() if path.is_relative_to(base) else path.name
    with _MANIFEST_LOCK:
        manifest = load_manifest(manifest_path)
        artifacts = manifest.setdefault("artifacts", [])
        artifacts[:] = [a for a in artifacts if a.get("path") != rel]
        artifacts.append(
            {
                "path": rel,
                "source_url": source_url,
                "fetched_or_built_at": datetime.now(UTC).isoformat(),
                "row_count": row_count,
                "artifact_type": artifact_type,
                "sha256": digest,
            }
        )
        atomic_write_json(manifest_path, manifest)
