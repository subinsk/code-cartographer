"""Chunk <-> flat-metadata serialization for stores that only accept scalar
metadata values (Chroma). `heading_path` is JSON-encoded; everything else maps
to str/int. Round-trips losslessly so a Hit can rebuild a full Chunk."""

from __future__ import annotations

import json

from src.common.types import Chunk


def chunk_to_metadata(chunk: Chunk) -> dict:
    return {
        "id": chunk.id,
        "file": chunk.file,
        "start_line": chunk.start_line,
        "end_line": chunk.end_line,
        "language": chunk.language,
        "symbol_name": chunk.symbol_name or "",
        "symbol_kind": chunk.symbol_kind or "",
        "parent_symbol": chunk.parent_symbol or "",
        "blob_hash": chunk.blob_hash,
        "heading_path": json.dumps(chunk.heading_path),
    }


def metadata_to_chunk(meta: dict, text: str) -> Chunk:
    return Chunk(
        file=meta["file"],
        start_line=int(meta["start_line"]),
        end_line=int(meta["end_line"]),
        language=meta["language"],
        text=text,
        blob_hash=meta.get("blob_hash", ""),
        symbol_name=meta.get("symbol_name") or None,
        symbol_kind=meta.get("symbol_kind") or None,
        parent_symbol=meta.get("parent_symbol") or None,
        heading_path=json.loads(meta.get("heading_path", "[]")),
        id=meta.get("id", ""),
    )
