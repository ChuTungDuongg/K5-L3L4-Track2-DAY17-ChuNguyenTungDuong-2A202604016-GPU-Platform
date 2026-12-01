"""Section 2 · stage 5b · how parcels are split across worker processes.  YOU EDIT THIS FILE.

Each worker process receives the full list of parcel IDs and keeps the parcels
assigned to its rank. Use the full parcel ID to spread load from busy depots
and a stable hash so every process agrees on the assignment.
"""
from __future__ import annotations

import hashlib


def shard_key(parcel_id: str) -> str:
    return parcel_id


def shard_of(key: str, n: int) -> int:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest, "big") % n
