"""Heap weight of an object graph, for a byte-bounded cache."""

from __future__ import annotations

import gc
import sys

import pyarrow as pa


def heap_bytes(root: object) -> int:
    """`sys.getsizeof` over every object reachable from `root`, classes excluded. A record batch
    counts its Arrow buffers (`nbytes`).
    """
    seen: set[int] = set()
    pending: list[object] = [root]
    size = 0
    while pending:
        obj = pending.pop()
        if id(obj) in seen or isinstance(obj, type):
            continue
        seen.add(id(obj))
        size += sys.getsizeof(obj)
        if isinstance(obj, pa.RecordBatch):
            size += obj.nbytes
        else:
            pending.extend(gc.get_referents(obj))
    return size
