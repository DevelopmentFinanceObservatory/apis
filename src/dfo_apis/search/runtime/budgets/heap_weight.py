"""Heap weight of an object graph, for a byte-bounded cache."""

from __future__ import annotations

import gc
import sys

import pyarrow as pa


def heap_bytes(root: object) -> int:
    """`sys.getsizeof` summed over every object reachable from `root` once, through
    `gc.get_referents`, apart from classes, which already exist without it. A record batch
    counts its Python object and its Arrow buffers (`nbytes`), and the walk does not descend
    into it."""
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
