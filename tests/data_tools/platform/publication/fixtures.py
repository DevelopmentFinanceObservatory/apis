from __future__ import annotations

from collections.abc import Iterator

import pytest

from dfo_data_tools.platform.publication import uri
from tests.data_tools.platform.publication.support import BUCKET, FakeStorageClient, StoredObject


@pytest.fixture
def gs_bucket(monkeypatch) -> Iterator[dict[str, StoredObject]]:
    """Replaces `google.cloud.storage.Client` with an in-memory bucket and drops the cached client
    before and after. Yields the object store, for tests that simulate a concurrent write or
    delete.
    """
    buckets: dict[str, dict[str, StoredObject]] = {}
    monkeypatch.setattr("google.cloud.storage.Client", lambda: FakeStorageClient(buckets))
    uri._build_client.cache_clear()
    yield buckets.setdefault(BUCKET, {})
    uri._build_client.cache_clear()
