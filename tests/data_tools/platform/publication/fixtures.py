"""The `gs_bucket` fixture over the fake GCS client in `tests.data_tools.platform.publication.support`."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from dfo_data_tools.platform.publication import uri
from tests.data_tools.platform.publication.support import BUCKET, FakeStorageClient, StoredObject


@pytest.fixture
def gs_bucket(monkeypatch) -> Iterator[dict[str, StoredObject]]:
    """Monkeypatches `google.cloud.storage.Client` so the client
    `dfo_data_tools.platform.publication.uri` builds for its `gs://` helpers reads and
    writes an in-memory bucket, real `NotFound`/`PreconditionFailed`
    exceptions included. The module's cached client is dropped before and
    after, so no test reads another's bucket. Yields `BUCKET`'s own object
    store, keyed by object name, for a test that needs to inspect or mutate
    it directly (simulating a concurrent write or delete).
    """
    buckets: dict[str, dict[str, StoredObject]] = {}
    monkeypatch.setattr("google.cloud.storage.Client", lambda: FakeStorageClient(buckets))
    uri._build_client.cache_clear()
    yield buckets.setdefault(BUCKET, {})
    uri._build_client.cache_clear()
