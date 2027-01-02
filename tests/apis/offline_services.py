import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import dfo_data_tools.indexes.origin_catalogue.serving.service as catalogue_service_module
from dfo_data_tools.indexes.binding.release import URI_ENV_VAR, bound_served_release
from dfo_data_tools.release.serving.service import get_release_service, reset_release_service
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import fake_catalogue_service
from tests.data_tools.release.support import build_session_release

SDMX_BASE_URL = "https://datacommons.one.org/core/api"

STARTUP_ENV = {
    "DFO_PUBLIC_SITE_URL": "https://site.example",
    "DATASETS_GRAPH_BASE_URL": SDMX_BASE_URL,
    "DATASETSSDMX_BASE_URL": SDMX_BASE_URL,
    "DATASETS_ARTIFACT_BUCKET_WORKING": "working-bucket",
    "DATASETS_ARTIFACT_BUCKET_PINNED": "pinned-bucket",
}


@contextmanager
def offline_services() -> Iterator[None]:
    for name, value in STARTUP_ENV.items():
        os.environ.setdefault(name, value)
    release_dir = Path(tempfile.mkdtemp(prefix="test-graph-release-"))
    os.environ[URI_ENV_VAR] = (release_dir / "releases").as_uri()
    try:
        build_session_release(os.environ[URI_ENV_VAR])
        with (
            catalogue_service_module.singleton.poisoned_for_test(fake_catalogue_service()),
            bound_served_release(get_release_service()),
        ):
            yield
    finally:
        reset_release_service()
        shutil.rmtree(release_dir, ignore_errors=True)
