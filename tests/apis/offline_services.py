"""Serve the test catalogue and release outside pytest."""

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

# What the surfaces read at construction and startup. The doubles stand in for every service
# these name. `offline_services()` sets them, and a test that enters the app's lifespan sets
# them too.
STARTUP_ENV = {
    "DFO_PUBLIC_SITE_URL": "https://site.example",
    "DATASETS_GRAPH_BASE_URL": SDMX_BASE_URL,
    "DATASETSSDMX_BASE_URL": SDMX_BASE_URL,
    "DATASETS_ARTIFACT_BUCKET_WORKING": "working-bucket",
    "DATASETS_ARTIFACT_BUCKET_PINNED": "pinned-bucket",
}


@contextmanager
def offline_services() -> Iterator[None]:
    """Do for a process outside pytest what `tests/conftest.py` does for the test suite: set
    `STARTUP_ENV` where unset, install the fake origin catalogue service, publish the suite's
    graph release (`build_session_release`) to a temporary `GRAPH_RELEASE_URI`, and bind the
    release the process's release service serves, which every surface reads."""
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
