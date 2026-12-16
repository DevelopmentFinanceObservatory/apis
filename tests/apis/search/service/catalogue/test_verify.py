"""Pins `python -m dfo_apis.search.service.catalogue.verify`: the exit status and outcome for a published build,
a pointer or build that does not load, a build of another graph release than the one served, no
release, a format root with nothing published, and no URI."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from dfo_apis.search.service.catalogue import verify
from dfo_apis.search.service.catalogue.artifact import BUILD_FILE, FORMAT_ROOT
from dfo_data_tools.platform.publication import POINTER_FILE, VERSIONS_PREFIX
from dfo_data_tools.platform.publication.uri import write_uri_bytes
from dfo_data_tools.release.format import Pointer, pointer_uri
from tests.apis.search.service.catalogue.support import publish_catalogue, sample_catalogue


@pytest.fixture(autouse=True)
def served_release(tmp_path, monkeypatch) -> Callable[[str], None]:
    """Points `GRAPH_RELEASE_URI` at a release root whose pointer names the sample build's
    release, and returns a function that points it at another release id."""
    root = (tmp_path / "releases").as_uri()
    monkeypatch.setenv("GRAPH_RELEASE_URI", root)

    def point(release_id: str) -> None:
        write_uri_bytes(pointer_uri(root), Pointer(release_id=release_id).to_json())

    point(sample_catalogue().inputs.coverage_build_id)
    return point


def _logged(capsys: pytest.CaptureFixture[str]) -> dict:
    (line,) = capsys.readouterr().out.splitlines()
    return json.loads(line)


def test_a_published_build_opens(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SEARCH_CATALOGUE_URI", tmp_path.as_uri())
    published = publish_catalogue(tmp_path.as_uri())

    assert verify.main() == verify.OPENED
    logged = _logged(capsys)
    assert logged["outcome"] == "opened"
    assert (logged["catalogue_version"], logged["key"]) == (
        published.catalogue_version,
        published.key,
    )
    assert logged["build_commit"] == published.inputs.build_commit
    assert logged["release_id"] == published.inputs.coverage_build_id


def _malformed_pointer(root: Path) -> None:
    (root / POINTER_FILE).write_text("{")


def _missing_build(root: Path) -> None:
    for build in (root / VERSIONS_PREFIX).iterdir():
        (build / BUILD_FILE).unlink()


def _unparsable_build(root: Path) -> None:
    for build in (root / VERSIONS_PREFIX).iterdir():
        (build / BUILD_FILE).write_text("{")


@pytest.mark.parametrize(
    "damage",
    [_malformed_pointer, _missing_build, _unparsable_build],
    ids=["malformed-pointer", "missing-build", "unparsable-build"],
)
def test_a_build_that_does_not_load_is_refused(
    tmp_path, monkeypatch, capsys, damage: Callable[[Path], None]
):
    monkeypatch.setenv("SEARCH_CATALOGUE_URI", tmp_path.as_uri())
    publish_catalogue(tmp_path.as_uri())
    damage(tmp_path / FORMAT_ROOT)

    assert verify.main() == verify.REFUSED
    logged = _logged(capsys)
    assert (logged["outcome"], logged["severity"]) == ("refused", "ERROR")
    assert logged["error"] == "CatalogueArtifactError"


def test_a_build_of_another_release_than_the_served_one_is_refused(
    tmp_path, monkeypatch, capsys, served_release
):
    """A build that loads but was built against an older release, as the format root holds when
    the deploy's own run failed after a release publish, does not pass."""
    monkeypatch.setenv("SEARCH_CATALOGUE_URI", tmp_path.as_uri())
    published = publish_catalogue(tmp_path.as_uri())
    served_release("release-newer")

    assert verify.main() == verify.RELEASE_MISMATCH
    logged = _logged(capsys)
    assert (logged["outcome"], logged["severity"]) == ("release_mismatch", "ERROR")
    assert (logged["coverage_build_id"], logged["release_id"]) == (
        published.inputs.coverage_build_id,
        "release-newer",
    )


@pytest.mark.parametrize(
    ("release_root", "reason"), [(None, "release_uri_missing"), ("empty", "no_release")]
)
def test_a_build_with_no_served_release_to_check_against_is_refused(
    tmp_path, monkeypatch, capsys, release_root: str | None, reason: str
):
    monkeypatch.setenv("SEARCH_CATALOGUE_URI", tmp_path.as_uri())
    publish_catalogue(tmp_path.as_uri())
    if release_root is None:
        monkeypatch.delenv("GRAPH_RELEASE_URI")
    else:
        monkeypatch.setenv("GRAPH_RELEASE_URI", (tmp_path / release_root).as_uri())

    assert verify.main() == verify.NO_RELEASE
    logged = _logged(capsys)
    assert (logged["outcome"], logged["severity"], logged["reason"]) == (
        "no_release",
        "ERROR",
        reason,
    )


def test_a_format_root_with_nothing_published_has_no_pointer(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SEARCH_CATALOGUE_URI", tmp_path.as_uri())

    assert verify.main() == verify.NO_POINTER
    assert _logged(capsys)["outcome"] == "no_pointer"


def test_no_uri_exits_without_reading(monkeypatch, capsys):
    monkeypatch.delenv("SEARCH_CATALOGUE_URI", raising=False)

    assert verify.main() == verify.NO_URI
    assert _logged(capsys)["outcome"] == "no_uri"
