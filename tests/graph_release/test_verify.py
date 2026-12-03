"""Pins `python -m graph_release.verify`: the exit status and outcome for a release that opens
with its views, one whose views do not build, a format with no pointer, no URI, and a release
built from another builder code hash or declarations hash than the image's."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from graph_release import job, verify
from graph_release.declarations import WITHHOLD_DATASETS_ENV
from graph_release.format import Manifest
from tests.graph_release.support import build_test_release, build_view_release, sample_tables

_SETTINGS = {
    "release_uri": "file:///releases",
    "spanner_project": "p",
    "spanner_instance": "i",
    "spanner_database": "d",
    "datacommons_service": "projects/p/locations/l/services/s",
    "graph_base_url": "http://graph.invalid/core/api",
    "sdmx_base_url": "http://graph.invalid/core/api",
}


def _build_declarations_hash(withhold: str = "") -> str:
    """The declarations hash the build job records under the withhold setting `withhold`."""
    settings = job.JobSettings(**_SETTINGS, withhold_datasets=withhold)
    return job.release_declarations(settings).declarations_hash()


def _image_release(root: str, **options: object) -> Manifest:
    """A release whose views build, built from this image's inputs with nothing withheld."""
    return build_view_release(
        root,
        builder_code_hash=job.builder_code_hash(),
        declarations_hash=_build_declarations_hash(),
        **options,
    )


@pytest.fixture(autouse=True)
def _no_withheld_datasets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(WITHHOLD_DATASETS_ENV, raising=False)


def _logged(capsys: pytest.CaptureFixture[str]) -> dict:
    (line,) = capsys.readouterr().out.splitlines()
    return json.loads(line)


@pytest.mark.parametrize(
    ("publish", "status", "outcome"),
    [
        (_image_release, verify.OPENED, "opened"),
        (lambda root: build_test_release(root, tables=sample_tables()), verify.REFUSED, "refused"),
        (lambda _root: None, verify.NO_POINTER, "no_pointer"),
    ],
    ids=["opens", "views-refused", "no-pointer"],
)
def test_verify_opens_the_pointers_release_with_its_views(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    publish: Callable[[str], Manifest | None],
    status: int,
    outcome: str,
):
    root = (tmp_path / "releases").as_uri()
    published = publish(root)
    monkeypatch.setenv("GRAPH_RELEASE_URI", root)

    assert verify.main() == status
    logged = _logged(capsys)
    assert logged["event"] == "graph_release_verify"
    assert logged["outcome"] == outcome
    if outcome == "opened":
        assert published is not None
        assert logged["release_id"] == published.release_id
        assert logged["severity"] == "INFO"
    else:
        assert logged["severity"] == "ERROR"
    if outcome == "refused":
        assert logged["error"] == "ViewRefused"


def test_verify_refuses_without_a_uri(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.delenv("GRAPH_RELEASE_URI", raising=False)

    assert verify.main() == verify.NO_URI
    assert _logged(capsys)["outcome"] == "no_uri"


@pytest.mark.parametrize(
    ("built_from", "stale"),
    [
        ({"declarations_hash": _build_declarations_hash("IATI")}, "declarations_hash"),
        ({"builder_code_hash": "another-builder"}, "builder_code_hash"),
    ],
    ids=["declarations", "builder-code"],
)
def test_verify_refuses_a_release_built_from_other_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    built_from: dict[str, str],
    stale: str,
):
    root = (tmp_path / "releases").as_uri()
    published = build_view_release(
        root,
        **{
            "builder_code_hash": job.builder_code_hash(),
            "declarations_hash": _build_declarations_hash(),
            **built_from,
        },
    )
    monkeypatch.setenv("GRAPH_RELEASE_URI", root)

    assert verify.main() == verify.STALE_INPUTS
    logged = _logged(capsys)
    assert (logged["outcome"], logged["severity"]) == ("stale_inputs", "ERROR")
    assert logged["release_id"] == published.release_id
    differing = {
        key
        for key, value in logged["image_inputs"].items()
        if logged["release_inputs"][key] != value
    }
    assert differing == {stale}


@pytest.mark.parametrize(
    ("setting", "status"),
    [("IATI", verify.OPENED), ("", verify.STALE_INPUTS)],
    ids=["same-setting", "setting-dropped"],
)
def test_verify_reads_the_withheld_datasets_as_the_build_does(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    setting: str,
    status: int,
):
    root = (tmp_path / "releases").as_uri()
    build_view_release(
        root,
        builder_code_hash=job.builder_code_hash(),
        declarations_hash=_build_declarations_hash("IATI"),
    )
    monkeypatch.setenv("GRAPH_RELEASE_URI", root)
    monkeypatch.setenv(WITHHOLD_DATASETS_ENV, setting)

    assert verify.main() == status
    capsys.readouterr()


def test_verify_opens_a_held_release_built_from_other_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    # The builder builds nothing while the pointer is held, so refusing the held release would
    # stop every deploy, the one fixing what the hold rolled back included.
    root = (tmp_path / "releases").as_uri()
    published = build_view_release(root, hold=True)
    monkeypatch.setenv("GRAPH_RELEASE_URI", root)

    assert verify.main() == verify.OPENED
    logged = _logged(capsys)
    assert (logged["outcome"], logged["severity"]) == ("opened", "WARNING")
    assert (logged["hold"], logged["inputs_match"]) == (published.release_id, False)
