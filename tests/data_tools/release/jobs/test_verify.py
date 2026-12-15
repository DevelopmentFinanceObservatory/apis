"""Pins `python -m dfo_data_tools.release.jobs.verify`: the exit status and outcome for a release that opens
with its views, one whose views do not build, a format with no pointer, no URI, and a release
built from another builder code hash or declarations hash than the image's."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from dfo_data_tools.platform.publication.uri import join_uri, write_uri_bytes
from dfo_data_tools.release.format import Manifest
from dfo_data_tools.release.jobs import job, verify
from dfo_data_tools.release.parts.declarations import WITHHOLD_DATASETS_ENV
from tests.data_tools.release.support import build_test_release, build_view_release, sample_tables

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


def _image_release(root: str) -> Manifest:
    """A release whose views build, built from this image's inputs with nothing withheld."""
    return build_view_release(root, **_image_inputs())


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
    # A hold clears nothing that stops the release opening.
    assert "override" not in logged


def test_verify_reports_no_pointer_whatever_the_withhold_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.setenv("GRAPH_RELEASE_URI", (tmp_path / "releases").as_uri())
    monkeypatch.setenv(WITHHOLD_DATASETS_ENV, "no-such-dataset")

    assert verify.main() == verify.NO_POINTER
    assert _logged(capsys)["outcome"] == "no_pointer"


def test_verify_refuses_without_a_uri(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.delenv("GRAPH_RELEASE_URI", raising=False)

    assert verify.main() == verify.NO_URI
    assert _logged(capsys)["outcome"] == "no_uri"


def _image_inputs() -> dict[str, str]:
    """The builder code and declarations hashes this image builds from with nothing withheld."""
    return {
        "builder_code_hash": job.builder_code_hash(),
        "declarations_hash": _build_declarations_hash(),
    }


@pytest.mark.parametrize("stale", ["declarations_hash", "builder_code_hash"])
def test_verify_refuses_a_release_built_from_other_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    stale: str,
):
    other = {
        "declarations_hash": _build_declarations_hash("IATI"),
        "builder_code_hash": "another-builder",
    }
    root = (tmp_path / "releases").as_uri()
    published = build_view_release(root, **{**_image_inputs(), stale: other[stale]})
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
    assert (
        logged["override"]
        == f"python -m dfo_data_tools.release.jobs.hold set {published.release_id}"
    )


@pytest.mark.parametrize(
    ("record", "status", "outcome"),
    [
        (
            lambda release_id, image: {"last_built": {"release_id": release_id, "inputs": image}},
            verify.OPENED,
            "opened",
        ),
        (
            lambda _release_id, image: {"last_built": {"release_id": "another", "inputs": image}},
            verify.STALE_INPUTS,
            "stale_inputs",
        ),
        (
            lambda release_id, image: {
                "last_built": {
                    "release_id": release_id,
                    "inputs": {"builder_code_hash": image["builder_code_hash"]},
                }
            },
            verify.STALE_INPUTS,
            "stale_inputs",
        ),
        (lambda _release_id, _image: None, verify.STALE_INPUTS, "stale_inputs"),
        (lambda _release_id, _image: [], verify.REFUSED, "refused"),
        (lambda _release_id, _image: {"last_built": None}, verify.STALE_INPUTS, "stale_inputs"),
        (lambda _release_id, _image: {"last_built": []}, verify.REFUSED, "refused"),
    ],
    ids=[
        "records-this-release",
        "records-another-release",
        "one-hash",
        "no-state",
        "not-object",
        "no-last-built",
        "last-built-not-object",
    ],
)
def test_verify_reads_the_state_files_record_of_the_release(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    record: Callable[[str, dict[str, str]], object],
    status: int,
    outcome: str,
):
    # The manifest holds other inputs, as after a build whose release id equals the serving one.
    root = (tmp_path / "releases").as_uri()
    published = build_view_release(root)
    state = record(published.release_id, _image_inputs())
    if state is not None:
        write_uri_bytes(join_uri(root, job.STATE_FILE), json.dumps(state).encode())
    monkeypatch.setenv("GRAPH_RELEASE_URI", root)

    assert verify.main() == status
    logged = _logged(capsys)
    assert logged["outcome"] == outcome
    # A hold clears a stale release and an input-check refusal alike.
    override = f"python -m dfo_data_tools.release.jobs.hold set {published.release_id}"
    assert logged.get("override") == (None if outcome == "opened" else override)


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


@pytest.mark.parametrize("state", [None, b"not json"], ids=["no-state", "corrupt-state"])
def test_verify_opens_a_held_release_built_from_other_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    state: bytes | None,
):
    # The builder builds nothing while the pointer is held, so refusing the held release would
    # stop every deploy, the one fixing what the hold rolled back included.
    root = (tmp_path / "releases").as_uri()
    published = build_view_release(root, hold=True)
    if state is not None:
        write_uri_bytes(join_uri(root, job.STATE_FILE), state)
    monkeypatch.setenv("GRAPH_RELEASE_URI", root)

    assert verify.main() == verify.OPENED
    logged = _logged(capsys)
    assert (logged["outcome"], logged["severity"]) == ("opened", "WARNING")
    assert (logged["hold"], logged["inputs_match"]) == (published.release_id, False)
    assert ("error" in logged) == (state is not None)


def test_verify_opens_a_matching_release_without_reading_the_state_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    root = (tmp_path / "releases").as_uri()
    _image_release(root)
    write_uri_bytes(join_uri(root, job.STATE_FILE), b"not json")
    monkeypatch.setenv("GRAPH_RELEASE_URI", root)

    assert verify.main() == verify.OPENED
    logged = _logged(capsys)
    assert (logged["outcome"], logged["inputs_match"]) == ("opened", True)
