"""`scripts/stage_eval_data.py` against a local directory standing in for the deployed buckets."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

import scripts.stage_eval_data as m
from graph_release.format import FORMAT, open_release, pointer_path
from origin_catalogue.schema import FORMAT_ROOT as CATALOGUE_ROOT
from tests.graph_release.support import build_fixture_index_release

REPO = Path(__file__).resolve().parents[2]


def _publish(bucket: Path, root: str, pointer: dict, builds: dict[str, dict[str, bytes]]) -> None:
    """Lay out ``bucket/root`` as a publishing job does: builds under ``versions/``,
    then ``current.json``."""
    for build_id, files in builds.items():
        for name, data in files.items():
            path = bucket / root / "versions" / build_id / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    (bucket / root / "current.json").write_text(json.dumps(pointer))


@pytest.fixture
def release(tmp_path) -> tuple[str, str]:
    """A published graph release's root URI and release id."""
    root = (tmp_path / "release-bucket").as_uri()
    return root, build_fixture_index_release(root).release_id


@pytest.fixture
def catalogue(tmp_path) -> str:
    """A catalogue bucket's base URI, with an older build and a pointer to the current one."""
    bucket = tmp_path / "catalogue-bucket"
    _publish(
        bucket,
        "format-1",
        {"build_id": "c2", "identity": "i1"},
        {
            "c1": {"manifest.json": b"old"},
            "c2": {"manifest.json": b"c", "tables/arcs.parquet": b"a"},
        },
    )
    return bucket.as_uri()


def _files(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _rebuilds(calls: list[tuple[str, Path, Path]]):
    """A ``rebuild`` that records each call and names the release by its tree."""

    def rebuild(checkout: Path, source: Path, dest: Path) -> str:
        calls.append((checkout.name, source, dest))
        return f"{checkout.name}-release"

    return rebuild


def test_stages_the_current_build_of_every_root_the_checkouts_read(catalogue, release, tmp_path):
    release_uri, release_id = release
    dest = tmp_path / "staged"

    calls: list[tuple[str, Path, Path]] = []

    env = m.stage(
        head=Path("head"),
        base=Path("base"),
        release_uri=release_uri,
        catalogue_uri=catalogue,
        dest=dest,
        root_of=lambda _checkout: "format-1",
        format_of=lambda _checkout: FORMAT,
        rebuild=_rebuilds(calls),
    )

    # Each tree rebuilds the staged release into its own root, which its app reads.
    assert calls == [
        ("head", dest / "graph-release", dest / "graph-release-head"),
        ("base", dest / "graph-release", dest / "graph-release-base"),
    ]
    assert env == {
        "GRAPH_RELEASE_URI": (dest / "graph-release-head").resolve().as_uri(),
        "BASE_GRAPH_RELEASE_URI": (dest / "graph-release-base").resolve().as_uri(),
        "ORIGIN_CATALOGUE_URI": (dest / "origin-catalogue").resolve().as_uri(),
    }
    # The staged release opens as the deployed one does.
    staged = open_release((dest / "graph-release").as_uri(), local_dir=tmp_path / "local")
    assert staged.manifest.release_id == release_id
    # Only the pointed-at build is copied, and the pointer stays as published.
    assert _files(dest / "origin-catalogue") == {
        "format-1/current.json": json.dumps({"build_id": "c2", "identity": "i1"}).encode(),
        "format-1/versions/c2/manifest.json": b"c",
        "format-1/versions/c2/tables/arcs.parquet": b"a",
    }


def test_stages_the_release_pointer_of_every_format_the_checkouts_read(
    catalogue, release, tmp_path
):
    release_uri, release_id = release
    older = FORMAT - 2
    # The deployed root keeps an older format's pointer beside the current one.
    bucket = Path(release_uri.removeprefix("file://"))
    older_pointer = bucket / pointer_path(format_version=older)
    older_pointer.parent.mkdir(parents=True)
    older_pointer.write_bytes((bucket / pointer_path()).read_bytes())
    dest = tmp_path / "staged"
    formats = {"head": FORMAT, "base": older}

    m.stage(
        head=Path("head"),
        base=Path("base"),
        release_uri=release_uri,
        catalogue_uri=catalogue,
        dest=dest,
        root_of=lambda _checkout: "format-1",
        format_of=lambda checkout: formats[checkout.name],
        rebuild=_rebuilds([]),
    )

    staged = _files(dest / "graph-release")
    assert {pointer_path(), pointer_path(format_version=older)} <= staged.keys()
    assert json.loads(staged[pointer_path(format_version=older)])["release_id"] == release_id
    # A part both pointers name is copied once.
    assert len([name for name in staged if name.startswith("parts/")]) == len(
        [name for name in _files(bucket) if name.startswith("parts/")]
    )


@pytest.mark.parametrize(
    ("catalogue_root", "release_format", "release_published", "parts_unnamed", "message"),
    [
        ("format-9", FORMAT, True, False, "no current.json"),
        ("format-empty", FORMAT, True, False, "which is empty"),
        ("format-1", FORMAT, False, False, "no release pointer"),
        ("format-1", FORMAT - 2, True, False, "no release pointer"),
        ("format-1", FORMAT, True, True, "lists no readable parts"),
    ],
)
def test_a_root_or_release_without_a_build_exits_3(
    catalogue,
    release,
    tmp_path,
    monkeypatch,
    capsys,
    catalogue_root,
    release_format,
    release_published,
    parts_unnamed,
    message,
):
    release_uri = release[0] if release_published else (tmp_path / "no-release").as_uri()
    if parts_unnamed:
        manifest = Path(release[0].removeprefix("file://"), "manifests", f"{release[1]}.json")
        body = json.loads(manifest.read_text())
        for part in body["parts"]:
            del part["suffix"]
        manifest.write_text(json.dumps(body))
    bucket = Path(catalogue.removeprefix("file://"))
    (bucket / "format-empty").mkdir()
    (bucket / "format-empty" / "current.json").write_text('{"build_id": "gone"}')
    monkeypatch.setenv(m.rebuild_module.GRAPH_BASE_URL_ENV, "https://graph.invalid/core/api")
    monkeypatch.setattr(m, "checkout_catalogue_root", lambda _checkout: catalogue_root)
    monkeypatch.setattr(m, "checkout_release_format", lambda _checkout: release_format)

    code = m.main(
        [
            "--head",
            ".",
            "--base",
            ".",
            "--dest",
            str(tmp_path / "staged"),
            "--release-uri",
            release_uri,
            "--catalogue-uri",
            catalogue,
        ]
    )

    assert code == 3
    assert message in capsys.readouterr().err


UNAVAILABLE = m.rebuild_module.GRAPH_UNAVAILABLE_EXIT


@pytest.mark.parametrize(
    ("failing", "returncode", "exit_code"),
    [
        ("head", 1, 4),
        ("base", 1, 3),
        # A graph that cannot answer the base parties leaves no comparison, in either tree.
        ("head", UNAVAILABLE, 3),
        ("base", UNAVAILABLE, 3),
    ],
)
def test_a_tree_that_cannot_rebuild_fails_the_staging(
    catalogue, release, tmp_path, monkeypatch, capsys, failing, returncode, exit_code
):
    def rebuild(checkout: Path, source: Path, dest: Path, *, runner: Path) -> str:
        if checkout.name == failing:
            raise subprocess.CalledProcessError(returncode, ["python", "rebuild.py"])
        return "rebuilt"

    monkeypatch.setenv(m.rebuild_module.GRAPH_BASE_URL_ENV, "https://graph.invalid/core/api")
    monkeypatch.setattr(m, "checkout_catalogue_root", lambda _checkout: "format-1")
    monkeypatch.setattr(m, "checkout_release_format", lambda _checkout: FORMAT)
    monkeypatch.setattr(m, "checkout_rebuild", rebuild)

    code = m.main(
        [
            "--head",
            str(tmp_path / "head"),
            "--base",
            str(tmp_path / "base"),
            "--dest",
            str(tmp_path / "staged"),
            "--release-uri",
            release[0],
            "--catalogue-uri",
            catalogue,
        ]
    )

    assert code == exit_code
    # No environment is printed, so no app can read the deployed DFO layer in its place.
    assert capsys.readouterr().out == ""


def test_an_unset_graph_url_stops_before_staging(catalogue, release, tmp_path, monkeypatch):
    monkeypatch.delenv(m.rebuild_module.GRAPH_BASE_URL_ENV, raising=False)
    argv = ["--head", ".", "--base", ".", "--dest", str(tmp_path / "staged")]

    with pytest.raises(SystemExit) as exited:
        m.main([*argv, "--release-uri", release[0], "--catalogue-uri", catalogue])

    assert exited.value.code == 2
    assert not (tmp_path / "staged").exists()


def test_checkout_rebuild_runs_the_head_runner_in_the_checkout(tmp_path):
    # A base checkout may predate `graph_release.rebuild`, so the runner is a copy of head's
    # file outside the checkout, run as a script from the checkout's own environment.
    runner = m.copy_rebuild_runner(tmp_path / "runner")
    assert runner.read_bytes() == Path(m.rebuild_module.__file__).read_bytes()
    probe = tmp_path / "probe" / m.RUNNER_FILE
    probe.parent.mkdir()
    probe.write_text("import os, sys\nprint(os.getcwd(), sys.prefix, *sys.argv[1:])\n")

    cwd, prefix, *args = m.checkout_rebuild(
        REPO, tmp_path / "release", tmp_path / "rebuilt", runner=probe
    ).split()

    assert Path(cwd) == REPO
    assert Path(prefix) == REPO / ".venv"
    assert args == [
        "--source",
        str((tmp_path / "release").resolve()),
        "--dest",
        str((tmp_path / "rebuilt").resolve()),
    ]


def test_checkout_rebuild_fails_loudly_in_the_checkout_environment(tmp_path):
    runner = m.copy_rebuild_runner(tmp_path / "runner")
    with pytest.raises(subprocess.CalledProcessError):
        m.checkout_rebuild(REPO, tmp_path / "no-release", tmp_path / "rebuilt", runner=runner)


def test_checkout_catalogue_root_reads_the_checkout_environment():
    assert m.checkout_catalogue_root(REPO) == CATALOGUE_ROOT


def test_checkout_release_format_reads_the_checkout_environment():
    assert m.checkout_release_format(REPO) == FORMAT
