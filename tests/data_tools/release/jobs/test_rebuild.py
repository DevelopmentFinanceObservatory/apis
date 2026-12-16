"""`dfo_data_tools.release.jobs.rebuild` over a release of the recorded slice (`tests.data_tools.release.recorded`)
whose DFO parts `SLICE_DECLARATIONS` built, reading base parties from `RecordedMixer`."""

from __future__ import annotations

import dataclasses
import gzip
import json
import types
from pathlib import Path

import pytest

from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.datacommons.graph.wire.records import SubjectPage
from dfo_data_tools.release import settings as release_settings
from dfo_data_tools.release.format import (
    DFO,
    FORMAT,
    UPGRADES_FROM,
    Pointer,
    ReleaseFormatError,
    open_release,
    pointer_path,
    read_activated_pointer,
)
from dfo_data_tools.release.jobs import rebuild
from dfo_data_tools.release.jobs.rebuild import rebuild_dfo_layer
from dfo_data_tools.release.parts.declarations import (
    WITHHOLD_DATASETS_ENV,
    Declarations,
    withhold_setting,
)
from dfo_data_tools.release.parts.dfo import build_dfo_parts, dfo_inputs
from tests.data_tools.release.recorded import (
    MIXER_PARTIES,
    SLICE_BASE_PARTIES,
    SLICE_DECLARATIONS,
    NoEntityPopulation,
    RecordedMixer,
    iati_platform_parts,
    slice_declarations_with_iati,
    slice_platform_parts,
)
from tests.data_tools.release.support import build_test_release


@pytest.fixture(autouse=True)
def _activation_order_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(release_settings, "DFO_GRAPH_RELEASE_ACTIVATION_ORDER", True)


@pytest.fixture
def source(tmp_path: Path) -> Path:
    root = tmp_path / "deployed"
    parts = slice_platform_parts()
    built = build_dfo_parts(dfo_inputs(parts, SLICE_DECLARATIONS), SLICE_BASE_PARTIES)
    build_test_release(root.as_uri(), tables=parts.tables(), blobs=built.blobs())
    return root


def _files(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _rebuild(source: Path, dest: Path, declarations: Declarations, graph=None):
    before = _files(source)
    manifest = rebuild_dfo_layer(
        source, dest, graph=graph or RecordedMixer(), declarations=declarations
    )
    assert _files(source) == before
    opened = open_release(dest.as_uri(), local_dir=dest / "opened")
    assert opened.manifest == manifest
    return manifest, opened


def test_unchanged_declarations_reproduce_the_stored_release(source: Path, tmp_path: Path):
    stored = open_release(source.as_uri(), local_dir=tmp_path / "stored").manifest

    manifest, _ = _rebuild(source, tmp_path / "rebuilt", SLICE_DECLARATIONS)

    assert manifest.release_id == stored.release_id
    assert [(ref.name, ref.sha256) for ref in manifest.parts] == [
        (ref.name, ref.sha256) for ref in stored.parts
    ]
    assert manifest.declarations_hash == SLICE_DECLARATIONS.declarations_hash()
    # Every part is a hard link into the source, never a copy.
    for ref in manifest.parts:
        rebuilt = tmp_path / "rebuilt" / "parts" / ref.file_name
        assert rebuilt.stat().st_ino == (source / "parts" / ref.file_name).stat().st_ino


def test_the_rebuilt_pointer_carries_an_activation_on_the_microsecond_scale(
    source: Path, tmp_path: Path
):
    _rebuild(source, tmp_path / "rebuilt", SLICE_DECLARATIONS)

    pointer = read_activated_pointer((tmp_path / "rebuilt").as_uri())
    assert pointer is not None
    assert pointer[0].activation == pointer[1]
    assert pointer[1] < 10**17


def test_a_changed_declaration_rebuilds_the_code_index(source: Path, tmp_path: Path):
    stored = open_release(source.as_uri(), local_dir=tmp_path / "stored").manifest
    crs, imputed = SLICE_DECLARATIONS.datasets
    declarations = dataclasses.replace(
        SLICE_DECLARATIONS,
        datasets=(dataclasses.replace(crs, ratio_base_axis="destination"), imputed),
    )

    manifest, opened = _rebuild(source, tmp_path / "rebuilt", declarations)

    assert manifest.release_id != stored.release_id
    assert manifest.declarations_hash == declarations.declarations_hash()
    assert [ref for ref in manifest.parts if ref.layer != DFO] == [
        ref for ref in stored.parts if ref.layer != DFO
    ]
    assert opened.blobs["declarations"] == declarations.declarations_json()
    document = json.loads(gzip.decompress(opened.blobs["code_index_blocks"]))
    assert [row.get("ratio_base_axis") for row in document["datasets"]] == ["destination", None]
    # The superseded DFO parts are not linked into the rebuilt root.
    assert sorted(p.name for p in (tmp_path / "rebuilt" / "parts").iterdir()) == sorted(
        {ref.file_name for ref in manifest.parts}
    )


def _as_format(source: Path, format_version: int) -> str:
    """Republish `source`'s release as one of `format_version`, as a deployed bucket holds it
    before a format bump: its manifest under that format's id and that format's pointer alone,
    and none of the parts the format lacks. Returns the release id."""
    stored = open_release(source.as_uri(), local_dir=source / "parts").manifest
    earlier = dataclasses.replace(
        stored,
        format=format_version,
        parts=tuple(
            ref for ref in stored.parts if ref.name not in {"entities", "national_currencies"}
        ),
    )
    (source / "manifests" / f"{earlier.release_id}.json").write_bytes(earlier.to_json())
    (source / pointer_path()).unlink()
    pointer = source / pointer_path(format_version=format_version)
    pointer.parent.mkdir(parents=True)
    pointer.write_bytes(Pointer(release_id=earlier.release_id).to_json())
    return earlier.release_id


def test_a_release_of_the_declared_earlier_format_upgrades_to_the_running_format(
    source: Path, tmp_path: Path
):
    """The format-`UPGRADES_FROM` release keeps its platform parts, hard-linked, and gains the
    DFO parts the running code builds, the `entities` and `national_currencies` parts among them, as a release of
    `FORMAT` the running reader opens."""
    stored = open_release(source.as_uri(), local_dir=tmp_path / "stored").manifest
    assert UPGRADES_FROM is not None
    _as_format(source, UPGRADES_FROM)

    manifest, opened = _rebuild(source, tmp_path / "rebuilt", SLICE_DECLARATIONS)

    assert manifest.format == FORMAT
    assert manifest.release_id == stored.release_id
    assert {"entities", "national_currencies"} <= opened.blobs.keys()
    assert not (tmp_path / "rebuilt" / pointer_path(format_version=UPGRADES_FROM)).exists()
    for ref in manifest.parts:
        if ref.layer != DFO:
            rebuilt = tmp_path / "rebuilt" / "parts" / ref.file_name
            assert rebuilt.stat().st_ino == (source / "parts" / ref.file_name).stat().st_ino


def test_a_release_of_an_undeclared_format_is_refused(source: Path, tmp_path: Path):
    _as_format(source, FORMAT - 2)

    with pytest.raises(ReleaseFormatError, match=f"it holds \\['format-{FORMAT - 2}'\\]"):
        rebuild_dfo_layer(
            source, tmp_path / "rebuilt", graph=RecordedMixer(), declarations=SLICE_DECLARATIONS
        )


def test_a_non_empty_destination_is_refused(source: Path, tmp_path: Path):
    dest = tmp_path / "rebuilt"
    dest.mkdir()
    (dest / "stale").write_text("x")

    with pytest.raises(FileExistsError):
        rebuild_dfo_layer(source, dest, graph=RecordedMixer(), declarations=SLICE_DECLARATIONS)


class _WiderMixer(RecordedMixer):
    """`RecordedMixer` answering one more arc, as a tree reading another base-party property
    gets from the graph."""

    def node_arcs_many(self, dcids, *, properties, deadline=None):
        found = super().node_arcs_many(dcids, properties=properties)
        return {
            dcid: None if arcs is None else {**arcs, "dacCode": ("1",)}
            for dcid, arcs in found.items()
        }


def test_the_base_parties_are_read_from_the_graph_not_the_stored_part(source: Path, tmp_path: Path):
    stored = open_release(source.as_uri(), local_dir=tmp_path / "stored")
    graph = _WiderMixer()

    manifest, opened = _rebuild(source, tmp_path / "rebuilt", SLICE_DECLARATIONS, graph)

    assert graph.calls, "the rebuild read no base parties"
    assert sorted(party for call in graph.calls for party in call) == sorted(MIXER_PARTIES)
    assert opened.blobs["base_parties"] != stored.blobs["base_parties"]
    assert {
        party: arcs["dacCode"] for party, arcs in json.loads(opened.blobs["base_parties"]).items()
    } == {party: ["1"] for party in MIXER_PARTIES}
    assert manifest.release_id != stored.manifest.release_id


class _KenyaShillingMixer(RecordedMixer):
    """`RecordedMixer` listing one `CurrencyUnit` node, `CurrencyKES`, that names Kenya
    through `nationalCurrencyOf`."""

    def node_subjects(self, dcid, *, property, filters=None, max_results, deadline=None):
        if dcid != "CurrencyUnit":
            return super().node_subjects(
                dcid, property=property, filters=filters, max_results=max_results
            )
        return SubjectPage(dcids=("CurrencyKES",), truncated=False)

    def node_arcs_many(self, dcids, *, properties, deadline=None):
        if list(dcids) != ["CurrencyKES"]:
            return super().node_arcs_many(dcids, properties=properties)
        return {
            "CurrencyKES": {"nationalCurrencyOf": ("country/KEN",), "typeOf": ("CurrencyUnit",)}
        }


def test_the_national_currencies_are_read_from_the_graph_not_the_stored_part(
    source: Path, tmp_path: Path
):
    stored = open_release(source.as_uri(), local_dir=tmp_path / "stored")

    _, opened = _rebuild(source, tmp_path / "rebuilt", SLICE_DECLARATIONS, _KenyaShillingMixer())

    assert json.loads(stored.blobs["national_currencies"]) == {}
    assert json.loads(opened.blobs["national_currencies"]) == {"country/KEN": ["KES"]}


# `None` answers no node for any party, so `read_base_parties` raises `MissingBaseParties`; a
# truncated population raises `EntityPopulationOverCeiling`, and a truncated listing of currency
# units `UpstreamResponseError`.
@pytest.mark.parametrize(
    ("failure", "truncated"),
    [
        (GraphReadError("mixer down"), False),
        (None, False),
        (GraphReadError("unread"), True),
        (None, "CurrencyUnit"),
    ],
    ids=["read_error", "missing_party", "population_over_ceiling", "currency_units_truncated"],
)
def test_a_graph_that_cannot_answer_the_base_parties_exits_unavailable(
    source: Path, tmp_path: Path, monkeypatch, failure, truncated
):
    class Graph(NoEntityPopulation):
        def __init__(self, **_kwargs):
            pass

        def node_subjects(self, dcid, *, property, filters=None, max_results, deadline=None):
            page = super().node_subjects(
                dcid, property=property, filters=filters, max_results=max_results
            )
            return dataclasses.replace(page, truncated=truncated in (True, dcid))

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return None

        def node_arcs_many(self, dcids, *, properties, deadline=None):
            if failure is not None:
                raise failure
            if truncated == "CurrencyUnit":
                return RecordedMixer().node_arcs_many(dcids, properties=properties)
            return dict.fromkeys(dcids)

    monkeypatch.setattr(rebuild, "GraphClient", Graph)
    monkeypatch.setattr(rebuild, "DECLARATIONS", SLICE_DECLARATIONS)
    monkeypatch.setenv(rebuild.GRAPH_BASE_URL_ENV, "https://graph.invalid/core/api")
    dest = tmp_path / "rebuilt"

    code = rebuild.main(["--source", str(source), "--dest", str(dest)])

    assert code == rebuild.GRAPH_UNAVAILABLE_EXIT
    assert not (dest / pointer_path()).exists()


@pytest.mark.parametrize(
    ("tree_has_setting", "expected"),
    [(True, {"duplicate_lone_node_reads": True}), (False, {})],
    ids=["tree_with_setting", "tree_predating_setting"],
)
def test_the_graph_client_takes_the_lone_node_setting_only_from_a_tree_that_has_it(
    source: Path, tmp_path: Path, monkeypatch, tree_has_setting, expected
):
    built: list[dict] = []

    class Graph(NoEntityPopulation):
        def __init__(self, **kwargs):
            built.append(kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return None

        def node_arcs_many(self, dcids, *, properties, deadline=None):
            raise GraphReadError("stop after the client is built")

    tree_graph = types.SimpleNamespace()
    if tree_has_setting:
        tree_graph.DUPLICATE_LONE_NODE_READS_ENV = "GRAPH_DUPLICATE_LONE_NODE_READS"
        tree_graph.duplicate_lone_node_reads_from_env = lambda name: (
            name == "GRAPH_DUPLICATE_LONE_NODE_READS"
        )
    monkeypatch.setattr(rebuild, "origin_graph", tree_graph)
    monkeypatch.setattr(rebuild, "GraphClient", Graph)
    monkeypatch.setattr(rebuild, "DECLARATIONS", SLICE_DECLARATIONS)
    monkeypatch.setenv(rebuild.GRAPH_BASE_URL_ENV, "https://graph.invalid/core/api")

    code = rebuild.main(["--source", str(source), "--dest", str(tmp_path / "rebuilt")])

    assert code == rebuild.GRAPH_UNAVAILABLE_EXIT
    assert {k: v for k, v in built[0].items() if k == "duplicate_lone_node_reads"} == expected


class _RecordedGraphClient(RecordedMixer):
    """`RecordedMixer` constructed and entered as `rebuild.main` builds a `GraphClient`."""

    def __init__(self, **_kwargs):
        super().__init__()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return None


def test_a_rebuild_with_the_builders_setting_replays_a_withheld_release(
    tmp_path: Path, monkeypatch
):
    """A release the builder built with IATI withheld, from a graph that holds an IATI member's
    series, rebuilds under the same `GRAPH_RELEASE_WITHHOLD_DATASETS` byte for byte."""
    declared = slice_declarations_with_iati()
    parts = iati_platform_parts(observed=True)
    built = build_dfo_parts(
        dfo_inputs(parts, withhold_setting(declared, "IATI")), SLICE_BASE_PARTIES
    )
    source = tmp_path / "deployed"
    build_test_release(source.as_uri(), tables=parts.tables(), blobs=built.blobs())
    stored = open_release(source.as_uri(), local_dir=tmp_path / "stored").manifest
    monkeypatch.setattr(rebuild, "GraphClient", _RecordedGraphClient)
    monkeypatch.setattr(rebuild, "DECLARATIONS", declared)
    monkeypatch.setenv(rebuild.GRAPH_BASE_URL_ENV, "https://graph.invalid/core/api")
    monkeypatch.setenv(WITHHOLD_DATASETS_ENV, "IATI")
    dest = tmp_path / "rebuilt"

    code = rebuild.main(["--source", str(source), "--dest", str(dest)])

    assert code == 0
    rebuilt = open_release(dest.as_uri(), local_dir=tmp_path / "opened").manifest
    assert rebuilt.release_id == stored.release_id
