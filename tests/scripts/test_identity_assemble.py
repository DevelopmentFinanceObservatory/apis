"""The offline join of identity snapshot parts, on synthetic parts."""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import UTC, datetime

import pytest
from dfo_spec_kit import identity

from dfo_apis.maintenance.identity_parts import (
    CAN_BE_ABSENT,
    CREATED_BY,
    EXAMPLE,
    EXPECTED_TABLES,
    ID_IN_TEXT,
    IN_TEXT,
    NOT_READ,
    SOURCES,
    UNGRANTED,
    Header,
    IdentityV2Line,
    PartRefused,
    ReferenceLine,
    Rendered,
    RenderedLine,
    Trailer,
    encode,
    read_part,
    split_match,
    uncreated_reason,
)
from dfo_apis.stores.specs.runtime import runtime_rules
from scripts.identity_assemble import assemble, main, unmatched_stores
from scripts.identity_pilot import Snapshot, grouped_line, pilot

_AT = datetime(2026, 1, 5, tzinfo=UTC)
_DOCUMENT = {
    "identity_version": "spec1",
    "shape": {"kind": "statvar_schema", "measured_property": "amount"},
    "slots": [],
    "entities": {},
    "requested_window": {"kind": "all"},
}
_OLD = identity.spec_id_from_value(_DOCUMENT)
_UNKNOWN = "spec_" + "0" * 32
_V2 = "spec_" + "2" * 32
_FRAME = "cv_" + "a" * 32
_CARD = "cv_" + "b" * 32
_TAXONOMY = {
    "release": "rel-1",
    "content_hash": "a" * 64,
    "families": [
        {"id": "flow", "five_tuple": "|amount|||", "properties": ["sector"], "datasets": []}
    ],
}


def line(number: int, source: str, spec_id: str, **fields: object) -> ReferenceLine:
    return ReferenceLine.model_validate(
        {"key": f"{number:032x}", "source": source, "spec_id": spec_id, **fields}
    )


def part(
    store: str,
    *lines: ReferenceLine,
    release: str = "rel-1",
    v2: tuple[str, ...] = (),
    rendered: tuple[Rendered, ...] = (),
    unextracted: dict[str, tuple[str, ...]] | None = None,
    other_ids: dict[str, int] | None = None,
    cached: dict[str, tuple[str, ...]] | None = None,
    ungranted: tuple[str, ...] = (),
    **trailer: object,
) -> str:
    """A part whose columns are named after its sources, one each, beside those of `cached` and
    `ungranted`, and for apis one of each expected table. `trailer` gives other members of its trailer."""
    counts = dict.fromkeys(SOURCES[store], 0) | (
        Counter(item.source for item in lines) + Counter(other_ids or {})
    )
    tables = EXPECTED_TABLES if store == "apis" else ()
    end = Trailer.model_validate(
        {
            "counts": counts,
            "identity_v2": len(v2),
            "other_ids": other_ids or {},
            "rendered": len(rendered),
            "schemas": sorted(
                {"public"} | {name.partition(".")[0] for name in (*ungranted, *tables)}
            ),
            "columns": {
                f"public.{source}": {"treatment": "read", "sources": (source,)}
                for source in SOURCES[store]
            }
            | {f"{table}.n": {"treatment": "type", "reason": "bigint"} for table in tables}
            | {name: {"treatment": "ungranted", "reason": "no grant"} for name in ungranted},
            "cached_ids": {
                name: {
                    "found": len(ids),
                    "occurrences": len(ids),
                    "unextracted": ids,
                    "latest_expiry": _AT if ids else None,
                }
                for name, ids in (cached or {}).items()
            },
            "text_ids": {
                f"public.{source}": {
                    "found": len(ids := (unextracted or {}).get(source, ())),
                    "occurrences": len(ids),
                    "unextracted": ids,
                }
                for source in SOURCES[store]
            },
            "read_at": {store: (_AT, _AT)},
            "unextracted_versions": (),
            "definitions_withheld": (),
            **trailer,
        }
    )
    header = Header.model_validate({"store": store, "release": release, "started_at": _AT})
    extra = [
        *(IdentityV2Line(identity_v2=i) for i in v2),
        *(RenderedLine(rendered=pair) for pair in rendered),
    ]
    return "".join(encode(item) for item in (header, *lines, *extra, end))


APIS = (
    line(1, "spec_registry", _OLD),
    line(2, "spec_definition", _OLD, definition=_DOCUMENT),
    line(3, "rendering_name", _OLD, content_version=_FRAME, options={"without_party_totals": True}),
    line(4, "component_revision", _V2),
)
AI = (
    line(5, "turn_specs", _OLD),
    line(6, "conversation_card_lineage", _OLD, content_version=_FRAME),
)
WEBSITE = (line(7, "share_ref", _UNKNOWN),)


def joined(*texts: str, **options: object):
    """The join, with every store accepted that needs it unless `accept_stores` is given."""
    parts = [read_part(text.splitlines(), name=f"part {i}") for i, text in enumerate(texts)]
    options.setdefault("accept_stores", unmatched_stores(parts))
    return assemble(parts, taxonomy=_TAXONOMY, working_taxonomy=_TAXONOMY, aliases={}, **options)


def test_the_join_makes_a_snapshot_the_rehearsal_accepts():
    """Definitions and options are joined, an identity version 2 reference is left out, and a
    reference with no definition stays and is held."""
    document, summary = joined(
        part("apis", *APIS, v2=(_V2,)), part("ai", *AI), part("website", *WEBSITE)
    )
    report = pilot(Snapshot.model_validate(document))

    by_key = {int(ref["key"], 16): ref for ref in document["references"]}
    assert sorted(by_key) == [1, 2, 3, 5, 6, 7]
    assert by_key[5]["definition"] == by_key[1]["definition"] == _DOCUMENT
    assert by_key[6]["options"] == {"without_party_totals": True}
    assert by_key[5]["options"] == {}
    assert not any("content_version" in ref for ref in document["references"])
    assert document["inventory"]["component_revision"] == 0
    assert summary["identity_v2_left_out"] == {"component_revision": 1}
    assert summary["without_definition"] == 1
    assert report["references"][f"{7:032x}"] == {"status": "held", "reason": "placement_error"}
    assert report["references"][f"{5:032x}"]["status"] == "publishable"


@pytest.mark.parametrize(
    ("texts", "reason"),
    [
        pytest.param(
            (part("apis", *APIS), part("ai", *AI), part("website", *WEBSITE, release="rel-2")),
            "releases",
            id="another-release",
        ),
        pytest.param(
            tuple(part(store, release="rel-2") for store in SOURCES),
            "cutover taxonomy",
            id="taxonomy-of-another-release",
        ),
        pytest.param((part("apis", *APIS), part("ai", *AI)), "no part counts", id="no-part"),
        pytest.param(
            (part("apis"), part("ai"), part("website"), part("website")), "two parts", id="repeated"
        ),
        pytest.param(
            (part("apis", *APIS), part("ai", line(1, "turn_specs", _OLD)), part("website")),
            "one key",
            id="shared-key",
        ),
        pytest.param(
            (
                part("apis", *APIS),
                part("ai"),
                part("website", unextracted={"share.data": (_UNKNOWN,)}),
            ),
            "no reference names",
            id="id-only-in-text",
        ),
        pytest.param(
            (
                part("apis", *APIS, cached={"datasets.memo.payload": (_UNKNOWN,)}),
                part("ai", unextracted={"turn_specs": (_UNKNOWN,)}),
                part("website"),
            ),
            "no reference names",
            id="id-in-a-cached-answer-and-in-text",
        ),
        pytest.param(
            (part("apis", *APIS), part("ai", ungranted=("public.turns.body",)), part("website")),
            r"no grant to read: {'ai\.public\.turns\.body'",
            id="ungranted-column",
        ),
        pytest.param(
            (
                part("apis", *APIS),
                part("ai"),
                part(
                    "website",
                    unextracted={"share.data": (_UNKNOWN,)},
                    usage_log={"event.props": {"references": 1, "ids": (_UNKNOWN,)}},
                ),
            ),
            "no reference names",
            id="id-in-the-usage-log-and-in-text",
        ),
        pytest.param(
            (part("apis", *APIS), part("ai", other_ids={"turn_specs": 1}), part("website")),
            "name no spec_",
            id="damaged-id",
        ),
    ],
)
def test_parts_that_do_not_make_one_snapshot_are_refused(texts, reason):
    with pytest.raises(PartRefused, match=reason):
        joined(*texts)


def test_an_id_found_in_text_passes_when_a_part_names_it_or_the_operator_accepts_it():
    parts = (
        part("apis", *APIS),
        part("ai"),
        part("website", unextracted={"share.data": (_UNKNOWN, _OLD)}),
    )
    document, summary = joined(*parts, accept_unextracted=[_UNKNOWN])
    assert len(document["references"]) == len(APIS)
    assert summary["accepted_unextracted"] == {_UNKNOWN: ["website: public.share.data"]}
    with pytest.raises(PartRefused, match="accepted ids"):
        joined(*parts, accept_unextracted=[_UNKNOWN, _OLD])


def test_an_id_that_only_cached_answers_hold_is_counted_and_does_not_stop_the_run():
    cached = {"datasets.memo.payload": (_UNKNOWN, _OLD), "datasets.memo.datasets": (_UNKNOWN,)}
    apis = part("apis", *APIS[1:], cached=cached)
    _, summary = joined(apis, part("ai", *AI[:1]), part("website"))
    assert summary["reported_without_stopping"]["cached_only"] == {
        "count": 1,
        "ids": [_UNKNOWN],
        "versions": [],
        "latest_expiry": _AT.isoformat(),
    }


@pytest.mark.parametrize(
    ("entry", "named"),
    [
        pytest.param(f"{_OLD}@{_FRAME}", True, id="pair-another-part-names"),
        pytest.param(_FRAME, True, id="version-another-part-names"),
        # The card names another version of the id than the link in the text.
        pytest.param(f"{_OLD}@{_CARD}", False, id="other-version-of-a-named-id"),
        pytest.param(f"{_UNKNOWN}@{_FRAME}", False, id="named-version-of-another-id"),
        pytest.param(_CARD, False, id="version-alone"),
        pytest.param("xcv_" + "1" * 12, False, id="version-of-another-form"),
        pytest.param(f"{_V2}@{_CARD}", True, id="identity-v2"),
    ],
)
def test_a_version_found_in_text_passes_when_a_part_names_it_or_the_operator_accepts_it(
    entry, named
):
    parts = (
        part("apis", *APIS, v2=(_V2,)),
        part("ai"),
        part("website", unextracted_versions=(entry,)),
    )
    if named:
        _, summary = joined(*parts)
        assert summary["accepted_unextracted_versions"] == {}
        passed = {entry: ["website"]} if entry.startswith(_V2) else {}
        assert summary["reported_without_stopping"]["identity_v2_versions"] == {
            "count": len(passed),
            "versions": passed,
        }
        with pytest.raises(PartRefused, match="accepted versions"):
            joined(*parts, accept_unextracted_versions=[entry])
    else:
        with pytest.raises(PartRefused, match=entry):
            joined(*parts)
        _, summary = joined(*parts, accept_unextracted_versions=[entry])
        assert summary["accepted_unextracted_versions"] == {entry: ["website"]}


def test_a_version_is_reported_with_each_store_and_column_that_holds_it():
    parts = (
        part(
            "apis",
            *APIS,
            unextracted_versions=(_CARD,),
            version_columns={_CARD: ("public.anchors", "public.mint_records")},
        ),
        part("ai"),
        part("website", unextracted_versions=(_CARD,)),
    )
    with pytest.raises(PartRefused, match=r"apis: public\.anchors.*apis: public\.mint_records"):
        joined(*parts)
    _, summary = joined(*parts, accept_unextracted_versions=[_CARD])
    places = ["apis: public.anchors", "apis: public.mint_records", "website"]
    assert summary["accepted_unextracted_versions"] == {_CARD: places}


def test_a_version_of_another_identity_v2_dataset_is_listed_and_does_not_stop_the_run():
    entry = f"{_OLD}@{_CARD}"
    apis = part("apis", *APIS, identity_v2_versions=(entry,))
    _, summary = joined(apis, part("ai"), part("website"))
    assert summary["reported_without_stopping"]["identity_v2_versions"] == {
        "count": 1,
        "versions": {entry: ["apis"]},
    }


def test_a_frame_object_no_reference_names_is_reported_unless_a_column_holds_it_too():
    pair = f"{_UNKNOWN}@{_CARD}"
    # A line names the second pair, and the third is a frame of an identity version 2 dataset.
    versions = (pair, f"{_OLD}@{_FRAME}", f"{_V2}@{_CARD}")
    frames = {"ids": (_UNKNOWN,), "versions": versions}
    apis = part("apis", *APIS, v2=(_V2,), unnamed_frames=frames)
    _, summary = joined(apis, part("ai"), part("website"))
    assert summary["reported_without_stopping"]["unnamed_frames"] == {
        "count": 2,
        "ids": [_UNKNOWN],
        "versions": [pair],
    }

    held = part("apis", *APIS, unnamed_frames=frames, unextracted_versions=(pair,))
    with pytest.raises(PartRefused, match="versions no reference names"):
        joined(held, part("ai"), part("website"))


def test_the_rehearsal_counts_grouped_references_and_the_versions_they_name():
    options = {"groupby": {"by": ["time_period"], "op": "sum"}}
    document, _ = joined(
        part(
            "apis",
            line(1, "spec_definition", _OLD, definition=_DOCUMENT),
            line(2, "spec_registry", _OLD),
            line(3, "rendering_name", _OLD, content_version=_FRAME, options=options),
        ),
        part(
            "ai",
            line(5, "turn_specs", _OLD, content_version=_FRAME),
            line(6, "turn_specs", _OLD, content_version=_FRAME),
            line(7, "turn_specs", _OLD, content_version=_CARD, options=options),
        ),
        part("website"),
    )
    counts = pilot(Snapshot.model_validate(document))["grouped"]
    assert counts == {
        "references": 4,
        "versions": 2,
        "by_source": {
            "rendering_name": {"references": 1, "versions": 1},
            "turn_specs": {"references": 3, "versions": 2},
        },
    }
    assert re.findall(r"\d+", grouped_line(counts)) == ["4", "2", "1", "1", "3", "2"]


def test_the_command_prints_a_count_for_each_class_that_did_not_stop_it(tmp_path, capsys):
    release = runtime_rules().baseline.release
    assert release is not None
    frames = {"ids": (_UNKNOWN,), "versions": (f"{_UNKNOWN}@{_CARD}",)}
    texts = {
        "apis": part(
            "apis",
            *APIS,
            release=release,
            unnamed_frames=frames,
            computed_frames={"public.spec_registry": 3},
        ),
        "ai": part("ai", release=release, definitions_withheld=(_UNKNOWN,)),
        "website": part("website", release=release),
    }
    for name, text in texts.items():
        (tmp_path / name).write_text(text)

    paths = [str(tmp_path / name) for name in texts]
    accepted = ("--accept-store", "ai.public", "--accept-store", "website.public")
    assert main([*paths, "--out", str(tmp_path / "snapshot.json"), *accepted]) == 0
    captured = capsys.readouterr()
    classes = json.loads(captured.out)["reported_without_stopping"]
    lines = captured.err.splitlines()
    stores = {"apis.public": "1 of 2", "ai.public": "0 of 0", "website.public": "0 of 0"}
    assert len(lines) == len(classes) + len(NOT_READ) + len(stores)
    assert all(f"{store}: {share} ids known" in lines for store, share in stores.items())
    assert all(any(store in line for line in lines) for store in NOT_READ)
    counts = {
        name: next(int(n) for n in re.findall(r"\b\d+\b", line))
        for name in classes
        for line in lines
        if line.endswith(f"({name})")
    }
    assert counts == {name: stated["count"] for name, stated in classes.items()}
    assert (counts["unnamed_frames"], counts["definitions_withheld"]) == (2, 1)
    assert counts["computed_frames"] == 3


def test_an_environment_with_no_version_1_reference_is_refused_in_words(tmp_path, capsys):
    release = runtime_rules().baseline.release
    assert release is not None
    texts = {
        "apis": part("apis", line(1, "v2_version", _V2), release=release, v2=(_V2,)),
        "ai": part("ai", line(2, "turn_specs", _V2), release=release),
        "website": part("website", release=release),
    }
    for name, text in texts.items():
        (tmp_path / name).write_text(text)

    out = tmp_path / "snapshot.json"
    assert main([*(str(tmp_path / name) for name in texts), "--out", str(out)]) == 1
    printed = capsys.readouterr().err
    assert "no version 1 reference is left. 2 references" in printed
    assert "ai.public: 1 of 1 ids known" in printed.splitlines()
    assert not out.exists()


def test_the_usage_log_is_reported_and_does_not_stop_the_run():
    usage = {
        "references": 9,
        "ids": (_UNKNOWN, _OLD),
        "versions": (f"{_OLD}@{_FRAME}", _CARD),
    }
    apis = part("apis", *APIS)
    _, summary = joined(apis, part("ai"), part("website", usage_log={"event.props": usage}))
    assert summary["reported_without_stopping"]["usage_log"] == {
        "references": 9,
        "count": 2,
        "ids": [_UNKNOWN],
        "versions": [_CARD],
    }


def test_withheld_definitions_are_listed_and_those_no_part_defines_apart():
    website = part("website", *WEBSITE, definitions_withheld=(_UNKNOWN, _OLD, _V2))
    _, summary = joined(part("apis", *APIS, v2=(_V2,)), part("ai"), website)
    assert summary["reported_without_stopping"]["definitions_withheld"] == {
        "count": 2,
        "ids": [_UNKNOWN, _OLD],
        "undefined": [_UNKNOWN],
    }


def _without(text: str, *sources: str) -> dict:
    """The trailer of `text` with `sources` stated absent and no column of theirs."""
    end = json.loads(text.splitlines()[-1])
    for source in sources:
        del end["columns"][f"public.{source}"], end["text_ids"][f"public.{source}"]
    return end | {"absent": dict.fromkeys(sources, "gone")}


def _with_trailer(text: str, end: dict) -> str:
    return "\n".join([*text.splitlines()[:-1], json.dumps(end)])


def test_a_source_is_absent_only_where_its_table_can_be():
    apis, website = part("apis", *APIS), part("website", *WEBSITE)
    ai = part("ai", *AI)
    backup = "plan_rewrite_backup.row"
    dropped = _without(ai, backup)
    document, summary = joined(apis, _with_trailer(ai, dropped), website)
    assert document["inventory"][backup] == 0
    assert summary["reported_without_stopping"]["absent"] == {
        "count": 1,
        "sources": {backup: CAN_BE_ABSENT[backup][1]},
    }

    held = {"public.plan_rewrite_backup.id": {"treatment": "type", "reason": "bigint"}}
    listed = dropped | {"columns": dropped["columns"] | held}
    with pytest.raises(PartRefused, match="whose table it lists"):
        joined(apis, _with_trailer(ai, listed), website)

    empty = part("ai")
    gone = _without(empty, *SOURCES["ai"])
    gone |= {"columns": held, "schemas": ["public"]}
    with pytest.raises(PartRefused, match=r"every database has: .*'turn_specs'"):
        joined(apis, _with_trailer(empty, gone), website)


def test_a_source_whose_table_is_not_created_yet_is_stated_with_its_reason():
    apis, others = part("apis", *APIS), (part("ai", *AI), part("website", *WEBSITE))
    sources = {"definition_row", "v2_version", "v2_component"}
    # What a database serving version 1 alone lacks.
    lacked = {table: file for table, file in CREATED_BY.items() if file.startswith("1")}
    end = _without(apis, *sources) | {"uncreated": lacked, "unlisted": ["datasets.copied"]}
    end["columns"] = {
        name: column
        for name, column in end["columns"].items()
        if name.rpartition(".")[0] not in lacked
    }
    document, summary = joined(_with_trailer(apis, end), *others)
    reasons = {source: CAN_BE_ABSENT[source][1] for source in sorted(sources)}
    assert document["absent"] == reasons
    assert Snapshot.model_validate(document).absent == reasons
    reported = summary["reported_without_stopping"]
    assert reported["absent"] == {"count": 3, "sources": reasons}
    assert reported["uncreated"] == {
        "count": len(lacked),
        "tables": {table: uncreated_reason(table) for table in sorted(lacked)},
    }
    assert reported["unlisted"] == {"count": 1, "tables": ["datasets.copied"]}

    memo = {"datasets.memo": CREATED_BY["datasets.memo"]}
    for wrong, reason in (
        ({"uncreated": {}}, "absent when its table is uncreated"),
        ({"uncreated": {"datasets.version_record": "0004"}}, "does not create"),
        (
            {"uncreated": lacked | {"datasets.version_member": "0004_version_records.sql"}},
            r"does not create: \['datasets\.version_member'\]",
        ),
        ({"absent": {}}, "absent when its table is uncreated"),
        # An older collector left out a table that no source reads.
        (
            {"uncreated": {t: file for t, file in lacked.items() if t != "datasets.id_map"}},
            r"uncreated: \['datasets\.id_map'\]",
        ),
        (
            {
                "columns": end["columns"]
                | {"datasets.memo.key": {"treatment": "type", "reason": "bigint"}},
                "absent": {},
                "uncreated": memo,
            },
            "whose columns it lists",
        ),
    ):
        with pytest.raises(PartRefused, match=reason):
            joined(_with_trailer(apis, end | wrong), *others)


@pytest.mark.parametrize(
    ("ai", "reason"),
    [
        pytest.param((), "no reference", id="empty"),
        pytest.param((line(5, "turn_specs", _UNKNOWN),), "0 of 1 ids", id="other-ids"),
        pytest.param(
            (
                line(5, "turn_specs", _OLD),
                line(6, "turn_specs", _UNKNOWN),
                line(8, "turn_specs", "spec_" + "1" * 32),
                line(9, "turn_frame_lineage", _OLD),
            ),
            "1 of 3 ids",
            id="below-half",
        ),
        pytest.param(
            (line(5, "turn_specs", "ops_" + "1" * 10),), "0 of 1 ids", id="other-derived-ids"
        ),
    ],
)
def test_a_store_that_could_be_the_wrong_one_is_refused_until_accepted(ai, reason):
    parts = (part("apis", *APIS), part("ai", *ai), part("website", line(7, "share_ref", _OLD)))
    with pytest.raises(PartRefused, match=rf"wrong ones: {{'ai\.public': '{reason}"):
        joined(*parts, accept_stores=())
    _, summary = joined(*parts, accept_stores=["ai.public"])
    assert summary["accepted_stores"].keys() == {"ai.public"}
    with pytest.raises(PartRefused, match="need no acceptance"):
        joined(*parts, accept_stores=["ai.public", "website.public"])


@pytest.mark.parametrize(
    ("ids", "share"),
    [
        pytest.param((_OLD,), (1, 1), id="one-id"),
        pytest.param((_OLD, _UNKNOWN), (1, 2), id="half"),
        pytest.param((_OLD, _V2, _UNKNOWN), (2, 3), id="above-half-with-an-identity-v2-id"),
        pytest.param((_OLD, "ops_" + "1" * 10, "ops_" + "2" * 10), (1, 1), id="unpublished-frames"),
    ],
)
def test_a_store_with_half_of_its_ids_recorded_passes_with_its_share(ids, share):
    ai = part("ai", *(line(10 + n, "turn_specs", spec_id) for n, spec_id in enumerate(ids)))
    website = part("website", line(7, "share_ref", _OLD))
    _, summary = joined(part("apis", *APIS, v2=(_V2,)), ai, website, accept_stores=())
    assert summary["accepted_stores"] == {}
    assert tuple(summary["store_shares"]["ai.public"].values()) == share


def test_a_bucket_object_gone_before_its_read_is_reported_with_the_ids_of_its_name():
    pair = f"{_OLD}@{_FRAME}"
    gone = {"listed": 3, "gone": 2, "gone_ids": (_OLD,), "gone_versions": (pair,)}
    apis = part("apis", *APIS, objects={"mints/": gone})
    _, summary = joined(apis, part("ai"), part("website"))
    assert summary["reported_without_stopping"]["gone_objects"] == {
        "count": 2,
        "ids": [_OLD],
        "versions": [pair],
    }


def test_a_column_with_no_grant_passes_when_apis_is_known_to_lack_it_or_the_operator_accepts_it():
    parts = (
        part("apis", *APIS, ungranted=tuple(UNGRANTED["apis"])),
        part("ai", ungranted=("public.turns.body",)),
        part("website", ungranted=tuple(UNGRANTED["website"])),
    )
    _, summary = joined(*parts, accept_ungranted=["ai.public.turns.body"])
    assert summary["columns_not_searched"].keys() == {
        "ai.public.turns.body",
        *(f"{store}.{column}" for store, columns in UNGRANTED.items() for column in columns),
    }
    with pytest.raises(PartRefused, match="need no acceptance"):
        joined(*parts, accept_ungranted=["ai.public.turns.body", "ai.public.turns.other"])


_GROUPBY = {"groupby": {"by": ["time_period"]}}


def test_the_summary_lists_the_ids_no_reference_names_bare():
    grouped = line(8, "share_ref", _UNKNOWN, options=_GROUPBY)
    unknown = line(9, "share_ref", _V2, content_version=_CARD)
    _, summary = joined(
        part("apis", *APIS[:3]),
        part("ai", *AI),
        part("website", grouped, unknown),
        accept_options_unknown=1,
    )
    assert summary["no_bare_reference"] == [_UNKNOWN, _V2]


@pytest.mark.parametrize(
    ("known", "rendered", "options"),
    [
        pytest.param((), (), None, id="unknown-pair"),
        pytest.param(
            (line(9, "version_records", _OLD, content_version=_CARD, options={}),),
            (),
            {},
            id="raw-version",
        ),
        pytest.param(
            (line(9, "v2_version", _OLD, content_version=_CARD, options={}),),
            (),
            {},
            id="version-v2-built",
        ),
        pytest.param(
            (line(9, "version_records", _OLD, content_version=_CARD),),
            (),
            None,
            id="derived-version-with-no-record",
        ),
        pytest.param(
            (line(9, "version_records", _OLD, content_version=_CARD, options=_GROUPBY),),
            (),
            _GROUPBY,
            id="derived-version",
        ),
        pytest.param(
            (
                line(8, "version_records", _OLD, content_version=_CARD),
                line(9, "mint_records", _OLD, content_version=_CARD, options=_GROUPBY),
            ),
            (),
            _GROUPBY,
            id="mint-record-of-a-version-with-no-record",
        ),
        pytest.param(
            (
                line(8, "version_records", _OLD, content_version=_CARD),
                line(
                    9,
                    "rendering_name",
                    _OLD,
                    content_version="cv_" + "c" * 32,
                    dataset_version=_CARD,
                    options={**_GROUPBY, "columns": ["name"]},
                ),
            ),
            (),
            _GROUPBY,
            id="derived-version-of-a-named-rendering",
        ),
        pytest.param(
            (),
            (Rendered(spec_id=_OLD, content_version=_CARD, options=_GROUPBY),),
            _GROUPBY,
            id="file-with-no-rendering-name",
        ),
    ],
)
def test_a_card_pair_takes_the_options_apis_knows_or_is_held_as_unknown(known, rendered, options):
    card = line(5, "turn_frame_lineage", _OLD, content_version=_CARD)
    parts = (part("apis", *APIS, *known, rendered=rendered), part("ai", card), part("website"))
    # A `version_records` row of an unknown version is a reference too.
    count = 0 if options is not None else 1 + len(known)
    if count:
        with pytest.raises(PartRefused, match=r"unknown options.*'turn_frame_lineage': 1"):
            joined(*parts)
    document, summary = joined(*parts, accept_options_unknown=count)
    reference = next(ref for ref in document["references"] if ref["key"] == card.key)
    assert reference["options_unknown"] is (options is None)
    assert reference["options"] == (options or {})
    pair = {
        "spec_id": _OLD,
        "content_version": _CARD,
        "references": count,
        "sources": {"turn_frame_lineage": 1} | dict.fromkeys((row.source for row in known), 1),
    }
    assert summary["options_unknown"]["pairs"] == ([pair] if count else [])
    outcomes = pilot(Snapshot.model_validate(document))["references"]
    if options is None:
        assert outcomes[card.key] == {"status": "options_unknown"}
        assert outcomes[f"{1:032x}"]["status"] == "publishable"


def test_a_reference_whose_version_was_dropped_has_unknown_options():
    dropped = line(5, "turn_specs", _OLD, version_dropped=True)
    document, summary = joined(
        part("apis", *APIS), part("ai", dropped), part("website"), accept_options_unknown=1
    )
    assert document["references"][-1]["options_unknown"] is True
    assert summary["versions_dropped"] == 1


def test_a_definition_on_a_line_serves_its_id_and_is_listed_as_outside_the_registry():
    share = line(8, "share_ref", _OLD, definition=_DOCUMENT)
    wrong = line(9, "share_ref", _UNKNOWN, definition=_DOCUMENT)
    texts = (part("apis"), part("ai", *AI[:1]), part("website", share, wrong))
    document, summary = joined(*texts)
    by_key = {int(ref["key"], 16): ref for ref in document["references"]}
    assert by_key[5]["definition"] == _DOCUMENT
    assert summary["defined_outside_registry"] == {
        "count": 1,
        "definition_row": [],
        "reference_line": [_OLD],
    }
    row = line(10, "definition_row", _OLD, definition=_DOCUMENT)
    _, summary = joined(part("apis", row), *texts[1:])
    assert summary["defined_outside_registry"]["definition_row"] == [_OLD]


_WHOLE = part("website", *WEBSITE).splitlines()


def _trailer(edit) -> list[str]:
    end = json.loads(_WHOLE[2])
    edit(end)
    return [*_WHOLE[:2], json.dumps(end)]


@pytest.mark.parametrize(
    "lines",
    [
        pytest.param([_WHOLE[0], _WHOLE[2]], id="lost-line"),
        pytest.param(_WHOLE[:-1], id="cut-short"),
        pytest.param(
            [_WHOLE[0], _WHOLE[1], _WHOLE[2].replace('"share_ref":1,', "")], id="missing-source"
        ),
        pytest.param(
            [_WHOLE[0], json.dumps({**json.loads(_WHOLE[1]), "title": "Private"}), _WHOLE[2]],
            id="unknown-member",
        ),
        pytest.param(
            [_WHOLE[0], _WHOLE[1].replace(_UNKNOWN, "Private"), _WHOLE[2]], id="text-as-id"
        ),
        pytest.param([*_WHOLE, _WHOLE[1]], id="line-after-trailer"),
        pytest.param(_trailer(lambda end: end.pop("text_ids")), id="no-text-search"),
        pytest.param(
            _trailer(lambda end: end["text_ids"].pop("public.share.data")), id="column-not-searched"
        ),
        pytest.param(_trailer(lambda end: end.pop("columns")), id="no-columns"),
        pytest.param(
            _trailer(
                lambda end: (
                    end["columns"].pop("public.share.data"),
                    end["text_ids"].pop("public.share.data"),
                )
            ),
            id="source-with-no-column",
        ),
        pytest.param(
            _trailer(
                lambda end: end["columns"].update(
                    {"public.title": {"treatment": "type", "reason": "text"}}
                )
            ),
            id="text-column-excused-by-type",
        ),
        pytest.param(
            _trailer(
                lambda end: end["columns"].update(
                    {"public.token": {"treatment": "secret", "reason": "a digest"}}
                )
            ),
            id="column-excused-as-a-secret",
        ),
        pytest.param(_trailer(lambda end: end.pop("schemas")), id="no-schemas"),
        pytest.param(_trailer(lambda end: end.pop("unextracted_versions")), id="no-version-search"),
        pytest.param(
            _trailer(lambda end: end.pop("definitions_withheld")), id="no-withheld-definitions"
        ),
        pytest.param(
            _trailer(lambda end: end["unextracted_versions"].append("Private")),
            id="text-as-version",
        ),
        pytest.param(
            _trailer(
                lambda end: end.update(usage_log={"share.data": {"references": 0, "ids": []}})
            ),
            id="usage-log-of-another-column",
        ),
        pytest.param(
            part("ai", usage_log={"event.props": {"references": 0, "ids": ()}}).splitlines(),
            id="usage-log-in-the-ai-part",
        ),
        pytest.param(
            part("ai", unnamed_frames={"ids": (), "versions": ()}).splitlines(),
            id="unnamed-frames-in-the-ai-part",
        ),
        pytest.param(
            part("ai", identity_v2_versions=(_FRAME,)).splitlines(),
            id="apis-versions-in-the-ai-part",
        ),
        pytest.param(
            _trailer(lambda end: end.update(version_columns={_CARD: ["public.share.data"]})),
            id="column-of-an-unlisted-version",
        ),
        pytest.param(
            _trailer(lambda end: end["schemas"].append("archive")), id="schema-with-no-column"
        ),
        pytest.param(
            _trailer(
                lambda end: end["columns"].update(
                    {"archive.t.c": {"treatment": "type", "reason": "uuid"}}
                )
            ),
            id="column-of-an-unlisted-schema",
        ),
        pytest.param(
            part("website", *WEBSITE, cached={"datasets.memo.payload": ()}).splitlines(),
            id="cached-ids-in-the-website-part",
        ),
        pytest.param(
            part("ai", cached={"datasets.memo.payload": ()}).splitlines(),
            id="cached-ids-in-the-ai-part",
        ),
        pytest.param(
            part("website", *WEBSITE, v2=(_OLD,)).splitlines(), id="identity-v2-outside-apis"
        ),
    ],
)
def test_a_part_that_differs_from_its_format_or_counts_is_refused(lines):
    with pytest.raises(PartRefused) as refused:
        read_part(lines, name="website")
    assert "Private" not in str(refused.value)


def test_the_documented_example_is_a_part():
    example = read_part(EXAMPLE.splitlines(), name="example")
    assert example.header.store == "website"
    assert len(example.references) == 3


@pytest.mark.parametrize(
    ("text", "ids"),
    [
        (f"source_{_OLD}", [_OLD]),
        (f'{{"{_OLD}": 1}}', [_OLD]),
        (f"scope_sector_{_OLD}_2024", [_OLD]),
        (f"line\\n{_OLD}", [_OLD]),
        (f"{_OLD}0", []),
    ],
)
def test_the_text_pattern_finds_an_id_inside_a_longer_name(text, ids):
    assert re.findall(ID_IN_TEXT, text) == ids


@pytest.mark.parametrize(
    ("text", "found"),
    [
        (f"see [A](/api/datasets/{_OLD}/{_CARD}).", [(_OLD, _CARD)]),
        (f"/v2/datasets/{_OLD}/versions/{_CARD}/data", [(_OLD, _CARD)]),
        (f"/data?spec={_OLD}&v={_CARD}", [(_OLD, _CARD)]),
        (f"/data?spec={_OLD}&amp;v={_CARD}", [(_OLD, _CARD)]),
        (f"%2Fdatasets%2F{_OLD}%2F{_CARD}", [(_OLD, _CARD)]),
        (json.dumps({"spec_id": _OLD, "content_version": _CARD}), [(_OLD, _CARD)]),
        (
            json.dumps(json.dumps({"spec_id": _OLD, "content_version": _CARD})),
            [(_OLD, _CARD)],
        ),
        (json.dumps({"content_version": _CARD, "spec_id": _OLD}), [(None, _CARD), (_OLD, None)]),
        (f"{_OLD}, then {_CARD}", [(_OLD, None), (None, _CARD)]),
        (f"{_OLD}/{_CARD}0", [(_OLD, None)]),
        (f"{_CARD},{_FRAME}", [(None, _CARD), (None, _FRAME)]),
    ],
)
def test_the_text_pattern_pairs_a_version_with_the_id_before_it(text, found):
    assert [split_match(match) for match in re.findall(IN_TEXT, text)] == found
