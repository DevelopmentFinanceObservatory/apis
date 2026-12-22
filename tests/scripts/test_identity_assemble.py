"""The offline join of identity snapshot parts, on synthetic parts."""

from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, datetime

import pytest
from dfo_spec_kit import identity

from dfo_apis.maintenance.identity_parts import (
    EXAMPLE,
    SOURCES,
    Header,
    IdentityV2Line,
    PartRefused,
    ReferenceLine,
    TextIds,
    Trailer,
    encode,
    read_part,
)
from scripts.identity_assemble import assemble
from scripts.identity_pilot import Snapshot, pilot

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
    **trailer: object,
) -> str:
    counts = dict.fromkeys(SOURCES[store], 0) | Counter(item.source for item in lines)
    end = Trailer.model_validate(
        {"counts": counts, "identity_v2": len(v2), "read_at": {store: (_AT, _AT)}, **trailer}
    )
    header = Header.model_validate({"store": store, "release": release, "started_at": _AT})
    return "".join(
        encode(item) for item in (header, *lines, *(IdentityV2Line(identity_v2=i) for i in v2), end)
    )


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
    parts = [read_part(text.splitlines(), name=f"part {i}") for i, text in enumerate(texts)]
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
                part("website", text_ids={"share.data": TextIds(found=1, unextracted=(_UNKNOWN,))}),
            ),
            "no reference names",
            id="id-only-in-text",
        ),
    ],
)
def test_parts_that_do_not_make_one_snapshot_are_refused(texts, reason):
    with pytest.raises(PartRefused, match=reason):
        joined(*texts)


def test_an_id_found_in_text_passes_when_a_part_names_it_or_the_operator_accepts_it():
    found = {"share.data": TextIds(found=2, unextracted=(_UNKNOWN, _OLD))}
    document, _ = joined(
        part("apis", *APIS),
        part("ai"),
        part("website", text_ids=found),
        accept_unextracted=[_UNKNOWN],
    )
    assert len(document["references"]) == len(APIS)


_WHOLE = part("website", *WEBSITE).splitlines()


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
