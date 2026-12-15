"""`describe` answers one definition through the identity-entry resubmit path, and the
engine's describe entry answers a stored dataset as stored, with no model call, on the
offline fixture graph the dataset_resubmit tests use."""

from __future__ import annotations

import asyncio
from unittest.mock import patch

import pytest

from dfo_apis.search.models.doors.request import DatasetResubmitInput, ResolveRequest
from dfo_apis.search.models.terms.identity import BaseIdentity, IdentityWindowLatest
from dfo_apis.search.runtime.errors import MintedQueryMismatch
from dfo_apis.stores.specs.identity import recompute_identity
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_apis.v2.answer.describe import describe
from dfo_apis.v2.answer.identity_entry import base_definition, stored_identity_entry
from search.engine.app import search_documents
from search.engine.deps import search_deps
from search.engine.entry import dataset_resubmit
from search.engine.entry.describe import DescribeEntry, DescribeInput, DescribeRequest
from search.engine.region import promote_validate
from tests.apis.search.support._base_identity import GDP_SHAPE, make_identity, subject_entity
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import member_walk_reader, offline_resolve
from tests.apis.search.test_dataset_resubmit import _ACTIVITY_SOURCE_SLOT
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import listing
from tests.fixtures import FakeGraph, fixture_provenance_names, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_listed_catalogue",
)


@pytest.fixture
def _listed_catalogue(bind_catalogue, serve_catalogue) -> None:
    catalogue = listing(fixture_provenance_names("dc/base/IndiaCensus"))
    bind_catalogue(catalogue)
    serve_catalogue(catalogue)


class _NoModelLLM:
    """Fails any model call: `describe` composes its part without one."""

    async def generate_structured(self, *, prompt, system, schema):
        raise AssertionError("describe called a model")


def _gdp_of_india() -> StoredDefinition:
    """India's GDP, the identity `test_identity_entry_resolves_definite` posts, as the
    registry stores it."""
    posted = make_identity(
        GDP_SHAPE, [_ACTIVITY_SOURCE_SLOT], entities=[subject_entity("country/IND")]
    )
    recomputed = recompute_identity(posted.model_dump(mode="json", exclude_none=True))
    return StoredDefinition(
        spec_id=recomputed.spec_id,
        schema_version=1,
        identity=recomputed.identity,
        identity_bytes=recomputed.identity_bytes,
        identity_digest=recomputed.identity_digest,
    )


def test_describe_answers_the_part_the_identity_entry_resubmit_answers():
    stored = _gdp_of_india()
    graph = FakeGraph()
    context = search_deps(
        graph=graph,
        resolver=make_resolver(graph),
        llm=_NoModelLLM(),
        sdmx=FakeSdmxClient(),
        documents=search_documents(),
        materialise_graph=member_walk_reader(graph),
    )

    part = asyncio.run(describe(base_definition(stored), context=context))

    resubmitted = offline_resolve(
        ResolveRequest(input=DatasetResubmitInput(entries=[stored_identity_entry(stored)]))
    )
    assert part.status == "definite"
    assert part.spec.spec_id == stored.spec_id
    # Timing is the one member two runs of one path differ on.
    untimed = {"timing_ms"}
    assert part.model_dump(mode="json", exclude=untimed) == resubmitted.parts[0].model_dump(
        mode="json", exclude=untimed
    )


def _described(stored: StoredDefinition) -> DescribeRequest:
    return DescribeRequest(
        input=DescribeInput(
            entry=DescribeEntry(
                dataset_id=stored.spec_id, identity=BaseIdentity.model_validate(stored.identity)
            )
        )
    )


def test_describe_entry_answers_the_stored_definition_with_no_words():
    stored = _gdp_of_india()
    # A described dataset is read as stored: no fresh search's choice runs over it.
    with (
        patch.object(dataset_resubmit, "served_posted_identity", side_effect=AssertionError),
        patch.object(dataset_resubmit, "elect_latest_window", side_effect=AssertionError),
    ):
        (part,) = offline_resolve(_described(stored), llm=_NoModelLLM()).parts

    (resubmitted,) = offline_resolve(
        ResolveRequest(input=DatasetResubmitInput(entries=[stored_identity_entry(stored)]))
    ).parts
    assert part.status == "definite"
    assert part.spec.spec_id == stored.spec_id
    assert part.spec.definition.identity.model_dump(exclude_none=True) == stored.identity
    assert [m.ref.ref for m in part.spec.resolved.members] == [
        m.ref.ref for m in resubmitted.spec.resolved.members
    ]
    assert part.variable_text is None


def test_describe_entry_refuses_an_answer_read_as_another_query():
    stored = _gdp_of_india()

    def _read_elsewhere(identity):
        return identity.model_copy(update={"requested_window": IdentityWindowLatest()})

    with patch.object(promote_validate, "canonicalise_identity", side_effect=_read_elsewhere):
        # A resubmit answers the identity it read.
        (resubmitted,) = offline_resolve(
            ResolveRequest(input=DatasetResubmitInput(entries=[stored_identity_entry(stored)]))
        ).parts
        assert resubmitted.spec.spec_id != stored.spec_id
        with pytest.raises(MintedQueryMismatch, match=stored.spec_id) as mismatch:
            offline_resolve(_described(stored), llm=_NoModelLLM())
    assert mismatch.value.members == ["requested_window"]


def test_describe_entry_refuses_an_id_its_definition_does_not_hash_to():
    stored = _gdp_of_india()
    with pytest.raises(ValueError, match="spec_0"):
        DescribeEntry(dataset_id="spec_0", identity=BaseIdentity.model_validate(stored.identity))
