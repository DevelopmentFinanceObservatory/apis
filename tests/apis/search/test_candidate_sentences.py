"""Each candidate renders a distinct sentence that round-trips and marks its own variable."""

from __future__ import annotations

import pytest

from dfo_apis.search.models.doors.request import RawTextInput, ResolveOptions, ResolveRequest
from dfo_apis.search.models.doors.response import CandidatesPart
from tests.apis.search.render._helpers import assert_round_trip
from tests.apis.search.support._binders import REMITTANCES_CANDIDATES, KeyedBindReplyLLM
from tests.apis.search.support._harness import offline_resolve

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def test_candidate_sentences_index_aligned_and_distinct():
    """The query returns distinct candidate sentences. Each plan round-trips, marks its `what`
    token as distinguishing, and leaves the place both readings share unmarked. The bind
    reply is the hand-built `REMITTANCES_CANDIDATES`, since the sampled one answers definite.
    """
    req = ResolveRequest(
        input=RawTextInput(query="remittances as percentage of GDP in Nigeria"),
        response_options=ResolveOptions(),
    )
    result = offline_resolve(req, llm=KeyedBindReplyLLM(REMITTANCES_CANDIDATES)).parts[0]

    assert isinstance(result, CandidatesPart)
    specs = result.candidates.specs
    assert len(specs) >= 2

    rendered = []
    for spec in specs:
        assert spec.resolved.rendered_sentence is not None
        assert spec.resolved.sentence_plan is not None
        assert_round_trip(spec.resolved.sentence_plan, spec.resolved.rendered_sentence)
        rendered.append(spec.resolved.rendered_sentence)

        what_tok = next(t for t in spec.resolved.sentence_plan if t.axis == "what")
        assert what_tok.distinguishes is True
        for tok in spec.resolved.sentence_plan:
            if tok.axis == "where":
                assert tok.distinguishes is None
    assert len(set(rendered)) == len(rendered), (
        f"expected distinct candidate sentences, got {rendered}"
    )
