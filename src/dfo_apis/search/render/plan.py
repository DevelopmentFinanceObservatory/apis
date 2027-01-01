"""A resolved Spec's confirmation sentence plan: its heading and byline as tokens."""

from __future__ import annotations

from collections.abc import Mapping

from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.models.terms.grammar import SentenceToken
from dfo_apis.search.render.heading import heading_for
from dfo_apis.search.render.tokens import plan_tokens, sentence_from_plan


def render_sentence_plan(
    spec: Spec,
    *,
    keep_how_properties: frozenset[str] = frozenset(),
    axis_declarations: Mapping[str, str] | None = None,
) -> list[SentenceToken]:
    return plan_tokens(
        heading_for(
            spec,
            axis_declarations=axis_declarations,
            keep_how_properties=keep_how_properties,
        )
    )


def render_sentence(spec: Spec) -> str:
    return sentence_from_plan(render_sentence_plan(spec))


def plain_sentence_plan(text: str) -> list[SentenceToken]:
    return [SentenceToken(kind="text", text=text)]
