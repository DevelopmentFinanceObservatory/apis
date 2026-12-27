"""The raw resolve response, read by member name.

Every function reads one dotted path under ``node``, where ``at`` is ``node``'s schema path.
It keeps the three outcomes of ``base.read_path``: the value, ``None`` when the body omits
the member or a parent, and ``Unverifiable`` when the response schema declares no such path.
Every direct ``read_path`` call a check makes with a literal path goes through these
functions. ``read_path`` itself is called directly only for a path chosen at run time. Checks
also read the response through the typed readers ``SpecView.read``, ``Answer.read`` and
``Answer.identity`` and through ``base.py``'s ``kind``, ``parts`` and ``status``, which this
module does not cover.
"""

from __future__ import annotations

from typing import Any

from search.eval.checks.base import ScoreContext, read_path


def asked(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``asked`` under ``node``."""
    return read_path(node, "asked", ctx, at=at)


def assumptions(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``assumptions`` under ``node``."""
    return read_path(node, "assumptions", ctx, at=at)


def binding_ref(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``binding.ref`` under ``node``."""
    return read_path(node, "binding.ref", ctx, at=at)


def binding_refs(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``binding.refs`` under ``node``."""
    return read_path(node, "binding.refs", ctx, at=at)


def binding_state(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``binding.state`` under ``node``."""
    return read_path(node, "binding.state", ctx, at=at)


def binding_value_ref_ref(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``binding.value.ref.ref`` under ``node``."""
    return read_path(node, "binding.value.ref.ref", ctx, at=at)


def binding_values(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``binding.values`` under ``node``."""
    return read_path(node, "binding.values", ctx, at=at)


def candidates_specs(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``candidates.specs`` under ``node``."""
    return read_path(node, "candidates.specs", ctx, at=at)


def code(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``code`` under ``node``."""
    return read_path(node, "code", ctx, at=at)


def count(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``count`` under ``node``."""
    return read_path(node, "count", ctx, at=at)


def departures(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``departures`` under ``node``."""
    return read_path(node, "departures", ctx, at=at)


def diagnostics_warnings(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``diagnostics.warnings`` under ``node``."""
    return read_path(node, "diagnostics.warnings", ctx, at=at)


def entities(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``entities`` under ``node``."""
    return read_path(node, "entities", ctx, at=at)


def excluded_datasets(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``excluded_datasets`` under ``node``."""
    return read_path(node, "excluded_datasets", ctx, at=at)


def key_property_ref(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``key.property.ref`` under ``node``."""
    return read_path(node, "key.property.ref", ctx, at=at)


def label(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``label`` under ``node``."""
    return read_path(node, "label", ctx, at=at)


def no_data_flagged_match(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``no_data.flagged_match`` under ``node``."""
    return read_path(node, "no_data.flagged_match", ctx, at=at)


def no_data_nearest_real(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``no_data.nearest_real`` under ``node``."""
    return read_path(node, "no_data.nearest_real", ctx, at=at)


def operations(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``operations`` under ``node``."""
    return read_path(node, "operations", ctx, at=at)


def params(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``params`` under ``node``."""
    return read_path(node, "params", ctx, at=at)


def parts(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``parts`` under ``node``."""
    return read_path(node, "parts", ctx, at=at)


def polarity(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``polarity`` under ``node``."""
    return read_path(node, "polarity", ctx, at=at)


def property_(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``property`` under ``node``."""
    return read_path(node, "property", ctx, at=at)


def query_echo_extract_skipped(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``query_echo.extract_skipped`` under ``node``."""
    return read_path(node, "query_echo.extract_skipped", ctx, at=at)


def reason(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``reason`` under ``node``."""
    return read_path(node, "reason", ctx, at=at)


def ref(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``ref`` under ``node``."""
    return read_path(node, "ref", ctx, at=at)


def ref_ref(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``ref.ref`` under ``node``."""
    return read_path(node, "ref.ref", ctx, at=at)


def request_basis(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``request_basis`` under ``node``."""
    return read_path(node, "request_basis", ctx, at=at)


def restatement(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``restatement`` under ``node``."""
    return read_path(node, "restatement", ctx, at=at)


def role(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``role`` under ``node``."""
    return read_path(node, "role", ctx, at=at)


def route_mode(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``route.mode`` under ``node``."""
    return read_path(node, "route.mode", ctx, at=at)


def scope_place_ref(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``scope.place.ref`` under ``node``."""
    return read_path(node, "scope.place.ref", ctx, at=at)


def skills(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``skills`` under ``node``."""
    return read_path(node, "skills", ctx, at=at)


def names(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """The native names under ``node``."""
    return read_path(node, "names", ctx, at=at)


def refusal_code(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """The native refusal code under ``node``."""
    return read_path(node, "refusal.code", ctx, at=at)


def sources(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``sources`` under ``node``."""
    return read_path(node, "sources", ctx, at=at)


def spec(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``spec`` under ``node``."""
    return read_path(node, "spec", ctx, at=at)


def spec_resolved_skills(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``spec.resolved.skills`` under ``node``."""
    return read_path(node, "spec.resolved.skills", ctx, at=at)


def spec_spec_id(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``spec.spec_id`` under ``node``."""
    return read_path(node, "spec.spec_id", ctx, at=at)


def spec_id(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``spec_id`` under ``node``."""
    return read_path(node, "spec_id", ctx, at=at)


def status(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``status`` under ``node``."""
    return read_path(node, "status", ctx, at=at)


def unsupported(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``unsupported`` under ``node``."""
    return read_path(node, "unsupported", ctx, at=at)


def unsupported_code(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``unsupported.code`` under ``node``."""
    return read_path(node, "unsupported.code", ctx, at=at)


def warnings(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``warnings`` under ``node``."""
    return read_path(node, "warnings", ctx, at=at)
