"""`excluded_series`: whether a stored version has rows of a series the registry excludes."""

import pytest

from dfo_apis.datasets.versions.manifests import excluded_series
from dfo_apis.datasets.versions.manifests.excluded_series import serves_excluded_series

_SERIES, _OTHER = "worldBank/EXCLUDED", "worldBank/KEPT"
_SOURCE, _ELSEWHERE = "dc/base/WorldBankDatasets", "dc/base/WorldDevelopmentIndicators"


def _trace(
    *provenances: str | None, counts: dict[str, int | None], components: list | None = None
) -> dict:
    trace: dict[str, object] = {
        "resolved_stat_vars": [
            {"ref": ref} | ({} if count is None else {"observation_count": count})
            for ref, count in counts.items()
        ],
        "facets": [
            {"axis": "unit", "ref": _SOURCE},
            *({"axis": "provenance", "ref": ref} for ref in provenances),
        ],
    }
    return trace if components is None else trace | {"components": components}


def _component(provenance: str, *stat_vars: str) -> dict:
    return {"provenance": provenance, "stat_vars": list(stat_vars)}


@pytest.mark.parametrize(
    ("trace", "excluded"),
    [
        pytest.param(_trace(_SOURCE, counts={_SERIES: 3}), True, id="pair"),
        pytest.param(_trace(f"dcid:{_SOURCE}", counts={f"dcid:{_SERIES}": 3}), True, id="refs"),
        pytest.param(_trace(_SOURCE, counts={_SERIES: None}), True, id="uncounted"),
        pytest.param(_trace(_SOURCE, counts={_OTHER: 3, _SERIES: 1}), True, id="group-member"),
        pytest.param(_trace(_SOURCE, counts={_OTHER: 3, _SERIES: 0}), False, id="no-row"),
        pytest.param(_trace(_SOURCE, counts={_OTHER: 3}), False, id="other-series"),
        pytest.param(_trace(_ELSEWHERE, counts={_SERIES: 3}), False, id="other-provenance"),
        pytest.param(_trace(counts={_SERIES: 3}), True, id="provenance-unrecorded"),
        pytest.param(_trace(None, counts={_SERIES: 3}), False, id="null-provenance"),
        pytest.param(
            _trace(
                "dc/composite",
                counts={_SERIES: 3, _OTHER: 3},
                components=[_component(_ELSEWHERE, _OTHER), _component(_SOURCE, _SERIES)],
            ),
            True,
            id="component",
        ),
        pytest.param(
            _trace(
                "dc/composite",
                counts={_SERIES: 3, _OTHER: 3},
                components=[_component(_ELSEWHERE, _SERIES), _component(_SOURCE, _OTHER)],
            ),
            False,
            id="component-other-provenance",
        ),
        pytest.param(None, False, id="no-trace"),
    ],
)
def test_a_trace_is_judged_by_its_recorded_pairs(monkeypatch, trace, excluded):
    monkeypatch.setattr(
        excluded_series, "base_series_exclusions", lambda: {_SERIES: frozenset({_SOURCE})}
    )
    assert serves_excluded_series(trace) is excluded
