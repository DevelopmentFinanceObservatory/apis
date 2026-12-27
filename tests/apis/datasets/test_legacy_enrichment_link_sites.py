"""The legacy file link's exception is checked while that route is present."""

from tests.apis.datasets.test_enrichment_link_sites import _LEGACY_EXEMPT, _production_sites


def test_the_legacy_exemption_still_names_a_site_that_passes_no_digest() -> None:
    assert _LEGACY_EXEMPT.keys() <= set(_production_sites())
