"""Map a `licenseType` dcid to the Open Definition and SPDX ids a download bundle writes.

The two lists differ. `PublicDomain` maps to neither, because `PDDL-1.0` is a specific dedication
its publishers did not make.
"""

from __future__ import annotations

from typing import NamedTuple


class LicenceIds(NamedTuple):
    open_definition: str | None
    spdx: str | None


PUBLIC_DOMAIN = "PublicDomain"
_IDS: dict[str, LicenceIds] = {
    "CreativeCommons0": LicenceIds("CC0-1.0", "CC0-1.0"),
    "OpenDataCommonsOpenDatabaseLicense": LicenceIds("ODbL-1.0", "ODbL-1.0"),
    "OpenDataCommonsAttributionLicense": LicenceIds("ODC-BY-1.0", "ODC-By-1.0"),
    "CommunityDataLicenseAgreementPermissive1.0": LicenceIds(None, "CDLA-Permissive-1.0"),
    "CommunityDataLicenseAgreementSharing1.0": LicenceIds(None, "CDLA-Sharing-1.0"),
    "CreativeCommonsAttributionIntergovernmentalOrganizationLicense": LicenceIds(
        None, "CC-BY-3.0-IGO"
    ),
    "CreativeCommonsAttributionLicenseGeneric": LicenceIds(None, "CC-BY-2.5"),
}

_NO_IDS = LicenceIds(None, None)


def licence_ids(licence_type: str | None) -> LicenceIds:
    if licence_type is None:
        return _NO_IDS
    return _IDS.get(licence_type, _NO_IDS)


def licence_title(licence_type: str | None, label: str | None) -> str | None:
    if licence_type == PUBLIC_DOMAIN:
        return "Public domain"
    return label
