"""The flow family of an elected shape, which decides how a heading names the roles.

Role names cannot decide it, since OECD aid and World Bank IDS statistical variables both declare
`financingProvider` and `financingRecipient`. Index rows use the dataset account, and others their
population type and constraint values.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Final

from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.platform.vocabulary.roles import FlowAccount, FlowFamily

_ACCOUNT_FAMILIES: Final[Mapping[FlowAccount, FlowFamily]] = {"provider": "aid"}
_FLOW_TYPE: Final = "financialFlowType"
_POSITION_TYPE: Final = "financialPositionType"

_DEBT_FLOW_FAMILIES: Final[Mapping[str, FlowFamily]] = {
    "ServicingPayment": "debt_service",
    "InterestPayment": "debt_service",
    "PrincipalRepayment": "debt_service",
    "Disbursement": "debt_lending",
}
_DEBT_POSITION_FAMILIES: Final[Mapping[str, FlowFamily]] = {
    "AmountOutstanding": "debt_stock",
    "PrincipalArrears": "debt_stock",
    "InterestArrears": "debt_stock",
    "AmountUndisbursed": "debt_lending",
}


def _declared_account(index: CodeIndex, dcid: str) -> FlowAccount | None:
    family = index.family_by_dcid.get(dcid)
    if family is None:
        return None
    accounts = {
        index.datasets[provenance].account
        for provenance in family.datasets
        if provenance in index.datasets
    }
    return accounts.pop() if len(accounts) == 1 else None


def _member_family(
    population_type: str | None, constraints: Mapping[str, str]
) -> FlowFamily | None:
    if population_type == "FinancialFlow":
        return _DEBT_FLOW_FAMILIES.get(constraints.get(_FLOW_TYPE, ""))
    if population_type == "FinancialPosition":
        return _DEBT_POSITION_FAMILIES.get(constraints.get(_POSITION_TYPE, ""))
    return None


def flow_family(
    *,
    index: CodeIndex,
    population_type: str | None,
    stat_vars: Iterable[str],
    members: Iterable[Mapping[str, str]],
) -> FlowFamily | None:
    """The flow family every member shares, or `None`, which a renderer reads as generic wording.

    An index row in `stat_vars` decides over `members`' constraint values. `None` also for mixed
    families, or an index row beside an unindexed `StatVar` or a different account.
    """
    accounts = {_declared_account(index, dcid) for dcid in stat_vars}
    if declared := {account for account in accounts if account is not None}:
        return _ACCOUNT_FAMILIES[declared.pop()] if len(accounts) == 1 else None
    families = {_member_family(population_type, constraints) for constraints in members}
    if len(families) != 1:
        return None
    return families.pop()
