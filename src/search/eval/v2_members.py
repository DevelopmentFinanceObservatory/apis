"""Read exact dataset members from the protected v2 evaluation capability."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import httpx

from search.eval.apis_auth import apis_auth
from search.eval.checks.base import MembersReader, MembersRefused
from search.eval.runner import EVAL_HEADERS


def members_reader(
    url: str, *, headers: Mapping[str, str] | None = None, client: httpx.Client | None = None
) -> MembersReader:
    """Read each dataset once, refusing partial, malformed, or inaccessible results.

    The caller needs the ``records`` grant. ``apis_auth`` proves it to a deployed service, and
    ``headers`` to an app on this machine.
    """
    sent = {**(headers or {}), **EVAL_HEADERS}
    cached: dict[str, list[str]] = {}

    def read(spec_id: str, definition: Mapping[str, Any]) -> list[str]:
        if spec_id not in cached:
            path = f"{url.rstrip('/')}/internal/datasets/records/{spec_id}/members"
            if client is None:
                response = httpx.get(
                    path,
                    headers=sent,
                    auth=apis_auth(),
                    timeout=90,
                )
            else:
                response = client.get(path, headers=sent)
            if response.status_code == 422:
                try:
                    problem = response.json()
                except ValueError:
                    problem = None
                if (
                    isinstance(problem, Mapping)
                    and isinstance(problem.get("type"), str)
                    and bool(problem["type"])
                    and type(problem.get("status")) is int
                    and problem["status"] == 422
                    and problem.get("action") == "fix"
                    and isinstance(problem.get("code"), str)
                    and problem.get("code")
                    in {"member_not_resolvable", "derived_membership_requires_version"}
                    and isinstance(problem.get("detail", ""), str)
                ):
                    raise MembersRefused(code=problem["code"], detail=problem.get("detail", ""))
            response.raise_for_status()
            try:
                body = response.json()
                members = body["members"]
                count = body["served_count"]
                if not isinstance(members, list) or type(count) is not int or count != len(members):
                    raise ValueError("member count does not prove completeness")
                refs = [item["ref"] for item in members]
                if any(not isinstance(ref, str) or not ref for ref in refs):
                    raise ValueError("invalid member ref")
                refs = [ref.removeprefix("dcid:") for ref in refs]
                if any(not ref for ref in refs):
                    raise ValueError("invalid member ref")
                if len(refs) != len(set(refs)):
                    raise ValueError("duplicate member ref")
            except (ValueError, KeyError, TypeError) as error:
                raise httpx.RemoteProtocolError(
                    f"incomplete or invalid member response: {error}", request=response.request
                ) from error
            cached[spec_id] = refs
        return cached[spec_id]

    return read
