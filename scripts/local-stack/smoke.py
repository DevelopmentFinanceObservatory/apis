"""Check every seeded reading over HTTP against the running local stack.

For each reading `seed.py` recorded in `$LOCAL_STACK_SEEDED`:

- `GET /api/datasets/{spec_id}/versions` lists its content version;
- `GET /api/datasets/{spec_id}/{content_version}` answers its manifest, with artifacts;
- `GET .../observations` answers every fixture series with the fixture's points;
- each artifact's files link answers 302, and the bytes at the location hash to its digest.

`analysis_step` runs last, over the German ODA and Kenya population readings:

- `POST /api/datasets/analysis` divides German ODA by Kenya's population, pairing the recipient
  with the place, and answers a format 2 ref to an `ops_`/`ocv_` frame over both roots;
- `GET /api/datasets/derived/{ops}/{ocv}` names the frame and its roots, and its Parquet file
  hashes to the ref's `artifact.digest` and holds one Kenya row a year with the quotient the
  fixture gives;
- the bare derived root under `latest` answers the same `ops_` and `ocv_`;
- `POST /api/presentation/components` makes a table card of the frame from the release's
  minimal table intent, whose description names the sources the two roots credit and then the
  roots, in the ref's order, and a stat card, whose title and series label it prints;
- `POST /api/presentation/shares` makes a live share of the card with its page, embed and data
  URLs and a `shw_` token, which replaces it; a wrong token refuses 403, a delete takes it
  down, and the delete retried with the token answers 204 again;
- `PUT /api/presentation/shares/{id}/import` stores a share of the card under an id the website
  chose, 201 and then 200 on a re-run, refuses a caller without the import principal 403, and
  the token whose digest it stored replaces the share.

`breakdown_step` runs over the CRS reading, four StatVars of two purposes:

- an aggregate by recipient reads it summed, counting four StatVars in `stat_vars_summed` and
  naming the summed version in `derived_roots`, and totals the fixture's points;
- an aggregate by recipient and `crsPurpose` keeps `stat_var_crsPurpose`, whose cells are the
  two purposes' code dcids;
- a filter naming purpose 72040 by its label, its publisher code and its dcid computes one
  frame, totalling that purpose's points;
- that filter under the aggregate reads the sum with the purpose's code as its
  `groupby.codes` selection, which the derived recipe's root options state, and answers the
  frame and values of the same tree over a root stating the groupby with no codes;
- a filter by `GBS`, a text two purposes hold, refuses 422 `breakdown_label_ambiguous` naming
  both;
- the summed version's artifact locations aged past retention through `psql`, the aggregate
  again answers 200 and stores the version's frame under the next renewal, `<digest>#r1` on a
  fresh stack.

Exits 1 on the first failed check.

Run through `scripts/local-stack/stack.sh smoke`.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import secrets
import string
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
import pyarrow.parquet as pq
from upstream import Reading, load_fixture, series_key

from dfo_data_tools.assembler.catalogue import BakedReleaseRegistry

ANALYSIS_ROUTE = "/api/datasets/analysis"
SHARES_ROUTE = "/api/presentation/shares"
WRITE_TOKEN = "x-dfo-write-token"
PRINCIPAL = "x-dfo-principal"
ODA_READING = "oda_germany_to_kenya_ghana_nigeria"
POPULATION_READING = "kenya_population"
CRS_READING = "crs_germany_to_kenya_by_purpose"
PURPOSE_COLUMN = "stat_var_crsPurpose"
COMPOSE_FILE = Path(__file__).with_name("compose.yaml")


class SmokeFailure(Exception):
    pass


def _get(client: httpx.Client, path: str) -> httpx.Response:
    response = client.get(path)
    if response.status_code != 200:
        raise SmokeFailure(f"GET {path} answered {response.status_code}: {response.text[:400]}")
    return response


def check_versions(client: httpx.Client, entry: Mapping[str, object]) -> str:
    body = _get(client, f"/api/datasets/{entry['spec_id']}/versions").json()
    listed = [version["content_version"] for version in body["versions"]]
    if entry["content_version"] not in listed:
        raise SmokeFailure(f"versions of {entry['spec_id']} list {listed}")
    return f"versions lists {entry['content_version']} ({len(listed)} listed)"


def check_manifest(client: httpx.Client, entry: Mapping[str, object]) -> list[Mapping]:
    path = f"/api/datasets/{entry['spec_id']}/{entry['content_version']}"
    manifest = _get(client, path).json()
    if manifest["content_version"] != entry["content_version"]:
        raise SmokeFailure(f"manifest at {path} names {manifest['content_version']}")
    if not manifest["artifacts"]:
        raise SmokeFailure(f"manifest at {path} lists no artifacts")
    return manifest["artifacts"]


def check_observations(client: httpx.Client, entry: Mapping[str, object], reading: Reading) -> str:
    path = f"/api/datasets/{entry['spec_id']}/{entry['content_version']}/observations"
    served = {
        series_key(series["stat_var"]["ref"], [entity["ref"] for entity in series["entities"]]): [
            (point["date"], point["value"]) for point in series["points"]
        ]
        for series in _get(client, path).json()["series"]
    }
    expected = {
        series_key(series.stat_var, list(series.entities.values())): list(series.points)
        for series in reading.series
    }
    if served != expected:
        raise SmokeFailure(f"observations at {path}: served {served}, expected {expected}")
    rows = sum(len(points) for points in served.values())
    return f"observations: {len(served)} series, {rows} points, equal to the fixture"


def check_files(client: httpx.Client, artifacts: Sequence[Mapping]) -> str:
    for artifact in artifacts:
        link = client.get(artifact["url"])
        if link.status_code != 302:
            raise SmokeFailure(f"GET {artifact['url']} answered {link.status_code}: {link.text}")
        location = link.headers["location"]
        download = client.get(location)
        if download.status_code != 200:
            raise SmokeFailure(f"GET {location} answered {download.status_code}")
        digest = "sha256:" + hashlib.sha256(download.content).hexdigest()
        if digest != artifact["artifact_digest"]:
            raise SmokeFailure(f"{location} holds {digest}, not {artifact['artifact_digest']}")
    media = sorted({artifact["media_type"] for artifact in artifacts})
    return f"files: {len(artifacts)} links redirect to bytes matching their digests ({media})"


def _post(
    client: httpx.Client,
    path: str,
    body: object,
    *,
    status: int = 200,
    headers: Mapping[str, str] | None = None,
) -> httpx.Response:
    response = client.post(path, json=body, headers=headers)
    if response.status_code != status:
        raise SmokeFailure(f"POST {path} answered {response.status_code}: {response.text[:400]}")
    return response


def _root(entry: Mapping[str, object]) -> dict[str, object]:
    return {"spec_id": entry["spec_id"], "content_version": entry["content_version"]}


def _expected_quotients(oda: Reading, population: Reading) -> dict[str, float]:
    """German ODA to Kenya over Kenya's population, in each year both readings hold."""
    (to_kenya,) = [
        series for series in oda.series if series.entities["financingRecipient"] == "country/KEN"
    ]
    (people,) = population.series
    persons = dict(people.points)
    return {year: value / persons[year] for year, value in to_kenya.points if year in persons}


def check_quotient(
    client: httpx.Client, oda: Mapping[str, object], population: Mapping[str, object]
) -> Mapping[str, Any]:
    """`quotient_of` of the German ODA reading over Kenya's population, pairing the recipient
    with the place by role. Answers the ref's member naming the derived frame."""
    tree = {
        "verb": "quotient_of",
        "arguments": {"on": {"destination": "place"}},
        "inputs": {"data": _root(oda), "other": _root(population)},
    }
    body = _post(client, ANALYSIS_ROUTE, {"tree": tree}).json()
    ref = body["ref"]
    if body["status"] != "ready" or ref["format_version"] != 2 or len(ref["members"]) != 1:
        raise SmokeFailure(f"analysis answered {body['status']} with ref {ref}")
    (member,) = ref["members"]
    derived = _derived_pair(member)
    if not (
        derived["spec_id"].startswith("ops_") and derived["content_version"].startswith("ocv_")
    ):
        raise SmokeFailure(f"analysis ref names {derived}")
    if [_root(root) for root in member["roots"]] != [_root(oda), _root(population)]:
        raise SmokeFailure(f"analysis ref roots {member['roots']}")
    return member


def _derived_pair(member: Mapping[str, Any]) -> dict[str, str]:
    return {"spec_id": member["spec"]["spec_id"], "content_version": member["content_version"]}


def _derived_path(derived: Mapping[str, str]) -> str:
    return f"/api/datasets/derived/{derived['spec_id']}/{derived['content_version']}"


def check_derived_reads(
    client: httpx.Client,
    member: Mapping[str, Any],
    roots: Sequence[Mapping[str, object]],
    expected: Mapping[str, float],
) -> str:
    """The derived manifest names the frame and its roots, and its Parquet file hashes to the
    ref's artifact digest and holds one row for Kenya in each year with the quotient the
    fixture gives."""
    derived = _derived_pair(member)
    manifest = _get(client, _derived_path(derived)).json()
    named = {"spec_id": manifest["spec_id"], "content_version": manifest["content_version"]}
    if named != derived or [_root(root) for root in manifest["roots"]] != list(map(_root, roots)):
        raise SmokeFailure(f"derived manifest names {named} over {manifest['roots']}")
    path = f"{_derived_path(derived)}/file?format=parquet&bundle=false&layout=frame"
    body = _get(client, path).content
    digest = "sha256:" + hashlib.sha256(body).hexdigest()
    if digest != member["artifact"]["digest"]:
        raise SmokeFailure(f"{path} holds {digest}, not the ref's {member['artifact']['digest']}")
    table = pq.read_table(io.BytesIO(body))
    rows = table.select(["financingRecipient", "time_period", "value"]).to_pylist()
    served = {row["time_period"]: row["value"] for row in rows}
    if {row["financingRecipient"] for row in rows} != {"country/KEN"} or served.keys() != set(
        expected
    ):
        raise SmokeFailure(f"derived file rows {rows}, expected Kenya in {sorted(expected)}")
    off = {
        year: served[year] for year in expected if not math.isclose(served[year], expected[year])
    }
    if off:
        raise SmokeFailure(f"derived file values {off} differ from the fixture's {expected}")
    return (
        f"derived: manifest and Parquet file hashing to the ref's digest, {len(rows)} rows equal "
        "to the fixture's quotients"
    )


def check_latest(client: httpx.Client, derived: Mapping[str, str]) -> str:
    """The bare derived root under `latest` computes the same frame again."""
    body = _post(client, ANALYSIS_ROUTE, {"tree": dict(derived), "latest": True}).json()
    (member,) = body["ref"]["members"]
    again = {"spec_id": member["spec"]["spec_id"], "content_version": member["content_version"]}
    if again != derived:
        raise SmokeFailure(f"latest on {derived} answered {again}")
    return "latest: the derived root answers the same ops_ and ocv_"


def minimal_card_intent(kind: str) -> Mapping[str, object]:
    """The baked intent the local Presentation process uses for this card kind."""
    return BakedReleaseRegistry().pinned().minimal_intents[kind]


def _card(client: httpx.Client, kind: str, derived: Mapping[str, str]) -> Mapping[str, Any]:
    """A card of `kind` on the derived frame, from the release's minimal intent of that kind."""
    intent = {
        **minimal_card_intent(kind),
        "frame_ref": dict(derived),
        "select": {"stat_var": f"dcid:{derived['spec_id']}"},
    }
    # A card create spends its caller's card allowance, named from X-Forwarded-For.
    card = _post(
        client,
        "/api/presentation/components",
        {"intent": intent},
        status=201,
        headers={"X-Forwarded-For": "127.0.0.1"},
    ).json()
    if not card["component_id"].startswith("cmp_") or card["revision"] != 1:
        raise SmokeFailure(f"{kind} create answered {card}")
    return card


def create_card(client: httpx.Client, member: Mapping[str, Any], credited: Sequence[str]) -> str:
    """A table card on the derived frame, whose description names the sources its roots
    credit, `credited`, then the frame's roots, in the ref's order
    (`dfo_data_tools.description.text.blocks.computed_sources`)."""
    card = _card(client, "table", _derived_pair(member))
    named = [source["ref"] for source in card["resolved_payload"]["description"]["sources"]]
    roots = [root["spec_id"] for root in member["roots"]]
    if named != [*credited, *roots]:
        raise SmokeFailure(
            f"card describes sources {named}, not the credited {list(credited)} then the ref "
            f"roots {roots}"
        )
    return card["component_id"]


def stat_card(client: httpx.Client, derived: Mapping[str, str]) -> str:
    """A stat card on the derived frame: its title and its series label."""
    component = _card(client, "stat_card", derived)["resolved_payload"]["component"]
    return (
        f"stat card: title {component['title']['text']!r}, series label {component['label']!r}, "
        f"unit {component['unit']}"
    )


def check_share(client: httpx.Client, component_id: str) -> str:
    """Create a live share of the card, replace it with its token, refuse a wrong token, and
    take it down."""
    site = os.environ["DFO_PUBLIC_SITE_URL"]
    cards = {"cards": [{"component_id": component_id, "revision": 1}]}
    # A direct call names its caller from the rightmost X-Forwarded-For entry.
    response = client.post(
        SHARES_ROUTE, json={**cards, "latest": True}, headers={"X-Forwarded-For": "127.0.0.1"}
    )
    if response.status_code != 201:
        raise SmokeFailure(f"POST {SHARES_ROUTE} answered {response.status_code}: {response.text}")
    share = response.json()
    share_id, token = share["id"], share["write_token"]
    expected = {
        "url": f"{site}/s/{share_id}",
        "embed_url": f"{site}/embed/{share_id}",
        "data_urls": [f"{site}/api/v1/presentation/shares/{share_id}/slots/1/data"],
        "latest": True,
    }
    if {key: share[key] for key in expected} != expected or not token.startswith("shw_"):
        raise SmokeFailure(f"share create answered {share}")
    path = f"{SHARES_ROUTE}/{share_id}"
    # A replace names its caller too: the frames it pins spend that caller's pin allowance.
    caller = {"X-Forwarded-For": "127.0.0.1"}
    replaced = client.put(path, json=cards, headers={WRITE_TOKEN: token, **caller})
    if replaced.status_code != 200 or replaced.json()["revision"] != 2:
        raise SmokeFailure(f"PUT {path} answered {replaced.status_code}: {replaced.text}")
    refused = client.put(path, json=cards, headers={WRITE_TOKEN: "shw_" + "0" * 22, **caller})
    if refused.status_code != 403 or refused.json()["code"] != "write_token_invalid":
        raise SmokeFailure(f"PUT {path} with a wrong token answered {refused.status_code}")
    deleted = client.delete(path, headers={WRITE_TOKEN: token})
    if deleted.status_code != 204:
        raise SmokeFailure(f"DELETE {path} answered {deleted.status_code}: {deleted.text}")
    gone = client.get(path)
    if gone.status_code != 404 or gone.json()["code"] != "not_found":
        raise SmokeFailure(f"GET {path} after the delete answered {gone.status_code}")
    retried = client.delete(path, headers={WRITE_TOKEN: token})
    if retried.status_code != 204:
        raise SmokeFailure(f"a retried DELETE {path} answered {retried.status_code}")
    return (
        f"share {share_id}: created live with its urls and token, replaced to revision 2, "
        "a wrong token refused 403, deleted, then 404, and a retried delete 204"
    )


def check_share_import(client: httpx.Client, component_id: str) -> str:
    """Import a share of the card under an id the website chose, import it again, refuse a
    caller without the import principal, and replace it with the token whose digest it holds."""
    share_id = "".join(secrets.choice(string.ascii_letters + string.digits) for _ in range(8))
    token = "shw_" + secrets.token_urlsafe(16)
    path = f"{SHARES_ROUTE}/{share_id}/import"
    body = {
        "kind": "card",
        "mode": "live",
        "owner": "local-user",
        "created_at": "2026-09-01T10:00:00Z",
        "title": "Imported",
        "slots": [{"component_id": component_id, "revision": 1, "frame": None}],
        "payload": None,
        "write_token_sha256": hashlib.sha256(token.encode()).hexdigest(),
    }
    principal = {PRINCIPAL: os.environ["PRESENTATION_SHARE_IMPORT_PRINCIPAL"]}
    refused = client.put(path, json=body, headers={PRINCIPAL: "local-refresh-principal"})
    if refused.status_code != 403 or refused.json()["code"] != "share_import_not_permitted":
        raise SmokeFailure(f"PUT {path} as another principal answered {refused.status_code}")
    for status in (201, 200):
        answer = client.put(path, json=body, headers=principal)
        if answer.status_code != status or answer.json() != {
            "id": share_id,
            "imported": status == 201,
        }:
            raise SmokeFailure(f"PUT {path} answered {answer.status_code}: {answer.text}")
    cards = {"cards": [{"component_id": component_id, "revision": 1}]}
    replaced = client.put(
        f"{SHARES_ROUTE}/{share_id}",
        json=cards,
        headers={WRITE_TOKEN: token, "X-Forwarded-For": "127.0.0.1"},
    )
    if replaced.status_code != 200 or replaced.json()["revision"] != 2:
        raise SmokeFailure(f"a replace of the imported share answered {replaced.status_code}")
    return (
        f"share import {share_id}: another principal refused 403, imported 201, again 200, "
        "and its website token replaced it"
    )


def analysis_step(
    client: httpx.Client,
    seeded: Mapping[str, Mapping[str, object]],
    readings: Mapping[str, Reading],
) -> list[str]:
    """Divide the German ODA reading by Kenya's population, read the derived frame back, read
    it again under `latest`, and draw and share a card of it. Answers a line per check."""
    oda, population = seeded[ODA_READING], seeded[POPULATION_READING]
    member = check_quotient(client, oda, population)
    derived = _derived_pair(member)
    expected = _expected_quotients(readings[ODA_READING], readings[POPULATION_READING])
    credited = [
        reading.series[0].facet.provenance
        for reading in (readings[ODA_READING], readings[POPULATION_READING])
    ]
    component_id = create_card(client, member, credited)
    return [
        f"analysis: quotient_of answered {derived['spec_id']} {derived['content_version']}",
        check_derived_reads(client, member, [oda, population], expected),
        check_latest(client, derived),
        f"card: {component_id} on the derived frame, describing its roots' sources and its roots",
        stat_card(client, derived),
        check_share(client, component_id),
        check_share_import(client, component_id),
    ]


def _aggregate(data: Mapping[str, Any], group_by: Sequence[str]) -> dict[str, Any]:
    return {
        "verb": "aggregate",
        "arguments": {"aggregation": "sum", "group_by": list(group_by)},
        "inputs": {"data": dict(data)},
    }


def _purpose_filter(data: Mapping[str, Any], value: str) -> dict[str, Any]:
    predicate = {"kind": "category_match", "column": PURPOSE_COLUMN, "values": [value]}
    return {"verb": "filter", "arguments": {"predicates": [predicate]}, "inputs": {"data": data}}


def _frame_rows(client: httpx.Client, body: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The rows of the frame-layout file of the derived frame `body`'s ref names."""
    (member,) = body["ref"]["members"]
    path = f"{_derived_path(_derived_pair(member))}/file?format=parquet&bundle=false&layout=frame"
    return pq.read_table(io.BytesIO(_get(client, path).content)).to_pylist()


def check_summed(
    client: httpx.Client, crs: Mapping[str, object], reading: Reading
) -> tuple[str, Mapping[str, Any]]:
    """An aggregate by recipient over the CRS reading reads it summed over its StatVars. Answers
    a line and the 200 body."""
    body = _post(client, ANALYSIS_ROUTE, {"tree": _aggregate(_root(crs), ["destination"])}).json()
    (derived,) = body["derived_roots"] or [{}]
    expected = [
        {
            "spec_id": crs["spec_id"],
            "content_version": derived.get("content_version"),
            "count": len(reading.stat_vars),
        }
    ]
    if (
        body["stat_vars_summed"] != expected
        or derived.get("base_content_version") != crs["content_version"]
    ):
        raise SmokeFailure(
            f"summed read answered stat_vars_summed {body['stat_vars_summed']}, derived_roots "
            f"{body['derived_roots']}"
        )
    total = sum(row["value"] for row in _frame_rows(client, body))
    held = sum(value for series in reading.series for _, value in series.points)
    if not math.isclose(total, held):
        raise SmokeFailure(f"summed read totals {total}, the fixture {held}")
    return (
        f"summed root: {len(reading.stat_vars)} StatVars summed into {body['rows']} rows "
        f"totalling the fixture's {held:,.0f}"
    ), body


def check_dcid_cells(client: httpx.Client, crs: Mapping[str, object], reading: Reading) -> str:
    """Grouping by the purpose keeps it as `stat_var_crsPurpose`, whose cells are code dcids."""
    tree = _aggregate(_root(crs), ["destination", "crsPurpose"])
    body = _post(client, ANALYSIS_ROUTE, {"tree": tree}).json()
    cells = {row[PURPOSE_COLUMN] for row in _frame_rows(client, body)}
    expected = {dcid.split("_")[-2] for dcid in reading.stat_vars}
    if PURPOSE_COLUMN not in body["role_keys"] or cells != expected:
        raise SmokeFailure(f"purpose cells {cells}, expected the dcids {expected}")
    return f"dcid cells: {PURPOSE_COLUMN} holds {sorted(cells)}"


def check_purpose_filters(client: httpx.Client, crs: Mapping[str, object], reading: Reading) -> str:
    """A filter naming one purpose by its label, its publisher code and its dcid keeps the same
    rows, the fixture's points of that purpose, and computes one frame."""
    dcid = "CRSPurposeCode72040"
    frames: set[str] = set()
    for value in ("emergency food assistance", "72040", dcid):
        tree = _aggregate(_purpose_filter(_root(crs), value), ["destination"])
        body = _post(client, ANALYSIS_ROUTE, {"tree": tree}).json()
        frames.add(body["frame_content_version"])
        total = sum(row["value"] for row in _frame_rows(client, body))
        held = sum(
            value
            for series in reading.series
            if series.stat_var.endswith(f"_{dcid}_Nominal")
            for _, value in series.points
        )
        if not math.isclose(total, held):
            raise SmokeFailure(f"the filter by {value!r} totals {total}, the fixture {held}")
    if len(frames) != 1:
        raise SmokeFailure(f"the three spellings of {dcid} computed frames {frames}")
    return f"purpose filters: a label, a publisher code and a dcid keep one frame {frames.pop()}"


def check_selected_codes(client: httpx.Client, crs: Mapping[str, object]) -> str:
    """A purpose filter under an aggregate reads the sum it infers with the purpose's code as a
    `groupby.codes` selection, and answers the frame of the same tree over a root stating that
    groupby with no codes."""
    dcid = "CRSPurposeCode72040"
    groupby = {"by": ["crsPurpose", "time_period"], "op": "sum"}
    stated = {**_root(crs), "rendering": {"groupby": groupby}}
    pushed, unpushed = (
        _post(
            client,
            ANALYSIS_ROUTE,
            {"tree": _aggregate(_purpose_filter(root, dcid), ["destination"])},
        ).json()
        for root in (_root(crs), stated)
    )
    (member,) = pushed["ref"]["members"]
    recipe = _get(client, _derived_path(_derived_pair(member))).json()["recipe"]
    (options,) = [root["options"] for root in recipe["roots"]]
    if options.get("groupby") != {**groupby, "codes": {"crsPurpose": [dcid]}}:
        raise SmokeFailure(f"the filtered sum's root options are {options}")
    (unpushed_member,) = unpushed["ref"]["members"]
    if "codes" in unpushed_member["roots"][0]["rendering"]["groupby"]:
        raise SmokeFailure(f"the stated groupby read {unpushed_member['roots']}")
    answer = ("frame_content_version", "output_digest", "rows")
    values = [
        sorted(row["value"] for row in _frame_rows(client, body)) for body in (pushed, unpushed)
    ]
    if (
        [pushed[key] for key in answer] != [unpushed[key] for key in answer]
        or not values[0]
        or values[0] != values[1]
    ):
        raise SmokeFailure(f"the selected sum answered {pushed}, the unselected {unpushed}")
    return (
        f"selected codes: the filter by {dcid} sums with codes {options['groupby']['codes']}, "
        f"answering the unselected frame {pushed['frame_content_version']}"
    )


def check_ambiguous_label(client: httpx.Client, crs: Mapping[str, object]) -> str:
    """A label two purposes share refuses with both as candidates."""
    tree = _aggregate(_purpose_filter(_root(crs), "GBS"), ["destination"])
    problem = _post(client, ANALYSIS_ROUTE, {"tree": tree}, status=422).json()
    candidates = sorted(one["dcid"] for one in problem.get("fix", {}).get("candidates", ()))
    if problem["code"] != "breakdown_label_ambiguous" or candidates != [
        "CRSPurposeCode510",
        "CRSPurposeCode51010",
    ]:
        raise SmokeFailure(f"the label 'GBS' answered {problem}")
    return f"ambiguous label: 'GBS' refused breakdown_label_ambiguous with {candidates}"


def _psql(sql: str) -> str:
    """`sql` run as the migrator on the stack's datasets database; its unaligned output."""
    command = [
        *("docker", "compose", "-f", str(COMPOSE_FILE), "exec", "-T", "postgres"),
        *("psql", "-v", "ON_ERROR_STOP=1", "-U", "dfo_local_migrator", "-d", "datasets"),
        *("-tAc", sql),
    ]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise SmokeFailure(f"psql answered {done.returncode}: {done.stderr}")
    return done.stdout.strip()


def check_expired_rerender(client: httpx.Client, crs: Mapping[str, object], first: Mapping) -> str:
    """The summed root's derived version aged past retention renders again on the next request,
    which answers 200 and stores the stored frame again under the next renewal's object name,
    `<digest>#r1` on a fresh stack."""
    (derived,) = first["derived_roots"]
    version = derived["content_version"]
    if not version.startswith("cv_") or not version.isascii():
        raise SmokeFailure(f"derived root {derived}")
    of_version = (
        "artifact_digest IN (SELECT artifact_digest FROM datasets.version_artifact "
        f"WHERE content_version = '{version}'"
    )
    stored_frame = f"WHERE {of_version} AND rendering->>'format' = 'frame')"
    renewals = {
        int(n)
        for n in _psql(f"SELECT renewal FROM datasets.artifact_location {stored_frame}").split()
    }
    if len(renewals) != 1:
        raise SmokeFailure(f"{version}'s stored frame is held at renewals {renewals}")
    renewed = f"#r{renewals.pop() + 1}"
    aged = _psql(
        "UPDATE datasets.artifact_location SET stored_at = '2000-01-01T00:00:00+00:00' "
        f"WHERE {of_version}) RETURNING artifact_digest"
    )
    if not aged:
        raise SmokeFailure(f"no artifact location of {version} to age")
    again = _post(client, ANALYSIS_ROUTE, {"tree": _aggregate(_root(crs), ["destination"])})
    names = _psql(f"SELECT object_name FROM datasets.artifact_location {stored_frame}").split()
    if not names or not all(name.endswith(renewed) for name in names):
        raise SmokeFailure(f"after the re-render {version}'s stored frame is at {names}")
    if again.json()["frame_content_version"] != first["frame_content_version"]:
        raise SmokeFailure(f"the re-rendered answer {again.json()} differs from {first}")
    return f"expired re-render: {version} aged, answered 200, stored frame renewed as {names}"


def breakdown_step(client: httpx.Client, crs: Mapping[str, object], reading: Reading) -> list[str]:
    """The checks over the CRS reading's coded, summable purpose axis. Answers a line each."""
    summed, first = check_summed(client, crs, reading)
    return [
        summed,
        check_dcid_cells(client, crs, reading),
        check_purpose_filters(client, crs, reading),
        check_selected_codes(client, crs),
        check_ambiguous_label(client, crs),
        check_expired_rerender(client, crs, first),
    ]


def main() -> int:
    seeded = json.loads(Path(os.environ["LOCAL_STACK_SEEDED"]).read_text())
    readings = {reading.name: reading for reading in load_fixture().readings}
    if not seeded:
        print("no seeded readings; run `stack.sh seed` first", file=sys.stderr)
        return 1
    checks = 0
    with httpx.Client(base_url=os.environ["LOCAL_STACK_BASE_URL"], timeout=60) as client:
        try:
            for entry in seeded:
                print(f"{entry['name']} {entry['spec_id']} {entry['content_version']}")
                print(f"  {check_versions(client, entry)}")
                artifacts = check_manifest(client, entry)
                print(f"  manifest: {len(artifacts)} artifacts")
                print(f"  {check_observations(client, entry, readings[entry['name']])}")
                print(f"  {check_files(client, artifacts)}")
                checks += 4
            by_name = {str(entry["name"]): entry for entry in seeded}
            for line in analysis_step(client, by_name, readings):
                print(line)
                checks += 1
            crs = by_name[CRS_READING]
            for line in breakdown_step(client, crs, readings[CRS_READING]):
                print(line)
                checks += 1
        except SmokeFailure as failure:
            print(f"FAILED: {failure}", file=sys.stderr)
            return 1
    print(f"smoke passed: {checks} checks over {len(seeded)} readings")
    return 0


if __name__ == "__main__":
    sys.exit(main())
