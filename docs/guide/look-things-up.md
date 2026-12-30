---
description: Find the id of a place, organisation, code, or indicator, list what belongs to it, and read a source's documentation.
---

# How to look up names and codes

Every place, organisation, code, source, and indicator is a node with an id, such as `country/NGA` or `CRSPurposeCode12220`. The three routes under `/v2/graph/node` find nodes and describe them. A question or an edit can then name a node by its id.

You need `curl` and `jq`, [uv](https://docs.astral.sh/uv/) for the last example, and the address of the API.

```bash
export DFO_API=https://developmentfinance.org
```

## Find a node by name

Send up to 25 names, one `name` each.

```bash
curl -fsSG "$DFO_API/v2/graph/node" \
  --data-urlencode "name=Nigeria" \
  --data-urlencode "name=Congo" \
  --data-urlencode "name=basic health care" \
  --data-urlencode "name=Sahel" \
  | jq -c '.items[] | {name, status, node: .node.id, choices: [.choices[]?.id]}'
```

```json
{"name":"Nigeria","status":"found","node":"country/NGA","choices":[]}
{"name":"Congo","status":"ambiguous","node":null,"choices":["country/COD","country/COG"]}
{"name":"basic health care","status":"found","node":"CRSPurposeCode12220","choices":[]}
{"name":"Sahel","status":"not_held","node":null,"choices":[]}
```

`found` gives one node. `ambiguous` gives several `choices`, for you to pick from. `not_held` means that no node has that name.

## Read nodes by id

Send up to 50 ids, one `id` each. An id that doesn't exist comes back with the status `not_held`.

```bash
curl -fsS "$DFO_API/v2/graph/node?id=country/NGA&id=CRSPurposeCode12220" \
  | jq -c '.items[] | {id, kind, label}'
```

```json
{"id":"country/NGA","kind":"place","label":"Nigeria"}
{"id":"CRSPurposeCode12220","kind":"code","label":"basic health care (CRS Purpose)"}
```

`kind` is `place`, `group`, `organisation`, `indicator`, `source`, `code`, `class`, `property`, or `other`.

## Check the years an indicator covers

`/v2/graph/node/detail` describes one node in full. For an indicator, add a `place` to get the years with data there.

```bash
curl -fsS "$DFO_API/v2/graph/node/detail?id=Count_Person&place=country/KEN" \
  | jq '{label, first: .coverage.years[0], last: .coverage.years[-1], complete: .coverage.complete}'
```

```json
{
  "label": "Total population",
  "first": 1960,
  "last": 2025,
  "complete": true
}
```

## Read a source's documentation

The same route has the documentation of a source: its publisher, citation, licence, the years it covers, and each step the DFO applied to it.

```bash
curl -fsS "$DFO_API/v2/graph/node/detail?id=provenance/OECDCreditorReportingSystem" \
  | jq '.documentation | {
      publisher: .details.publisher,
      years: .scope_and_units.years_covered,
      granularity: .scope_and_units.granularity,
      steps: [.transformation_log[].transformation]
    }'
```

```json
{
  "publisher": "Organisation for Economic Co-operation and Development (OECD)",
  "years": "1973-2025",
  "granularity": "Annual, by provider and recipient",
  "steps": [
    "Download the source data",
    "Mark the partial year",
    "Exclude donor core contributions to multilaterals",
    "Standardise providers and recipients",
    "Select dimensions",
    "Aggregate totals"
  ]
}
```

`gaps` names the fields the source has no documented value for.

## List what belongs to a node

`/v2/graph/node/members` lists the members of a node by `relation`.

| Relation | For | Lists |
| --- | --- | --- |
| `includes` | A group or region | Its countries |
| `code` | A code list | Every code in it |
| `child` | A code | The codes directly below it |
| `dataset` | A publisher | Its datasets |
| `variable` | A dataset, most `provenance/` sources, or a place | Its indicators |

```bash
curl -fsS "$DFO_API/v2/graph/node/members?id=CRSPurposeCode122&relation=child&page_size=3" \
  | jq -c '.count, (.items[] | {id, code, label})'
```

```json
9
{"id":"CRSPurposeCode12220","code":"12220","label":"basic health care"}
{"id":"CRSPurposeCode12230","code":"12230","label":"basic health infrastructure"}
{"id":"CRSPurposeCode12240","code":"12240","label":"basic nutrition"}
```

A page has 50 items unless `page_size` asks for up to 500. While a response has a `next_page_token`, send it back as `page_token` with the same parameters. `count` is the size of the whole list, where it is known. `gaps`, where present, names what the list lacks, such as `membership_incomplete`.

`includes` lists countries. For the rest, set `projection` to `territories`, `other_states`, `former_states`, or `institutions`. A group with dated membership also takes `as_of`. The European Union had 28 members at the start of 2015.

```bash
curl -fsS "$DFO_API/v2/graph/node/members?id=EuropeanUnion&relation=includes&as_of=2015-01-01" | jq '.count'
```

```text
28
```

## Browse by kind

With no name or id to start from, list a `kind`. This lists the code lists and how many codes each has.

```bash
curl -fsS "$DFO_API/v2/graph/node?kind=code" | jq -c '.items[] | {id, label, count}'
```

```json
{"id":"CRSCooperationModalityEnum","label":"modality","count":36}
{"id":"CRSPurposeCodeEnum","label":"sector","count":362}
{"id":"CRSTypeOfFinanceEnum","label":"instrument","count":72}
{"id":"CRSTypeOfFlowEnum","label":"flow","count":11}
{"id":"ClimateChangePolicyObjectiveEnum","label":"climate objective","count":5}
{"id":"DAC1AidTypeEnum","label":"aid type","count":148}
{"id":"DAC2aAidTypeEnum","label":"aid type","count":21}
{"id":"DAC2bAidTypeEnum","label":"official flow type","count":12}
{"id":"IATITransactionTypeEnum","label":"transaction type","count":7}
```

## Download every indicator

The complete list of indicators is one Parquet file, with the columns `stat_var`, `name`, `origins`, `datasets`, and `sources`.

```bash
curl -fsSL "$DFO_API/v2/graph/node?kind=indicator&format=parquet" -o indicators.parquet

uv run --with pyarrow python -c '
import pyarrow.compute as pc
import pyarrow.parquet as pq

table = pq.read_table("indicators.parquet")
print(table.num_rows, "indicators")
matches = table.filter(pc.match_substring_regex(table["name"], "(?i)remittances"))
for row in matches.slice(0, 3).to_pylist():
    print(row["stat_var"], "|", row["name"])
'
```

```text
213312 indicators
Amount_Remittance_InwardRemittance | Inward Remittances
Amount_Remittance_InwardRemittance_AsFractionOf_Amount_EconomicActivity_GrossDomesticProduction_Nominal | Inward Remittances as a Percentage of Nominal Gross Domestic Production
Amount_Remittance_OutwardRemittance | Outward Remittances
```

## Troubleshooting

- `400 request_invalid` on an id that starts with `dcid:`. Remove the prefix.
- `404 not_found` on the detail or members route. No node has that id.
- `400 request_invalid` with the parameter `relation`. The node has no list of that kind.
- `400 request_invalid` with the parameter `as_of`. The group's membership has no dates.

## Next

[How to resolve a question](resolve-a-question.md#send-the-pieces-yourself) shows how to use a node id in a question.
