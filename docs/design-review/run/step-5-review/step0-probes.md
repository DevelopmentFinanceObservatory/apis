# Step 0 probes: v1 doors against a /v2 dataset id

Rig http://127.0.0.1:8083, apis step5-int at 5d2ceb018, identity version 2, live dev graph.

## Setup
- POST /v2/search/resolve {"question": "total ODA from France to Kenya 2020-2022"} -> 200, status definite, parts[0].dataset.id = spec_2ee84b3cac331a9c197255172106d1b8
- GET /v2/datasets/{id} -> 200, kind base, identity_version 2, latest_version null. Definition:
```json
{"facets": {"provenance": "provenance/ONEDAC2aBilateral"}, "family": "provenance/OECDDAC2A@FinancialFlow|amount|measuredValue|Nominal|", "identity_version": 2, "roles": {"provider": ["country/FRA"], "recipient": ["country/KEN"]}, "shape": {"measure": "amount", "measurement_qualifier": "Nominal", "population_type": "FinancialFlow", "slots": {"dac2aAidType": "DAC2aAidType206", "financialFlowType": "Disbursement", "nettingBasis": "Net"}, "stat_type": "measuredValue"}, "window": {"from": 2020, "kind": "range", "to": 2022}}
```
- POST /v2/datasets/{id}/versions (Prefer: wait=60, body {}) -> 201, version cv_b3866ab7a1bc34036f3aa7ef9298f4c9, 3 rows.

## Door 1: POST /api/datasets (v1 mint), body as data-mcp attempt_mint builds it, scope {}
Request (a), without_party_totals true:
```json
{"schema_version": 1, "input": {"kind": "spec_id", "spec_id": "spec_2ee84b3cac331a9c197255172106d1b8", "scope": {}, "definition": {"schema_version": 1, "spec_id": "spec_2ee84b3cac331a9c197255172106d1b8", "identity": "<definition above>"}}, "options": {"format": "parquet", "bundle": false, "layout": "frame", "columns": ["party_class", "party_kind", "party_whole"], "without_party_totals": true}}
```
Request (b), stat_vars sum: the same body with options {format, bundle, layout, groupby: {by: [time_period], op: sum}}.
Responses (a) and (b), both 409:
```json
{"type":"/codes/spec_not_exportable","title":"Spec Not Exportable","status":409,"detail":"Version 2 requires the v2 data path","code":"spec_not_exportable","trace_id":"63dd9eb2a06343fca577c4ccfed8acad","capability_version":"dset_a3131a8b05d77abb","retryable":false}
{"type":"/codes/spec_not_exportable","title":"Spec Not Exportable","status":409,"detail":"Version 2 requires the v2 data path","code":"spec_not_exportable","trace_id":"8e63a3ca79584918a40992a1d455c5b1","capability_version":"dset_a3131a8b05d77abb","retryable":false}
```

## Door 2: POST /api/datasets/analysis, root naming the v2 version's frame pair
Request:
```json
{"tree":{"verb":"aggregate","arguments":{"aggregation":"sum","group_by":["time_period"]},"inputs":{"data":{"spec_id":"spec_2ee84b3cac331a9c197255172106d1b8","content_version":"cv_b3866ab7a1bc34036f3aa7ef9298f4c9","rendering":{"without_party_totals":false,"columns":[]}}}},"latest":false}
```
Response 404, and the same 404 with latest true:
```json
{"type":"/codes/snapshot_not_found","title":"Snapshot Not Found","status":404,"detail":"the frame spec_2ee84b3cac331a9c197255172106d1b8, cv_b3866ab7a1bc34036f3aa7ef9298f4c9 cannot be read: no such version is stored. Run the analysis with latest=True to read its dataset's current version","code":"snapshot_not_found","trace_id":"dc83c872fe824a408da61f28fbb1eec0","capability_version":"dset_a3131a8b05d77abb","retryable":false,"retry_mode":"correct_and_retry","fix":{"spec_id":"spec_2ee84b3cac331a9c197255172106d1b8","content_version":"cv_b3866ab7a1bc34036f3aa7ef9298f4c9","latest":true}}
```

## Result
- Mint, without_party_totals: refused, 409 spec_not_exportable, detail "Version 2 requires the v2 data path".
- Mint, stat_vars sum: refused, 409 spec_not_exportable, same detail.
- Analysis: refused, 404 snapshot_not_found ("no such version is stored"); the v1 door does not know the frame pair, and no 409 names the v2 path.
