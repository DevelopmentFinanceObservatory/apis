# Use v2 through the existing MCP address

Keep the address and tool names that MCP clients use today. The MCP server in `ai` calls the private v2 API with its service identity. A client can ask for data, rank the results, and draw a chart without knowing the private API address or obtaining a DFO service credential.

This is part of the consumer migration through Step 6. Rehearse it on the six [test branches](handover.md#test-revisions) before switching traffic. Keep the public API hostname, mounting `/v2/mcp` inside `apis`, and retiring the current MCP server for the [Step 7 decision](../../07-migration.md#step-7-go-or-no-go-the-public-host-and-the-mcp-adapter). Keep `DFO_V2_MOUNT_MCP` off.

## What has to work

The current [tool catalogue](https://github.com/DevelopmentFinanceObservatory/ai/blob/746cf3af3a11bb461bf07c2cdd990bf02eac1c36/services/harness/src/harness/public_mcp/catalogue.py#L70) includes `export_data`. The future [seven-tool contract](../../05-target-contract.md#mcp-tools) includes `refine` instead. Keep existing clients working throughout this migration. Any change to the public tool list needs its own compatibility check.

| Current tool | Evidence required before switching |
| --- | --- |
| `search` | Observe `POST /v2/search/resolve`. A question with several interpretations must give the caller a choice. |
| `get_data` | Use the selected dataset. Verify the version, job completion, typed rows, and file contents. Keep the dataset ID and content version together. |
| `run_steps` | Derive through `POST /v2/datasets` with that exact input version. Build the result through the version routes. Check the actual rows, units, warnings, and output version. Never silently substitute the newest version or send a v2 frame to the legacy runner. |
| `chart` | Draw the derived result through the v2 component routes. Verify the caller and source version. Refuse an unauthorised write and a stale edit. |
| `describe` | Read the component back and check the version it drew. Exercise Graph and source lookups, including the remaining catalogue count read. |
| `export_data` | Download the exact result from outside the private network through the website's `/v2` proxy. Verify the redirect, rows, and version. Keep private service addresses and credentials out of the response. |
| `get_skill` | Check the local guides against the actual tool list and supported operations. Check every suggested follow-up call. |

## A single conversation is the release test

Ask for aid by country in one year, choose a dataset, and fetch it. Advance the source to a newer version with a different ranking. Ask for the top five from the fetched result, chart them, read back the chart, and download the result. Compare all five countries, their order, and their values with an independent calculation over the original file. Repeat with a withdrawn input and confirm that the old data cannot be retrieved. Exercise a queued build and a retry without creating an extra chart.

Run through the public MCP transport against the private services. Record the six commits, tool names, upstream routes, result codes, and version IDs. Keep question text, keys, and signed links out of logs. Fail if a native data operation takes a v1 fallback, if an unrecognised input selects a default, or if a response drops a warning. Check issued legacy references separately. Rehearse switching back before retiring any reader.

## Current evidence

The [native rank adapter](https://github.com/DevelopmentFinanceObservatory/ai/blob/7481fb1d4ccc97fd674c001efa052d221aaf8ed4/services/harness/src/harness/public_mcp/tools/steps/native_rank.py) supports `rank` and `top_n` for one calendar year and one comparable value per member of a single role. It reads the canonical version behind a typed rendering. Unconfirmed identities and unsupported ranking options refuse explicitly. Check other public operations and their suggested next calls before rollout.

The HTTP probe fetched a version, advanced the source, then called both ranking operations. Both returned Kenya and Nigeria from the original version. A fresh read put Ghana first. In a separate conversation through the website’s `/mcp` proxy, `get_skill`, `get_data`, `run_steps`, `export_data`, `chart`, and `describe` worked together. The chart used the ranked version, and the CSV matched the digest and both values. The test used a local website and storage emulator. A tokenless write without the end caller’s address returned 400. The website’s address-based relay succeeded.

The first [top-five rehearsal](rehearsal/run-mcp-five.sh) stopped before ranking. Six countries returned 11 rows because Ethiopia also had five earlier years. The probe now selects 2023 before checking the six distinct countries. Rerun it and confirm the original result ends with Tanzania even after Ghana enters the top five. Use the full services for Search, Graph, browser downloads, withdrawal, and rollback. Verify a queued build and retry, and check that every native data request stays on v2. Keep the public host decision separate.
