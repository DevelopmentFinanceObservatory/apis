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

The [combined tool test](https://github.com/DevelopmentFinanceObservatory/ai/blob/746cf3af3a11bb461bf07c2cdd990bf02eac1c36/services/harness/tests/public_mcp/test_combined.py#L696) exercises individual tools with different inputs. Its analysis fixture is separate from the version returned by `get_data`. The [legacy runner](https://github.com/DevelopmentFinanceObservatory/ai/blob/746cf3af3a11bb461bf07c2cdd990bf02eac1c36/services/analysis-mcp/src/analysis_mcp/runner/tree.py#L264) refuses that version. Start with this boundary. Preserve the refusal on the legacy route and implement native derivation before enabling the switch. Check every advertised operation and its recovery instructions before declaring parity.
