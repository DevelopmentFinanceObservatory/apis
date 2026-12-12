# Plan: contract trial and estimate calibration

Goal: test whether an agent or developer can use `/v2` as written, and measure how fast this team's way of working does a sized piece of the plan.

## Slices

- [x] C1 OpenAPI 3.1 document for the 20 core routes and `POST /v2/mcp` (Opus). Owns `experiments/contract-trial/openapi.yaml`, `check_examples.py`. Fails if: the document does not validate; an example in 05 does not validate against its route's schema; 05 leaves a shape undefined so the schema has to guess. Output: the list of gaps and contradictions found in 05.
- [ ] C4 Calibration trial (Sonnet, scoped), parallel with C1. Deletions D3 then D1 of `07-migration.md` section 2 in a scratch worktree. Records wall time, diff size and test results for both. Fails if: a "no caller" claim in the plan is false, or the tests cannot be made to pass. Output: `experiments/calibration/` patch files and timings.
- [ ] C2 Mock server and tool wrapper (Sonnet, scoped by C1). Owns `mock_server.py`, `fixtures/`, `dfo_tool.py`, `replay_journeys.py`. Serves the 20 routes from fixtures built from the projected recorded answers, with a job that outlasts a wait, an expired version, a stale dataset, a refusal with alternatives, a row ceiling and a pending xlsx. `dfo_tool.py` gives the seven MCP tools with the 2,000-character text rule and logs every call. Fails if: a response does not validate against C1, or a journey in 05 section 6 cannot be replayed.
- [ ] C3 Agent trial (coordinator runs it). Fresh agents on two models get the tool descriptions and tasks, nothing else. A developer variant gets only the quickstart. Measures: task success, tool calls a task, HTTP calls a tool call, problems met and recovered, characters a response. Fails if: the task "fetch an indicator and state its latest value" takes more than two tool calls at the median (Q-15 target is one); any `fix` problem is recovered by neither model; an agent needs a fact that no response gave it.
- [ ] Review: check the mock against the contract, read every trial transcript finding against the log.
- [ ] Fold findings into 05, the experiments README and the estimate section of the README. Commit, push, hand back.

Order: C1 and C4 in parallel, then C2, then C3.

## Open decisions

None blocks the first slice.
