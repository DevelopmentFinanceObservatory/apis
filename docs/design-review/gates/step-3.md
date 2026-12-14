# Step 3 · Identity version 2

Claimed by Jorge Rivera with Codex on 14 December 2026. Status **in progress**. Steps 2 and 3 use separate worktrees and keep their gate order.

[Draft apis PR #812](https://github.com/DevelopmentFinanceObservatory/apis/pull/812) carries the brief. Its head is `2fa55c40` against `ed8ef268` on `v2`. It adds the pure base canonicaliser and seven candidate vectors with a synthetic taxonomy family. Its focused identity and pilot tests passed (22 tests) with `just test tests/apis/datasets/identities/test_identity_v2.py tests/scripts/test_identity_pilot.py`. Ruff and type checking passed.

The analytics dbt models read recorded events. The migration plan already names the analytics jobs that call the API. The earlier pause was based on a misclassification of the log readers. Work continues on #812.

The shared OpenAPI grammar, frozen production taxonomy, importer, runtime wiring, and complete vector replay remain pending. The registry rehearsal and its collision report have yet to run on the scrubbed v2 clone. No step 3 gate, merge, or setting change has taken place.
