# Plan: three last reviews

- [x] R1 Plan claims against code, seven agents (Sonnet): a) step 3, b) step 4 in apis, c) step 4 in consumers, d) step 5 in apis, e) step 5 in consumers, f) deletions D2 and D4 to D8, g) steps 0, 1, 2, 6, 7.
- [x] R2 Cold read of 05, 06, 07, appendix C and openapi.yaml for contradictions (Opus).
- [x] R3 Threat model of the public surface (Opus).
- [x] Triage: read every finding against the source, sort into fix now, owner decision, leave.
- [x] Fix pass on the documents, rerun check_examples, vale.
- [x] Commit, push, hand back with owner decisions.

Verification: `check_examples.py` reports 0 invalid; vale prints nothing new on edited files; 05 and 06 cache tables identical.
