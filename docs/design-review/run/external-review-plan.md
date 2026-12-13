# Plan: external review round

Goal: write the agreed rulings (`rulings.md`) into the design, fix the identity prototype, then give the owner an overview artifact.

Wave 1, parallel, disjoint files:

- [ ] A. `05-target-contract.md` and `appendix-c-codes.md` (rulings tagged [05], [C])
- [ ] B. `06-target-architecture.md` (rulings tagged [06])
- [ ] C. `07-migration.md` and `README.md` (rulings tagged [07], [R])
- [ ] D. `experiments/identity-v2/` and its entry in `experiments/README.md` (ruling 1.7)

Wave 2, after A:

- [ ] E. `experiments/contract-trial/` brought into line with 05 (ruling 8.2), checks re-run
- [ ] F. Cold read of 05, 06, 07, README against the rulings and against each other

Then:

- [ ] Fix pass on F's findings
- [ ] Overview artifact: three content agents in parallel (design overview, decisions, renames), assembled and published
- [ ] Vale, prettier, structure checks, commit, push
- [ ] Hand back: designs ready for the owner's read

Verification recipe: `check_examples.py` (0 invalid, 0 unmapped), `validate_mock.py` (0 failed), vale on every edited file (no new hits), prettier --check, 05/06 cache tables identical, `git status` shows nothing under src/, packages/, tests/.
