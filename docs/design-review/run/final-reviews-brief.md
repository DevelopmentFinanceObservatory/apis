# Brief: three last reviews of the design

Request (owner, 12 December 2026): "Yes do the reviews etc that you can do now", after I proposed three reviews.

1. Check the migration plan's factual claims against the code, for every step and every deletion not yet tried.
2. A cold read of the contract and its sibling documents for contradictions, after about 330 lines of 05 changed today.
3. A threat model of the public surface, before step 7 opens a public host.

Dials: research and review only. Sonnet for code-claim checks, Opus for the cold read and the threat model. No production code changes. No pull request. Commit findings and document fixes on `cc/festive-bardeen-ga77ab`. Do not read anything named `apis-reorg-run`. Consumer and infra clones under `/home/user/developmentfinanceobservatory/` are read-only.

Anything that changes the design goes to the owner before the documents change. Corrections of fact (a wrong count, a wrong file, a contradiction between two documents where one is plainly the intended one) are fixed directly.
