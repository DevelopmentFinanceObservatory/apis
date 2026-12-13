# The estimate at the team's pace

## Verdict

The plan in `07-migration.md` is about eight to twelve weeks of full-time work for the team that built today's service, roughly three times the first build. On the calendar that is about four months with the team full-time and six to nine months at the first build's rhythm. The conventional figure for the same plan is 63 to 91 engineer-weeks. Typing accounts for almost all of the difference. Waiting accounts for none of it.

## The question

The owner puts the build of today's service at about three weeks of full-time work by a mixed team of people and agents, done without a scoped plan. How long does the scoped plan take at that pace?

## Method

1. **The record.** `history.py` reads `origin/main` from the first commit after the import snapshot. It groups commits into sessions, counts lines added and removed by directory, counts `fix` and `feat` subjects, and blames every file to find how many added lines survive.
2. **Three past changes of the size of a plan step.** `changes.py` selects the commits of the graph release cutover, the engine move with the share import, and the recipe schema cutover. It measures days from first commit to last, `fix` commits after the first `feat`, and active hours two ways (the share of commits in the sessions that touched the change, and the whole of those sessions).
3. **The pipeline.** `gh_summary.py` summarises the last 100 CI runs, the last 100 eval gate runs and the last 100 closed pull requests.
4. **A timed trial.** One agent took two deletions from section 2 of the plan, D3 then D1, in a scratch worktree of `origin/main`. It logged wall time, the diff, the checks run and every claim in the plan that the code contradicted. Nothing was committed. `timings.json` has the log, `D1.numstat` the per-file diff sizes and `D1.patch.gz` the patch, which is unreviewed.

## Results

### The record

| Measure                                         | Value                              |
| ----------------------------------------------- | ---------------------------------- |
| Span of the record                              | 64 days, 54 with a commit          |
| Active hours                                    | 361, of which 250 in three weeks   |
| Share of commits by one author, merges excluded | 96%                                |
| Source lines added and removed                  | 347,440 and 116,787                |
| Test lines added and removed                    | 555,941 and 166,231                |
| Added lines that survive on `main`              | 65%                                |
| `fix` commits to `feat` commits                 | 644 to 191, or 3.4 to 1            |
| Pull request, open to merge                     | Median 2.2 hours, 39% under 1 hour |
| CI run                                          | Median 11 minutes                  |
| Eval gate, successful run                       | Median 17 minutes                  |
| Eval gate runs that failed                      | 26 of 100                          |

The owner's three weeks and the record agree if a full-time week of this team is about 120 active hours.

### Three past changes

| Change                          | Days, first commit to last | Commits | `fix` after first `feat` | Source lines added | Active hours, low and high |
| ------------------------------- | -------------------------- | ------- | ------------------------ | ------------------ | -------------------------- |
| Graph release cutover           | 5.3                        | 46      | 20                       | 11,026             | 13 and 58                  |
| Engine move and share import    | 1.9                        | 4       | 2                        | 29,295             | 3 and 12                   |
| Recipe schema version 2 cutover | 4.7                        | 47      | 19                       | 4,494              | 9 and 74                   |

The estimate uses 10 to 40 active hours for a change of this size.

### The timed trial

**D3, the one-off share routes.** The agent stopped after two minutes. The website's migration scripts and a Cloud Run Job in `infra` call the import route, and the telemetry replay job calls `share-sample`. Whether the migration has finished is a fact about production.

**D1, the publish door.** 68 minutes of one agent's time, of which about 12 reading, 31 editing and 25 waiting on tests. The diff is 82 files, 10,005 lines removed and 2,436 added. Lint, format, types and the lockfile check pass. A targeted run of eight test directories gave 10,872 passed and 3 failed in 10 minutes. Two failures wait for spec-kit to drop the route from its registry and for the pin here to move. One waits for a decision to raise `SUM_FOLD_VERSION`.

The plan was wrong about D1 in four ways. The door's frame-writing helpers are used by the Analysis run and the recipe door, so about 690 lines stay under another name. `codes_publish.py` and the Recipe models stay. About 100 tests used the door as their set-up. The consumer repositories have fixtures that name the route, where the plan said generated types only.

A full run of the test suite with four workers reached 36% in 20 minutes and was stopped.

## How the estimate is built

Every part of the plan is counted in pieces the size of the three past changes, from what the part ships, at 10 to 40 active hours a piece. The table is in `07-migration.md` section 15. The plan is 37 to 46 pieces and the deletions. At 120 active hours a week the rows sum to 4 to 17 weeks. Eight to twelve is a judgment around the middle of the piece range, which gives a little over ten weeks. Every step's claims about the code were checked by reading `apis` and the four consumers, and the piece counts include the dependants that check found.

Calendar time adds the waits the plan asks for. Step 0 sets the eval thresholds from a month of nightly trend data. Steps 4, 5 and 6 wait for a week of zero first-party calls before a v1 route group is deleted. Step 7 is decided once steps 4 to 6 are in use. Owner decisions gate four steps. The next step can be built on a branch during a wait, and that is the only overlap assumed.

## Limits

- The 120 active hours in a full-time week are the 361 hours of the record divided by the owner's three weeks. The record does not test that figure.
- The record covers `apis` only. Work in `ai`, the website and the SDK is most of steps 4 to 7, so the estimate leans low.
- An active hour is an hour inside a run of commits. It counts agents working unattended, and one session lasted 64 hours. A cap of 12 hours a session gives 308 hours in place of 361.
- The count of pieces in every plan step is a judgment. A step that turns out to be twice as many pieces doubles its row.
- Three past changes are a small sample, and the two measures of their active hours differ by a factor of four to eight.
- The trial covered two deletions, the easiest kind of work in the plan. No piece of steps 1 to 7 was built.
- The D1 patch stopped with three tests red, the full suite unfinished and the newest FastAPI minor untested. The time to land it is an estimate.
- How much of the first build's rework came from changing direction is unmeasured. The low end of the range assumes most of it.
