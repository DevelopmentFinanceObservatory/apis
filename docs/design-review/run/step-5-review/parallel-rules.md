# Rules for parallel agents (step 5 review run)

Several agents run at once on one machine (18 cores, 48 GB) that has crashed under load. Other sessions also run suites here.

- Before any test, build or replay run: if the 1-minute load is above 30, wait in a loop (`until [ "$(sysctl -n vm.loadavg | awk '{print int($2)}')" -le 30 ]; do sleep 20; done`) and say in the report how long you waited.
- Tests: run only the test files that cover what you changed (the module's own test file and any test that imports the changed symbol; find them with grep). Never a whole directory, even if an older brief names one; CI and the coordinator's final run cover the rest. pytest under `nice -n 10`, `-n 2` where xdist exists. node tests: the touched files only.
- The bank replay is the coordinator's to run on the full bank. If your change needs replay evidence, run it on the cases your change affects (the script takes case ids; check `--help`), not all 645.
- Work only in your own worktree, named in your brief. Never edit another worktree or the main checkouts. Prefix every command with `cd <your worktree> &&`.
- No git command that changes state except where your brief allows it (no stash, checkout, reset, clean, rebase, push).
- Apis contract source for consumers: /Users/jorge/repos/dfo-apis-worktrees/step5-int (branch cc/step-5-int, pushed). Its fixtures generator is `scripts/project_consumer_fixtures.py` (run `--help` there with its `.venv/bin/python`); regenerate your repo's fixtures from that tree, do not hand-edit generated fixtures. The apis tree may have uncommitted work by another agent; read only its committed state (`git -C /Users/jorge/repos/dfo-apis-worktrees/step5-int show HEAD:<path>`) if a file looks mid-edit, and never write there.
- Repos are public: no secrets, no session links, no private names in code or text.
- Report first line `## STATUS:`; time limits are in your brief.

## One test run at a time (all step 5 agents)
Every pytest, node --test, or replay run from a step 5 agent goes through one lock, so runs queue instead of overlapping:
`/usr/bin/lockf -k /private/tmp/claude-501/step5-tests.lock nice -n 10 <command>`
Named test files only, at most `-n 4`. The full bank replay is the coordinator's (or the agent the coordinator names) and also takes the lock. The load guard stays as well.

- ai test runs use /private/tmp/claude-501/step5-ai-tests.lock; apis runs and replays keep step5-tests.lock.

## Disk
- Throwaway Postgres runs as `docker run --rm -d --name <name> ...` and is stopped with `docker stop <name>`: --rm removes the container's anonymous data volume. Without it each run leaves a volume behind; 185 such volumes filled the disk and stopped Docker Desktop.
- Do not archive HEAD copies or replay banks into the scratchpad without deleting them when the comparison is done.
