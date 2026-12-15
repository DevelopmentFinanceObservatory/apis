import os
from pathlib import Path


def check(role, stage):
    target = int(os.environ[role])
    masks = set()
    for path in Path("/proc/self/task").iterdir():
        try:
            masks.add(tuple(os.sched_getaffinity(int(path.name))))
        except ProcessLookupError:
            continue
    print("affinity", role, stage, sorted(masks), flush=True)
    assert masks == {(target,)}


def pin(role):
    os.sched_setaffinity(0, {int(os.environ[role])})
    check(role, "start")
