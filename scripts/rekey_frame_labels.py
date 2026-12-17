"""Add recorded bind responses under the keys of their prompts with `[default]` frame labels.

The binder's FRAME block labels an empty "operations: none" or "open roles: none" line
`[default]` on every door (`frame._stated_operations`, `frame._stated_open_roles`). Older
recordings in `tests/fixtures/llm_responses.json` were keyed by prompts that labelled those
lines with the door's reader, `[extraction]` on the raw-text door and `[caller]` on the parsed
door. The bank stores no prompt text, only `sha1(system + chr(1) + prompt)` in each key
(`tests/fixtures/keys.py`), so the old key of a new prompt is found from the prompt a test
asked for: a harvest misses file, which `FakeLLM` writes when `SEARCH_LLM_HARVEST_PATH` is
set, records each missed prompt in full.

For each miss, the script swaps `[default]` on those two lines back to each reader label,
hashes the result, and looks the old key up in the bank. It adds the recording under the
miss's key and keeps the old key. Where both labels have a recording and the two differ, the
raw-text door's (`[extraction]`) is kept. A miss no old key answers is a prompt that changed in
some other way, so the script lists every such miss, writes nothing and exits 1.

After the branches merge, re-key once:

1. ``SEARCH_LLM_HARVEST_PATH=/tmp/misses.jsonl uv run pytest -n 2 <test files>``
2. ``uv run python scripts/rekey_frame_labels.py tests/fixtures/llm_responses.json /tmp/misses.jsonl``
3. Rerun the same test files with no misses file; none should miss.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Iterable, Mapping
from itertools import product
from pathlib import Path
from typing import Any

_LINES = ("  operations: none ", "  open roles: none ")
_DEFAULT = "[default]\n"
_READERS = ("extraction", "caller", "reader")


class UnmatchedMisses(Exception):
    """Misses no old key answers; each is a prompt that changed beyond the frame labels."""

    def __init__(self, keys: list[str]) -> None:
        super().__init__(f"{len(keys)} misses match no recorded prompt: {keys}")
        self.keys = keys


def _key(prefix: str, system: str, prompt: str) -> str:
    return f"{prefix}:{hashlib.sha1((system + chr(1) + prompt).encode()).hexdigest()}"


def _old_prompts(prompt: str) -> Iterable[tuple[tuple[str | None, ...], str]]:
    """`prompt` with each `[default]` frame line given back each reader label, and the labels
    used, one of them `None` where that line keeps `[default]`."""
    for labels in product((None, *_READERS), repeat=len(_LINES)):
        old = prompt
        for line, label in zip(_LINES, labels, strict=True):
            if label is not None:
                old = old.replace(line + _DEFAULT, f"{line}[{label}]\n")
        if old != prompt:
            yield labels, old


def rekey(bank: Mapping[str, Any], misses: Iterable[Mapping[str, str]]) -> dict[str, Any]:
    """`bank` with each miss's recording added under its key, the old keys kept.

    Raises:
        UnmatchedMisses: Some miss matches no recorded prompt.
    """
    added: dict[str, Any] = {}
    unmatched: list[str] = []
    for miss in misses:
        key = miss["key"]
        if miss.get("outcome") != "miss" or key in bank or key in added:
            continue
        prefix = key.split(":", 1)[0]
        found = {
            old: labels
            for labels, prompt in _old_prompts(miss["prompt"])
            if (old := _key(prefix, miss["system"], prompt)) in bank
        }
        if not found:
            unmatched.append(key)
            continue
        responses = {json.dumps(bank[old], sort_keys=True) for old in found}
        pick = next(iter(found))
        if len(responses) > 1:
            pick = next(old for old, labels in found.items() if "extraction" in labels)
        added[key] = bank[pick]
    if unmatched:
        raise UnmatchedMisses(unmatched)
    return {**bank, **added}


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    bank_path, misses_path = Path(argv[0]), Path(argv[1])
    bank = json.loads(bank_path.read_text(encoding="utf-8"))
    misses = [json.loads(line) for line in misses_path.read_text(encoding="utf-8").splitlines()]
    try:
        rekeyed = rekey(bank, misses)
    except UnmatchedMisses as exc:
        print(f"rekey_frame_labels: {exc}; nothing written", file=sys.stderr)
        return 1
    bank_path.write_text(json.dumps(rekeyed, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"rekey_frame_labels: added {len(rekeyed) - len(bank)} keys")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
