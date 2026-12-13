"""Stress the MCP text rule beyond the corpus.

The corpus holds no answer of more than four parts. 05 section 4 names a six-part CI case.
This builds a six-part answer from the corpus parts with the longest rendered text, then
renders it under the stated rule and under the cut rule of 05 section 4.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from mapper import _part_lines, render_mcp, to_v2  # noqa: E402

CORPUS = Path("/tmp/claude-0/s/798083557427/scratchpad/answer-projection/corpus.jsonl")


def main() -> None:
    parts = []
    worst = 0
    for line in CORPUS.open():
        env = json.loads(line)["envelope"]
        answer, _ = to_v2(env)
        worst = max(worst, len(render_mcp(answer, cut=False)[0]))
        for p in answer["parts"]:
            block = "\n".join(_part_lines(p))
            parts.append((len(block), p))
    parts.sort(key=lambda t: -t[0])
    six = [copy.deepcopy(p) for _, p in parts[:6]]
    for i, p in enumerate(six):
        p["index"] = i
    answer = {
        "status": "mixed",
        "parts": six,
        "warnings": [],
        "next": [],
        "refusal": None,
    }
    rule, _ = render_mcp(answer, cut=False)
    cut, step = render_mcp(answer, cut=True)
    result = {
        "largest_part_blocks_chars": [n for n, _ in parts[:6]],
        "six_part_stated_rule_chars": len(rule),
        "six_part_with_cut_chars": len(cut),
        "six_part_cut_step": step,
        "largest_corpus_answer_stated_rule_chars": worst,
    }
    (HERE / "stress-mcp.json").write_text(json.dumps(result, indent=1))
    (HERE / "stress-mcp-six-parts.txt").write_text(cut)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
