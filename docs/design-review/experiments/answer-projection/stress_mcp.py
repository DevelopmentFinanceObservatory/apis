"""Stress the MCP text rule beyond the corpus.

The corpus holds no answer of more than four parts. 05 section 4 names a six-part CI case.
This builds six-part answers from the corpus parts with the longest rendered text, and a
variant that adds the v1 display text of each assumption and departure (the `detail` this
experiment proposes), then renders them under the stated rule and under the proposed cut.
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


def with_detail(answer: dict, env: dict) -> dict:
    out = copy.deepcopy(answer)
    for p, p1 in zip(out["parts"], env.get("parts") or [], strict=False):
        for a, a1 in zip(p["assumptions"], p1.get("assumptions") or [], strict=False):
            if a1.get("text"):
                a["detail"] = a1["text"]
        for d, d1 in zip(p["departures"], p1.get("departures") or [], strict=False):
            if d1.get("text"):
                d["detail"] = d1["text"]
    return out


def main() -> None:
    parts = []
    worst_detail = 0
    for line in CORPUS.open():
        env = json.loads(line)["envelope"]
        answer, _ = to_v2(env)
        detailed = with_detail(answer, env)
        worst_detail = max(worst_detail, len(render_mcp(detailed, cut=False)[0]))
        for p in detailed["parts"]:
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
        "largest_corpus_answer_with_detail_stated_rule_chars": worst_detail,
    }
    (HERE / "stress-mcp.json").write_text(json.dumps(result, indent=1))
    (HERE / "stress-mcp-six-parts.txt").write_text(cut)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
