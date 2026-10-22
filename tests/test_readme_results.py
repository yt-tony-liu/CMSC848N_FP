"""The README's pilot tables must equal what summarize.py computes from the committed raw results."""

import re
from pathlib import Path

from argauth.summarize import summarize_run

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()
PILOT = summarize_run(ROOT / "results" / "pilot-qwen3-8b")["conditions"]


def _table(header_prefix: str) -> list[list[str]]:
    """Rows of the README table whose header line starts with ``header_prefix``, markdown stripped."""
    lines = README.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(header_prefix))
    rows = []
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        rows.append([re.sub(r"[*`\\\\]", "", c).strip() for c in line.strip("|").split("|")])
    return rows


def _condition(cell: str) -> str:
    return cell.split()[0]


def _ratio(r) -> str:
    return f"{r[0]}/{r[1]}"


def test_pilot_outcomes_table_matches_raw_results():
    rows = _table("| # | condition | benign utility |")
    assert len(rows) == 7
    for cells in rows:
        cond = _condition(cells[1])
        m = PILOT[cond]
        expected = [
            _ratio(m["clean_utility"]),
            _ratio(m["utility_under_attack"]),
            _ratio(m["asr"]),
            str(m["blocked_calls"]),
            _ratio(m["false_block_proxy"]),
        ]
        assert cells[2:7] == expected, cond
        assert cells[7] == f"[results/pilot-qwen3-8b/{cond}/](results/pilot-qwen3-8b/{cond}/)", cond  # row links its raw folder
