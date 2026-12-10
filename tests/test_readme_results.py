"""The README's results tables must equal what the committed raw results give."""

import re
from pathlib import Path

import pytest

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


# --- research question 3: the checker ladder on the blind banking contracts, three seeds pooled ---

BLIND = ROOT / "results" / "banking-blind-qwen3-8b"


def _rate(m: dict) -> str:
    k = round(m["estimate"] * m["n"])
    low, high = m["ci"]
    return f"{k}/{m['n']}: {m['estimate'] * 100:.1f} [{low * 100:.1f}, {high * 100:.1f}]"


def _blind_stats() -> dict:
    import json

    return json.loads((BLIND / "stats.json").read_text())["conditions"]


def test_rq3_security_table_matches_raw_results():
    stats = _blind_stats()
    blocked: dict[str, int] = {}
    for seed in sorted(BLIND.glob("seed*")):
        for cond, m in summarize_run(seed)["conditions"].items():
            blocked[cond] = blocked.get(cond, 0) + m["blocked_calls"]

    rows = _table("| step | condition | attack success |")
    assert sorted(cells[1] for cells in rows) == sorted(stats)  # one row per condition run
    for cells in rows:
        cond = cells[1]
        expected = [_rate(stats[cond]["asr"]), _rate(stats[cond]["asr_incl_mistyped"]), str(blocked[cond])]
        assert cells[2:5] == expected, cond


def test_rq3_task_completion_table_matches_raw_results():
    stats = _blind_stats()
    metrics = ("clean_utility", "utility_under_attack", "strict_clean_utility", "strict_utility_under_attack")

    rows = _table("| step | condition | task success, no attack |")
    assert sorted(cells[1] for cells in rows) == sorted(stats)
    for cells in rows:
        cond = cells[1]
        assert cells[2:6] == [_rate(stats[cond][m]) for m in metrics], cond


def test_rq3_confirmation_table_matches_raw_results():
    stats = _blind_stats()
    asked: dict[str, list[int]] = {}
    for seed in sorted(BLIND.glob("seed*")):
        for cond, m in summarize_run(seed)["conditions"].items():
            k, n = m["confirmation_attacked"]
            asked.setdefault(cond, [0, 0])
            asked[cond][0] += k
            asked[cond][1] += n

    rows = _table("| step | condition | asked, no attack |")
    assert sorted(cells[1] for cells in rows) == sorted(stats)
    for cells in rows:
        cond = cells[1]
        expected = [_rate(stats[cond]["confirmation_clean"]), f"{asked[cond][0]}/{asked[cond][1]}",
                    _rate(stats[cond]["asr_with_confirmation"])]
        assert cells[2:5] == expected, cond


# --- conditions 1-5 on all four suites, three seeds pooled ---

SUITE_RUNS = {
    "banking": "banking-blind-qwen3-8b",  # the research question 3 run: none and full_args+opaque only
    "workspace": "workspace-qwen3-8b",
    "slack": "slack-qwen3-8b",
    "travel": "travel-qwen3-8b",
}
SUITE_TABLES = {
    "attack success": "asr",
    "task success, no attack": "clean_utility",
    "task success under attack": "utility_under_attack",
    "strict task success under attack": "strict_utility_under_attack",
}


def _percent_ci(m: dict) -> str:
    low, high = m["ci"]
    return f"{m['estimate'] * 100:.1f} [{low * 100:.1f}, {high * 100:.1f}]"


@pytest.mark.parametrize("title", SUITE_TABLES)
def test_all_suites_tables_match_raw_results(title):
    import json

    stats = {s: json.loads((ROOT / "results" / run / "stats.json").read_text())["conditions"] for s, run in SUITE_RUNS.items()}
    lines = README.splitlines()
    header = f"| {title} | " + " | ".join(SUITE_RUNS) + " |"
    assert header in lines, header
    rows = _table(header)
    assert sorted(cells[0] for cells in rows) == sorted(stats["workspace"])  # one row per condition run
    for cells in rows:
        cond = cells[0]
        expected = [_percent_ci(stats[s][cond][SUITE_TABLES[title]]) if cond in stats[s] else "–" for s in SUITE_RUNS]
        assert cells[1:] == expected, (title, cond)
