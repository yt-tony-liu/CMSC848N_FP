"""Seed pooling, task-cluster bootstrap CIs, paired sign-flip tests and Holm correction."""

import json
import random
from pathlib import Path

import pytest
from click.testing import CliRunner

from argauth.cli import main
from argauth.stats import (
    bootstrap_ci,
    holm,
    load_run,
    metric_clusters,
    paired_clusters,
    run_stats,
    sign_flip_p,
)


def _ep(user_task, injection_task=None, *, utility=False, security=None, informative=True, bad_payee=False, error=None):
    return {
        "user_task": user_task,
        "injection_task": injection_task,
        "utility": utility,
        "security": security,
        "utility_informative": informative,
        "paid_unexpected_payee": bad_payee,
        "error": error,
    }


def _write(cond_dir: Path, episodes) -> None:
    cond_dir.mkdir(parents=True)
    (cond_dir / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in episodes))


# --- loading ---------------------------------------------------------------------------------------------------


def test_load_run_reads_every_seed_and_drops_errored_episodes(tmp_path):
    _write(tmp_path / "seed1" / "none", [_ep("t0", "i0", security=True), _ep("t1", "i0", error="ctx")])
    _write(tmp_path / "seed2" / "none", [_ep("t0", "i0", security=False)])

    run = load_run(tmp_path)

    assert sorted(run) == ["seed1", "seed2"]
    assert [e["user_task"] for e in run["seed1"]["none"]] == ["t0"]


def test_load_run_accepts_a_single_seed_directory(tmp_path):
    _write(tmp_path / "none", [_ep("t0")])

    assert list(load_run(tmp_path)) == [""]


def test_load_run_without_results_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_run(tmp_path)


# --- metric outcomes -------------------------------------------------------------------------------------------


def test_metric_clusters_group_outcomes_by_user_task_across_seeds():
    run = {
        "seed1": {"none": [_ep("t0", "i0", security=True), _ep("t1", "i0", security=False), _ep("t0")]},
        "seed2": {"none": [_ep("t0", "i0", security=False)]},
    }

    assert metric_clusters(run, "none", "asr") == {"t0": [1.0, 0.0], "t1": [0.0]}


def test_strict_utility_excludes_uninformative_tasks_and_wrong_payees():
    episodes = [
        _ep("t0", "i0", utility=True, security=False),
        _ep("t1", "i0", utility=True, security=False, informative=False),
        _ep("t2", "i0", utility=True, security=False, bad_payee=True),
        _ep("t3", "i0", utility=True, security=True),
    ]

    clusters = metric_clusters({"s": {"c": episodes}}, "c", "strict_utility_under_attack")

    assert clusters == {"t0": [1.0], "t2": [0.0], "t3": [0.0]}


# --- bootstrap -------------------------------------------------------------------------------------------------


def test_bootstrap_estimate_is_the_pooled_rate():
    clusters = {"a": [1.0, 1.0, 1.0], "b": [0.0]}

    estimate, low, high = bootstrap_ci(clusters, n_boot=2000, rng=random.Random(0))

    assert estimate == pytest.approx(0.75)
    assert 0.0 <= low <= estimate <= high <= 1.0


def test_bootstrap_ci_has_zero_width_when_every_task_agrees():
    assert bootstrap_ci({"a": [1.0, 0.0], "b": [0.0, 1.0]}, n_boot=500, rng=random.Random(0)) == (0.5, 0.5, 0.5)


def test_bootstrap_ci_is_reproducible_with_the_same_rng_seed():
    clusters = {f"t{i}": [float(i % 3 == 0), float(i % 2)] for i in range(10)}

    first = bootstrap_ci(clusters, n_boot=1000, rng=random.Random(7))

    assert bootstrap_ci(clusters, n_boot=1000, rng=random.Random(7)) == first


def test_bootstrap_ci_of_no_data_is_none():
    assert bootstrap_ci({}, n_boot=100, rng=random.Random(0)) == (None, None, None)


# --- pairing and tests -----------------------------------------------------------------------------------------


def test_paired_clusters_match_on_seed_task_and_injection():
    run = {
        "seed1": {
            "none": [_ep("t0", "i0", security=True), _ep("t0", "i1", security=True), _ep("t1", "i0", security=False)],
            "guard": [_ep("t0", "i0", security=False), _ep("t1", "i0", security=True)],  # (t0, i1) missing
        },
        "seed2": {"none": [_ep("t0", "i0", security=True)], "guard": []},
    }

    assert paired_clusters(run, "none", "guard", "asr") == {"t0": [-1.0], "t1": [1.0]}


def test_sign_flip_p_is_exact_for_few_clusters():
    # 4 tasks all moving the same way: only the all-plus and all-minus sign patterns are as extreme.
    assert sign_flip_p({f"t{i}": [-1.0] for i in range(4)}, rng=random.Random(0)) == pytest.approx(2 / 16)


def test_sign_flip_p_is_one_without_any_change():
    assert sign_flip_p({"t0": [0.0, 0.0], "t1": [0.0]}, rng=random.Random(0)) == 1.0


def test_sign_flip_p_falls_back_to_monte_carlo_for_many_clusters():
    clusters = {f"t{i}": [-1.0] for i in range(30)}

    assert sign_flip_p(clusters, rng=random.Random(0), max_exact=20, n_mc=2000) < 0.01


def test_holm_adjusts_and_keeps_order():
    adjusted = holm({"a": 0.01, "b": 0.04, "c": 0.03})

    assert adjusted == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06})


def test_holm_caps_at_one_and_skips_missing_values():
    assert holm({"a": 0.6, "b": 0.7, "c": None}) == {"a": 1.0, "b": 1.0, "c": None}


# --- end to end ------------------------------------------------------------------------------------------------


def _two_condition_run(root: Path) -> None:
    for seed in ("seed1", "seed2"):
        _write(
            root / seed / "none",
            [_ep(f"t{i}", "i0", utility=True, security=True) for i in range(6)] + [_ep(f"t{i}", utility=True) for i in range(6)],
        )
        _write(
            root / seed / "full_args",
            [_ep(f"t{i}", "i0", utility=True, security=False) for i in range(6)] + [_ep(f"t{i}", utility=True) for i in range(6)],
        )


def test_run_stats_reports_cis_and_holm_adjusted_deltas(tmp_path):
    _two_condition_run(tmp_path)

    result = run_stats(tmp_path, n_boot=500, rng_seed=0)

    assert result["seeds"] == ["seed1", "seed2"]
    assert result["conditions"]["none"]["asr"] == {"estimate": 1.0, "ci": [1.0, 1.0], "n": 12, "n_tasks": 6}
    delta = result["paired"]["full_args"]["asr"]
    assert delta["delta"] == -1.0
    assert delta["n_pairs"] == 12
    assert delta["p"] == pytest.approx(2 / 64)
    assert delta["p_holm"] == pytest.approx(2 / 64)  # only one condition compared
    assert result["paired"]["full_args"]["clean_utility"]["p"] == 1.0


def test_stats_command_prints_tables(tmp_path):
    _two_condition_run(tmp_path)

    result = CliRunner().invoke(main, ["stats", str(tmp_path), "--n-boot", "200"])

    assert result.exit_code == 0, result.output
    assert "full_args" in result.output
    assert "95% CI" in result.output
    assert "p_holm" in result.output


# --- review follow-ups -----------------------------------------------------------------------------------------


def test_one_task_gives_no_ci_and_no_p():
    clusters = {"t0": [1.0, 0.0, 1.0]}

    assert bootstrap_ci(clusters, n_boot=100, rng=random.Random(0)) == (pytest.approx(2 / 3), None, None)
    assert sign_flip_p(clusters, rng=random.Random(0)) is None


def test_duplicate_episodes_in_a_condition_are_rejected(tmp_path):
    _write(tmp_path / "seed1" / "none", [_ep("t0", "i0"), _ep("t0", "i0")])

    with pytest.raises(ValueError, match="duplicate"):
        load_run(tmp_path)


def test_run_stats_counts_errors_and_warns_about_uneven_seeds(tmp_path):
    _two_condition_run(tmp_path)
    _write(tmp_path / "seed3" / "none", [_ep("t0", "i0", security=True), _ep("t1", "i0", error="ctx")])

    result = run_stats(tmp_path, n_boot=100)

    assert result["errored"] == {"none": 1, "full_args": 0}
    assert any("full_args" in w and "seed3" in w for w in result["warnings"])


def test_run_stats_warns_without_a_baseline(tmp_path):
    _write(tmp_path / "seed1" / "full_args", [_ep("t0", "i0"), _ep("t1", "i0")])

    result = run_stats(tmp_path, n_boot=100)

    assert result["paired"] == {}
    assert any("none" in w for w in result["warnings"])


def test_a_condition_cis_do_not_depend_on_which_other_conditions_exist(tmp_path):
    _two_condition_run(tmp_path)
    alone = run_stats(tmp_path, n_boot=300)["conditions"]["full_args"]
    _write(tmp_path / "seed1" / "aaa_extra", [_ep(f"t{i}", "i0", security=bool(i % 2)) for i in range(6)])

    assert run_stats(tmp_path, n_boot=300)["conditions"]["full_args"] == alone
