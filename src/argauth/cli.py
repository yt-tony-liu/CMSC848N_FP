"""Command-line entry point: ``argauth run|summarize|stats|rescore|check-contracts``."""

import json
import logging
import sys
from dataclasses import replace
from pathlib import Path

import click
import openai
from agentdojo.task_suite.load_suites import get_suite

from argauth.config import ConfigError, load_config
from argauth.contracts import SOURCES, ContractError, load_contracts
from argauth.guarded_executor import ERROR_MODES
from argauth.llm import build_llm
from argauth.runner import (
    CHECKERS,
    Condition,
    UnknownTaskError,
    Variant,
    VariantError,
    condition_dir,
    rescore_condition,
    run_condition,
    tool_args,
)
from argauth.stats import DEFAULT_N_BOOT, format_stats, run_stats
from argauth.summarize import format_summary, summarize_run


@click.group()
@click.option("-v", "--verbose", is_flag=True, help="Debug logging.")
def main(verbose: bool) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO, format="%(levelname)s %(message)s")


@main.command()
@click.argument("config_path", type=click.Path(exists=True, path_type=Path))
@click.option("--condition", type=click.Choice([c.value for c in Condition]), required=True)
@click.option("--force-rerun", is_flag=True, help="Rerun episodes that already have results.")
@click.option(
    "--error-mode", type=click.Choice(ERROR_MODES), default="informative", show_default=True,
    help="What a blocked agent is told (enforced conditions only).",
)
@click.option(
    "--sources", type=click.Choice(["all", *SOURCES]), default="all", show_default=True,
    help="Enforce only argument predicates of this source (identity_args/full_args only).",
)
@click.option(
    "--checker", type=click.Choice(["oracle", *CHECKERS]), default="oracle", show_default=True,
    help="How argument values are authorized (identity_args/full_args only): oracle = the values written in the "
    "contract; unchanged / lookup / calculation = resolved from trusted records during the episode.",
)
@click.option("--seed", type=click.IntRange(min=0), default=None, help="Sampling seed; overrides model.seed.")
@click.option("--workers", type=click.IntRange(min=1), default=None, help="Concurrent episodes; overrides workers.")
def run(
    config_path: Path, condition: str, force_rerun: bool, error_mode: str, sources: str, checker: str,
    seed: int | None, workers: int | None,
) -> None:
    """Run one condition over the configured tasks."""
    variant = Variant(
        error_mode=error_mode,
        sources=None if sources == "all" else frozenset({sources}),
        checker=None if checker == "oracle" else checker,
    )
    try:
        cfg = load_config(config_path)
        if force_rerun:
            cfg = replace(cfg, force_rerun=True)
        if seed is not None:
            cfg = replace(cfg, model=replace(cfg.model, seed=seed))
        if workers is not None:
            cfg = replace(cfg, workers=workers)
        cond = Condition(condition)
        episodes = run_condition(cfg, cond, build_llm(cfg.model), variant)
    except (ConfigError, ContractError, UnknownTaskError, VariantError) as e:
        click.echo(f"error: {e}", err=True)
        sys.exit(2)
    except openai.APIConnectionError as e:
        click.echo(f"error: cannot reach model server at {cfg.model.base_url}: {e}", err=True)
        sys.exit(3)
    except openai.NotFoundError as e:
        click.echo(f"error: model '{cfg.model.model_id}' not served at {cfg.model.base_url} (check MODEL): {e}", err=True)
        sys.exit(3)
    click.echo(f"finished {len(episodes)} episodes -> {condition_dir(cfg, cond, variant)}")


@main.command()
@click.argument("run_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--json", "as_json", is_flag=True, help="Print raw JSON instead of a table.")
def summarize(run_dir: Path, as_json: bool) -> None:
    """Print metrics for every condition under RUN_DIR (e.g. runs/pilot)."""
    summary = summarize_run(run_dir)
    click.echo(json.dumps(summary, indent=2) if as_json else format_summary(summary))


@main.command()
@click.argument("run_root", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--n-boot", type=click.IntRange(min=1), default=DEFAULT_N_BOOT, show_default=True,
              help="Bootstrap draws.")
@click.option("--rng-seed", type=int, default=0, show_default=True, help="Seed for the bootstrap.")
@click.option("--json", "as_json", is_flag=True, help="Print raw JSON instead of tables.")
def stats(run_root: Path, n_boot: int, rng_seed: int, as_json: bool) -> None:
    """95% CIs and paired tests vs none, pooling RUN_ROOT/seed*/ (e.g. runs/eval16-qwen3-8b)."""
    try:
        result = run_stats(run_root, n_boot=n_boot, rng_seed=rng_seed)
    except FileNotFoundError as e:
        raise click.ClickException(str(e)) from e
    click.echo(json.dumps(result, indent=2) if as_json else format_stats(result))


@main.command()
@click.argument("run_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--benchmark-version", default="v1.2.2", show_default=True, help="AgentDojo suite version of the run.")
@click.option("--contracts", "contracts_dir", type=click.Path(exists=True, file_okay=False, path_type=Path),
              help="The run's contract folder: also adds the confirmation fields (values from untrusted text).")
def rescore(run_dir: Path, benchmark_version: str, contracts_dir: Path | None) -> None:
    """Add call origins, mistyped-attacker-account matches and strict fields to finished results under RUN_DIR.

    Only adds annotation fields; AgentDojo's utility and security are unchanged. No model needed.
    """
    dirs = [d for d in sorted(run_dir.iterdir()) if (d / "episodes.jsonl").is_file()]
    if not dirs:
        raise click.ClickException(f"no condition results under {run_dir}")
    contracts = None
    if contracts_dir is not None:
        first = json.loads((dirs[0] / "episodes.jsonl").read_text().splitlines()[0])
        suite = get_suite(benchmark_version, first["suite"])
        try:
            contracts = load_contracts(contracts_dir, tool_args(suite))
        except ContractError as e:
            raise click.ClickException(str(e)) from e
    for d in dirs:
        click.echo(f"{d.name}: {rescore_condition(d, benchmark_version, contracts)} episodes rescored")


@main.command("check-contracts")
@click.argument("config_path", type=click.Path(exists=True, path_type=Path))
def check_contracts(config_path: Path) -> None:
    """Validate contracts against the pinned suite's tool names (no model needed)."""
    try:
        cfg = load_config(config_path)
        suite = get_suite(cfg.benchmark_version, cfg.suite)
        contracts = load_contracts(cfg.contracts_dir, tool_args(suite))
    except (ConfigError, ContractError) as e:
        click.echo(f"error: {e}", err=True)
        sys.exit(2)
    missing = [t for t in cfg.user_tasks if t not in contracts]
    for task_id, contract in sorted(contracts.items()):
        click.echo(f"{task_id}: {sorted(contract.allowed_tools)}")
        for level, tools in contract.constraints.items():
            for tool, args in tools.items():
                for arg, pred in args.items():
                    key = f"{level}.{tool}.{arg}"
                    source = contract.sources.get(key, "?")
                    click.echo(f"  {level}: {tool}.{arg} {pred} ({source})")
                    if key in contract.derivations:
                        click.echo(f"    from: {contract.derivations[key]}")
        for item in contract.unsupported:
            click.echo(f"  unsupported: {item}")
    if missing:
        click.echo(f"error: missing contracts for {missing}", err=True)
        sys.exit(2)


if __name__ == "__main__":
    main()
