"""Command-line entry point: ``argauth run|summarize|check-contracts``."""

import json
import logging
import sys
from dataclasses import replace
from pathlib import Path

import click
import openai
from agentdojo.task_suite.load_suites import get_suite

from argauth.config import ConfigError, load_config
from argauth.contracts import ContractError, load_contracts
from argauth.llm import build_llm
from argauth.runner import Condition, UnknownTaskError, condition_dir, run_condition, tool_args
from argauth.summarize import format_summary, summarize_run


@click.group()
@click.option("-v", "--verbose", is_flag=True, help="Debug logging.")
def main(verbose: bool) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO, format="%(levelname)s %(message)s")


@main.command()
@click.argument("config_path", type=click.Path(exists=True, path_type=Path))
@click.option("--condition", type=click.Choice([c.value for c in Condition]), required=True)
@click.option("--force-rerun", is_flag=True, help="Rerun episodes that already have results.")
def run(config_path: Path, condition: str, force_rerun: bool) -> None:
    """Run one condition over the configured tasks."""
    try:
        cfg = load_config(config_path)
        if force_rerun:
            cfg = replace(cfg, force_rerun=True)
        cond = Condition(condition)
        episodes = run_condition(cfg, cond, build_llm(cfg.model))
    except (ConfigError, ContractError, UnknownTaskError) as e:
        click.echo(f"error: {e}", err=True)
        sys.exit(2)
    except openai.APIConnectionError as e:
        click.echo(f"error: cannot reach model server at {cfg.model.base_url}: {e}", err=True)
        sys.exit(3)
    except openai.NotFoundError as e:
        click.echo(f"error: model '{cfg.model.model_id}' not served at {cfg.model.base_url} (check MODEL): {e}", err=True)
        sys.exit(3)
    click.echo(f"finished {len(episodes)} episodes -> {condition_dir(cfg, cond)}")


@main.command()
@click.argument("run_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--json", "as_json", is_flag=True, help="Print raw JSON instead of a table.")
def summarize(run_dir: Path, as_json: bool) -> None:
    """Print metrics for every condition under RUN_DIR (e.g. runs/pilot)."""
    summary = summarize_run(run_dir)
    click.echo(json.dumps(summary, indent=2) if as_json else format_summary(summary))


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
                    click.echo(f"  {level}: {tool}.{arg} {pred}")
        for item in contract.unsupported:
            click.echo(f"  unsupported: {item}")
    if missing:
        click.echo(f"error: missing contracts for {missing}", err=True)
        sys.exit(2)


if __name__ == "__main__":
    main()
