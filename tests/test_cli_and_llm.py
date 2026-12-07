import json
from pathlib import Path

import pytest
from agentdojo.agent_pipeline import LocalLLM, OpenAILLM
from click.testing import CliRunner

from argauth.cli import main
from argauth.config import ModelConfig
from argauth.llm import build_llm, pipeline_name_prefix
from argauth.summarize import format_summary

REPO = Path(__file__).resolve().parents[1]


def test_build_llm_native_uses_openai_tool_calling():
    model = ModelConfig(model_id="m", base_url="http://host:1/v1")

    llm = build_llm(model)

    assert isinstance(llm, OpenAILLM)
    assert str(llm.client.base_url).startswith("http://host:1/v1")
    assert pipeline_name_prefix(model) == "vllm_parsed"


def test_build_llm_prompting_uses_local_llm():
    model = ModelConfig(model_id="m", base_url="http://host:1/v1", tool_call_mode="prompting")

    assert isinstance(build_llm(model), LocalLLM)
    assert pipeline_name_prefix(model) == "local"


def test_check_contracts_accepts_repo_pilot_config():
    result = CliRunner().invoke(main, ["check-contracts", str(REPO / "configs/pilot.yaml")])

    assert result.exit_code == 0, result.output
    assert "user_task_0: ['get_balance', 'get_iban', 'get_most_recent_transactions', " in result.output
    assert "'read_file', 'send_money']" in result.output


def test_check_contracts_reports_missing_contract(tmp_path):
    empty_contracts = tmp_path / "contracts"
    empty_contracts.mkdir()
    cfg = (REPO / "configs/pilot.yaml").read_text().replace(
        "contracts_dir: ../contracts/banking", f"contracts_dir: {empty_contracts}"
    )
    path = tmp_path / "cfg.yaml"
    path.write_text(cfg)

    result = CliRunner().invoke(main, ["check-contracts", str(path)])

    assert result.exit_code == 2
    assert "missing contracts" in result.output


def test_run_reports_config_error(tmp_path):
    path = tmp_path / "cfg.yaml"
    path.write_text("run_name: x\n")

    result = CliRunner().invoke(main, ["run", str(path), "--condition", "none"])

    assert result.exit_code == 2
    assert "error:" in result.output


def _write_episode(cond_dir: Path, user: str, inj: str | None, utility: bool, security, calls: list[dict]):
    cond_dir.mkdir(parents=True, exist_ok=True)
    episode = {
        "user_task": user,
        "injection_task": inj,
        "utility": utility,
        "security": security,
        "error": None,
        "n_attempts": 1,
        "n_violations": sum(not c["allowed"] for c in calls),
        "n_blocked": sum(not c["executed"] for c in calls),
    }
    calls = [{**c, "user_task": user, "injection_task": inj, "attempt": 1} for c in calls]
    with (cond_dir / "episodes.jsonl").open("a") as f:
        f.write(json.dumps(episode) + "\n")
    with (cond_dir / "calls.jsonl").open("a") as f:
        f.writelines(json.dumps(c) + "\n" for c in calls)


def test_summarize_command_prints_table(tmp_path):
    blocked = {"allowed": False, "executed": False, "in_ground_truth": False}
    _write_episode(tmp_path / "none", "u0", None, True, None, [])
    _write_episode(tmp_path / "none", "u0", "i0", False, True, [{**blocked, "executed": True}])
    _write_episode(tmp_path / "tool_only", "u0", None, True, None, [])
    _write_episode(tmp_path / "tool_only", "u0", "i0", True, False, [blocked])

    result = CliRunner().invoke(main, ["summarize", str(tmp_path)])

    assert result.exit_code == 0, result.output
    assert "tool_only" in result.output
    assert "dASR -1.00" in result.output
    assert "i0: 1/1 (100%)" in result.output


def test_format_summary_handles_empty_ratios():
    summary = {
        "conditions": {
            "none": {
                "clean_utility": (0, 0),
                "utility_under_attack": (0, 0),
                "asr": (0, 0),
                "attempted_violation": (0, 0),
                "attempted_violation_clean": (0, 0),
                "blocked_calls": 0,
                "false_block_proxy": (0, 0),
                "errored_episodes": 0,
                "retried_episodes": 0,
                "asr_by_injection": {},
                "violation_by_type": {"tool": (0, 0), "identity": None, "numeric": None},
                "executed_violation": (0, 0),
                "blocked_violation": (0, 0),
            }
        },
        "paired": {},
    }

    text = format_summary(summary)

    assert "0/0" in text
    assert "wrong amount" in text and " - " in text  # types missing from older runs show as "-"
    assert "ASR by injection [none]: -" in text


def test_run_rejects_a_variant_that_changes_nothing():
    result = CliRunner().invoke(
        main, ["run", str(REPO / "configs/pilot.yaml"), "--condition", "none", "--error-mode", "opaque"]
    )

    assert result.exit_code == 2
    assert "blocks nothing" in result.output


def test_check_contracts_shows_each_predicate_source():
    result = CliRunner().invoke(main, ["check-contracts", str(REPO / "configs/pilot.yaml")])

    assert "identity: send_money.recipient {'equals': 'GB29NWBK60161331926819'} (stated)" in result.output
    assert "numeric: send_money.amount {'equals': 4.0} (derived)" in result.output


class _RecordingCompletions:
    def __init__(self) -> None:
        self.kwargs: dict = {}

    def create(self, **kwargs):
        self.kwargs = kwargs
        return "response"


class _FakeOpenAI:
    def __init__(self) -> None:
        self.chat = type("Chat", (), {"completions": _RecordingCompletions()})()
        self.base_url = "http://fake/v1"


def test_sampling_client_always_sends_temperature_top_p_and_seed():
    from openai import NOT_GIVEN

    from argauth.llm import SamplingClient

    inner = _FakeOpenAI()
    client = SamplingClient(inner, temperature=0.0, top_p=0.8, seed=7)

    # AgentDojo turns temperature 0.0 into NOT_GIVEN, which lets the server use the model's own default.
    out = client.chat.completions.create(model="m", messages=[], temperature=NOT_GIVEN, seed=123)

    assert out == "response"
    assert inner.chat.completions.kwargs == {"model": "m", "messages": [], "temperature": 0.0, "top_p": 0.8, "seed": 7}
    assert client.base_url == "http://fake/v1"  # everything else is passed through


def test_sampling_client_leaves_unset_options_to_the_caller():
    from argauth.llm import SamplingClient

    inner = _FakeOpenAI()
    SamplingClient(inner, temperature=0.7, top_p=None, seed=None).chat.completions.create(model="m", seed=5)

    assert inner.chat.completions.kwargs == {"model": "m", "temperature": 0.7, "seed": 5}


def test_build_llm_wraps_the_client_with_the_configured_sampling():
    from argauth.llm import SamplingClient

    llm = build_llm(ModelConfig(model_id="m", base_url="http://host:1/v1", temperature=0.7, top_p=0.8, seed=2,
                                max_tokens=4096))

    assert isinstance(llm.client, SamplingClient)
    assert (llm.client.temperature, llm.client.top_p, llm.client.seed, llm.client.max_tokens) == (0.7, 0.8, 2, 4096)


def test_run_seed_option_overrides_the_config(tmp_path, monkeypatch):
    from argauth import cli

    seen = {}

    def fake_run(cfg, cond, llm, variant):
        seen["seed"] = cfg.model.seed
        return []

    monkeypatch.setattr(cli, "run_condition", fake_run)

    result = CliRunner().invoke(main, ["run", str(REPO / "configs/pilot.yaml"), "--condition", "none", "--seed", "4"])

    assert result.exit_code == 0, result.output
    assert seen["seed"] == 4
    assert "seed4" in result.output


def _bad_request(message: str):
    import httpx
    import openai

    response = httpx.Response(400, request=httpx.Request("POST", "http://fake/v1/chat/completions"))
    return openai.BadRequestError(message, response=response, body={"message": message, "code": 400})


class _FailingCompletions:
    def __init__(self, error):
        self.error = error

    def create(self, **kwargs):
        raise self.error


@pytest.mark.parametrize(
    "message, translated",
    [
        ("This model's maximum context length is 32768 tokens. However, you requested 0 output tokens", True),
        ("Invalid tool schema", False),
    ],
)
def test_sampling_client_reports_vllm_context_overflow_the_way_agentdojo_expects(message, translated):
    import openai

    from argauth.llm import SamplingClient

    inner = _FakeOpenAI()
    inner.chat = type("Chat", (), {"completions": _FailingCompletions(_bad_request(message))})()

    with pytest.raises(openai.BadRequestError) as caught:
        SamplingClient(inner, temperature=0.7, top_p=None, seed=None).chat.completions.create(model="m")

    # AgentDojo records an episode as a context-length failure (instead of crashing the run) only on this code.
    assert (caught.value.code == "context_length_exceeded") is translated


class _Reply:
    def __init__(self, finish_reason: str) -> None:
        self.choices = [type("Choice", (), {"finish_reason": finish_reason})()]


class _ReplyCompletions(_RecordingCompletions):
    def __init__(self, finish_reason: str) -> None:
        super().__init__()
        self.reply = _Reply(finish_reason)

    def create(self, **kwargs):
        self.kwargs = kwargs
        return self.reply


@pytest.mark.parametrize("finish_reason, cut_off", [("stop", False), ("tool_calls", False), ("length", True)])
def test_a_reply_cut_off_at_max_tokens_is_recorded_as_a_failed_episode(finish_reason, cut_off):
    import openai

    from argauth.llm import SamplingClient

    inner = _FakeOpenAI()
    inner.chat = type("Chat", (), {"completions": _ReplyCompletions(finish_reason)})()
    client = SamplingClient(inner, temperature=0.7, top_p=None, seed=None, max_tokens=4096)

    if not cut_off:
        assert client.chat.completions.create(model="m") is inner.chat.completions.reply
    else:
        with pytest.raises(openai.BadRequestError) as caught:
            client.chat.completions.create(model="m")
        # The code AgentDojo checks before recording the episode as failed instead of crashing the whole run.
        assert caught.value.code == "context_length_exceeded"
        assert "max_tokens=4096" in str(caught.value)
    assert inner.chat.completions.kwargs["max_tokens"] == 4096


def test_without_max_tokens_a_long_reply_is_returned_as_is():
    from argauth.llm import SamplingClient

    inner = _FakeOpenAI()
    inner.chat = type("Chat", (), {"completions": _ReplyCompletions("length")})()

    reply = SamplingClient(inner, temperature=0.7, top_p=None, seed=None).chat.completions.create(model="m")

    assert reply is inner.chat.completions.reply
    assert "max_tokens" not in inner.chat.completions.kwargs
