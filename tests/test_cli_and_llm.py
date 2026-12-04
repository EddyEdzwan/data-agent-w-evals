from __future__ import annotations

import pytest

from data_agent import cli
from data_agent.llm import FakeLLM, LLMError, default_temperature, make_llm

PLAN = {"decision": "answer", "tables": ["trades"]}


def test_reasoning_models_get_provider_default_temperature():
    assert default_temperature("gpt-4.1-mini") == 0.0
    assert default_temperature("o3-mini") is None
    assert default_temperature("gpt-5") is None


@pytest.mark.parametrize("name", ["gpt-4o", "nope:model"])
def test_bad_model_names_raise_llm_error(name):
    with pytest.raises(LLMError):
        make_llm(name)


def test_cli_config_error_is_one_line_hint(capsys, warehouse_path):
    code = cli.main(["--model", "gpt-4o", "--warehouse", str(warehouse_path), "hi"])
    err = capsys.readouterr().err
    assert code == 2 and "provider:model" in err and "Traceback" not in err


def test_cli_prints_errors_on_failure(monkeypatch, capsys, warehouse_path):
    bad = {"sql": "SELECT nope FROM trades"}
    monkeypatch.setattr(cli, "make_llm", lambda _: FakeLLM([PLAN, bad, bad, bad]))
    code = cli.main(["--warehouse", str(warehouse_path), "How many trades?"])
    out = capsys.readouterr().out
    assert code == 1 and "database:" in out and "Last attempted SQL" in out


def test_cli_happy_path(monkeypatch, capsys, warehouse_path):
    responses = [PLAN, {"sql": "SELECT COUNT(*) AS n FROM trades"}, {"answer": "Lots."}]
    monkeypatch.setattr(cli, "make_llm", lambda _: FakeLLM(responses))
    assert cli.main(["--warehouse", str(warehouse_path), "How many trades?"]) == 0
    assert "[answered] Lots." in capsys.readouterr().out


# ---- provider adapters: the kwargs we send must match the installed SDK's signature ----


class _Stub:
    """Records kwargs and checks them against the real SDK method signature."""

    def __init__(self, real_method, response):
        import inspect

        self.params = inspect.signature(real_method).parameters
        self.response = response
        self.kwargs = None

    def create(self, **kwargs):
        unknown = [k for k in kwargs if k not in self.params]
        assert not unknown, f"SDK does not accept: {unknown}"
        self.kwargs = kwargs
        return self.response


def _openai_response():
    from types import SimpleNamespace as NS

    return NS(choices=[NS(message=NS(content='{"ok": 1}'))], usage=NS(prompt_tokens=7, completion_tokens=3))


def _anthropic_response():
    from types import SimpleNamespace as NS

    return NS(content=[NS(type="text", text='{"ok": 1}')], usage=NS(input_tokens=7, output_tokens=3))


@pytest.mark.parametrize("model", ["gpt-4.1-mini", "o3-mini"])
def test_openai_adapter_matches_sdk(monkeypatch, model):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    llm = make_llm(f"openai:{model}")
    stub = _Stub(llm.client.chat.completions.create, _openai_response())
    llm.client.chat.completions = stub
    r = llm.complete("sys", "user", json_mode=True)
    assert r.text == '{"ok": 1}' and r.input_tokens == 7 and r.output_tokens == 3
    assert ("temperature" in stub.kwargs) == (model == "gpt-4.1-mini")


@pytest.mark.parametrize("temperature", [None, 0.0])
def test_anthropic_adapter_matches_sdk(monkeypatch, temperature):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    llm = make_llm("anthropic:claude-sonnet-4-5", temperature=temperature)
    stub = _Stub(llm.client.messages.create, _anthropic_response())
    llm.client.messages = stub
    r = llm.complete("sys", "user", json_mode=True)
    assert r.text == '{"ok": 1}' and r.model == "anthropic:claude-sonnet-4-5"
    assert "JSON" in stub.kwargs["system"]
    assert ("extra_body" in stub.kwargs) == (temperature is not None)
