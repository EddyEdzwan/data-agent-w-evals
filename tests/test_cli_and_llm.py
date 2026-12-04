from __future__ import annotations

import json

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
    code = cli.main(["-v", "--warehouse", str(warehouse_path), "How many trades?"])
    out = capsys.readouterr().out
    assert code == 1 and "[failed]" in out and "database:" in out and "Last attempted SQL" in out


def test_cli_happy_path(monkeypatch, capsys, warehouse_path):
    responses = [PLAN, {"sql": "SELECT COUNT(*) AS n FROM trades"}, {"answer": "Lots."}]
    monkeypatch.setattr(cli, "make_llm", lambda _: FakeLLM(responses))
    assert cli.main(["--warehouse", str(warehouse_path), "How many trades?"]) == 0
    assert capsys.readouterr().out.strip() == "Lots."  # default: answer only


def _run(monkeypatch, capsys, warehouse_path, *flags):
    responses = [PLAN, {"sql": "SELECT COUNT(*) AS n FROM trades"}, {"answer": "Lots."}]
    monkeypatch.setattr(cli, "make_llm", lambda _: FakeLLM(responses))
    assert cli.main([*flags, "--warehouse", str(warehouse_path), "How many trades?"]) == 0
    return capsys.readouterr().out


def test_cli_show_sql_only(monkeypatch, capsys, warehouse_path):
    out = _run(monkeypatch, capsys, warehouse_path, "--show-sql")
    assert "SELECT COUNT(*)" in out and "| n |" not in out and "tokens" not in out


def test_cli_show_table_only(monkeypatch, capsys, warehouse_path):
    out = _run(monkeypatch, capsys, warehouse_path, "--show-table")
    assert "| n |" in out and "SQL (" not in out


def test_cli_verbose_shows_everything(monkeypatch, capsys, warehouse_path):
    out = _run(monkeypatch, capsys, warehouse_path, "-v")
    assert "SQL (1 attempt(s))" in out and "| n |" in out and "tokens" in out


def _capture_warehouse(monkeypatch):
    seen = {}
    real = cli.DuckDBWarehouse

    def spy(path, **kw):
        seen.update(kw)
        return real(path, **kw)

    monkeypatch.setattr(cli, "DuckDBWarehouse", spy)
    return seen


def test_cli_limits_from_flags(monkeypatch, capsys, warehouse_path):
    seen = _capture_warehouse(monkeypatch)
    _run(monkeypatch, capsys, warehouse_path, "--max-rows", "7", "--timeout", "2.5")
    assert seen == {"max_rows": 7, "timeout_s": 2.5}


def test_cli_limits_from_env(monkeypatch, capsys, warehouse_path):
    monkeypatch.setenv("MAX_ROWS", "42")
    monkeypatch.setenv("QUERY_TIMEOUT_S", "3")
    seen = _capture_warehouse(monkeypatch)
    _run(monkeypatch, capsys, warehouse_path)
    assert seen == {"max_rows": 42, "timeout_s": 3.0}


def test_cli_flags_override_env(monkeypatch, capsys, warehouse_path):
    monkeypatch.setenv("MAX_ROWS", "42")
    seen = _capture_warehouse(monkeypatch)
    _run(monkeypatch, capsys, warehouse_path, "--max-rows", "5")
    assert seen["max_rows"] == 5


@pytest.mark.parametrize("flags", [["--max-rows", "0"], ["--timeout", "-1"], ["--max-rows", "abc"]])
def test_cli_rejects_bad_limits(flags, warehouse_path):
    with pytest.raises(SystemExit):
        cli.main([*flags, "--warehouse", str(warehouse_path), "q"])


def test_cli_rejects_bad_env(monkeypatch, warehouse_path):
    monkeypatch.setenv("QUERY_TIMEOUT_S", "soon")
    with pytest.raises(SystemExit, match="QUERY_TIMEOUT_S"):
        cli.main(["--warehouse", str(warehouse_path), "q"])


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


# ---- structured outputs -------------------------------------------------------------------


def test_strict_json_schema_shape():
    from data_agent.agent import PlanOutput
    from data_agent.llm import strict_json_schema

    s = strict_json_schema(PlanOutput)
    assert s["additionalProperties"] is False
    assert set(s["required"]) == {"decision", "tables", "clarifying_question", "reason"}
    assert "default" not in json.dumps(s)


def test_openai_sends_json_schema(monkeypatch):
    from data_agent.agent import SqlOutput

    monkeypatch.setenv("OPENAI_API_KEY", "test")
    llm = make_llm("openai:gpt-4.1-mini")
    stub = _Stub(llm.client.chat.completions.create, _openai_response())
    llm.client.chat.completions = stub
    llm.complete("sys", "user", json_mode=True, schema=SqlOutput)
    rf = stub.kwargs["response_format"]
    assert (
        rf["type"] == "json_schema"
        and rf["json_schema"]["name"] == "SqlOutput"
        and rf["json_schema"]["strict"]
    )


def test_openai_falls_back_to_json_mode_when_schema_rejected(monkeypatch):
    import httpx
    import openai

    from data_agent.agent import SqlOutput

    monkeypatch.setenv("OPENAI_API_KEY", "test")
    llm = make_llm("openai:gpt-4.1-mini")
    seen = []

    class Completions:
        def create(self, **kwargs):
            seen.append(kwargs["response_format"]["type"])
            if kwargs["response_format"]["type"] == "json_schema":
                req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
                raise openai.BadRequestError(
                    "Invalid parameter: 'response_format' of type 'json_schema' is not supported",
                    response=httpx.Response(400, request=req),
                    body=None,
                )
            return _openai_response()

    llm.client.chat.completions = Completions()
    assert llm.complete("s", "u", schema=SqlOutput).text == '{"ok": 1}'
    llm.complete("s", "u", schema=SqlOutput)  # remembers: goes straight to json_object
    assert seen == ["json_schema", "json_object", "json_object"]


def test_anthropic_puts_schema_in_system_prompt(monkeypatch):
    from data_agent.agent import SqlOutput

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    llm = make_llm("anthropic:claude-sonnet-4-5")
    stub = _Stub(llm.client.messages.create, _anthropic_response())
    llm.client.messages = stub
    llm.complete("sys", "user", schema=SqlOutput)
    assert '"sql"' in stub.kwargs["system"] and "JSON schema" in stub.kwargs["system"]


def test_agent_rejects_output_not_matching_schema(warehouse):
    from data_agent.agent import DataAgent

    agent = DataAgent(
        FakeLLM(
            [
                {"decision": "answer", "tables": ["trades"]},
                {"query": "SELECT 1"},
                {"sql": "SELECT 1"},
                {"answer": "1"},
            ]
        ),
        warehouse,
    )
    res = agent.ask("q")
    assert res.status == "answered" and "SqlOutput" in res.errors[0]


def test_openai_other_bad_requests_are_not_masked(monkeypatch):
    import httpx
    import openai

    from data_agent.agent import SqlOutput

    monkeypatch.setenv("OPENAI_API_KEY", "test")
    llm = make_llm("openai:gpt-4.1-mini")

    class Completions:
        def create(self, **kwargs):
            req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
            raise openai.BadRequestError(
                "maximum context length exceeded", response=httpx.Response(400, request=req), body=None
            )

    llm.client.chat.completions = Completions()
    with pytest.raises(openai.BadRequestError):
        llm.complete("s", "u", schema=SqlOutput)
    assert llm.supports_schema  # one unrelated error must not switch the run to JSON mode


def test_plan_schema_constrains_decision():
    from data_agent.agent import PlanOutput
    from data_agent.llm import strict_json_schema

    assert strict_json_schema(PlanOutput)["properties"]["decision"]["enum"] == ["answer", "clarify", "refuse"]
