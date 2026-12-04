"""The data agent: a LangGraph state machine from question to answer.

    plan ──► (refuse | clarify) ─────────────────────────────────────► END
      │
      └─► write_sql ──► validate ──► execute ──► answer ──────────────► END
              ▲  │          │            │
              │  │          ▼            ▼
              └──┴──── repair (guardrail, database or malformed-LLM error) ──► give_up ► END
                       while attempts <= max_repairs, else give up

LLM steps: plan, write_sql / repair_sql, answer. Code steps: validate, execute.
Every step is recorded in `steps` with latency, and LLM steps with model and token usage
(including failed LLM steps, so cost is never undercounted).
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ValidationError

from data_agent import prompts
from data_agent.data.dictionary import all_objects, load_dictionary, render_for_prompt, render_overview
from data_agent.guardrails import GuardrailError, validate_sql
from data_agent.llm import LLM, LLMError, LLMResponse, parse_json
from data_agent.warehouse import QueryError, QueryResult, Warehouse

Status = Literal["answered", "clarify", "refused", "failed"]
ErrorKind = Literal["guardrail", "database", "llm_output", "llm_call"]


def fence(text: str) -> str:
    """Neutralise untrusted text before placing it inside <question>/<query_result> tags.

    Escaping every angle bracket (rather than stripping known tags) means no casing, spacing or
    nesting trick can produce a closing tag, so untrusted text cannot leave its fence.
    """
    return text.replace("<", "&lt;").replace(">", "&gt;")


_TAG_LIKE = re.compile(r"<\s*/?\s*(question|query_result)\b[^>]*>?", re.IGNORECASE)


def strip_fence_tags(text: str) -> str:
    """For SQL shown to the answer model: remove anything resembling our fence tags (repeated
    until stable, so nesting can't reassemble one) while leaving ordinary `<` comparisons intact."""
    while True:
        new = _TAG_LIKE.sub("", text)
        if new == text:
            return text
        text = new


# ---- structured outputs for each LLM step ---------------------------------------------


class PlanOutput(BaseModel):
    # Constrained in the schema (enforced by OpenAI strict mode); any other value fails validation,
    # which the agent treats as a planner failure: it fails closed and runs no query.
    decision: Literal["answer", "clarify", "refuse"]
    tables: list[str] = []
    clarifying_question: str | None = None
    reason: str = ""


class SqlOutput(BaseModel):
    sql: str
    assumptions: str = ""


class AnswerOutput(BaseModel):
    answer: str


class StepLLMError(LLMError):
    """An LLM step failed. Carries the response (if one came back) so usage is still recorded."""

    def __init__(self, message: str, kind: ErrorKind, response: LLMResponse | None = None):
        super().__init__(message)
        self.kind = kind
        self.response = response


class AgentState(TypedDict, total=False):
    question: str
    decision: str
    reason: str
    clarifying_question: str | None
    tables: list[str]
    sql: str  # SQL that ran (normalised by the validator)
    sql_original: str  # SQL exactly as the model wrote it
    validated: bool
    assumptions: str
    error: str | None
    error_kind: ErrorKind | None
    errors: list[str]  # every error in order, so the root cause isn't hidden by the last one
    attempts: int
    result: QueryResult | None
    answer_context: str  # the result table exactly as the answer model saw it
    answer: str
    status: Status
    steps: list[dict[str, Any]]


@dataclass
class AgentResult:
    question: str
    status: Status
    answer: str
    model: str
    sql: str | None = None
    sql_original: str | None = None
    assumptions: str = ""
    tables: list[str] = field(default_factory=list)
    result: QueryResult | None = None
    answer_context: str | None = None
    attempts: int = 0
    error: str | None = None
    errors: list[str] = field(default_factory=list)
    steps: list[dict[str, Any]] = field(default_factory=list)
    wall_time_s: float = 0.0  # end-to-end time, including graph overhead

    @property
    def input_tokens(self) -> int:
        return sum(s.get("input_tokens", 0) for s in self.steps)

    @property
    def output_tokens(self) -> int:
        return sum(s.get("output_tokens", 0) for s in self.steps)

    @property
    def llm_calls(self) -> int:
        return sum(1 for s in self.steps if "model" in s)

    @property
    def latency_s(self) -> float:
        """Sum of step latencies (LLM + database). See wall_time_s for end-to-end time."""
        return sum(s.get("latency_s", 0.0) for s in self.steps)

    def to_dict(self, max_rows: int | None = None) -> dict[str, Any]:
        r = self.result
        return {
            "question": self.question,
            "status": self.status,
            "answer": self.answer,
            "model": self.model,
            "sql": self.sql,
            "sql_original": self.sql_original,
            "assumptions": self.assumptions,
            "tables": self.tables,
            "attempts": self.attempts,
            "error": self.error,
            "errors": self.errors,
            "columns": r.columns if r else None,
            "rows": r.to_records(limit=max_rows) if r else None,
            "row_count": len(r.rows) if r else None,
            "truncated": r.truncated if r else None,
            "answer_context": self.answer_context,
            "llm_calls": self.llm_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "latency_s": round(self.latency_s, 3),
            "wall_time_s": round(self.wall_time_s, 3),
            "steps": self.steps,
        }


class DataAgent:
    """Answers questions over a warehouse.

    prune_schema: if True (default), the SQL step sees only the planned tables plus their related
    tables; if False it sees the whole data dictionary. Exposed so evals can measure the trade-off.
    """

    def __init__(
        self,
        llm: LLM,
        warehouse: Warehouse,
        max_repairs: int = 2,
        prune_schema: bool = True,
        answer_rows: int = 50,
    ):
        self.llm = llm
        self.warehouse = warehouse
        self.max_repairs = max_repairs
        self.prune_schema = prune_schema
        self.answer_rows = answer_rows
        self.allowed_tables = set(all_objects()) & warehouse.table_names()
        self.as_of = load_dictionary()["warehouse"]["as_of_date"]
        self.graph = self._build_graph()

    # ---- public API ------------------------------------------------------------------

    def ask(self, question: str) -> AgentResult:
        start = time.perf_counter()
        final: AgentState = self.graph.invoke(
            {"question": question.strip(), "attempts": 0, "steps": [], "errors": [], "error": None}
        )
        return AgentResult(
            question=question,
            status=final.get("status", "failed"),
            answer=final.get("answer", ""),
            model=self.llm.model,
            sql=final.get("sql") or None,
            sql_original=final.get("sql_original") or None,
            assumptions=final.get("assumptions", ""),
            tables=final.get("tables", []),
            result=final.get("result"),
            answer_context=final.get("answer_context"),
            attempts=final.get("attempts", 0),
            error=final.get("error"),
            errors=final.get("errors", []),
            steps=final.get("steps", []),
            wall_time_s=time.perf_counter() - start,
        )

    # ---- graph -----------------------------------------------------------------------

    def _build_graph(self):
        g = StateGraph(AgentState)
        g.add_node("plan", self._plan)
        g.add_node("write_sql", self._write_sql)
        g.add_node("validate", self._validate)
        g.add_node("execute", self._execute)
        g.add_node("answer", self._answer)
        g.add_node("give_up", self._give_up)

        g.add_edge(START, "plan")
        g.add_conditional_edges("plan", self._after_plan, ["write_sql", END])
        g.add_conditional_edges("write_sql", self._after_step, ["validate", "write_sql", "give_up"])
        g.add_conditional_edges("validate", self._after_step, ["execute", "write_sql", "give_up"])
        g.add_conditional_edges("execute", self._after_step, ["answer", "write_sql", "give_up"])
        g.add_edge("answer", END)
        g.add_edge("give_up", END)
        return g.compile()

    def _after_plan(self, s: AgentState) -> str:
        return "write_sql" if s.get("decision") == "answer" else END

    def _after_step(self, s: AgentState) -> str:
        """Shared router after write_sql, validate and execute."""
        if s.get("error"):
            if s.get("error_kind") == "llm_call":
                return "give_up"  # provider/network failure: retrying the prompt won't help
            return "write_sql" if s["attempts"] <= self.max_repairs else "give_up"
        if s.get("result") is not None:
            return "answer"
        if s.get("validated"):
            return "execute"
        return "validate"

    # ---- nodes -----------------------------------------------------------------------

    def _plan(self, s: AgentState) -> AgentState:
        system = prompts.PLAN_SYSTEM.format(overview=render_overview())
        user = f"<question>\n{fence(s['question'])}\n</question>"
        try:
            resp, data = self._call_json(system, user, PlanOutput)
        except StepLLMError as e:
            return self._llm_failure(
                s, "plan", e, status="failed", answer=f"Sorry, something went wrong: {e}"
            )

        decision = str(data.get("decision", "")).lower()
        if decision not in ("answer", "clarify", "refuse"):
            # Fail closed: an unexpected planner output is not a licence to run a query.
            msg = f"Planner returned an invalid decision: {decision!r}"
            err = StepLLMError(msg, "llm_output", resp)
            return self._llm_failure(
                s, "plan", err, status="failed", answer=f"Sorry, something went wrong: {msg}"
            )

        tables = [t for t in data.get("tables") or [] if t in self.allowed_tables]
        if decision == "answer" and not tables:
            tables = sorted(self.allowed_tables)
        out: AgentState = {
            "decision": decision,
            "reason": str(data.get("reason") or ""),
            "tables": tables,
            "steps": s["steps"] + [self._step("plan", resp, decision=decision, tables=tables)],
        }
        if decision == "clarify":
            q = data.get("clarifying_question") or "Could you clarify what you mean?"
            out.update(status="clarify", answer=str(q), clarifying_question=str(q))
        elif decision == "refuse":
            out.update(
                status="refused",
                answer="I can only answer questions about the trading desk's data "
                f"(trades, positions, shipments, prices, FX, freight, counterparties). {out['reason']}",
            )
        return out

    def _write_sql(self, s: AgentState) -> AgentState:
        attempts = s.get("attempts", 0) + 1
        schema = render_for_prompt(s["tables"] if self.prune_schema else None)
        system = prompts.SQL_SYSTEM.format(as_of=self.as_of, schema=schema)
        question = fence(s["question"])
        if s.get("error"):  # any earlier failure, even with no SQL yet, goes to the repair prompt
            user = prompts.REPAIR_USER.format(
                question=question, sql=s.get("sql_original") or "(none)", error=s["error"]
            )
            name = "repair_sql"
        else:
            user = prompts.SQL_USER.format(question=question)
            name = "write_sql"
        try:
            resp, data = self._call_json(system, user, SqlOutput)
        except StepLLMError as e:
            return {"attempts": attempts, **self._llm_failure(s, name, e)}
        sql = str(data.get("sql") or "").strip().rstrip(";").strip()
        return {
            "attempts": attempts,
            "sql": sql,
            "sql_original": sql,
            "validated": False,
            "assumptions": str(data.get("assumptions") or ""),
            "error": None,
            "error_kind": None,
            "result": None,
            "steps": s["steps"] + [self._step(name, resp, attempt=attempts, sql=sql)],
        }

    def _validate(self, s: AgentState) -> AgentState:
        start = time.perf_counter()
        try:
            v = validate_sql(s.get("sql", ""), self.allowed_tables, dialect=self.warehouse.dialect)
        except GuardrailError as e:
            step = {"step": "validate", "ok": False, "error": str(e), "latency_s": _since(start)}
            return self._error(s, str(e), "guardrail", step)
        step = {"step": "validate", "ok": True, "tables": sorted(v.tables), "latency_s": _since(start)}
        # Run the validator's normalised SQL rather than the raw text, so what runs is exactly
        # what was checked (no parser differential between sqlglot and DuckDB).
        return {"sql": v.sql, "validated": True, "error": None, "steps": s["steps"] + [step]}

    def _execute(self, s: AgentState) -> AgentState:
        start = time.perf_counter()
        try:
            result = self.warehouse.run(s["sql"])
        except QueryError as e:
            step = {"step": "execute", "ok": False, "error": str(e), "latency_s": _since(start)}
            return self._error(s, str(e), "database", step)
        step = {
            "step": "execute", "ok": True, "rows": len(result.rows),
            "truncated": result.truncated, "latency_s": _since(start),
        }  # fmt: skip
        return {"result": result, "error": None, "steps": s["steps"] + [step]}

    def _answer(self, s: AgentState) -> AgentState:
        result = s["result"]
        assert result is not None
        table = result.to_markdown(limit=self.answer_rows)
        user = prompts.ANSWER_USER.format(
            question=fence(s["question"]),
            sql=strip_fence_tags(s["sql"]),
            assumptions=s.get("assumptions") or "none",
            row_count=len(result.rows),
            truncated=", truncated" if result.truncated else "",
            table=fence(table),
        )
        try:
            resp, data = self._call_json(prompts.ANSWER_SYSTEM, user, AnswerOutput)
        except StepLLMError as e:
            # The query succeeded, so return the table rather than failing the whole question.
            fallback = result.to_markdown(limit=20)
            out = self._llm_failure(s, "answer", e)
            return {"status": "answered", "answer": fallback, "answer_context": table,
                    "error": None, "error_kind": None, "steps": out["steps"],
                    "errors": out["errors"]}  # fmt: skip
        return {
            "status": "answered",
            "answer": str(data.get("answer") or "").strip() or result.to_markdown(limit=20),
            "answer_context": table,
            "steps": s["steps"] + [self._step("answer", resp)],
        }

    def _give_up(self, s: AgentState) -> AgentState:
        return {
            "status": "failed",
            "answer": "Sorry, I couldn't answer that: no working query after "
            f"{s.get('attempts', 0)} attempt(s). Last error: {s.get('error')}",
        }

    # ---- helpers ---------------------------------------------------------------------

    def _call_json(
        self, system: str, user: str, schema: type[BaseModel]
    ) -> tuple[LLMResponse, dict[str, Any]]:
        try:
            resp = self.llm.complete(system, user, json_mode=True, schema=schema)
        except Exception as e:  # provider, network, auth errors
            raise StepLLMError(f"{type(e).__name__}: {e}", "llm_call") from e
        try:
            return resp, schema.model_validate(parse_json(resp.text)).model_dump()
        except LLMError as e:
            raise StepLLMError(str(e), "llm_output", resp) from e
        except ValidationError as e:
            msg = f"Model output did not match {schema.__name__}: {e.errors()[0]['msg']}"
            raise StepLLMError(msg, "llm_output", resp) from e

    def _error(self, s: AgentState, msg: str, kind: ErrorKind, step: dict[str, Any]) -> AgentState:
        return {
            "error": msg,
            "error_kind": kind,
            "errors": s.get("errors", []) + [f"{kind}: {msg}"],
            "steps": s["steps"] + [step],
        }

    def _llm_failure(self, s: AgentState, name: str, e: StepLLMError, **extra: Any) -> AgentState:
        step = self._step(name, e.response, ok=False, error=str(e)) if e.response else {
            "step": name, "ok": False, "error": str(e),
        }  # fmt: skip
        out = self._error(s, str(e), e.kind, step)
        out.update(extra)
        return out

    @staticmethod
    def _step(name: str, resp: LLMResponse, ok: bool = True, **extra: Any) -> dict[str, Any]:
        return {
            "step": name,
            "ok": ok,
            "model": resp.model,
            "input_tokens": resp.input_tokens,
            "output_tokens": resp.output_tokens,
            "latency_s": round(resp.latency_s, 3),
            **extra,
        }


def _since(start: float) -> float:
    return round(time.perf_counter() - start, 4)
