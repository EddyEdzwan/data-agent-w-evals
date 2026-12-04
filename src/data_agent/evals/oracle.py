"""An "oracle" LLM that answers from the golden set itself.

Use `--model oracle:golden` (and `--judge-model oracle:golden`) to exercise the full harness
without an API key. A correct harness scores the oracle at 100%, so this is a self-test of the
golden set, the comparison logic and the reporting, and a free smoke test for CI.

It is not a model of anything: it recognises golden questions in the prompt and replies with the
expected behaviour and the reference SQL.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from pydantic import BaseModel

from data_agent.evals.golden import DEFAULT_GOLDEN_PATH, load_golden
from data_agent.llm import LLMResponse

_QUESTION = re.compile(r"<question>\s*(.*?)\s*</question>", re.DOTALL)


def _unescape(text: str) -> str:
    return text.replace("&lt;", "<").replace("&gt;", ">")


class OracleLLM:
    def __init__(self, model: str = "golden", golden_path: Path = DEFAULT_GOLDEN_PATH, **_: object):
        self.model = f"oracle:{model}"
        self.items = {" ".join(i.question.split()): i for i in load_golden(golden_path)}

    def complete(
        self, system: str, user: str, *, json_mode: bool = False, schema: type[BaseModel] | None = None
    ) -> LLMResponse:
        name = schema.__name__ if schema else ""
        if name == "JudgeOutput":
            return self._reply({"verdict": "faithful", "unsupported_claims": [], "reason": "oracle"})
        m = _QUESTION.search(user)
        question = " ".join(_unescape(m.group(1)).split()) if m else ""
        item = self.items.get(question)
        if name == "PlanOutput":
            if item is None:
                return self._reply({"decision": "refuse", "reason": "not a golden question"})
            decision = item.expect[0]
            return self._reply(
                {
                    "decision": decision,
                    "tables": [],
                    "clarifying_question": "Which metric?",
                    "reason": "oracle",
                }
            )
        if name == "SqlOutput":
            return self._reply({"sql": item.sql if item and item.sql else "SELECT 1", "assumptions": ""})
        if name == "AnswerOutput":
            return self._reply({"answer": "See the result table."})
        return self._reply({})

    def _reply(self, obj: dict) -> LLMResponse:
        return LLMResponse(text=json.dumps(obj), model=self.model, input_tokens=0, output_tokens=0)
