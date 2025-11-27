"""LangGraph-based agent for the Retail Analytics Copilot assignment."""

from __future__ import annotations

import ast
import json
import os
from typing import Any, Dict, List, Optional, Tuple, TypedDict

import dspy
from langgraph.graph import StateGraph, START, END

from agent.dspy_signatures import Planner, Router, Synthesizer, TextToSQL
from agent.dspy_config import init_dspy
from agent.rag.retrieval import Retriever
from agent.tools.logger import TraceLogger
from agent.tools.sqlite_tool import SQLiteTool
from agent.utils.validator import matches_format

# ---------------------------------------------------------------------------
# Global configuration
# ---------------------------------------------------------------------------

MAX_SQL_ATTEMPTS = 2
MAX_SYNTH_ATTEMPTS = 2
ROUTE_OPTIONS = {"sql", "rag", "hybrid"}

# Initialize DSPy + local LM
init_dspy()

# Shared tools
retriever = Retriever()
db = SQLiteTool("data/northwind.db")
db_schema = json.dumps(db.get_schema(), indent=2)
db_tables = db.get_tables()

# Trace logger
LOG_PATH = os.path.join("logs", "trace.jsonl")
os.makedirs(os.path.dirname(LOG_PATH) or ".", exist_ok=True)
trace_logger = TraceLogger(LOG_PATH)


class AgentState(TypedDict, total=False):
    """Shared LangGraph state."""

    question: str
    format_hint: str
    route: str
    plan: Dict[str, Any]
    retrieved_docs: List[Dict[str, Any]]
    doc_context: str
    doc_ids: List[str]
    sql_query: str
    sql_columns: List[str]
    sql_rows: List[Tuple[Any, ...]]
    sql_error: Optional[str]
    tables_used: List[str]
    sql_attempt: int
    format_ok: bool
    format_error: str
    final_answer_raw: Any
    raw_citations: List[str]
    synth_attempt: int
    answer_ok: bool
    answer_error: str
    final_answer: Any
    citations: List[str]
    confidence: float
    explanation: str


def _log(node: str, state: AgentState, extra: Optional[Dict[str, Any]] = None) -> None:
    payload = {"node": node, "question": state.get("question")}
    if extra:
        payload.update(extra)
    trace_logger.log(payload)


def _coerce_answer(answer: Any, format_hint: str) -> Any:
    """Normalize the synthesizer answer to match the expected format."""
    if answer is None:
        raise ValueError("empty answer")

    def _as_dict(obj: Any) -> Any:
        if isinstance(obj, (dict, list)):
            return obj
        text = str(obj).strip()
        try:
            return json.loads(text)
        except Exception:
            return ast.literal_eval(text)

    hint = format_hint.strip().lower()

    if hint == "int":
        return int(float(str(answer).strip()))

    if hint == "float":
        return round(float(str(answer).strip()), 2)

    if hint.startswith("{"):
        data = _as_dict(answer)
        if not isinstance(data, dict):
            raise ValueError("object answer must be dict")
        return data

    if hint.startswith("list["):
        data = _as_dict(answer)
        if not isinstance(data, list):
            raise ValueError("list answer must be list")
        return data

    return answer


def _serialize_rows(rows: List[Tuple[Any, ...]]) -> List[List[Any]]:
    return [list(r) for r in rows]


def _infer_tables(sql: str) -> List[str]:
    tables = []
    lowered = sql.lower()
    for tbl in db_tables:
        if tbl.lower() in lowered:
            tables.append(tbl)
    return tables


def _merge_citations(state: AgentState, extra: Optional[List[str]] = None) -> List[str]:
    seen = set()
    ordered: List[str] = []

    def _add(items: Optional[List[str]]) -> None:
        if not items:
            return
        for item in items:
            if not item:
                continue
            normalized = item.strip()
            if normalized and normalized not in seen:
                seen.add(normalized)
                ordered.append(normalized)

    _add(state.get("doc_ids"))
    _add(state.get("tables_used"))
    _add(state.get("raw_citations"))
    _add(extra)
    return ordered


def _compute_confidence(state: AgentState) -> float:
    confidence = 0.45
    if state.get("tables_used"):
        confidence += 0.2
    if state.get("doc_ids"):
        confidence += 0.1
    if state.get("sql_error"):
        confidence -= 0.2
    if not state.get("format_ok", True):
        confidence -= 0.1
    return max(0.0, min(0.99, round(confidence, 2)))


def _build_explanation(state: AgentState) -> str:
    pieces = []
    if state.get("tables_used"):
        pieces.append(f"Used SQL over {', '.join(state['tables_used'])}")
    if state.get("doc_ids"):
        pieces.append("referenced marketing/policy docs")
    if not pieces:
        pieces.append("Heuristic synthesis")
    return "; ".join(pieces)[:180]


def _load_sql_generator():
    """Load the optimized Text-to-SQL module if it exists."""
    optimized_path = os.path.join("agent", "optimized_text_to_sql.json")
    if os.path.exists(optimized_path):
        try:
            print(f"Loading optimized TextToSQL from {optimized_path}")
            return dspy.load(optimized_path)
        except Exception as exc:
            print(f"Failed to load optimized TextToSQL: {exc}")
    return dspy.Predict(TextToSQL)


class HybridAgent:
    """LangGraph-powered hybrid agent."""

    def __init__(self) -> None:
        self.router = dspy.Predict(Router)
        self.planner = dspy.Predict(Planner)
        self.sql_generator = _load_sql_generator()
        self.synthesizer = dspy.Predict(Synthesizer)

        builder = StateGraph(AgentState)
        builder.add_node("router", self._route_node)
        builder.add_node("planner", self._planner_node)
        builder.add_node("retriever", self._retriever_node)
        builder.add_node("sql_generator", self._sql_generator_node)
        builder.add_node("executor", self._executor_node)
        builder.add_node("sql_validator", self._sql_validator_node)
        builder.add_node("synthesizer", self._synthesizer_node)
        builder.add_node("answer_guard", self._answer_guard_node)

        builder.add_edge(START, "router")
        builder.add_edge("router", "planner")
        builder.add_edge("planner", "retriever")
        builder.add_conditional_edges(
            "retriever",
            self._branch_after_retriever,
            {
                "rag": "synthesizer",
                "nl2sql": "sql_generator",
            },
        )
        builder.add_edge("sql_generator", "executor")
        builder.add_conditional_edges(
            "executor",
            self._after_executor,
            {
                "retry": "sql_generator",
                "validate": "sql_validator",
                "skip": "synthesizer",
            },
        )
        builder.add_conditional_edges(
            "sql_validator",
            self._after_sql_validator,
            {
                "retry": "sql_generator",
                "synthesize": "synthesizer",
            },
        )
        builder.add_edge("synthesizer", "answer_guard")
        builder.add_conditional_edges(
            "answer_guard",
            self._after_answer_guard,
            {
                "retry": "synthesizer",
                "done": END,
            },
        )

        self.graph = builder.compile()

    # ------------------------------------------------------------------ Nodes
    def _route_node(self, state: AgentState) -> AgentState:
        pred = self.router(question=state["question"])
        classification = (pred.classification or "hybrid").strip().lower()
        if classification not in ROUTE_OPTIONS:
            classification = "hybrid"
        _log("router", state, {"route": classification})
        return {"route": classification}

    def _planner_node(self, state: AgentState) -> AgentState:
        pred = self.planner(question=state["question"])
        plan = {
            "date_range": pred.date_range or "None",
            "kpi_formula": pred.kpi_formula or "None",
            "entities": pred.entities or "None",
        }
        _log("planner", state, {"plan": plan})
        return {"plan": plan}

    def _retriever_node(self, state: AgentState) -> AgentState:
        if state.get("route") not in {"rag", "hybrid"}:
            return {"retrieved_docs": [], "doc_context": "", "doc_ids": []}

        query = state["question"]
        plan = state.get("plan", {})
        entities = plan.get("entities")
        if entities and entities != "None":
            query = f"{query} {entities}"

        docs = retriever.retrieve(query, k=4)
        context = "\n".join(f"[{d['chunk_id']}] {d['text']}" for d in docs)
        doc_ids = [d["chunk_id"] for d in docs]
        _log("retriever", state, {"doc_ids": doc_ids})
        return {
            "retrieved_docs": docs,
            "doc_context": context,
            "doc_ids": doc_ids,
        }

    def _sql_generator_node(self, state: AgentState) -> AgentState:
        if state.get("route") not in {"sql", "hybrid"}:
            return {}

        attempt = state.get("sql_attempt", 0) + 1
        constraints = json.dumps(state.get("plan", {}), ensure_ascii=False)
        pred = self.sql_generator(
            question=state["question"],
            schema=db_schema,
            constraints=constraints,
        )
        sql_query = (pred.sql_query or "").strip()
        _log("sql_generator", state, {"attempt": attempt, "sql": sql_query})
        return {
            "sql_query": sql_query,
            "sql_attempt": attempt,
            "sql_error": None,
        }

    def _executor_node(self, state: AgentState) -> AgentState:
        if state.get("route") not in {"sql", "hybrid"}:
            return {}

        sql_query = state.get("sql_query") or ""
        try:
            columns, rows = db.execute_sql(sql_query)
            tables = _infer_tables(sql_query)
            _log("executor", state, {"rows": len(rows), "tables": tables})
            return {
                "sql_columns": columns,
                "sql_rows": rows,
                "sql_error": None,
                "tables_used": tables,
            }
        except Exception as exc:
            _log("executor_error", state, {"error": str(exc)})
            return {
                "sql_columns": [],
                "sql_rows": [],
                "sql_error": str(exc),
                "tables_used": [],
            }

    def _sql_validator_node(self, state: AgentState) -> AgentState:
        if state.get("route") not in {"sql", "hybrid"} or state.get("sql_error"):
            return {"format_ok": False if state.get("sql_error") else True, "format_error": state.get("sql_error", "")}

        ok, message = matches_format(
            state.get("sql_columns", []),
            state.get("sql_rows", []),
            state["format_hint"],
        )
        _log("sql_validator", state, {"ok": ok, "message": message})
        return {"format_ok": ok, "format_error": message}

    def _synthesizer_node(self, state: AgentState) -> AgentState:
        sql_payload = ""
        if state.get("sql_columns"):
            sql_payload = json.dumps(
                {
                    "columns": state.get("sql_columns", []),
                    "rows": _serialize_rows(state.get("sql_rows", [])),
                },
                ensure_ascii=False,
            )

        attempt = state.get("synth_attempt", 0) + 1
        pred = self.synthesizer(
            question=state["question"],
            format_hint=state["format_hint"],
            sql_query=state.get("sql_query", ""),
            sql_result=sql_payload,
            retrieved_context=state.get("doc_context", ""),
        )
        citations = []
        cand = getattr(pred, "citations", None)
        if isinstance(cand, list):
            citations = [str(c) for c in cand]
        _log("synthesizer", state, {"attempt": attempt})
        return {
            "final_answer_raw": getattr(pred, "answer", None),
            "raw_citations": citations,
            "synth_attempt": attempt,
        }

    def _answer_guard_node(self, state: AgentState) -> AgentState:
        try:
            final_answer = _coerce_answer(state.get("final_answer_raw"), state["format_hint"])
            citations = _merge_citations(state)
            if not citations:
                raise ValueError("missing citations")
            final_state = {
                "final_answer": final_answer,
                "citations": citations,
                "confidence": _compute_confidence(state),
                "explanation": _build_explanation(state),
                "answer_ok": True,
            }
            _log("answer_guard", state, {"status": "ok"})
            return final_state
        except Exception as exc:
            _log("answer_guard_error", state, {"error": str(exc)})
            return {"answer_ok": False, "answer_error": str(exc)}

    # -------------------------------------------------------- Conditionals
    @staticmethod
    def _branch_after_retriever(state: AgentState) -> str:
        if state.get("route") == "rag":
            return "rag"
        return "nl2sql"

    @staticmethod
    def _after_executor(state: AgentState) -> str:
        if state.get("route") not in {"sql", "hybrid"}:
            return "skip"
        if state.get("sql_error") and state.get("sql_attempt", 0) < MAX_SQL_ATTEMPTS:
            return "retry"
        if state.get("sql_error"):
            return "skip"
        return "validate"

    @staticmethod
    def _after_sql_validator(state: AgentState) -> str:
        if state.get("route") not in {"sql", "hybrid"}:
            return "synthesize"
        if not state.get("format_ok", True) and state.get("sql_attempt", 0) < MAX_SQL_ATTEMPTS:
            return "retry"
        return "synthesize"

    @staticmethod
    def _after_answer_guard(state: AgentState) -> str:
        if state.get("answer_ok"):
            return "done"
        if state.get("synth_attempt", 0) < MAX_SYNTH_ATTEMPTS:
            return "retry"
        return "done"

    # ------------------------------------------------------------------ API
    def run(self, question: str, format_hint: str) -> Dict[str, Any]:
        initial_state: AgentState = {
            "question": question,
            "format_hint": format_hint,
            "sql_attempt": 0,
            "synth_attempt": 0,
        }
        final_state = self.graph.invoke(initial_state)
        return {
            "final_answer": final_state.get("final_answer", final_state.get("final_answer_raw")),
            "sql": final_state.get("sql_query", ""),
            "citations": final_state.get("citations", []),
            "confidence": final_state.get("confidence", 0.4),
            "explanation": final_state.get("explanation", "Generated by Retail Analytics Copilot."),
        }


# Global instance for the CLI
app = HybridAgent()
