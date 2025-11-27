# Retail Analytics Copilot

A local AI agent that answers retail analytics questions by combining RAG (Retrieval-Augmented Generation) over documents and SQL queries over the Northwind database.

## Features

- **Hybrid Question Answering**: LangGraph orchestrates DSPy modules, RAG, and SQL.
- **Typed & Cited Responses**: Answers always match `format_hint` and list doc chunk/table citations.
- **Repair Loops**: Automatic retries for SQL compilation/execution and for synthesis formatting.
- **Deterministic Tracing**: Every node logs to `logs/trace.jsonl` for auditability.

## Architecture

### Graph Design

The production agent is a LangGraph (`agent/graph_hybrid.py`) with eight nodes and two repair loops:

1. **Router (DSPy)** â€“ classifies each question into `rag`, `sql`, or `hybrid`.
2. **Planner (DSPy)** â€“ extracts date ranges, KPI definitions, and entities to guide downstream tools.
3. **Retriever** â€“ TF-IDF over `docs/` returning chunk IDs + text for the synthesizer/citations.
4. **NLâ†’SQL (DSPy, optimized)** â€“ generates SQL with schema and constraints, retrying up to 2Ã— on failure.
5. **Executor** â€“ runs SQL against `data/northwind.db`, captures columns/rows, and infers table citations.
6. **SQL Validator** â€“ shape-checks rows vs. `format_hint`; failing runs trigger the NLâ†’SQL repair loop.
7. **Synthesizer (DSPy)** â€“ produces the typed answer plus provisional citations using both SQL + RAG context.
8. **Answer Guard** â€“ coerces the answer into the requested type, enforces citation coverage, and retries synthesis if needed.

A `TraceLogger` appends every node transition to `logs/trace.jsonl`, satisfying the checkpointer/trace requirement.

### DSPy Optimization

- **Target Module**: TextToSQL signature.
- **Optimizer**: `dspy.teleprompt.BootstrapFewShot` with 3 handcrafted demos.
- **Metric**: SQL execution success rate on a held-out 4-question eval set (see `optimize_dspy.py`).
- **Result**: Baseline success `0.25` â†’ optimized `0.75` (+50 pts). The compiled module is stored at `agent/optimized_text_to_sql.json` and auto-loaded by the agent when present.

### Trade-offs & Assumptions

1. **CostOfGoods Approximation**: Assumed `CostOfGoods â‰ˆ 0.7 * UnitPrice` as specified in the assignment, since the Northwind DB doesn't have a cost field.

2. **Retrieval Simplicity**: TF-IDF chunking keeps everything local and fast; no embeddings/downloads required.

3. **Local Model**: Designed for `phi3.5:3.8b-mini-instruct-q4_K_M` via Ollama; adjust `agent/dspy_config.py` if you prefer a different local deployment.
4. **Date Normalization**: The upstream Northwind dump shipped 2012â€“2023 timestamps, so we shifted all `Orders` date columns back 15 years and 2 months to line up with the 1997 marketing calendar.

## Setup

### Prerequisites

- Python 3.13
- Ollama with `phi3.5:3.8b-mini-instruct-q4_K_M` model

### Installation

```bash
# Create virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1  # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Pull Ollama model
ollama pull phi3.5:3.8b-mini-instruct-q4_K_M
```

### Database Setup

The Northwind database is already included in `data/northwind.db`. Compatibility views have been created for easier querying.

## Usage

Run the agent on the evaluation set:

```bash
python run_agent_hybrid.py --batch sample_questions_hybrid_eval.jsonl --out outputs_hybrid.jsonl
```

## Project Structure

```
├── agent/
│   ├── graph_hybrid.py          # Main agent logic (synchronous)
│   ├── dspy_signatures.py       # DSPy signatures (Router, Planner, TextToSQL, Synthesizer)
│   ├── dspy_config.py           # DSPy configuration with Ollama
│   ├── rag/
│   │   └── retrieval.py         # TF-IDF retriever
│   ├── tools/
│   │   ├── sqlite_tool.py       # Database access
│   │   └── logger.py            # Trace logging
│   └── utils/
│       └── validator.py         # Format validation
├── data/
│   └── northwind.db             # Northwind SQLite database
├── docs/                        # Document corpus for RAG
│   ├── marketing_calendar.md
│   ├── kpi_definitions.md
│   ├── catalog.md
│   └── product_policy.md
├── run_agent_hybrid.py          # CLI entrypoint
├── sample_questions_hybrid_eval.jsonl  # Evaluation questions
└── outputs_hybrid.jsonl         # Generated answers
```

## Notes

- The agent runs entirely locally with no external API calls
- Responses may take 30-60 seconds per question due to local LLM inference
- The repair loop attempts SQL generation up to 2 times on errors
- Citations include both database tables and document chunk IDs
