import json
from dataclasses import dataclass
from typing import List

import dspy
from dspy.teleprompt import BootstrapFewShot

from agent.dspy_config import init_dspy
from agent.dspy_signatures import TextToSQL
from agent.tools.sqlite_tool import SQLiteTool


@dataclass
class EvalExample:
    question: str
    constraints: str


def validate_sql(example, pred, trace=None):
    """Metric used by the optimizer: SQL must execute without errors."""
    try:
        db.execute_sql(pred.sql_query)
        return True
    except Exception:
        return False


class TextToSQLModule(dspy.Module):
    """Thin wrapper so we can plug the module into BootstrapFewShot."""

    def __init__(self, predictor=None):
        super().__init__()
        self.generate = predictor or dspy.Predict(TextToSQL)

    def forward(self, question, schema, constraints):
        return self.generate(question=question, schema=schema, constraints=constraints)


def evaluate_module(module, evalset: List[EvalExample]):
    """Return the execution success rate on the evalset."""
    successes = 0
    for item in evalset:
        pred = module(
            question=item.question,
            schema=schema,
            constraints=item.constraints,
        )
        if validate_sql(item, pred):
            successes += 1
    return successes / len(evalset)


# Initialize DSPy + DB
init_dspy()
db = SQLiteTool("data/northwind.db")
schema = json.dumps(db.get_schema(), indent=2)

# Training and evaluation corpora
train_examples = [
    dspy.Example(
        question="How many unique customers placed orders?",
        schema=schema,
        constraints="COUNT DISTINCT custom",
        sql_query="SELECT COUNT(DISTINCT CustomerID) FROM orders",
    ).with_inputs("question", "schema", "constraints"),
    dspy.Example(
        question="List the total quantity sold per category.",
        schema=schema,
        constraints="group by category",
        sql_query="""
            SELECT c.CategoryName, SUM(od.Quantity)
            FROM "Order Details" od
            JOIN Products p ON p.ProductID = od.ProductID
            JOIN Categories c ON c.CategoryID = p.CategoryID
            GROUP BY c.CategoryName
        """,
    ).with_inputs("question", "schema", "constraints"),
    dspy.Example(
        question="What is the total revenue?",
        schema=schema,
        constraints="SUM(UnitPrice * Quantity * (1 - Discount))",
        sql_query='SELECT SUM(UnitPrice * Quantity * (1 - Discount)) FROM "Order Details"',
    ).with_inputs("question", "schema", "constraints"),
]

eval_examples = [
    EvalExample(
        question="Top 3 products by revenue.",
        constraints="order by revenue desc limit 3",
    ),
    EvalExample(
        question="Total revenue for Beverages in 1997-06.",
        constraints="filter by category and date range",
    ),
    EvalExample(
        question="Number of orders per country.",
        constraints="group by country",
    ),
    EvalExample(
        question="Average order size overall.",
        constraints="AVG of quantity sums",
    ),
]


def main():
    print("Optimizing TextToSQL module...")

    baseline_module = TextToSQLModule()
    baseline_score = evaluate_module(baseline_module.forward, eval_examples)
    print(f"Baseline execution success: {baseline_score:.2f}")

    teleprompter = BootstrapFewShot(
        metric=validate_sql,
        max_bootstrapped_demos=2,
        max_labeled_demos=3,
    )
    compiled_sql = teleprompter.compile(TextToSQLModule(), trainset=train_examples)
    optimized_score = evaluate_module(compiled_sql, eval_examples)
    print(f"Optimized execution success: {optimized_score:.2f}")

    compiled_sql.save("agent/optimized_text_to_sql.json")
    print("Optimization complete. Saved to agent/optimized_text_to_sql.json")


if __name__ == "__main__":
    main()
