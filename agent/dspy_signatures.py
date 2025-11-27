import dspy
from typing import List, Literal

class Router(dspy.Signature):
    """Classify a user question into one of three categories:
    - 'sql': Requires database access (numbers, aggregations, top-k, specific records).
    - 'rag': Requires policy, calendar, or definitions from documents.
    - 'hybrid': Requires both (e.g., 'revenue during Summer 1997' where 'Summer 1997' is in docs).
    """
    question = dspy.InputField()
    classification = dspy.OutputField(desc="One of: sql, rag, hybrid")

class Planner(dspy.Signature):
    """Extract constraints and entities from the question to guide SQL generation or Retrieval."""
    question = dspy.InputField()
    date_range = dspy.OutputField(desc="Start and end dates if present, e.g., '1997-06-01 to 1997-06-30'. or 'None'")
    kpi_formula = dspy.OutputField(desc="Relevant KPI formula or definition if mentioned, e.g., 'AOV = ...'. or 'None'")
    entities = dspy.OutputField(desc="List of relevant categories, products, or customers. e.g., ['Beverages', 'Summer 1997']")

class TextToSQL(dspy.Signature):
    """Generate a SQLite query to answer the question. 
    Use the provided schema and constraints. 
    - Use 'orders', 'order_items', 'products', 'customers' views.
    - Revenue = SUM(UnitPrice * Quantity * (1 - Discount)).
    - For dates, use YYYY-MM-DD format.
    """
    question = dspy.InputField()
    schema = dspy.InputField(desc="Schema of available tables")
    constraints = dspy.InputField(desc="Specific constraints like date ranges or category names")
    sql_query = dspy.OutputField(desc="Executable SQLite query")

class Synthesizer(dspy.Signature):
    """Generate a final answer matching the format_hint based on the SQL result and/or retrieved docs.
    Include citations for all used sources (tables and doc chunks).
    """
    question = dspy.InputField()
    format_hint = dspy.InputField(desc="Expected output format, e.g., 'int', 'float', 'list[...]'")
    sql_query = dspy.InputField(desc="Executed SQL query (if any)")
    sql_result = dspy.InputField(desc="Result of the SQL query (if any)")
    retrieved_context = dspy.InputField(desc="Relevant text from documents (if any)")
    
    answer = dspy.OutputField(desc="The final answer matching the format_hint exactly")
    citations = dspy.OutputField(desc="List of strings: table names and doc chunk IDs used")
