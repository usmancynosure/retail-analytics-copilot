"""SQLite helper for schema introspection and SQL execution."""
import sqlite3
from typing import Dict, List, Tuple, Any


class SQLiteTool:
    def __init__(self, path: str):
        self.path = path
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        # return rows as tuples
        self.conn.row_factory = sqlite3.Row


    def get_tables(self) -> List[str]:
        cur = self.conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name;")
        return [r[0] for r in cur.fetchall()]


    def get_schema(self) -> Dict[str, List[Dict[str, Any]]]:
        tables = self.get_tables()
        schema = {}
        for t in tables:
            cur = self.conn.execute(f"PRAGMA table_info('{t}');")
            cols = [dict(zip([c[0] for c in cur.description], row)) for row in cur.fetchall()]
            # simplify to list of {name,type}
            schema[t] = [{"name": c['name'], "type": c['type']} for c in cols]
        return schema


    def execute_sql(self, sql: str) -> Tuple[List[str], List[Tuple[Any, ...]]]:
        cur = self.conn.cursor()
        cur.execute(sql)
        rows = cur.fetchall()
        cols = [d[0] for d in cur.description] if cur.description else []
        # convert sqlite3.Row to native tuples
        data = [tuple(r) for r in rows]
        return cols, data


    def explain_sql(self, sql: str) -> List[Tuple[Any, ...]]:
        cur = self.conn.cursor()
        cur.execute(f"EXPLAIN QUERY PLAN {sql}")
        return cur.fetchall()


    def close(self):
        self.conn.close()