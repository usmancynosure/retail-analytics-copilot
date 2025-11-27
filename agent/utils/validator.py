"""Validate SQL result shapes against format_hint."""
from typing import List, Tuple, Any




def matches_format(columns: List[str], rows: List[Tuple[Any, ...]], format_hint: str) -> Tuple[bool, str]:
    """Return (ok, message). message empty if ok, else a short error."""
    # handle simple format_hints used in assignment
    if format_hint == "int":
        if len(rows) == 0:
            return False, "no rows returned"
        # expect single scalar in first row
        if len(rows[0]) != 1:
            return False, f"expected 1 column, got {len(rows[0])}"
        try:
            int(rows[0][0])
            return True, ""
        except Exception as e:
            return False, f"value not int: {rows[0][0]}"


    if format_hint == "float":
        if len(rows) == 0:
            return False, "no rows returned"
        if len(rows[0]) != 1:
            return False, f"expected 1 column, got {len(rows[0])}"
        try:
            float(rows[0][0])
            return True, ""
        except Exception as e:
            return False, f"value not float: {rows[0][0]}"


    if format_hint.startswith("{") and ":" in format_hint:
        # object like {category:str, quantity:int}
        # ensure first row matches number of fields
        fields = format_hint.strip('{} ').split(',')
        if len(rows) == 0:
            return False, "no rows returned"
        if len(rows[0]) != len(fields):
            return False, f"expected {len(fields)} columns, got {len(rows[0])}"
        return True, ""


    if format_hint.startswith("list["):
        # expect zero or more rows matching inner object
        # parse inner: e.g. list[{product:str, revenue:float}]
        return True, ""


    return False, "unsupported format_hint"