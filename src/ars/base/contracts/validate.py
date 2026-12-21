"""Shared field validators for JSON contracts: unknown fields, finite numbers, vectors, identifiers, JSON params."""
import json
import math
from pathlib import Path


def object_fields(value, allowed, where):
    if not isinstance(value, dict):
        raise ValueError(f"{where}: expected an object")
    unknown = value.keys() - set(allowed)
    if unknown:
        raise ValueError(f"{where}: unknown fields {sorted(unknown)}")


def reject_graph(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key.lower() in {"graph", "graphs", "solution_graph"}:
                raise ValueError("Policy Agent / SolutionGraph is OUT_OF_SCOPE in ARS v1.4")
            reject_graph(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            reject_graph(item)
    elif isinstance(value, str) and any(x in value for x in ("SolutionGraph", "gap_core")):
        raise ValueError("Policy Agent / SolutionGraph is OUT_OF_SCOPE in ARS v1.4")


def number(value, name, *, positive=False, nonnegative=False):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name}: expected a finite number")
    if (positive and value <= 0) or (nonnegative and value < 0):
        raise ValueError(f"{name}: invalid sign")
    return float(value)


def vector(value, length, name, *, positive=False):
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"{name}: expected {length} numbers")
    return tuple(number(x, name, positive=positive) for x in value)


def identifier(value, field=None):
    import re
    if not isinstance(value,str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*",value):
        raise ValueError(f"{field + ': ' if field else ''}invalid stable identifier: {value!r}")


IK_PARAMS_MAX_BYTES = 16384


def json_params(value, where, *, limit=IK_PARAMS_MAX_BYTES):
    """Agent parameters: a JSON object of finite numbers, strings, booleans, null, lists and objects."""
    def walk(item, depth):
        if depth > 8:
            raise ValueError(f"{where}: nesting deeper than 8 levels")
        if item is None or isinstance(item, (bool, str)):
            return item
        if type(item) in (int, float):
            if not math.isfinite(item):
                raise ValueError(f"{where}: non-finite number")
            return item
        if isinstance(item, (list, tuple)):
            return [walk(v, depth + 1) for v in item]
        if isinstance(item, dict):
            if not all(isinstance(k, str) for k in item):
                raise ValueError(f"{where}: object keys must be strings")
            return {k: walk(v, depth + 1) for k, v in item.items()}
        raise ValueError(f"{where}: only JSON values are allowed")
    if not isinstance(value, dict):
        raise ValueError(f"{where}: expected an object")
    result = walk(value, 0)
    if len(json.dumps(result, sort_keys=True, allow_nan=False).encode()) > limit:
        raise ValueError(f"{where}: larger than {limit} bytes")
    return result


def read_json(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON field: {key}")
            result[key] = value
        return result
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique)
