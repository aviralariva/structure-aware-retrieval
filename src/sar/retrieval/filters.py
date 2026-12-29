"""Metadata schema and filter expressions, independent of the parser and of the kind of documents.

Schema (config/metadata.yaml): the fields records can be filtered on, with type, level, description, allowed values or
range, and two flags: `filterable` (the model may use it) and `enforced` (only the caller sets it; see Corpus.restrict).

Values live in each record's `meta` dict, built at load time (attach_meta): a field is read from the record's own
`metadata` dict, else from the key named by `source`; values are inherited downwards - document -> section ->
(sub)section -> chunk, document -> section -> asset - and a value set lower wins. `doc_id` is always present.

Filter expression (plain JSON, so a model, a caller or a config file can write one):
    {"field": "year", "eq": 2024}
    {"field": "language", "in": ["de", "en"]}
    {"field": "year", "range": [2020, 2024]}          (either end may be null)
    {"field": "venue", "exists": true}
    {"and": [e1, e2, ...]}   {"or": [e1, ...]}   {"not": e}
A condition may add "missing": "pass" (default "fail"): what a record without a value for the field gets.
A condition on a field that cannot exist at a record's level (a section field, asked of a whole document) passes there:
the decision is left to the levels that have it. Lists match when any element matches.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

LEVELS = ("document", "section", "chunk", "asset")
_DEPTH = {"document": 0, "section": 1, "chunk": 2, "asset": 2}
TYPES = ("str", "int", "float", "date", "bool", "list")
OPS = ("eq", "in", "range", "exists")
DEFAULT_SCHEMA = Path(__file__).resolve().parents[3] / "config" / "metadata.yaml"


class FilterError(ValueError):
    """A filter that names an unknown field, an unknown operator, or a value the schema does not allow."""


@dataclass
class FieldSpec:
    name: str
    type: str = "str"
    level: str = "document"
    source: str | None = None
    description: str = ""
    allowed: list | None = None
    range: list | None = None
    filterable: bool = True
    enforced: bool = False


@dataclass
class Schema:
    fields: dict[str, FieldSpec] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Schema":
        p = Path(path or os.environ.get("SAR_METADATA_SCHEMA") or DEFAULT_SCHEMA)
        spec = yaml.safe_load(open(p)) if p.exists() else {}
        out = {}
        for name, f in (spec.get("fields") or {}).items():
            fs = FieldSpec(name=name, **(f or {}))
            if fs.type not in TYPES:
                raise FilterError(f"schema {p}: field {name!r} has type {fs.type!r}; use one of {', '.join(TYPES)}")
            if fs.level not in LEVELS:
                raise FilterError(f"schema {p}: field {name!r} has level {fs.level!r}; use one of {', '.join(LEVELS)}")
            out[name] = fs
        return cls(out)

    def level_of(self, name: str) -> str:
        return "document" if name == "doc_id" else self.fields[name].level

    def model_fields(self) -> list[FieldSpec]:
        """The fields the model may filter on (enforced ones are never shown)."""
        return [f for f in self.fields.values() if f.filterable and not f.enforced]

    def describe(self) -> str:
        """One line per field the model may use, for a prompt."""
        lines = []
        for f in self.model_fields():
            extra = (f"; one of: {', '.join(map(str, f.allowed))}" if f.allowed else "") + \
                    (f"; range {f.range[0]}-{f.range[1]}" if f.range else "")
            lines.append(f"- {f.name} ({f.type}, per {f.level}): {f.description}{extra}")
        return "\n".join(lines)


# ---------------------------------------------------------------- values per record
def _read(record: dict, f: FieldSpec):
    own = record.get("metadata")
    if isinstance(own, dict) and f.name in own:
        return own[f.name]
    if not f.source:
        return None
    if "[]." in f.source:
        key, sub = f.source.split("[].", 1)
        vals = [x.get(sub) if isinstance(x, dict) else x for x in record.get(key) or []]
        return [v for v in vals if v is not None] or None
    v = record.get(f.source)
    return None if v in ("", "None") else v


def _own(record: dict, schema: Schema) -> dict:
    """Values a record sets explicitly in its 'metadata' dict: any declared field, whatever its usual level (a section
    can override the document's language or access group)."""
    m = record.get("metadata")
    return {k: v for k, v in m.items() if k in schema.fields and v is not None} if isinstance(m, dict) else {}


def attach_meta(schema: Schema, documents: dict, sections: dict, chunks: list[dict], assets: list[dict]) -> None:
    """Fill rec['meta'] on every record (in memory; the stored records stay as built), with inheritance."""
    at = lambda level: [f for f in schema.fields.values() if f.level == level]
    for d in documents.values():
        d["meta"] = {"doc_id": d["doc_id"], **{f.name: v for f in at("document") if (v := _read(d, f)) is not None},
                     **_own(d, schema)}
    own_sec = {key: {**{f.name: v for f in at("section") if (v := _read(s, f)) is not None}, **_own(s, schema)}
               for key, s in sections.items()}
    for (doc, sid), s in sections.items():
        m = dict(documents.get(doc, {}).get("meta") or {"doc_id": doc})
        for anc in list(s.get("ancestor_ids") or []) + [sid]:       # root first, the section itself last (wins)
            m.update(own_sec.get((doc, anc), {}))
        s["meta"] = m
    for c in chunks:
        sec = sections.get((c["doc_id"], c.get("section_id")))
        base = sec["meta"] if sec else documents.get(c["doc_id"], {}).get("meta", {"doc_id": c["doc_id"]})
        m = {**base, **{f.name: v for f in at("chunk") if (v := _read(c, f)) is not None}}
        # a chunk record that carries section-level values itself (section_kind, region) keeps them
        m.update({f.name: v for f in at("section") if f.name not in m and (v := _read(c, f)) is not None})
        c["meta"] = {**m, **_own(c, schema)}
    for a in assets:
        sec = sections.get((a["doc_id"], a.get("section_id")))
        base = sec["meta"] if sec else documents.get(a["doc_id"], {}).get("meta", {"doc_id": a["doc_id"]})
        a["meta"] = {**base, **{f.name: v for f in at("asset") if (v := _read(a, f)) is not None}, **_own(a, schema)}


# ---------------------------------------------------------------- expressions
def validate(expr: Any, schema: Schema, caller: bool = False) -> dict:
    """The expression, checked: known fields and operators, allowed values. caller=False (a model's filter) also
    refuses enforced fields. Raises FilterError with a message that says what to write instead."""
    if not isinstance(expr, dict) or not expr:
        raise FilterError(f"a filter is a JSON object, got {expr!r}")
    for op in ("and", "or"):
        if op in expr:
            if not isinstance(expr[op], list) or not expr[op]:
                raise FilterError(f"'{op}' takes a non-empty list of filters")
            return {op: [validate(e, schema, caller) for e in expr[op]]}
    if "not" in expr:
        return {"not": validate(expr["not"], schema, caller)}
    name = expr.get("field")
    known = ["doc_id"] + list(schema.fields)
    if name not in known:
        raise FilterError(f"unknown field {name!r}; filterable fields: "
                          + ", ".join(n for n in known if n == "doc_id" or caller or not schema.fields[n].enforced))
    f = schema.fields.get(name)
    if f and f.enforced and not caller:
        raise FilterError(f"unknown field {name!r}")              # enforced fields are not shown to the model
    ops = [o for o in OPS if o in expr]
    if len(ops) != 1:
        raise FilterError(f"field {name!r}: give exactly one of {', '.join(OPS)}; got {sorted(k for k in expr if k != 'field')}")
    op, val = ops[0], expr[ops[0]]
    if expr.get("missing", "fail") not in ("pass", "fail"):
        raise FilterError("'missing' is 'pass' or 'fail'")
    if op == "in" and not isinstance(val, list):
        raise FilterError(f"field {name!r}: 'in' takes a list")
    if op == "range" and not (isinstance(val, list) and len(val) == 2):
        raise FilterError(f"field {name!r}: 'range' takes [min, max] (either may be null)")
    if f and f.allowed and op in ("eq", "in"):
        bad = [v for v in (val if op == "in" else [val]) if v not in f.allowed]
        if bad:
            raise FilterError(f"field {name!r}: {bad} not allowed; allowed: {', '.join(map(str, f.allowed))}")
    return dict(expr)


def _match(op: str, want, have) -> bool:
    vals = have if isinstance(have, list) else [have]
    if op == "eq":
        return want in vals
    if op == "in":
        return any(v in want for v in vals)
    if op == "range":
        lo, hi = want
        return any(v is not None and (lo is None or v >= lo) and (hi is None or v <= hi) for v in vals)
    return True


def evaluate(expr: dict | None, meta: dict, level: str = "chunk", schema: Schema | None = None) -> bool:
    """Does a record (its meta, at this level) pass? Conditions on fields set below this level pass here."""
    if not expr:
        return True
    if "and" in expr:
        return all(evaluate(e, meta, level, schema) for e in expr["and"])
    if "or" in expr:
        return any(evaluate(e, meta, level, schema) for e in expr["or"])
    if "not" in expr:
        return not evaluate(expr["not"], meta, level, schema)
    name = expr["field"]
    if schema is not None and name in schema.fields:
        flev = schema.fields[name].level
        if _DEPTH[flev] > _DEPTH[level] or (flev == "asset" and level == "chunk") or (flev == "chunk" and level == "asset"):
            return True
    have = meta.get(name)
    if "exists" in expr:
        return (have is not None) == bool(expr["exists"])
    if have is None or have == []:
        return expr.get("missing", "fail") == "pass"
    op = next(o for o in OPS if o in expr)
    return _match(op, expr[op], have)


def fields_in(expr: dict | None) -> set[str]:
    if not expr:
        return set()
    if "and" in expr or "or" in expr:
        return set().union(*(fields_in(e) for e in expr.get("and") or expr.get("or")))
    if "not" in expr:
        return fields_in(expr["not"])
    return {expr["field"]}


def conj(*exprs: dict | None) -> dict | None:
    parts = [e for e in exprs if e]
    return None if not parts else parts[0] if len(parts) == 1 else {"and": parts}


def key(expr: dict | None) -> str:
    return json.dumps(expr, sort_keys=True)


# ---------------------------------------------------------------- the model's side
MODEL_OPS = ("is", "one_of", "from", "to")


def condition_model(schema: Schema):
    """A pydantic model for one filter condition the model may set: a field from the schema (enforced fields are
    never offered), an operator and a value as text. Flat on purpose: small models fill flat objects reliably."""
    from typing import Literal

    from pydantic import BaseModel, Field, create_model
    names = tuple(f.name for f in schema.model_fields()) or ("doc_id",)

    class _Cond(BaseModel):
        op: Literal[MODEL_OPS] = Field(description="is = equals; one_of = any of a comma-separated list; "
                                                   "from / to = at least / at most (numbers)")
        value: str = Field(description="the value; for one_of a comma-separated list")
    return create_model("FilterCondition", __base__=_Cond,
                        field=(Literal[names], Field(description="metadata field, from the list in the instructions")))


def _typed(f: FieldSpec | None, v: str):
    v = v.strip()
    if f and f.type == "int":
        return int(v)
    return v


def conditions_to_expr(conds: list, schema: Schema) -> tuple[dict | None, list[str]]:
    """The model's conditions as one validated expression (all must hold), and a note per condition dropped."""
    parts, dropped = [], []
    for c in conds or []:
        c = c if isinstance(c, dict) else c.model_dump()
        name, op, val = c.get("field"), c.get("op"), str(c.get("value", ""))
        f = schema.fields.get(name)
        try:
            if op == "is":
                e = {"field": name, "eq": _typed(f, val)}
            elif op == "one_of":
                e = {"field": name, "in": [_typed(f, x) for x in val.split(",") if x.strip()]}
            elif op in ("from", "to"):
                x = _typed(f, val)
                e = {"field": name, "range": [x, None] if op == "from" else [None, x]}
            else:
                raise FilterError(f"unknown operator {op!r}")
            parts.append(validate(e, schema))
        except (FilterError, ValueError) as ex:
            dropped.append(f"filter {name} {op} {val!r} dropped: {ex}")
    return (conj(*parts) if parts else None), dropped


def relaxations(expr: dict | None) -> list[dict | None]:
    """Weaker versions of an 'and' of conditions, dropping the last condition each step, ending with no filter.
    Only the model's own filter is relaxed: enforced filters live in Corpus.restrict and are never touched."""
    if not expr:
        return []
    parts = list(expr["and"]) if "and" in expr else [expr]
    return [conj(*parts[:i]) if i else None for i in range(len(parts) - 1, -1, -1)]


def describe_expr(expr: dict | None) -> str:
    """A short readable form for notes, e.g. 'year from 2023 and asset_kind is table'."""
    if not expr:
        return "no filter"
    if "and" in expr:
        return " and ".join(describe_expr(e) for e in expr["and"])
    if "or" in expr:
        return "(" + " or ".join(describe_expr(e) for e in expr["or"]) + ")"
    if "not" in expr:
        return "not " + describe_expr(expr["not"])
    n = expr["field"]
    if "eq" in expr:
        return f"{n} is {expr['eq']}"
    if "in" in expr:
        return f"{n} one of {', '.join(map(str, expr['in']))}"
    if "range" in expr:
        lo, hi = expr["range"]
        return " and ".join(x for x in ((f"{n} from {lo}" if lo is not None else ""),
                                        (f"{n} to {hi}" if hi is not None else "")) if x) or n
    return json.dumps(expr)
