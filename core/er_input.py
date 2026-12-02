"""Reads the structure out of the caller's CSV, JSON or SQL, so the model is shown a compact, accurate summary instead of a raw file.

Nothing here invents anything: every table, column, type and key in a summary was found in the input. The summary is what the
LLM drafts the ER model from (core/er_agent.py); for SQL the parsed tables and foreign keys are also kept as ``SqlTable`` facts, so a
declared table or key can be checked against (and, when the model dropped it, restored to) the model.

No third-party parser: CSV uses the standard library, JSON is read with ``json``, and the SQL reader understands the DDL an ER model
is drawn from (CREATE TABLE, plus PRIMARY KEY / FOREIGN KEY / UNIQUE added by ALTER TABLE). Anything else in a script is skipped.
"""
from __future__ import annotations

import csv
import io
import json
import re
from collections import Counter
from dataclasses import dataclass, field

from config.runtime import (
    ER_CSV_SAMPLE_ROWS,
    ER_DIGEST_MAX_CHARS,
    ER_JSON_MAX_DEPTH,
    ER_JSON_SAMPLE_ITEMS,
    ER_MAX_SOURCE_BYTES,
    ER_MAX_SOURCES,
    ER_MAX_TOTAL_BYTES,
)


class ErInputError(ValueError):
    """The input cannot be read as the type the caller said it is (the message says why, for the person who sent it)."""


class ErInputTooLarge(ErInputError):
    """The input is over the size limits."""


@dataclass
class SqlColumn:
    name: str
    type: str = ""
    nullable: bool = True
    primary: bool = False
    unique: bool = False


@dataclass
class SqlForeignKey:
    columns: list[str]
    ref_table: str
    ref_columns: list[str] = field(default_factory=list)


@dataclass
class SqlTable:
    name: str
    columns: list[SqlColumn] = field(default_factory=list)
    foreign_keys: list[SqlForeignKey] = field(default_factory=list)

    def column(self, name: str) -> SqlColumn | None:
        wanted = name.lower()
        return next((c for c in self.columns if c.name.lower() == wanted), None)


@dataclass
class Digest:
    text: str
    summary: dict
    sql_tables: list[SqlTable] = field(default_factory=list)


# ---------------------------------------------------------------------------------------------------------------------------
# The limits on what is sent
# ---------------------------------------------------------------------------------------------------------------------------

def check_sources(sources: list[tuple[str, str]]) -> None:
    """Refuse a request that is empty or over the limits. ``sources`` is [(name, text)]."""
    if not sources:
        raise ErInputError("Add at least one CSV, JSON or SQL source.")
    if len(sources) > ER_MAX_SOURCES:
        raise ErInputError(f"At most {ER_MAX_SOURCES} sources can be sent at once.")
    total = 0
    for name, text in sources:
        if not text.strip():
            raise ErInputError(f"'{name or 'A source'}' is empty.")
        size = len(text.encode("utf-8"))
        total += size
        if size > ER_MAX_SOURCE_BYTES:
            raise ErInputTooLarge(f"'{name or 'A source'}' is larger than {ER_MAX_SOURCE_BYTES // 1024} KB.")
    if total > ER_MAX_TOTAL_BYTES:
        raise ErInputTooLarge(f"The sources together are larger than {ER_MAX_TOTAL_BYTES // 1024} KB.")


def _stem(name: str, fallback: str) -> str:
    base = re.sub(r"\.[A-Za-z0-9]{1,5}$", "", (name or "").strip().split("/")[-1].split("\\")[-1])
    return base or fallback


def _clip(value: str, limit: int) -> str:
    return value if len(value) <= limit else value[: limit - 1] + "…"


# ---------------------------------------------------------------------------------------------------------------------------
# Value types (shared by CSV and JSON)
# ---------------------------------------------------------------------------------------------------------------------------

_INT = re.compile(r"^[+-]?(0|[1-9]\d*)$")
_DEC = re.compile(r"^[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?$")
_DATE = re.compile(r"^(\d{4}-\d{2}-\d{2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4})$")
_DATETIME = re.compile(r"^(\d{4}-\d{2}-\d{2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4})[T ]\d{1,2}:\d{2}(:\d{2}(\.\d+)?)?\s?(Z|[+-]\d{2}:?\d{2}|[AaPp][Mm])?$")
_UUID = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
_BOOL = {"true", "false", "yes", "no", "t", "f", "y", "n"}
_NULLS = {"", "null", "none", "na", "n/a", "nan", "\\n"}


def _text_type(value: str) -> str:
    v = value.strip()
    if v.lower() in _BOOL:
        return "boolean"
    if _INT.match(v):
        return "integer"
    if _DEC.match(v) and not re.fullmatch(r"\d+", v):
        return "decimal"
    if _DATETIME.match(v):
        return "datetime"
    if _DATE.match(v):
        return "date"
    if _UUID.match(v):
        return "uuid"
    return "string"


def _merge_types(types: set[str]) -> str:
    if not types:
        return "string"
    if len(types) == 1:
        return next(iter(types))
    if types <= {"integer", "decimal"}:
        return "decimal"
    if types <= {"date", "datetime"}:
        return "datetime"
    return "string"


# ---------------------------------------------------------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------------------------------------------------------

def _digest_csv(name: str, text: str, index: int) -> tuple[list[str], dict]:
    label = name or f"source_{index}.csv"
    body = text.lstrip("﻿")
    try:
        dialect = csv.Sniffer().sniff(body[:4096], delimiters=",;\t|")
        delimiter = dialect.delimiter
    except csv.Error:
        delimiter = ","
    try:
        reader = csv.reader(io.StringIO(body, newline=""), delimiter=delimiter)
        header: list[str] | None = None
        rows: list[list[str]] = []
        row_count = 0
        for raw in reader:
            if not any(cell.strip() for cell in raw):
                continue
            if header is None:
                header = [cell.strip() for cell in raw]
                continue
            row_count += 1
            if len(rows) < ER_CSV_SAMPLE_ROWS:
                rows.append(raw)
    except csv.Error as exc:
        raise ErInputError(f"'{label}' is not valid CSV: {exc}") from exc
    if not header or not any(header):
        raise ErInputError(f"'{label}' has no header row.")
    if all(_DEC.match(cell) for cell in header if cell):
        raise ErInputError(f"'{label}' has no header row: the first line holds values, not column names.")

    names: list[str] = []
    seen: Counter[str] = Counter()
    for position, cell in enumerate(header, start=1):
        base = cell or f"column_{position}"
        seen[base.lower()] += 1
        names.append(base if seen[base.lower()] == 1 else f"{base}_{seen[base.lower()]}")

    table = _stem(label, f"table_{index}")
    lines = [f'CSV source "{label}": one table named "{table}", {len(names)} columns, {row_count} data rows ({len(rows)} sampled)']
    columns_summary = []
    for col, col_name in enumerate(names):
        cells = [r[col].strip() if col < len(r) else "" for r in rows]
        present = [c for c in cells if c.lower() not in _NULLS]
        nulls = len(cells) - len(present)
        kind = _merge_types({_text_type(c) for c in present})
        distinct = len(set(present))
        notes = [kind]
        notes.append("no empty values in sample" if nulls == 0 else f"{nulls} of {len(cells)} sampled values empty")
        if len(present) >= _KEY_MIN_SAMPLE and distinct == len(present) and nulls == 0:
            notes.append("every sampled value is different (looks like a key)")
        elif present and distinct <= 8 and len(present) >= 20:
            notes.append(f"only {distinct} distinct values (looks like a category/code)")
        if kind == "string" and present:
            notes.append(f"longest {max(len(c) for c in present)} chars")
        examples = ", ".join(_clip(c, 40) for c in list(dict.fromkeys(present))[:3])
        if examples:
            notes.append(f"e.g. {examples}")
        lines.append(f"  - {col_name}: " + "; ".join(notes))
        columns_summary.append({"name": col_name, "type": kind})
    return lines, {"source": label, "kind": "csv", "tables": 1, "columns": len(names), "rows": row_count, "table": table,
                   "columnList": columns_summary}


# ---------------------------------------------------------------------------------------------------------------------------
# JSON (data, or a JSON Schema)
# ---------------------------------------------------------------------------------------------------------------------------

_MAX_KEYS = 80
_KEY_MIN_SAMPLE = 5          # "looks like a key" is only said when at least this many values were seen: two different values prove nothing


def _kind(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "decimal"
    if isinstance(value, str):
        return _text_type(value) if value.strip() else "string"
    if isinstance(value, list):
        return "array"
    return "object"


def _describe(values: list, lines: list[str], indent: int, depth: int) -> str:
    """The one-line description of what ``values`` (every value met at one position) look like; nested fields are appended to ``lines``."""
    kinds = Counter(_kind(v) for v in values)
    nullable = kinds.pop("null", 0) > 0
    dicts = [v for v in values if isinstance(v, dict)]
    lists = [v for v in values if isinstance(v, list)]
    scalars = [v for v in values if v is not None and not isinstance(v, (dict, list))]
    parts: list[str] = []
    if scalars:
        parts.append(_merge_types({_kind(v) for v in scalars}))
        distinct = len({json.dumps(v, sort_keys=True) for v in scalars})
        if len(scalars) >= _KEY_MIN_SAMPLE and distinct == len(scalars):
            parts.append("all distinct (looks like a key)")
        examples = ", ".join(_clip(str(v), 40) for v in list(dict.fromkeys(scalars))[:3])
        if examples:
            parts.append(f"e.g. {examples}")
    if dicts:
        parts.append("object")
        _describe_objects(dicts, lines, indent + 1, depth + 1)
    if lists:
        items = [item for lst in lists for item in lst][:ER_JSON_SAMPLE_ITEMS * 4]
        item_dicts = [i for i in items if isinstance(i, dict)]
        if item_dicts:
            parts.append(f"array of objects (about {round(sum(len(l) for l in lists) / len(lists), 1):g} per parent)")
            _describe_objects(item_dicts, lines, indent + 1, depth + 1)
        elif items:
            parts.append("array of " + _merge_types({_kind(i) for i in items if i is not None}))
        else:
            parts.append("array (empty in the sample)")
    if nullable:
        parts.append("can be null")
    return ", ".join(parts) if parts else "null"


def _describe_objects(objects: list[dict], lines: list[str], indent: int, depth: int) -> None:
    if depth > ER_JSON_MAX_DEPTH:
        lines.append("  " * indent + "- (nested deeper; not shown)")
        return
    total = len(objects)
    fields: dict[str, list] = {}
    for obj in objects:
        for key, value in obj.items():
            fields.setdefault(key, []).append(value)
    for key in list(fields)[:_MAX_KEYS]:
        values = fields[key]
        sub: list[str] = []
        summary = _describe(values, sub, indent, depth)
        optional = "" if len(values) == total else f"; present in {len(values)} of {total} objects"
        lines.append("  " * indent + f"- {key}: {summary}{optional}")
        lines.extend(sub)
    if len(fields) > _MAX_KEYS:
        lines.append("  " * indent + f"- … {len(fields) - _MAX_KEYS} more fields not shown")


def _schema_lines(node, lines: list[str], indent: int, depth: int, required: set[str]) -> None:
    """A JSON Schema's properties as the same kind of outline."""
    if not isinstance(node, dict) or depth > ER_JSON_MAX_DEPTH:
        return
    properties = node.get("properties")
    if isinstance(properties, dict):
        for key in list(properties)[:_MAX_KEYS]:
            child = properties[key] if isinstance(properties[key], dict) else {}
            kind = child.get("type") or ("ref " + str(child["$ref"]) if "$ref" in child else "any")
            if isinstance(kind, list):
                kind = "/".join(map(str, kind))
            item_type = child["items"].get("type") if isinstance(child.get("items"), dict) else None
            if kind == "array" and isinstance(item_type, str) and item_type != "object":
                kind = f"array of {item_type}"
            extra = [f"format {child['format']}"] if child.get("format") else []
            if child.get("enum"):
                extra.append("one of " + ", ".join(map(str, child["enum"][:8])))
            extra.append("required" if key in required else "optional")
            if child.get("description"):
                extra.append(_clip(str(child["description"]), 80))
            lines.append("  " * indent + f"- {key}: {kind}" + ("; " + "; ".join(extra) if extra else ""))
            items = child.get("items") if isinstance(child.get("items"), dict) else None
            if items:
                if "$ref" in items:
                    lines.append("  " * (indent + 1) + f"- (items) ref {items['$ref']}")
                else:
                    _schema_lines(items, lines, indent + 1, depth + 1, set(items.get("required") or []))
            _schema_lines(child, lines, indent + 1, depth + 1, set(child.get("required") or []))


def _digest_json(name: str, text: str, index: int) -> tuple[list[str], dict]:
    label = name or f"source_{index}.json"
    try:
        data = json.loads(text.lstrip("﻿"))
    except json.JSONDecodeError as first:
        records = []
        for raw in text.splitlines():
            if raw.strip():
                try:
                    records.append(json.loads(raw))
                except json.JSONDecodeError:
                    raise ErInputError(f"'{label}' is not valid JSON: {first.msg} (line {first.lineno}, column {first.colno}).") from None
        if not records:
            raise ErInputError(f"'{label}' is not valid JSON: {first.msg}.") from None
        data = records                                              # JSON Lines: one object per line
    stem = _stem(label, f"collection_{index}")
    lines: list[str] = []
    summary: dict = {"source": label, "kind": "json"}

    if isinstance(data, dict) and ("$schema" in data or (data.get("type") == "object" and isinstance(data.get("properties"), dict))):
        lines.append(f'JSON Schema "{label}" (describes "{data.get("title") or stem}"):')
        _schema_lines(data, lines, 1, 1, set(data.get("required") or []))
        definitions = data.get("$defs") or data.get("definitions")
        if isinstance(definitions, dict):
            for key in list(definitions)[:40]:
                lines.append(f'  definition "{key}":')
                _schema_lines(definitions[key], lines, 2, 2, set((definitions[key] or {}).get("required") or []))
        summary.update(structure="json-schema", tables=1 + (len(definitions) if isinstance(definitions, dict) else 0))
        return lines, summary

    if isinstance(data, list):
        items = data[:ER_JSON_SAMPLE_ITEMS]
        objects = [i for i in items if isinstance(i, dict)]
        if not objects:
            raise ErInputError(f"'{label}' is a list of values, not of objects, so there is no structure to model.")
        lines.append(f'JSON source "{label}": a list of {len(data)} objects ({len(objects)} sampled), one collection named "{stem}"; each object has:')
        _describe_objects(objects, lines, 1, 1)
        summary.update(structure="array", tables=1, rows=len(data))
    elif isinstance(data, dict):
        lines.append(f'JSON source "{label}": one object (named "{stem}") with these fields:')
        _describe_objects([data], lines, 1, 1)
        summary.update(structure="object", tables=1)
    else:
        raise ErInputError(f"'{label}' is a single value, not an object or a list of objects.")
    return lines, summary


# ---------------------------------------------------------------------------------------------------------------------------
# SQL (DDL)
# ---------------------------------------------------------------------------------------------------------------------------

_IDENT = r'(?:"[^"]+"|`[^`]+`|\[[^\]]+\]|[A-Za-z_][\w$]*)'
_QNAME = rf"{_IDENT}(?:\s*\.\s*{_IDENT})*"
_CREATE = re.compile(
    rf"^\s*CREATE\s+(?:OR\s+REPLACE\s+)?(?:(?:GLOBAL\s+|LOCAL\s+)?(?:TEMP|TEMPORARY)\s+|UNLOGGED\s+)?TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?({_QNAME})\s*\(",
    re.IGNORECASE,
)
_ALTER = re.compile(rf"^\s*ALTER\s+TABLE\s+(?:ONLY\s+)?(?:IF\s+EXISTS\s+)?({_QNAME})\s+(.*)$", re.IGNORECASE | re.DOTALL)
_PK = re.compile(rf"^(?:CONSTRAINT\s+{_IDENT}\s+)?PRIMARY\s+KEY\s*(?:CLUSTERED|NONCLUSTERED)?\s*\(([^)]*)\)", re.IGNORECASE)
_FK = re.compile(
    rf"^(?:CONSTRAINT\s+{_IDENT}\s+)?FOREIGN\s+KEY\s*(?:{_IDENT}\s*)?\(([^)]*)\)\s*REFERENCES\s+({_QNAME})\s*(?:\(([^)]*)\))?",
    re.IGNORECASE,
)
_UNIQUE = re.compile(rf"^(?:CONSTRAINT\s+{_IDENT}\s+)?UNIQUE\s*(?:KEY|INDEX)?\s*(?:{_IDENT}\s*)?\(([^)]*)\)", re.IGNORECASE)
_CONSTRAINT_START = re.compile(r"^(CONSTRAINT|PRIMARY|FOREIGN|UNIQUE|CHECK|KEY|INDEX|FULLTEXT|SPATIAL|EXCLUDE|LIKE|PERIOD)\b", re.IGNORECASE)
_COLUMN_TYPE = re.compile(
    r"^(.*?)(?=\s+(?:NOT\s+NULL|NULL|DEFAULT|PRIMARY\s+KEY|UNIQUE|REFERENCES|CHECK|COLLATE|GENERATED|AUTO_INCREMENT|AUTOINCREMENT"
    r"|IDENTITY|COMMENT|CONSTRAINT|ON\s+UPDATE)\b|$)",
    re.IGNORECASE | re.DOTALL,
)
_INLINE_REF = re.compile(rf"\bREFERENCES\s+({_QNAME})\s*(?:\(([^)]*)\))?", re.IGNORECASE)


def _strip_comments(sql: str) -> str:
    out: list[str] = []
    i, n = 0, len(sql)
    quote = ""
    while i < n:
        ch = sql[i]
        if quote:
            out.append(ch)
            if ch == quote:
                if quote == "'" and i + 1 < n and sql[i + 1] == "'":
                    out.append(sql[i + 1])
                    i += 1
                else:
                    quote = ""
        elif ch in "'\"`":
            quote = ch
            out.append(ch)
        elif ch == "[":
            quote = "]"
            out.append(ch)
        elif ch == "-" and sql.startswith("--", i):
            while i < n and sql[i] != "\n":
                i += 1
            continue
        elif ch == "/" and sql.startswith("/*", i):
            end = sql.find("*/", i + 2)
            i = n if end < 0 else end + 2
            out.append(" ")
            continue
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def _split_top_level(text: str, separator: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    quote = ""
    current: list[str] = []
    for ch in text:
        if quote:
            current.append(ch)
            if ch == quote:
                quote = ""
            continue
        if ch in "'\"`":
            quote = ch
        elif ch == "[":
            quote = "]"
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif ch == separator and depth == 0:
            parts.append("".join(current).strip())
            current = []
            continue
        current.append(ch)
    tail = "".join(current).strip()
    if tail:
        parts.append(tail)
    return [p for p in parts if p]


def _matching_paren(text: str, open_at: int) -> int:
    depth = 0
    quote = ""
    for i in range(open_at, len(text)):
        ch = text[i]
        if quote:
            if ch == quote:
                quote = ""
            continue
        if ch in "'\"`":
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return i
    return -1


def _ident(token: str) -> str:
    """The last part of a possibly qualified, possibly quoted name: schema."Orders" -> Orders."""
    last = re.split(r"\s*\.\s*(?=(?:\"|`|\[|[A-Za-z_]))", token.strip())[-1].strip()
    if len(last) >= 2 and ((last[0] == '"' and last[-1] == '"') or (last[0] == "`" and last[-1] == "`") or (last[0] == "[" and last[-1] == "]")):
        last = last[1:-1]
    return last


def _ident_list(text: str | None) -> list[str]:
    return [_ident(part) for part in _split_top_level(text or "", ",")] if text else []


def _apply_constraint(table: SqlTable, text: str) -> bool:
    """Apply one table-level constraint to ``table``. False when ``text`` is not one."""
    if m := _PK.match(text):
        for name in _ident_list(m.group(1)):
            if col := table.column(name):
                col.primary, col.nullable = True, False
        return True
    if m := _FK.match(text):
        table.foreign_keys.append(SqlForeignKey(_ident_list(m.group(1)), _ident(m.group(2)), _ident_list(m.group(3))))
        return True
    if m := _UNIQUE.match(text):
        names = _ident_list(m.group(1))
        if len(names) == 1 and (col := table.column(names[0])):
            col.unique = True
        return True
    return bool(_CONSTRAINT_START.match(text))


def _parse_column(table: SqlTable, definition: str) -> None:
    head = re.match(rf"^({_IDENT})\s*(.*)$", definition, re.DOTALL)
    if not head:
        return
    name, rest = _ident(head.group(1)), head.group(2)
    type_text = re.sub(r"\s+", " ", _COLUMN_TYPE.match(rest).group(1)).strip()
    upper = rest.upper()
    column = SqlColumn(name=name, type=type_text)
    if re.search(r"\bNOT\s+NULL\b", upper):
        column.nullable = False
    if re.search(r"\bPRIMARY\s+KEY\b", upper):
        column.primary, column.nullable = True, False
    if re.search(r"\bUNIQUE\b", upper):
        column.unique = True
    table.columns.append(column)
    if ref := _INLINE_REF.search(rest):
        table.foreign_keys.append(SqlForeignKey([name], _ident(ref.group(1)), _ident_list(ref.group(2))))


def parse_sql(text: str) -> list[SqlTable]:
    tables: dict[str, SqlTable] = {}
    alters: list[tuple[str, str]] = []
    for statement in _split_top_level(_strip_comments(text), ";"):
        if m := _CREATE.match(statement):
            open_at = m.end() - 1
            close_at = _matching_paren(statement, open_at)
            if close_at < 0:
                raise ErInputError(f"The CREATE TABLE statement for {_ident(m.group(1))} has an opening bracket that is never closed.")
            table = SqlTable(name=_ident(m.group(1)))
            definitions = _split_top_level(statement[open_at + 1:close_at], ",")
            for definition in definitions:                            # columns first, so a constraint can find its column
                if not _CONSTRAINT_START.match(definition):
                    _parse_column(table, definition)
            for definition in definitions:
                if _CONSTRAINT_START.match(definition):
                    _apply_constraint(table, definition)
            tables[table.name.lower()] = table
        elif m := _ALTER.match(statement):
            alters.append((_ident(m.group(1)), m.group(2)))
    for name, rest in alters:
        table = tables.get(name.lower())
        if table is None:
            continue
        for clause in _split_top_level(rest, ","):
            _apply_constraint(table, re.sub(r"^ADD\s+", "", clause.strip(), flags=re.IGNORECASE))
    result = list(tables.values())
    for table in result:                                              # a key written without its columns points at the other table's primary key
        for fk in table.foreign_keys:
            target = tables.get(fk.ref_table.lower())
            if target and not fk.ref_columns:
                fk.ref_columns = [c.name for c in target.columns if c.primary][: len(fk.columns)]
    return result


def _digest_sql(name: str, text: str, index: int) -> tuple[list[str], dict, list[SqlTable]]:
    label = name or f"source_{index}.sql"
    tables = parse_sql(text)
    if not tables:
        raise ErInputError(f"No CREATE TABLE statement was found in '{label}'.")
    lines = [f'SQL source "{label}": {len(tables)} tables']
    for table in tables:
        lines.append(f"  table {table.name}")
        for col in table.columns:
            flags = [col.type or "unspecified type"]
            if col.primary:
                flags.append("PRIMARY KEY")
            if not col.nullable and not col.primary:
                flags.append("NOT NULL")
            if col.unique:
                flags.append("UNIQUE")
            lines.append(f"    - {col.name}: " + ", ".join(flags))
        for fk in table.foreign_keys:
            lines.append(f"    FOREIGN KEY ({', '.join(fk.columns)}) REFERENCES {fk.ref_table}({', '.join(fk.ref_columns)})")
    return lines, {"source": label, "kind": "sql", "tables": len(tables), "columns": sum(len(t.columns) for t in tables),
                   "foreignKeys": sum(len(t.foreign_keys) for t in tables)}, tables


# ---------------------------------------------------------------------------------------------------------------------------
# One digest for the whole request
# ---------------------------------------------------------------------------------------------------------------------------

def build_digest(input_type: str, sources: list[tuple[str, str]]) -> Digest:
    """Read every source as ``input_type`` and return what the model is shown, plus a summary of what was found."""
    check_sources(sources)
    budget = max(2_000, ER_DIGEST_MAX_CHARS // len(sources))
    blocks: list[str] = []
    summaries: list[dict] = []
    sql_tables: list[SqlTable] = []
    truncated = False
    for index, (name, text) in enumerate(sources, start=1):
        if input_type == "csv":
            lines, summary = _digest_csv(name, text, index)
        elif input_type == "json":
            lines, summary = _digest_json(name, text, index)
        elif input_type == "sql":
            lines, summary, tables = _digest_sql(name, text, index)
            sql_tables.extend(tables)
        else:
            raise ErInputError(f"Unknown input type '{input_type}'. Use csv, json or sql.")
        block = "\n".join(lines)
        if len(block) > budget:
            block = block[:budget].rsplit("\n", 1)[0] + "\n  … (the rest of this source is not shown)"
            truncated = True
        blocks.append(block)
        summaries.append(summary)
    return Digest(
        text="\n\n".join(blocks),
        summary={"inputType": input_type, "sources": summaries, "truncated": truncated},
        sql_tables=sql_tables,
    )
