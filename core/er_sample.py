"""Example input files for the ER model feature: what a person can upload, shown for any scenario of the data-generation catalog.

These are EXAMPLES OF INPUT, not the way an ER model is made (that is ``POST /er/generate``, from scenarios and/or uploaded files). A person
who is unsure what to upload picks a journey or scenario they know and downloads CSV, JSON or SQL files for it, in the shape they prefer:

  * ``relationships="declared"``: the files say how they join (SQL with FOREIGN KEY, CSV and JSON with a ``relationships.txt`` of
    ``child.column -> parent.column`` lines). This is the recommended way to upload.
  * ``relationships="implied"``: the files say nothing about it (SQL without FOREIGN KEY): the model has to work the links out from names and values.
  * ``layout="single"`` (JSON only): ONE nested document, where each child sits inside its parent, so the model has to find the entities itself.

Nothing in a sample is written down in the code or the UI:
  1. the catalog says what the scenario is;
  2. the LLM designs the tables with the same drafting agent that reads scenarios for ``POST /er/generate`` (no files);
  3. ``core.er_datagen`` fills the tables with rows whose foreign keys match, so the files read back into the same model;
  4. the model and rows are written out in the requested shape.

Designing is the expensive step and does not depend on the shape, so a design is kept in memory per (scenario, rows, seed).
"""
from __future__ import annotations

import csv
import io
import json
import logging
import re
import threading
from collections import OrderedDict
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from config.runtime import ER_DATA_LLM_TIMEOUT_MS, ER_SAMPLE_CACHE_SIZE, ER_SAMPLE_DEFAULT_ROWS, ER_SAMPLE_MAX_ROWS
from core.er_agent import SCENARIO_SYSTEM_INSTRUCTION, ErGenerationError, ErModelAgent
from core.er_datagen import ErDataRequest, ErDataResponse, base_type, build_links, generate_data, generation_order
from core.er_models import ErGenerateRequest, ErIssue, ErModel, ErSource, has_errors
from core.er_scenarios import ErScenarioError, ErScenarioNotFound, resolve as resolve_scenarios

DESIGN_SYSTEM_INSTRUCTION = SCENARIO_SYSTEM_INSTRUCTION                          # the sample is designed exactly like a model drafted from scenarios

logger = logging.getLogger(__name__)


_CONTEXT_FOR_RULES = 1200                                                       # what ErDataRequest.context accepts


ErSampleError = ErScenarioError                                                  # the sample cannot be made as asked (no scenario chosen, ...)
ErSampleNotFound = ErScenarioNotFound                                            # the scenario or journey is not in the catalog


class ErSampleRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    inputType: Literal["csv", "json", "sql"]
    scenarioId: str | None = Field(None, max_length=120, description="A scenario of the catalog (for example 'LB-02')")
    journeyId: str | None = Field(None, max_length=200, description="A journey of the catalog: the sample then covers all its scenarios")
    relationships: Literal["declared", "implied"] = Field("declared", description="declared: the files say how they join (recommended). implied: they do not")
    layout: Literal["files", "single"] = Field("files", description="files: one per table. single: one nested JSON document (JSON only)")
    rows: int = Field(ER_SAMPLE_DEFAULT_ROWS, ge=1, le=ER_SAMPLE_MAX_ROWS, description="Rows per table")
    seed: int | None = Field(None, ge=0, le=2**31 - 1, description="A different seed gives a different sample of the same scenario")


class ErSampleScenario(BaseModel):
    id: str
    label: str
    industry: str = ""
    journey: str = ""
    scenarioType: str = ""


class ErSampleResponse(BaseModel):
    inputType: str
    title: str
    sources: list[ErSource]
    notes: str = Field("", description="What the data is; meant for the 'notes' box of POST /er/generate")
    relationshipsText: str = Field("", description="The relationships of the sample as lines ('child.column -> parent.column'), for the 'relationships' box of POST /er/generate. Empty when the files declare them themselves or imply them")
    relationships: str = "declared"
    layout: str = "files"
    scenario: ErSampleScenario
    tables: dict[str, int] = Field(default_factory=dict, description="Rows in each table of the sample")
    issues: list[ErIssue] = Field(default_factory=list)
    designedBy: str = ""


# ----------------------------------------------------------------------------------------------------------------------------------
# What the scenario is
# ----------------------------------------------------------------------------------------------------------------------------------

def scenario_context(request: ErSampleRequest) -> tuple[ErSampleScenario, str, str]:
    """(what to call it, the briefing the LLM reads, a short note for the person) from the catalog. Raises ErSampleError."""
    if bool(request.scenarioId) == bool(request.journeyId):
        raise ErSampleError("Choose a scenario or a journey to base the sample on (one of them).")
    brief = resolve_scenarios([request.scenarioId] if request.scenarioId else [], [request.journeyId] if request.journeyId else [])
    ref = brief.refs[0]
    scenario = ErSampleScenario(id=ref.id, label=ref.label, industry=brief.industry, journey=brief.journey, scenarioType=brief.scenario_type)
    return scenario, brief.briefing, brief.note


def _default_client() -> Any:
    from core.llm_client import GeminiClient                                   # imported here: needs google-genai and GEMINI_API_KEY
    return GeminiClient(timeout_ms=ER_DATA_LLM_TIMEOUT_MS)


def design_model(request: ErSampleRequest, client: Any) -> tuple[ErModel, list[ErIssue]]:
    """Design the tables for the scenario with the drafting agent (scenarios only, no files)."""
    reply = ErModelAgent(client_factory=lambda: client).generate(ErGenerateRequest(
        scenarioIds=[request.scenarioId] if request.scenarioId else [], journeyIds=[request.journeyId] if request.journeyId else []))
    if has_errors(reply.issues):
        raise ErGenerationError("The designed tables had errors the model could not fix: " + "; ".join(i.message for i in reply.issues if i.severity == "error")[:300])
    return reply.model, reply.issues


# ----------------------------------------------------------------------------------------------------------------------------------
# Writing the files
# ----------------------------------------------------------------------------------------------------------------------------------

def _file_stem(name: str, used: set[str]) -> str:
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()).strip("_.") or "table"
    stem, n = base, 2
    while stem.lower() in used:
        stem, n = f"{base}_{n}", n + 1
    used.add(stem.lower())
    return stem


def _csv_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


def render_csv(data: ErDataResponse) -> list[ErSource]:
    used: set[str] = set()
    out = []
    for table in data.tables:
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        names = [c.name for c in table.columns]
        writer.writerow(names)
        for row in table.rows:
            writer.writerow([_csv_cell(row.get(n)) for n in names])
        out.append(ErSource(name=_file_stem(table.entityName, used) + ".csv", content=buffer.getvalue()))
    return out


def render_json(data: ErDataResponse) -> list[ErSource]:
    used: set[str] = set()
    return [ErSource(name=_file_stem(t.entityName, used) + ".json", content=json.dumps(t.rows, indent=2, ensure_ascii=False) + "\n") for t in data.tables]


def relationship_lines(model: ErModel) -> str:
    """The relationships of the model as the lines a person can write: 'child.column -> parent.column', with '(one-to-one)' when it is."""
    links, _ = build_links(model)
    lines = []
    for link in links:
        line = f"{link.child.name}.{link.child_attr.name} -> {link.parent.name}.{link.parent_attr.name}"
        lines.append(line + (" (one-to-one)" if link.one_to_one else ""))
    return "\n".join(lines)


def render_json_nested(model: ErModel, data: ErDataResponse) -> list[ErSource]:
    """ONE document: each entity that is nobody's child is a top-level array, and every child sits inside its (first) parent without that
    parent's key, the way an API response or a document store holds it. The model must work the entities and keys out from the nesting."""
    links, _ = build_links(model)
    by_entity = {t.entityId: t for t in data.tables}
    parent_of: dict[str, Any] = {}
    for link in links:
        if link.parent.id != link.child.id and link.child.id not in parent_of:
            parent_of[link.child.id] = link
    entity_of = {e.id: e for e in model.entities}

    def nest(entity_id: str, rows: list[dict[str, Any]], seen: frozenset[str]) -> list[dict[str, Any]]:
        out = []
        children = [l for l in parent_of.values() if l.parent.id == entity_id and l.child.id not in seen]
        for row in rows:
            item = dict(row)
            for link in children:
                key = row.get(link.parent_attr.name)
                kids = [r for r in by_entity[link.child.id].rows if r.get(link.child_attr.name) == key]
                inner = nest(link.child.id, kids, seen | {entity_id})
                for kid in inner:
                    kid.pop(link.child_attr.name, None)                      # the nesting says whose child it is
                item[link.child.name] = inner
            out.append(item)
        return out

    roots = [e for e in model.entities if e.id not in parent_of]
    document = {e.name: nest(e.id, by_entity[e.id].rows, frozenset()) for e in roots}
    name = _file_stem(model.name or "document", set()).lower()
    return [ErSource(name=f"{name}.json", content=json.dumps(document, indent=2, ensure_ascii=False) + "\n")]


_SQL_TYPES = {"integer": "INTEGER", "decimal": "NUMERIC(14,2)", "boolean": "BOOLEAN", "date": "DATE", "datetime": "TIMESTAMP", "uuid": "UUID", "json": "JSONB", "string": "VARCHAR(255)"}


def _ident(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", name.strip()).strip("_") or "col"
    return cleaned if not cleaned[0].isdigit() else f"c_{cleaned}"


def _sql_value(value: Any) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (int, float)):
        return repr(value)
    return "'" + str(value).replace("'", "''") + "'"


def render_sql(model: ErModel, data: ErDataResponse, file_name: str = "", declare_relationships: bool = True) -> list[ErSource]:
    """One script: CREATE TABLE statements (keys and constraints included), parents first, then the rows as INSERT statements.
    Without ``declare_relationships`` the FOREIGN KEY lines are left out, so the script does not say how the tables join."""
    links, _ = build_links(model)
    by_entity = {t.entityId: t for t in data.tables}
    parts = [f"-- {model.name or 'Sample'}: {model.description}".rstrip(": "), ""]
    ordered = generation_order(model.entities, links)
    for entity in ordered:
        pk = [a for a in entity.attributes if a.isPrimaryKey]
        lines = []
        for a in entity.attributes:
            line = f"  {_ident(a.name)} {_SQL_TYPES.get(base_type(a.dataType), 'VARCHAR(255)')}"
            if not a.isNullable or a.isPrimaryKey:
                line += " NOT NULL"
            if a.isUnique and not (a.isPrimaryKey and len(pk) == 1):
                line += " UNIQUE"
            lines.append(line)
        if pk:
            lines.append(f"  PRIMARY KEY ({', '.join(_ident(a.name) for a in pk)})")
        for link in (l for l in links if declare_relationships and l.child.id == entity.id):
            lines.append(f"  FOREIGN KEY ({_ident(link.child_attr.name)}) REFERENCES {_ident(link.parent.name)} ({_ident(link.parent_attr.name)})")
        parts.append(f"CREATE TABLE {_ident(entity.name)} (\n" + ",\n".join(lines) + "\n);\n")
    for entity in ordered:
        table = by_entity[entity.id]
        if not table.rows:
            continue
        columns = ", ".join(_ident(c.name) for c in table.columns)
        for row in table.rows:
            parts.append(f"INSERT INTO {_ident(entity.name)} ({columns}) VALUES ({', '.join(_sql_value(row.get(c.name)) for c in table.columns)});")
        parts.append("")
    return [ErSource(name=f"{_ident(file_name or model.name or 'sample').lower()}.sql", content="\n".join(parts))]


# ----------------------------------------------------------------------------------------------------------------------------------
# The request
# ----------------------------------------------------------------------------------------------------------------------------------

class _Design:
    def __init__(self, model: ErModel, data: ErDataResponse, issues: list[ErIssue], scenario: ErSampleScenario, note: str, designed_by: str) -> None:
        self.model, self.data, self.issues, self.scenario, self.note, self.designed_by = model, data, issues, scenario, note, designed_by


_cache: OrderedDict[tuple[str, int, int | None], _Design] = OrderedDict()
_lock = threading.Lock()


def build_sample(request: ErSampleRequest, client_factory: Callable[[], Any] | None = None) -> ErSampleResponse:
    if request.layout == "single" and request.inputType != "json":
        raise ErSampleError("A single nested document is only available for JSON.")
    scenario, briefing, note = scenario_context(request)
    key = (scenario.id, request.rows, request.seed)
    with _lock:
        design = _cache.get(key)
        if design is not None:
            _cache.move_to_end(key)
    if design is None:
        client = (client_factory or _default_client)()
        model, issues = design_model(request, client)
        if not model.name:
            model.name = scenario.label
        model.description = model.description or note
        data = generate_data(ErDataRequest(model=model, defaultRows=request.rows, seed=request.seed, useLlm=True, context=briefing[:_CONTEXT_FOR_RULES]), client_factory=lambda: client)
        design = _Design(model, data, issues + data.issues, scenario, note, str(getattr(client, "model", "") or ""))
        with _lock:
            _cache[key] = design
            while len(_cache) > ER_SAMPLE_CACHE_SIZE:
                _cache.popitem(last=False)
    declared = request.relationships == "declared"
    relationships_text = ""
    if request.inputType == "csv":
        sources = render_csv(design.data)
    elif request.inputType == "json":
        sources = render_json_nested(design.model, design.data) if request.layout == "single" else render_json(design.data)
    else:
        sources = render_sql(design.model, design.data, scenario.label, declare_relationships=declared)
    if declared and request.inputType in ("csv", "json") and request.layout == "files":
        relationships_text = relationship_lines(design.model)
        if relationships_text:
            sources.append(ErSource(name="relationships.txt", content=(
                "# How these files join, one line each: child.column -> parent.column\n# Paste these lines into the Relationships box when you upload the files.\n" + relationships_text + "\n")))
    logger.info("ER sample %s %s: tables=%d rows=%d declared=%s layout=%s", request.inputType, scenario.id, len(design.data.tables), design.data.totalRows,
                declared, request.layout, extra={"event": "er_sample_built", "er_input_type": request.inputType})
    return ErSampleResponse(inputType=request.inputType, title=scenario.label, sources=sources, notes=design.note, scenario=scenario,
                            relationshipsText=relationships_text, relationships=request.relationships, layout=request.layout,
                            tables={t.entityName: t.rowCount for t in design.data.tables}, issues=design.issues, designedBy=design.designed_by)


def clear_cache() -> None:
    with _lock:
        _cache.clear()
