"""The data report: a scorecard of how well a set of generated (or supplied) tables agrees with its ER model.

Everything is measured from the rows, never from what the generator meant to do, and every check comes from the model itself, so a new
relationship or rule is checked without writing anything:

    referential   every foreign key value has a parent row (orphans)
    keys          primary and unique values do not repeat; required values are not empty
    cardinality   one-to-one links have at most one child; where a relationship sets a number of children per parent, every parent is inside it
                  (otherwise the spread is reported, not judged)
    rules         business rules of one entity, or across a relationship, hold
    temporal      the same, for rules that compare dates and times ("a SIM is activated after its subscription starts")

Each category has a pass rate: the share of what was evaluated that passed (foreign key values, parent rows, rows). A category that evaluated
nothing has no rate. There is deliberately no single overall number: it would hide which kind of problem there is.
"""
from __future__ import annotations

import json
from collections import Counter
from typing import Any, Literal

from pydantic import BaseModel, Field

from config.runtime import ER_REPORT_SAMPLES
from core.er_fanout import FanOut, band_for
from core.er_models import ErModel
from core.er_rules import CrossLink, check_rules

Category = Literal["referential", "keys", "cardinality", "rules", "temporal"]
Status = Literal["pass", "fail", "info", "skipped"]

CATEGORY_LABELS: dict[str, str] = {
    "referential": "Foreign keys",
    "keys": "Keys and required values",
    "cardinality": "Children per parent",
    "rules": "Business rules",
    "temporal": "Date and time order",
}


class ErCheckItem(BaseModel):
    id: str
    category: Category
    name: str
    entity: str = ""
    relationshipId: str | None = None
    status: Status
    evaluated: int = Field(0, description="What was looked at: foreign key values, parent rows, or rows, depending on the check")
    violations: int = Field(0, description="Of those, how many broke the check")
    detail: str = ""
    samples: list[str] = Field(default_factory=list, description="A few of the offending rows, in words")


class ErCategoryScore(BaseModel):
    category: Category
    label: str
    evaluated: int
    violations: int
    passRate: float | None = Field(None, description="Share of what was evaluated that passed (0 to 1); null when nothing was evaluated")
    status: Literal["pass", "fail", "none"]


class ErDataReport(BaseModel):
    ok: bool = Field(..., description="True when no check failed")
    categories: list[ErCategoryScore]
    checks: list[ErCheckItem]
    rowCounts: dict[str, int] = Field(default_factory=dict, description="Rows per entity id")


def _hashable(value: Any) -> Any:
    return value if value is None or isinstance(value, (str, int, float, bool)) else json.dumps(value, sort_keys=True, default=str)


def _short(value: Any) -> str:
    text = str(value)
    return text if len(text) <= 40 else text[:37] + "..."


def build_report(model: ErModel, links: list[Any], drivers: dict[str, FanOut], rows: dict[str, list[dict[str, Any]]], families: dict[str, str],
                 repaired: dict[str, int] | None, crosslinks: dict[str, CrossLink]) -> ErDataReport:
    """Run every check the model implies on ``rows`` ({entity id: [row]}). ``links`` are ``core.er_datagen.Link`` objects."""
    items: list[ErCheckItem] = []
    limit = ER_REPORT_SAMPLES

    # --- keys and required values -----------------------------------------------------------------------------------------------------
    for entity in model.entities:
        entity_rows = rows.get(entity.id, [])
        pk = [a for a in entity.attributes if a.isPrimaryKey]
        for a in entity.attributes:
            if not (a.isUnique or (a.isPrimaryKey and len(pk) == 1)):
                continue
            values = [_hashable(r.get(a.name)) for r in entity_rows if r.get(a.name) is not None]
            repeats = [(v, c) for v, c in Counter(values).items() if c > 1]
            extra = sum(c - 1 for _v, c in repeats)
            items.append(ErCheckItem(
                id=f"keys:{entity.id}:{a.id}", category="keys", name=f"{entity.name}.{a.name} is {'a primary key' if a.isPrimaryKey else 'unique'}: no value repeats",
                entity=entity.name, status="fail" if extra else "pass", evaluated=len(values), violations=extra,
                detail=f"{len(values):,} values, {len(set(values)):,} distinct." if values else "No values to check.",
                samples=[f"{_short(v)} appears {c} times" for v, c in repeats[:limit]]))
        if len(pk) > 1:
            combos = [tuple(_hashable(r.get(a.name)) for a in pk) for r in entity_rows]
            repeats = [(v, c) for v, c in Counter(combos).items() if c > 1]
            extra = sum(c - 1 for _v, c in repeats)
            names = ", ".join(a.name for a in pk)
            items.append(ErCheckItem(
                id=f"keys:{entity.id}:composite", category="keys", name=f"{entity.name}.({names}) is the primary key: no combination repeats", entity=entity.name,
                status="fail" if extra else "pass", evaluated=len(combos), violations=extra,
                samples=[f"({', '.join(_short(x) for x in v)}) appears {c} times" for v, c in repeats[:limit]]))
        for a in entity.attributes:
            if a.isNullable and not a.isPrimaryKey:
                continue
            empty = [i for i, r in enumerate(entity_rows) if r.get(a.name) is None]
            items.append(ErCheckItem(
                id=f"required:{entity.id}:{a.id}", category="keys", name=f"{entity.name}.{a.name} is never empty", entity=entity.name,
                status="fail" if empty else "pass", evaluated=len(entity_rows), violations=len(empty),
                samples=[f"row {i + 1} is empty" for i in empty[:limit]]))

    # --- foreign keys and cardinality --------------------------------------------------------------------------------------------------
    for link in links:
        rel = link.relationship
        child_rows = rows.get(link.child.id, [])
        parent_rows = rows.get(link.parent.id, [])
        parent_values = {_hashable(r.get(link.parent_attr.name)) for r in parent_rows}
        used = [(i, r.get(link.child_attr.name)) for i, r in enumerate(child_rows) if r.get(link.child_attr.name) is not None]
        orphans = [(i, v) for i, v in used if _hashable(v) not in parent_values]
        items.append(ErCheckItem(
            id=f"fk:{rel.id}", category="referential", relationshipId=rel.id, entity=link.child.name,
            name=f"Every {link.child.name}.{link.child_attr.name} points at an existing {link.parent.name}.{link.parent_attr.name}",
            status="fail" if orphans else "pass", evaluated=len(used), violations=len(orphans),
            samples=[f"{link.child.name} row {i + 1}: {link.child_attr.name} = {_short(v)} has no {link.parent.name}" for i, v in orphans[:limit]]))

        per_parent = Counter(_hashable(v) for _i, v in used)
        keyed = [r for r in parent_rows if r.get(link.parent_attr.name) is not None]
        counts = [per_parent.get(_hashable(r.get(link.parent_attr.name)), 0) for r in keyed]
        driver = drivers.get(link.child.id)
        where = f"{link.parent.name} → {link.child.name}"
        if driver is not None and driver.link.relationship.id == rel.id:
            bad: list[tuple[dict[str, Any], int, tuple[int, int]]] = []
            for r, c in zip(keyed, counts):
                low, high = band_for(driver, r)
                if not low <= c <= high:
                    bad.append((r, c, (low, high)))
            bands = {band_for(driver, r) for r in keyed}
            only = next(iter(bands)) if len(bands) == 1 else None
            expected = f"exactly {only[0]}" if only is not None and only[0] == only[1] else "within the set range"
            items.append(ErCheckItem(
                id=f"card:{rel.id}", category="cardinality", relationshipId=rel.id, entity=link.child.name,
                name=f"{where}: children per parent are {expected}", status="fail" if bad else "pass", evaluated=len(keyed), violations=len(bad),
                detail=_spread(counts),
                samples=[f"{link.parent.name} {_short(r.get(link.parent_attr.name))} has {c} {link.child.name} rows; expected {_band(b)}" for r, c, b in bad[:limit]]))
        elif rel.cardinality == "one_to_one":
            bad_one = [(r, c) for r, c in zip(keyed, counts) if c > 1]
            items.append(ErCheckItem(
                id=f"card:{rel.id}", category="cardinality", relationshipId=rel.id, entity=link.child.name,
                name=f"{where}: at most one {link.child.name} per {link.parent.name}", status="fail" if bad_one else "pass", evaluated=len(keyed), violations=len(bad_one),
                samples=[f"{link.parent.name} {_short(r.get(link.parent_attr.name))} has {c} {link.child.name} rows" for r, c in bad_one[:limit]]))
        else:
            items.append(ErCheckItem(
                id=f"card:{rel.id}", category="cardinality", relationshipId=rel.id, entity=link.child.name, name=f"{where}: spread of children per parent",
                status="info", detail=_spread(counts) + " No range is set for this relationship, so nothing is judged."))

    for rel in model.relationships:
        if rel.cardinality == "many_to_many":
            items.append(ErCheckItem(
                id=f"card:{rel.id}", category="cardinality", relationshipId=rel.id, name=rel.name or "Many-to-many relationship", status="skipped",
                detail="Many-to-many needs a junction entity with a one-to-many link from each side; once it has one, both sides are checked as foreign keys."))

    # --- business rules (inside one entity, or across a relationship) -------------------------------------------------------------------
    for rule in check_rules(model, rows, families, repaired, crosslinks):
        detail = ("Not applied to this model (see the notes)." if not rule.applied
                  else f"{rule.evaluated:,} rows checked, {rule.violations:,} break it" + (f", {rule.repaired:,} corrected while generating." if rule.repaired else "."))
        items.append(ErCheckItem(
            id=f"rule:{rule.ruleId}", category="temporal" if rule.category == "temporal" else "rules", name=rule.name or "Rule", entity=rule.entity,
            status="skipped" if not rule.applied else "pass" if rule.ok else "fail", evaluated=rule.evaluated, violations=rule.violations, detail=detail))

    categories: list[ErCategoryScore] = []
    for key, label in CATEGORY_LABELS.items():
        scored = [i for i in items if i.category == key and i.status in ("pass", "fail")]
        evaluated = sum(i.evaluated for i in scored)
        violations = sum(i.violations for i in scored)
        categories.append(ErCategoryScore(
            category=key, label=label, evaluated=evaluated, violations=violations,                                   # type: ignore[arg-type]
            passRate=round(1 - violations / evaluated, 4) if evaluated else None,
            status="fail" if any(i.status == "fail" for i in scored) else "pass" if scored else "none"))
    return ErDataReport(ok=not any(i.status == "fail" for i in items), categories=categories, checks=items,
                        rowCounts={e.id: len(rows.get(e.id, [])) for e in model.entities})


def _band(band: tuple[int, int]) -> str:
    return str(band[0]) if band[0] == band[1] else f"{band[0]} to {band[1]}"


def _spread(counts: list[int]) -> str:
    if not counts:
        return "No parent rows."
    return f"{len(counts):,} parents; children per parent: fewest {min(counts)}, average {sum(counts) / len(counts):.1f}, most {max(counts)}; {sum(1 for c in counts if c == 0):,} have none."
