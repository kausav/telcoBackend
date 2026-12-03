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

from config.runtime import ER_REPORT_ROWS, ER_REPORT_SAMPLES
from core.er_fanout import FanOut, band_for
from core.er_models import ErModel
from core.er_rules import CrossLink, check_rules

Category = Literal["referential", "keys", "cardinality", "rules", "temporal"]
Status = Literal["pass", "fail", "info", "skipped"]

# Plain words: the people who read the report are not database people.
CATEGORY_LABELS: dict[str, str] = {
    "referential": "Links between tables",
    "keys": "No repeats or blanks",
    "cardinality": "Number of linked records",
    "rules": "Your rules",
    "temporal": "Dates in order",
}


class ErRowRef(BaseModel):
    """One offending row: where it is in the table (0-based, in the order the rows were given) and, when one column is to blame, which."""
    row: int
    column: str | None = None


class ErCheckItem(BaseModel):
    id: str
    category: Category
    name: str
    entity: str = ""
    entityId: str | None = Field(None, description="The entity whose rows `rows` point into")
    relationshipId: str | None = None
    ruleId: str | None = Field(None, description="The business rule this check measures, if it is one")
    status: Status
    evaluated: int = Field(0, description="What was looked at: foreign key values, parent rows, or rows, depending on the check")
    violations: int = Field(0, description="Of those, how many broke the check")
    detail: str = ""
    headline: str = Field("", description="The result in one plain sentence, for people who do not know what a foreign key is")
    advice: str = Field("", description="What it means and what to do about it (only when the check failed)")
    samples: list[str] = Field(default_factory=list, description="A few of the offending rows, in words")
    rows: list[ErRowRef] = Field(default_factory=list, description=f"The first offending rows (at most {ER_REPORT_ROWS}), so a client can show them")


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


def _nice(name: str) -> str:
    """A column name as people say it: account_id -> account id."""
    return name.replace("_", " ").strip() or name


def _a(word: str) -> str:
    """'a device id', 'an account id'."""
    return f"an {word}" if word[:1].lower() in "aeiou" else f"a {word}"


def _plural(word: str) -> str:
    low = word.lower()
    if low.endswith(("s", "x", "z", "ch", "sh")):
        return word + "es"
    if low.endswith("y") and len(word) > 1 and low[-2] not in "aeiou":
        return word[:-1] + "ies"
    return word + "s"


def _n(count: int, word: str) -> str:
    """'1 Device', '3 Devices'."""
    return f"{count:,} {word if count == 1 else _plural(word)}"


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
            repeated = {v for v, _c in repeats}
            where = [ErRowRef(row=i, column=a.name) for i, r in enumerate(entity_rows) if r.get(a.name) is not None and _hashable(r.get(a.name)) in repeated][:ER_REPORT_ROWS]
            items.append(ErCheckItem(
                id=f"keys:{entity.id}:{a.id}", category="keys", name=f"{entity.name}.{a.name} is {'a primary key' if a.isPrimaryKey else 'unique'}: no value repeats",
                entity=entity.name, entityId=entity.id, status="fail" if extra else "pass", evaluated=len(values), violations=extra,
                detail=f"{len(values):,} values, {len(set(values)):,} distinct." if values else "No values to check.",
                samples=[f"{_short(v)} appears {c} times" for v, c in repeats[:limit]], rows=where,
                headline=(f"Every {entity.name} has its own {_nice(a.name)}" if not extra
                          else f"{_n(extra, entity.name)} {'reuses' if extra == 1 else 'reuse'} {_a(_nice(a.name))} that another {entity.name} already has"),
                advice="" if not extra else f"Each {entity.name} should have its own {_nice(a.name)}."))
        if len(pk) > 1:
            combos = [tuple(_hashable(r.get(a.name)) for a in pk) for r in entity_rows]
            repeats = [(v, c) for v, c in Counter(combos).items() if c > 1]
            extra = sum(c - 1 for _v, c in repeats)
            names = ", ".join(a.name for a in pk)
            repeated = {v for v, _c in repeats}
            where = [ErRowRef(row=i) for i, combo in enumerate(combos) if combo in repeated][:ER_REPORT_ROWS]
            items.append(ErCheckItem(
                id=f"keys:{entity.id}:composite", category="keys", name=f"{entity.name}.({names}) is the primary key: no combination repeats", entity=entity.name,
                entityId=entity.id, status="fail" if extra else "pass", evaluated=len(combos), violations=extra,
                samples=[f"({', '.join(_short(x) for x in v)}) appears {c} times" for v, c in repeats[:limit]], rows=where,
                headline=(f"Every {entity.name} has its own combination of {', '.join(_nice(a.name) for a in pk)}" if not extra
                          else f"{_n(extra, entity.name)} repeat{'s' if extra == 1 else ''} a combination of {', '.join(_nice(a.name) for a in pk)}"),
                advice="" if not extra else f"No two {_plural(entity.name)} may share that combination."))
        for a in entity.attributes:
            if a.isNullable and not a.isPrimaryKey:
                continue
            empty = [i for i, r in enumerate(entity_rows) if r.get(a.name) is None]
            items.append(ErCheckItem(
                id=f"required:{entity.id}:{a.id}", category="keys", name=f"{entity.name}.{a.name} is never empty", entity=entity.name, entityId=entity.id,
                status="fail" if empty else "pass", evaluated=len(entity_rows), violations=len(empty),
                samples=[f"row {i + 1} is empty" for i in empty[:limit]], rows=[ErRowRef(row=i, column=a.name) for i in empty[:ER_REPORT_ROWS]],
                headline=(f"Every {entity.name} has {_a(_nice(a.name))}" if not empty
                          else f"{len(empty):,} {entity.name} {'record has' if len(empty) == 1 else 'records have'} no {_nice(a.name)}"),
                advice="" if not empty else f"{_nice(a.name).capitalize()} is required. Fill it in, or mark it as optional in the model."))

    # --- foreign keys and cardinality --------------------------------------------------------------------------------------------------
    for link in links:
        rel = link.relationship
        child_rows = rows.get(link.child.id, [])
        parent_rows = rows.get(link.parent.id, [])
        parent_values = {_hashable(r.get(link.parent_attr.name)) for r in parent_rows}
        used = [(i, r.get(link.child_attr.name)) for i, r in enumerate(child_rows) if r.get(link.child_attr.name) is not None]
        orphans = [(i, v) for i, v in used if _hashable(v) not in parent_values]
        items.append(ErCheckItem(
            id=f"fk:{rel.id}", category="referential", relationshipId=rel.id, entity=link.child.name, entityId=link.child.id,
            name=f"Every {link.child.name}.{link.child_attr.name} points at an existing {link.parent.name}.{link.parent_attr.name}",
            status="fail" if orphans else "pass", evaluated=len(used), violations=len(orphans),
            samples=[f"{link.child.name} row {i + 1}: {link.child_attr.name} = {_short(v)} has no {link.parent.name}" for i, v in orphans[:limit]],
            rows=[ErRowRef(row=i, column=link.child_attr.name) for i, _v in orphans[:ER_REPORT_ROWS]],
            headline=(f"Every {link.child.name} belongs to a real {link.parent.name}" if not orphans
                      else f"{_n(len(orphans), link.child.name)} {'points' if len(orphans) == 1 else 'point'} to {_a(link.parent.name)} that does not exist"),
            advice="" if not orphans else f"Each {link.child.name} should belong to {_a(link.parent.name)} that is in the data, but these name one that is not."))

        per_parent = Counter(_hashable(v) for _i, v in used)
        keyed_at = [i for i, r in enumerate(parent_rows) if r.get(link.parent_attr.name) is not None]
        keyed = [parent_rows[i] for i in keyed_at]
        counts = [per_parent.get(_hashable(r.get(link.parent_attr.name)), 0) for r in keyed]
        driver = drivers.get(link.child.id)
        where = f"{link.parent.name} → {link.child.name}"
        if driver is not None and driver.link.relationship.id == rel.id:
            bad: list[tuple[dict[str, Any], int, tuple[int, int]]] = []
            bad_at: list[int] = []
            for at, r, c in zip(keyed_at, keyed, counts):
                low, high = band_for(driver, r)
                if not low <= c <= high:
                    bad.append((r, c, (low, high)))
                    bad_at.append(at)
            bands = {band_for(driver, r) for r in keyed}
            only = next(iter(bands)) if len(bands) == 1 else None
            expected = f"exactly {only[0]}" if only is not None and only[0] == only[1] else "within the set range"
            want = (f"{'exactly ' if only[0] == only[1] else ''}{_band(only)} {link.child.name if only[1] == 1 else _plural(link.child.name)}" if only is not None
                    else f"the number set for its group of {_plural(link.child.name)}")
            items.append(ErCheckItem(
                id=f"card:{rel.id}", category="cardinality", relationshipId=rel.id, entity=link.child.name, entityId=link.parent.id,
                name=f"{where}: children per parent are {expected}", status="fail" if bad else "pass", evaluated=len(keyed), violations=len(bad),
                detail=_spread(counts),
                samples=[f"{link.parent.name} {_short(r.get(link.parent_attr.name))} has {c} {link.child.name} rows; expected {_band(b)}" for r, c, b in bad[:limit]],
                rows=[ErRowRef(row=at, column=link.parent_attr.name) for at in bad_at[:ER_REPORT_ROWS]],
                headline=(f"Every {link.parent.name} has {want}" if not bad
                          else f"{_n(len(bad), link.parent.name)} {'has' if len(bad) == 1 else 'have'} the wrong number of {_plural(link.child.name)}"),
                advice="" if not bad else f"You set how many {_plural(link.child.name)} each {link.parent.name} should get. These have a different number."))
        elif rel.cardinality == "one_to_one":
            bad_one = [(at, r, c) for at, r, c in zip(keyed_at, keyed, counts) if c > 1]
            items.append(ErCheckItem(
                id=f"card:{rel.id}", category="cardinality", relationshipId=rel.id, entity=link.child.name, entityId=link.parent.id,
                name=f"{where}: at most one {link.child.name} per {link.parent.name}", status="fail" if bad_one else "pass", evaluated=len(keyed), violations=len(bad_one),
                samples=[f"{link.parent.name} {_short(r.get(link.parent_attr.name))} has {c} {link.child.name} rows" for _at, r, c in bad_one[:limit]],
                rows=[ErRowRef(row=at, column=link.parent_attr.name) for at, _r, _c in bad_one[:ER_REPORT_ROWS]],
                headline=(f"No {link.parent.name} has more than one {link.child.name}" if not bad_one
                          else f"{_n(len(bad_one), link.parent.name)} {'has' if len(bad_one) == 1 else 'have'} more than one {link.child.name}"),
                advice="" if not bad_one else f"This link allows one {link.child.name} per {link.parent.name}."))
        else:
            items.append(ErCheckItem(
                id=f"card:{rel.id}", category="cardinality", relationshipId=rel.id, entity=link.child.name, entityId=link.parent.id, name=f"{where}: spread of children per parent",
                status="info", detail=_spread(counts) + " No range is set for this relationship, so nothing is judged.",
                headline=(f"{_plural(link.parent.name)} have {min(counts)} to {max(counts)} {_plural(link.child.name)} each, {sum(counts) / len(counts):.1f} on average" if counts
                          else f"There are no {_plural(link.parent.name)} yet")))

    for rel in model.relationships:
        if rel.cardinality == "many_to_many":
            items.append(ErCheckItem(
                id=f"card:{rel.id}", category="cardinality", relationshipId=rel.id, name=rel.name or "Many-to-many relationship", status="skipped",
                detail="Many-to-many needs a junction entity with a one-to-many link from each side; once it has one, both sides are checked as foreign keys.",
                headline=f"{rel.name or 'A many-to-many link'} cannot be checked yet",
                advice="To store this kind of link, add a table in between (for example \"order lines\") with a link to each side."))

    # --- business rules (inside one entity, or across a relationship) -------------------------------------------------------------------
    for rule in check_rules(model, rows, families, repaired, crosslinks):
        detail = ("Not applied to this model (see the notes)." if not rule.applied
                  else f"{rule.evaluated:,} rows checked, {rule.violations:,} break it" + (f", {rule.repaired:,} corrected while generating." if rule.repaired else "."))
        items.append(ErCheckItem(
            id=f"rule:{rule.ruleId}", category="temporal" if rule.category == "temporal" else "rules", name=rule.name or "Rule", entity=rule.entity,
            entityId=rule.entityId or None, ruleId=rule.ruleId, status="skipped" if not rule.applied else "pass" if rule.ok else "fail", evaluated=rule.evaluated,
            violations=rule.violations, detail=detail, rows=[ErRowRef(row=i, column=rule.column or None) for i in rule.offending],
            headline=(f"Your rule \u201c{rule.name or 'Rule'}\u201d could not be applied" if not rule.applied
                      else f"Your rule \u201c{rule.name or 'Rule'}\u201d holds for all {rule.evaluated:,} {rule.entity} records" if rule.ok
                      else f"{rule.violations:,} {rule.entity} {'record breaks' if rule.violations == 1 else 'records break'} your rule \u201c{rule.name or 'Rule'}\u201d"),
            advice=("" if rule.ok or not rule.applied else "Some values do not fit the rule. Fix the values, or change the rule in the model.")))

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
