"""Business rules on generated data: "age is at least 18", "loan amount is at most 10 x income", "delivery is not before the order".

A rule is ``ErBusinessRule`` (``core.er_models``): one attribute compared with another attribute of the same entity (times a factor) or with
a fixed value. Generation first makes values from the attribute rules, then ``enforce_rules`` repairs the rows that break a business rule
(it moves the value just far enough, in a repeatable way), and finally ``check_rules`` counts violations from the rows themselves, so the
answer shown to the person is a measurement, not a promise.

A rule with ``viaRelationship`` reaches across one relationship: the entity is the child and each row is compared with the parent row its
foreign key points at ("activation is not before the subscription starts"). ``enforce_cross_rules`` repairs those. When several rules bound the same
attribute (a usage time after the subscription start AND before its end) the value is drawn inside the window they leave, not pushed to one edge;
if the window is empty for a row the row is left alone and the check reports it.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from pydantic import BaseModel, Field

from config.runtime import ER_REPORT_ROWS
from core.er_models import ErAttribute, ErBusinessRule, ErEntity, ErIssue, ErModel, foreign_key_attribute_ids


class ErRuleCheck(BaseModel):
    ruleId: str
    name: str
    entity: str
    evaluated: int = Field(..., description="Rows where both sides had a value")
    violations: int = Field(..., description="Of those, rows that break the rule")
    repaired: int = Field(0, description="Rows that broke it when first generated and were moved to satisfy it")
    applied: bool = Field(True, description="False when the rule could not be applied to this model (the issues say why); it is then not counted against the data")
    category: str = Field("rules", description="'temporal' when the rule compares dates or times, else 'rules'")
    acrossRelationship: bool = Field(False, description="True when each row is compared with its parent row (the rule reaches across a relationship)")
    entityId: str = ""
    column: str = Field("", exclude=True, description="The column the rule is about (named in the data report, not part of the check)")
    offending: list[int] = Field(default_factory=list, exclude=True, description="Positions (0-based) of the first rows that break the rule, for the data report")
    ok: bool


@dataclass(frozen=True)
class CrossLink:
    """How a child row finds its parent row: the child's foreign-key column and the parent column it holds (names, not ids)."""
    child_entity: str
    child_column: str
    parent_entity: str
    parent_column: str


def describe(rule: ErBusinessRule, entity: ErEntity) -> str:
    name = {a.id: a.name for a in entity.attributes}
    subject = name.get(rule.attributeId, "?")
    if rule.otherAttributeId:
        factor = "" if rule.factor == 1 else f" x {rule.factor:g}"
        return f"{subject} {rule.op} {name.get(rule.otherAttributeId, '?')}{factor}"
    return f"{subject} {rule.op} {rule.value}"


def _family(kind: str) -> str:
    return "number" if kind in ("integer", "decimal") else "time" if kind in ("date", "datetime") else "text"


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _time(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    text = value.strip().replace("Z", "+00:00")
    try:
        stamp = datetime.fromisoformat(text)
    except ValueError:
        return None
    return stamp if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc)


def _holds(op: str, left: Any, right: Any) -> bool:
    if op == "<":
        return left < right
    if op == "<=":
        return left <= right
    if op == ">":
        return left > right
    if op == ">=":
        return left >= right
    if op == "=":
        return left == right
    return left != right


def _read(kind: str, value: Any) -> Any:
    return _number(value) if kind == "number" else _time(value) if kind == "time" else (None if value is None else str(value))


def _resolve(rule: ErBusinessRule, entity: ErEntity, families: dict[str, str]) -> tuple[str, str, Any, str] | tuple[None, None, None, str]:
    """(kind, subject name, the other side, why-not). The other side is ('attr', name, factor) or ('const', value)."""
    by_id = {a.id: a for a in entity.attributes}
    subject = by_id.get(rule.attributeId)
    if subject is None:
        return None, None, None, "its attribute is not in the entity"
    kind = _family(families.get(subject.id, "string"))
    if rule.otherAttributeId:
        other = by_id.get(rule.otherAttributeId)
        if other is None:
            return None, None, None, "the attribute it compares with is not in the entity"
        if _family(families.get(other.id, "string")) != kind:
            return None, None, None, f"'{subject.name}' and '{other.name}' are not the same kind of value"
        if kind == "text" and rule.op not in ("=", "!="):
            return None, None, None, "text can only be compared with = or !="
        return kind, subject.name, ("attr", other.name, rule.factor if kind == "number" else 1.0), ""
    if kind == "number":
        number = _number(rule.value)
        if number is None:
            return None, None, None, f"'{rule.value}' is not a number"
        return kind, subject.name, ("const", number), ""
    if kind == "time":
        stamp = _time(rule.value)
        if stamp is None:
            return None, None, None, f"'{rule.value}' is not an ISO date"
        return kind, subject.name, ("const", stamp), ""
    if rule.op not in ("=", "!="):
        return None, None, None, "text can only be compared with = or !="
    return kind, subject.name, ("const", str(rule.value)), ""


def _right(kind: str, other: Any, row: dict[str, Any]) -> Any:
    if other[0] == "const":
        return other[1]
    value = _read(kind, row.get(other[1]))
    return None if value is None else (value * other[2] if kind == "number" else value)


def _format_time(original: Any, stamp: datetime) -> str:
    stamp = stamp.astimezone(timezone.utc)
    return stamp.date().isoformat() if isinstance(original, str) and len(original) == 10 else stamp.replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def _repair(kind: str, op: str, right: Any, current: Any, family: str, rng: random.Random) -> Any:
    u = rng.random()
    if kind == "number":
        spread = abs(right) * 0.5 * u if right else 0.0
        new = right - spread if op in ("<", "<=") else right + spread if op in (">", ">=") else right if op == "=" else right + (1 if right >= 0 else -1)
        if family == "integer":
            new = int(round(new))
            if op == "<" and new >= right:
                new = math.ceil(right) - 1
            elif op == ">" and new <= right:
                new = math.floor(right) + 1
            elif op == "<=" and new > right:
                new = math.floor(right)
            elif op == ">=" and new < right:
                new = math.ceil(right)
            elif op == "!=" and new == right:
                new += 1
            return new
        new = round(new, 2)
        step = 0.01
        if op == "<" and new >= right:
            new = round(right - step, 2)
        elif op == ">" and new <= right:
            new = round(right + step, 2)
        elif op == "<=" and new > right:
            new = math.floor(right * 100) / 100
        elif op == ">=" and new < right:
            new = math.ceil(right * 100) / 100
        elif op == "!=" and new == right:
            new = round(new + step, 2)
        return new
    if kind == "time":
        days = 1 + int(u * 30)
        new = right - timedelta(days=days) if op in ("<", "<=") else right + timedelta(days=days) if op in (">", ">=") else right if op == "=" else right + timedelta(days=1)
        return _format_time(current, new)
    return right if op == "=" else f"{current}_x"


def enforce_rules(model: ErModel, rows: dict[str, list[dict[str, Any]]], families: dict[str, str], seed: int) -> tuple[dict[str, int], list[ErIssue]]:
    """Move the values of rows that break a business rule. Returns ({rule id: rows repaired}, issues). Two passes, because one repair can
    disturb a rule on the same attribute that ran before it."""
    repaired: dict[str, int] = {}
    issues: list[ErIssue] = []
    entities = {e.id: e for e in model.entities}
    keys = foreign_key_attribute_ids(model)
    skipped: set[str] = set()
    for sweep in range(2):
        for rule in model.rules:
            entity = entities.get(rule.entityId)
            if entity is None or rule.id in skipped or rule.viaRelationship or rule.sumOfAttributeIds:
                continue                                                            # across a relationship: enforce_cross_rules; a sum: enforce_sum_rules
            kind, subject, other, why = _resolve(rule, entity, families)
            if kind is None:
                skipped.add(rule.id)
                issues.append(ErIssue(severity="warning", message=f"Business rule '{rule.name or rule.id}' was not applied: {why}.", entityId=entity.id))
                continue
            attr = next(a for a in entity.attributes if a.name == subject)
            if attr.isPrimaryKey or attr.id in keys:
                skipped.add(rule.id)
                continue
            family = families.get(attr.id, "string")
            for index, row in enumerate(rows.get(entity.id, [])):
                left = _read(kind, row.get(subject))
                right = _right(kind, other, row)
                if left is None or right is None or _holds(rule.op, left, right):
                    continue
                rng = random.Random(f"{seed}|rule|{rule.id}|{index}|{sweep}")
                row[subject] = _repair(kind, rule.op, right, row.get(subject), family, rng)
                repaired[rule.id] = repaired.get(rule.id, 0) + 1 if sweep == 0 else repaired.get(rule.id, 0)
    return repaired, issues


def check_rules(model: ErModel, rows: dict[str, list[dict[str, Any]]], families: dict[str, str], repaired: dict[str, int] | None = None,
                crosslinks: dict[str, CrossLink] | None = None) -> list[ErRuleCheck]:
    """Count, from the rows, how many break each rule. A rule that cannot be evaluated is reported as not applied (and not counted against the data)."""
    entities = {e.id: e for e in model.entities}
    out: list[ErRuleCheck] = []
    indexes: dict[str, dict[Any, dict[str, Any]]] = {}
    for rule in model.rules:
        entity = entities.get(rule.entityId)
        if entity is None:
            continue
        if rule.sumOfAttributeIds:
            out.append(_check_sum(rule, entity, rows, families, repaired))
            continue
        if rule.viaRelationship:
            out.append(_check_cross(rule, entity, model, rows, families, repaired, crosslinks or {}, indexes))
            continue
        kind, subject, other, _why = _resolve(rule, entity, families)
        label = rule.name or describe(rule, entity)
        if kind is None:
            out.append(ErRuleCheck(ruleId=rule.id, name=label, entity=entity.name, entityId=entity.id, evaluated=0, violations=0, repaired=0, applied=False, ok=True))
            continue
        evaluated = violations = 0
        offending: list[int] = []
        for position, row in enumerate(rows.get(entity.id, [])):
            left = _read(kind, row.get(subject))
            right = _right(kind, other, row)
            if left is None or right is None:
                continue
            evaluated += 1
            if not _holds(rule.op, left, right):
                violations += 1
                if len(offending) < ER_REPORT_ROWS:
                    offending.append(position)
        out.append(ErRuleCheck(ruleId=rule.id, name=label, entity=entity.name, entityId=entity.id, column=subject, offending=offending, evaluated=evaluated,
                               violations=violations, repaired=(repaired or {}).get(rule.id, 0), category="temporal" if kind == "time" else "rules", ok=violations == 0))
    return out


# ----------------------------------------------------------------------------------------------------------------------------------
# Rules across a relationship
# ----------------------------------------------------------------------------------------------------------------------------------

def _resolve_cross(rule: ErBusinessRule, model: ErModel, families: dict[str, str], crosslinks: dict[str, CrossLink]) -> tuple[str, str, str, CrossLink, float] | str:
    """(kind, subject column, parent column, link, factor), or the reason the rule cannot be applied."""
    entities = {e.id: e for e in model.entities}
    entity = entities.get(rule.entityId)
    link = crosslinks.get(rule.viaRelationship or "")
    if entity is None:
        return "its entity is not in the model"
    if link is None:
        return "the relationship it reaches across has no foreign key to follow"
    if link.child_entity != entity.id:
        return f"'{entity.name}' is not the child side of that relationship"
    parent = entities.get(link.parent_entity)
    subject = next((a for a in entity.attributes if a.id == rule.attributeId), None)
    other = next((a for a in parent.attributes if a.id == rule.otherAttributeId), None) if parent else None
    if subject is None or other is None:
        return "an attribute it names is not in the model"
    kind = _family(families.get(subject.id, "string"))
    if _family(families.get(other.id, "string")) != kind:
        return f"'{subject.name}' and '{other.name}' are not the same kind of value"
    if kind == "text" and rule.op not in ("=", "!="):
        return "text can only be compared with = or !="
    return kind, subject.name, other.name, link, (rule.factor if kind == "number" else 1.0)


def _parent_index(link: CrossLink, rows: dict[str, list[dict[str, Any]]], cache: dict[str, dict[Any, dict[str, Any]]]) -> dict[Any, dict[str, Any]]:
    key = f"{link.parent_entity}|{link.parent_column}"
    if key not in cache:
        cache[key] = {r[link.parent_column]: r for r in rows.get(link.parent_entity, []) if r.get(link.parent_column) is not None}
    return cache[key]


def _parent_value(kind: str, factor: float, parent_row: dict[str, Any] | None, column: str) -> Any:
    if parent_row is None:
        return None
    value = _read(kind, parent_row.get(column))
    return None if value is None else (value * factor if kind == "number" else value)


def _check_cross(rule: ErBusinessRule, entity: ErEntity, model: ErModel, rows: dict[str, list[dict[str, Any]]], families: dict[str, str],
                 repaired: dict[str, int] | None, crosslinks: dict[str, CrossLink], cache: dict[str, dict[Any, dict[str, Any]]]) -> ErRuleCheck:
    resolved = _resolve_cross(rule, model, families, crosslinks)
    parent_name = next((e.name for e in model.entities if e.id == (crosslinks.get(rule.viaRelationship or "").parent_entity if crosslinks.get(rule.viaRelationship or "") else "")), "")
    if isinstance(resolved, str):
        return ErRuleCheck(ruleId=rule.id, name=rule.name or f"{entity.name}: rule across a relationship", entity=entity.name, entityId=entity.id, evaluated=0, violations=0,
                           repaired=0, applied=False, acrossRelationship=True, ok=True)
    kind, subject, parent_column, link, factor = resolved
    label = rule.name or f"{subject} {rule.op} {parent_name}.{parent_column}" + ("" if factor == 1 else f" x {factor:g}")
    index = _parent_index(link, rows, cache)
    evaluated = violations = 0
    offending: list[int] = []
    for position, row in enumerate(rows.get(entity.id, [])):
        left = _read(kind, row.get(subject))
        right = _parent_value(kind, factor, index.get(row.get(link.child_column)), parent_column)
        if left is None or right is None:
            continue
        evaluated += 1
        if not _holds(rule.op, left, right):
            violations += 1
            if len(offending) < ER_REPORT_ROWS:
                offending.append(position)
    return ErRuleCheck(ruleId=rule.id, name=label, entity=entity.name, entityId=entity.id, column=subject, offending=offending, evaluated=evaluated, violations=violations,
                       repaired=(repaired or {}).get(rule.id, 0), category="temporal" if kind == "time" else "rules", acrossRelationship=True, ok=violations == 0)


def _step(kind: str, family: str, original: Any) -> Any:
    """The smallest move that makes a strict comparison hold."""
    if kind == "time":
        return timedelta(days=1) if isinstance(original, str) and len(original) == 10 else timedelta(seconds=1)
    return 1 if family == "integer" else 0.01


def _pick_between(kind: str, family: str, low: Any, high: Any, current: Any, rng: random.Random) -> Any | None:
    """A value from ``low`` to ``high`` (both included), or None when there is none."""
    if kind == "number":
        if family == "integer":
            first, last = math.ceil(low), math.floor(high)
            return rng.randint(first, last) if first <= last else None
        value = round(low + (high - low) * rng.random(), 2)
        value = max(value, math.ceil(low * 100) / 100)
        value = min(value, math.floor(high * 100) / 100)
        return value if low <= value <= high else None
    if isinstance(current, str) and len(current) == 10:                              # a date: whole days
        first, last = math.ceil((low - datetime(1970, 1, 1, tzinfo=timezone.utc)).total_seconds() / 86400), math.floor((high - datetime(1970, 1, 1, tzinfo=timezone.utc)).total_seconds() / 86400)
        if first > last:
            return None
        return _format_time(current, datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(days=rng.randint(first, last)))
    seconds = (high - low).total_seconds()
    return _format_time(current, low + timedelta(seconds=int(seconds * rng.random())))


def enforce_cross_rules(model: ErModel, rows: dict[str, list[dict[str, Any]]], families: dict[str, str], seed: int,
                        crosslinks: dict[str, CrossLink]) -> tuple[dict[str, int], list[ErIssue]]:
    """Move the child value of rows that break a rule across a relationship. Returns ({rule id: rows repaired}, issues)."""
    repaired: dict[str, int] = {}
    issues: list[ErIssue] = []
    entities = {e.id: e for e in model.entities}
    cache: dict[str, dict[Any, dict[str, Any]]] = {}
    groups: dict[tuple[str, str], list[tuple[ErBusinessRule, str, str, CrossLink, float]]] = {}
    keys = foreign_key_attribute_ids(model)
    for rule in model.rules:
        if not rule.viaRelationship:
            continue
        entity = entities.get(rule.entityId)
        if entity is None:
            continue
        resolved = _resolve_cross(rule, model, families, crosslinks)
        if isinstance(resolved, str):
            issues.append(ErIssue(severity="warning", message=f"Business rule '{rule.name or rule.id}' was not applied: {resolved}.", entityId=entity.id))
            continue
        kind, subject, parent_column, link, factor = resolved
        attr = next(a for a in entity.attributes if a.name == subject)
        if attr.isPrimaryKey or attr.id in keys:
            continue
        groups.setdefault((entity.id, attr.id), []).append((rule, kind, parent_column, link, factor))

    for (entity_id, attribute_id), members in groups.items():
        entity = entities[entity_id]
        attr = next(a for a in entity.attributes if a.id == attribute_id)
        family = families.get(attr.id, "string")
        kind = members[0][1]
        for index_in_rows, row in enumerate(rows.get(entity_id, [])):
            left = _read(kind, row.get(attr.name))
            if left is None:
                continue
            bounds: list[tuple[ErBusinessRule, str, Any]] = []
            for rule, _kind, parent_column, link, factor in members:
                right = _parent_value(kind, factor, _parent_index(link, rows, cache).get(row.get(link.child_column)), parent_column)
                if right is not None:
                    bounds.append((rule, rule.op, right))
            broken = [b for b in bounds if not _holds(b[1], left, b[2])]
            if not broken:
                continue
            rng = random.Random(f"{seed}|cross|{entity_id}|{attribute_id}|{index_in_rows}")
            current = row.get(attr.name)
            if kind == "text":
                equal = next((b for b in bounds if b[1] == "="), None)
                row[attr.name] = equal[2] if equal else f"{current}_x"
            else:
                step = _step(kind, family, current)
                low = high = None
                for _rule, op, right in bounds:
                    if op in (">", ">="):
                        value = right + step if op == ">" else right
                        low = value if low is None or value > low else low
                    elif op in ("<", "<="):
                        value = right - step if op == "<" else right
                        high = value if high is None or value < high else high
                    elif op == "=":
                        low = right if low is None or right > low else low
                        high = right if high is None or right < high else high
                if low is not None and high is not None:
                    new = _pick_between(kind, family, low, high, current, rng)
                elif low is not None:
                    new = _repair(kind, ">=", low, current, family, rng)
                elif high is not None:
                    new = _repair(kind, "<=", high, current, family, rng)
                else:                                                               # only "!=" rules are broken
                    new = _repair(kind, "!=", broken[0][2], current, family, rng)
                if new is None:
                    continue                                                        # no value satisfies every bound: left as it is, the check reports it
                if any(b[1] == "!=" and _read(kind, new) == b[2] for b in bounds):
                    new = _repair(kind, "!=", next(b[2] for b in bounds if b[1] == "!="), new, family, rng)
                row[attr.name] = new
            for rule, _op, _right in broken:
                repaired[rule.id] = repaired.get(rule.id, 0) + 1
    return repaired, issues



# ----------------------------------------------------------------------------------------------------------------------------------
# Derived values: attribute = the sum of other attributes of the same entity
# ----------------------------------------------------------------------------------------------------------------------------------

def _resolve_sum(rule: ErBusinessRule, entity: ErEntity, families: dict[str, str]) -> tuple[ErAttribute, list[ErAttribute], str] | str:
    """(total attribute, its parts, family of the total), or why the rule cannot be applied."""
    by_id = {a.id: a for a in entity.attributes}
    total = by_id.get(rule.attributeId)
    parts = [by_id.get(pid) for pid in rule.sumOfAttributeIds]
    if total is None or any(p is None for p in parts) or not parts:
        return "an attribute it names is not in the entity"
    if any(_family(families.get(a.id, "string")) != "number" for a in (total, *parts) if a is not None):
        return "a sum needs numbers"
    return total, [p for p in parts if p is not None], families.get(total.id, "decimal")


def _sum_of(parts: list[ErAttribute], row: dict[str, Any], family: str) -> float | int | None:
    values = [_number(row.get(p.name)) for p in parts]
    if all(v is None for v in values):
        return None                                                              # every part is empty: nothing to add up
    total = sum(v for v in values if v is not None)
    return int(round(total)) if family == "integer" else round(total, 2)


def enforce_sum_rules(model: ErModel, rows: dict[str, list[dict[str, Any]]], families: dict[str, str]) -> tuple[dict[str, int], list[ErIssue]]:
    """Set each total to the sum of its parts (never the other way round). Run after every other rule, because those can move a part."""
    repaired: dict[str, int] = {}
    issues: list[ErIssue] = []
    entities = {e.id: e for e in model.entities}
    keys = foreign_key_attribute_ids(model)
    for rule in model.rules:
        if not rule.sumOfAttributeIds:
            continue
        entity = entities.get(rule.entityId)
        if entity is None:
            continue
        resolved = _resolve_sum(rule, entity, families)
        if isinstance(resolved, str):
            issues.append(ErIssue(severity="warning", message=f"Business rule '{rule.name or rule.id}' was not applied: {resolved}.", entityId=entity.id))
            continue
        total, parts, family = resolved
        if total.isPrimaryKey or total.id in keys:
            continue
        for row in rows.get(entity.id, []):
            wanted = _sum_of(parts, row, family)
            if wanted is None:
                continue
            current = _number(row.get(total.name))
            if current is None or abs(current - wanted) > _SUM_TOLERANCE:
                row[total.name] = wanted
                repaired[rule.id] = repaired.get(rule.id, 0) + 1
    return repaired, issues


_SUM_TOLERANCE = 0.005


def _check_sum(rule: ErBusinessRule, entity: ErEntity, rows: dict[str, list[dict[str, Any]]], families: dict[str, str], repaired: dict[str, int] | None) -> ErRuleCheck:
    resolved = _resolve_sum(rule, entity, families)
    if isinstance(resolved, str):
        return ErRuleCheck(ruleId=rule.id, name=rule.name or f"{entity.name}: a sum", entity=entity.name, entityId=entity.id, evaluated=0, violations=0, repaired=0, applied=False, ok=True)
    total, parts, family = resolved
    label = rule.name or f"{total.name} = {' + '.join(p.name for p in parts)}"
    evaluated = violations = 0
    offending: list[int] = []
    for position, row in enumerate(rows.get(entity.id, [])):
        wanted = _sum_of(parts, row, family)
        current = _number(row.get(total.name))
        if wanted is None or current is None:
            continue
        evaluated += 1
        if abs(current - wanted) > _SUM_TOLERANCE:
            violations += 1
            if len(offending) < ER_REPORT_ROWS:
                offending.append(position)
    return ErRuleCheck(ruleId=rule.id, name=label, entity=entity.name, entityId=entity.id, column=total.name, offending=offending, evaluated=evaluated, violations=violations,
                       repaired=(repaired or {}).get(rule.id, 0), category="rules", ok=violations == 0)
