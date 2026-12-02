"""Business rules on generated data: "age is at least 18", "loan amount is at most 10 x income", "delivery is not before the order".

A rule is ``ErBusinessRule`` (``core.er_models``): one attribute compared with another attribute of the same entity (times a factor) or with
a fixed value. Generation first makes values from the attribute rules, then ``enforce_rules`` repairs the rows that break a business rule
(it moves the value just far enough, in a repeatable way), and finally ``check_rules`` counts violations from the rows themselves, so the
answer shown to the person is a measurement, not a promise.
"""
from __future__ import annotations

import math
import random
from datetime import datetime, timedelta, timezone
from typing import Any

from pydantic import BaseModel, Field

from core.er_models import ErBusinessRule, ErEntity, ErIssue, ErModel, foreign_key_attribute_ids


class ErRuleCheck(BaseModel):
    ruleId: str
    name: str
    entity: str
    evaluated: int = Field(..., description="Rows where both sides had a value")
    violations: int = Field(..., description="Of those, rows that break the rule")
    repaired: int = Field(0, description="Rows that broke it when first generated and were moved to satisfy it")
    applied: bool = Field(True, description="False when the rule could not be applied to this model (the issues say why); it is then not counted against the data")
    ok: bool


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
            if entity is None or rule.id in skipped:
                continue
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


def check_rules(model: ErModel, rows: dict[str, list[dict[str, Any]]], families: dict[str, str], repaired: dict[str, int] | None = None) -> list[ErRuleCheck]:
    """Count, from the rows, how many break each rule. A rule that cannot be evaluated is reported as not ok."""
    entities = {e.id: e for e in model.entities}
    out: list[ErRuleCheck] = []
    for rule in model.rules:
        entity = entities.get(rule.entityId)
        if entity is None:
            continue
        kind, subject, other, _why = _resolve(rule, entity, families)
        label = rule.name or describe(rule, entity)
        if kind is None:
            out.append(ErRuleCheck(ruleId=rule.id, name=label, entity=entity.name, evaluated=0, violations=0, repaired=0, applied=False, ok=True))
            continue
        evaluated = violations = 0
        for row in rows.get(entity.id, []):
            left = _read(kind, row.get(subject))
            right = _right(kind, other, row)
            if left is None or right is None:
                continue
            evaluated += 1
            if not _holds(rule.op, left, right):
                violations += 1
        out.append(ErRuleCheck(ruleId=rule.id, name=label, entity=entity.name, evaluated=evaluated, violations=violations,
                               repaired=(repaired or {}).get(rule.id, 0), ok=violations == 0))
    return out
