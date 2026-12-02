"""Relationships a person declares themselves ("orders.customer_id -> customers.customer_id"), kept exactly as given.

Files rarely say how they join: a CSV has no foreign keys and a JSON file has none either. A person who knows can say so, one line each,
and what they say wins over anything the LLM or the data suggests (the same rule as the declared keys of an SQL script). Accepted lines:

    orders.customer_id -> customers.customer_id        the left side holds the foreign key
    customers.customer_id <- orders.customer_id        the right side holds the foreign key
    orders(customer_id) references customers(customer_id)
    customers 1:N orders        customers.id 1:N orders.customer_id        orders N:1 customers      (also one-to-many, 1-to-many ...)
    people 1:1 passports       students N:M courses
    employees.manager_id -> employees.employee_id   (a self-reference)
A trailing "(one-to-one)" or "[1:1]" sets the cardinality of an arrow line. Blank lines and lines starting with # are ignored.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from core.er_models import ErAttribute, ErEntity, ErIssue, ErModel, ErRelationship, ensure_ids, slug


@dataclass
class DeclaredLink:
    parent: str
    parent_col: str | None
    child: str
    child_col: str | None
    cardinality: str            # one_to_many, one_to_one or many_to_many (always parent -> child)
    raw: str


_CARD_WORD = (r"(?:1\s*:\s*[nm*1]|[nm*]\s*:\s*[1nm*]|1\s*-\s*to\s*-\s*(?:many|one|1|n)|(?:one|many)[\s-]*to[\s-]*(?:one|many))")
_CARD_RE = re.compile(_CARD_WORD, re.I)
_ENDPOINT = re.compile(r"^([\w\-]+)(?:\.([\w\-]+)|\(\s*([\w\-]+)(?:\s*,\s*[\w\-]+)*\s*\))?$")


def _canon(word: str) -> str:
    w = re.sub(r"[\s\-]", "", word.lower().replace("to", ":") if "to" in word.lower() else word.lower())
    w = w.replace("one", "1").replace("many", "n").replace("*", "n").replace("m", "n")
    return {"1:1": "1:1", "1:n": "1:n", "n:1": "n:1", "n:n": "n:n"}.get(w, "1:n")


def _endpoint(token: str) -> tuple[str, str | None] | None:
    match = _ENDPOINT.match(token.strip().strip(",;"))
    if not match:
        parts = token.strip().strip(",;").split(".")
        if len(parts) == 3 and all(re.fullmatch(r"[\w\-]+", p) for p in parts):               # schema.table.column
            return parts[1], parts[2]
        return None
    return match.group(1), match.group(2) or match.group(3)


def _line(raw: str) -> DeclaredLink | str:
    text = raw.strip()
    tail = re.search(r"[\(\[]\s*(" + _CARD_WORD + r")\s*[\)\]]\s*$", text, re.I)
    forced = None
    if tail:
        forced = _canon(tail.group(1))
        text = text[: tail.start()].strip()
    text = re.sub(r"\s*(?:-{1,2}>|=>|→)\s*", " -> ", text)
    text = re.sub(r"\s*(?:<-{1,2}|←)\s*", " <- ", text)
    text = re.sub(r"\s+(?:references|refs|ref|fk to|fk)\s+", " -> ", text, flags=re.I)
    arrow = re.fullmatch(r"(\S+)\s+(->|<-)\s+(\S+)", text)
    if arrow:
        left, direction, right = _endpoint(arrow.group(1)), arrow.group(2), _endpoint(arrow.group(3))
        if left is None or right is None:
            return "could not read the table or column names"
        child, parent = (left, right) if direction == "->" else (right, left)
        card = {"1:1": "one_to_one", "n:n": "many_to_many"}.get(forced or "", "one_to_many")
        return DeclaredLink(parent[0], parent[1], child[0], child[1], card, raw.strip())
    card_line = re.fullmatch(r"(\S+)\s+(" + _CARD_WORD + r")\s+(\S+)", text, re.I)
    if card_line:
        a, b = _endpoint(card_line.group(1)), _endpoint(card_line.group(3))
        if a is None or b is None:
            return "could not read the table or column names"
        kind = _canon(card_line.group(2))
        if kind == "n:1":
            return DeclaredLink(b[0], b[1], a[0], a[1], "one_to_many", raw.strip())
        return DeclaredLink(a[0], a[1], b[0], b[1], {"1:1": "one_to_one", "n:n": "many_to_many"}.get(kind, "one_to_many"), raw.strip())
    return "expected 'child.column -> parent.column' or 'parent 1:N child'"


def parse_declared(text: str) -> tuple[list[DeclaredLink], list[ErIssue]]:
    """Read the person's relationship lines. A line that cannot be read becomes a warning; the others are returned."""
    links: list[DeclaredLink] = []
    issues: list[ErIssue] = []
    for number, raw in enumerate((text or "").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("//"):
            continue
        result = _line(line)
        if isinstance(result, str):
            issues.append(ErIssue(severity="warning", message=f"Relationship line {number} was not understood ({result}): {line[:80]}", path=f"relationships[{number}]"))
        else:
            links.append(result)
    return links, issues


def _singular(word: str) -> str:
    return word[:-3] + "y" if word.endswith("ies") and len(word) > 4 else word[:-1] if word.endswith("s") and not word.endswith("ss") and len(word) > 3 else word


def find_entity(model: ErModel, name: str) -> ErEntity | None:
    key = slug(name)
    for entity in model.entities:
        if slug(entity.name) == key:
            return entity
    single = _singular(key)
    return next((e for e in model.entities if _singular(slug(e.name)) == single), None)


def find_attribute(entity: ErEntity, name: str | None) -> ErAttribute | None:
    return next((a for a in entity.attributes if slug(a.name) == slug(name or "")), None) if name else None


def upsert_relationship(model: ErModel, parent: ErEntity, child: ErEntity, parent_attr: ErAttribute | None, child_attr: ErAttribute | None,
                        cardinality: str) -> bool:
    """Make the model say exactly this relationship. Returns True when it was added, False when an existing one was set to match."""
    existing = next((r for r in model.relationships if {r.fromEntity, r.toEntity} == {parent.id, child.id}
                     and (not r.toAttribute and not r.fromAttribute or (child_attr and child_attr.id in (r.fromAttribute, r.toAttribute)))), None)
    if existing is not None:
        existing.fromEntity, existing.toEntity = parent.id, child.id
        existing.fromAttribute = parent_attr.id if parent_attr else None
        existing.toAttribute = child_attr.id if child_attr else None
        existing.cardinality = cardinality                                          # type: ignore[assignment]
        return False
    model.relationships.append(ErRelationship(fromEntity=parent.id, toEntity=child.id, fromAttribute=parent_attr.id if parent_attr else None,
                                              toAttribute=child_attr.id if child_attr else None, cardinality=cardinality))   # type: ignore[arg-type]
    ensure_ids(model)
    return True


def reconcile_declared(model: ErModel, links: list[DeclaredLink]) -> list[ErIssue]:
    """Make the model carry every relationship the person declared. Returns one warning per correction or per line that could not be used."""
    notes: list[ErIssue] = []

    def warn(message: str) -> None:
        notes.append(ErIssue(severity="warning", message=message))

    for link in links:
        parent, child = find_entity(model, link.parent), find_entity(model, link.child)
        missing = [n for n, e in ((link.parent, parent), (link.child, child)) if e is None]
        if missing:
            warn(f"Your relationship '{link.raw}' names '{missing[0]}', which is not an entity of the model, so it was not applied.")
            continue
        assert parent is not None and child is not None
        parent_attr = find_attribute(parent, link.parent_col)
        if link.parent_col and parent_attr is None:
            warn(f"'{link.parent}.{link.parent_col}' (from '{link.raw}') is not in the model; the key of '{parent.name}' was used instead.")
        if parent_attr is None:
            keys = [a for a in parent.attributes if a.isPrimaryKey]
            parent_attr = keys[0] if len(keys) == 1 else None
        if link.cardinality == "many_to_many":
            if upsert_relationship(model, parent, child, None, None, "many_to_many"):
                notes.append(ErIssue(severity="warning", message=f"Your many-to-many relationship '{link.raw}' was added; as tables it needs a junction entity."))
            continue
        child_attr = find_attribute(child, link.child_col)
        if child_attr is None:
            candidates = [link.child_col] if link.child_col else []
            if parent_attr is not None:
                candidates += [parent_attr.name, f"{_singular(parent.name)}_{parent_attr.name}"]
            child_attr = next((a for c in candidates if (a := find_attribute(child, c))), None)
        if child_attr is None:
            name = link.child_col or (f"{_singular(parent.name)}_{parent_attr.name}" if parent_attr else f"{_singular(parent.name)}_id")
            child_attr = ErAttribute(name=name, dataType=parent_attr.dataType if parent_attr else "string", isNullable=True,
                                     description="Foreign key from your declared relationships")
            child.attributes.append(child_attr)
            ensure_ids(model)
            warn(f"'{child.name}.{name}' was added as the foreign key of your relationship '{link.raw}'.")
        if parent_attr is None:
            warn(f"Your relationship '{link.raw}' joins '{child.name}' to '{parent.name}', which has no key to point at; the relationship was kept without one.")
        created = upsert_relationship(model, parent, child, parent_attr, child_attr, link.cardinality)
        if created:
            warn(f"Your relationship '{link.raw}' was missing from the draft and was added.")
    return notes
