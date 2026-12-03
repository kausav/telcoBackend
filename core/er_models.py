"""The ER model contract: what ``POST /er/generate`` returns, what the UI edits, and what ``POST /er/validate`` checks.

An entity, an attribute and a relationship each carry an ``id`` that never changes, so the UI can rename anything without breaking
the links between them. A relationship points at entity ids (and optionally attribute ids). A foreign key is not stored: an
attribute is a foreign key when a relationship names it on its "many" side, so the two can never disagree after an edit.

Cardinality is read from the ``from`` entity towards the ``to`` entity:
    one_to_many   one ``from`` row relates to many ``to`` rows (the foreign key sits in ``to``)
    many_to_one   many ``from`` rows relate to one ``to`` row  (the foreign key sits in ``from``)
    one_to_one    at most one on each side                      (the foreign key sits in ``to``)
    many_to_many  many on both sides                            (needs a junction entity once it becomes tables)

Nothing in this module knows any industry, table or column: every entity in a model comes from the caller's input.
"""
from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from config.runtime import (
    ER_FANOUT_MAX,
    ER_FANOUT_MAX_GROUPS,
    ER_MAX_ATTRIBUTES,
    ER_MAX_ENTITIES,
    ER_MAX_RULES,
    ER_MAX_SOURCES,
    ER_NOTES_MAX_CHARS,
    ER_RELATIONSHIPS_MAX_CHARS,
    ER_RULES_MAX_CHARS,
    ER_SCENARIO_MAX_IDS,
)

Cardinality = Literal["one_to_one", "one_to_many", "many_to_one", "many_to_many"]
InputType = Literal["csv", "json", "sql"]
Severity = Literal["error", "warning"]

CARDINALITIES: tuple[str, ...] = ("one_to_one", "one_to_many", "many_to_one", "many_to_many")
_LOOSE = ConfigDict(extra="ignore", populate_by_name=True)


class ErPosition(BaseModel):
    """Where the UI drew an entity. Only the UI cares; it is kept so a saved model reopens the way it was laid out."""

    model_config = _LOOSE
    x: float = 0.0
    y: float = 0.0


Origin = Literal["input", "scenario"]


class ErValueShare(BaseModel):
    model_config = _LOOSE
    value: Any = None
    weight: float = 1.0


class ErAttributeProfile(BaseModel):
    """What the uploaded data showed about one column. It lets generated data resemble the input without copying it.

    A column that looks sensitive (an e-mail, a phone number, a card or national id, a name, an address, a date of birth) is marked
    ``sensitive`` and carries NO values and no range: only how often it was empty and how varied it was.
    """
    model_config = _LOOSE
    rows: int | None = None
    distinct: int | None = None
    nullRate: float | None = None
    min: float | None = None
    max: float | None = None
    values: list[ErValueShare] = Field(default_factory=list, description="The most frequent values of a low-variety column, with their counts")
    sensitive: bool = False


class ErScenarioRef(BaseModel):
    """A scenario or journey of the data-generation catalog that the model was drafted for. Data generation reads it again for context."""
    model_config = _LOOSE
    id: str
    label: str = ""
    kind: Literal["scenario", "journey"] = "scenario"


RuleOp = Literal["<", "<=", ">", ">=", "=", "!="]
RULE_OPS: tuple[str, ...] = ("<", "<=", ">", ">=", "=", "!=")


class ErBusinessRule(BaseModel):
    """A condition every generated row must meet: ``attribute  op  (otherAttribute x factor)`` or ``attribute  op  value``.

    "Loan amount is at most 10 x income" is ``loan_amount <= income x 10``; "age is at least 18" is ``age >= 18``;
    "delivery is not before the order" is ``delivered_at >= ordered_at``. Both attributes belong to the same entity. A key or a
    foreign key cannot be the subject of a rule (it is generated to be unique and to point at a real parent).

    A rule can also reach across one relationship: with ``viaRelationship`` set, the entity is the child, ``otherAttributeId`` belongs to its
    parent, and each row is compared with the parent row its foreign key points at. "A SIM is activated on or after its subscription starts"
    is ``activation_date >= start_date`` via the subscription link; "usage falls inside the subscription" is two such rules (``>=`` the start,
    ``<=`` the end).
    """
    model_config = _LOOSE
    id: str = ""
    name: str = ""
    entityId: str = ""
    attributeId: str = ""
    op: RuleOp = "<="
    otherAttributeId: str | None = None
    value: float | str | None = None
    factor: float = 1.0
    description: str = ""
    viaRelationship: str | None = Field(None, description="Id of a relationship that leads from this entity (the child) to its parent; "
                                                          "otherAttributeId is then an attribute of that parent")
    sumOfAttributeIds: list[str] = Field(default_factory=list, max_length=ER_MAX_ATTRIBUTES,
                                         description="When set, the rule is 'attribute = the sum of these attributes of the same entity' (op, value and factor are ignored)")


class ErAttribute(BaseModel):
    model_config = _LOOSE
    id: str = ""
    name: str = ""
    dataType: str = "string"
    isPrimaryKey: bool = False
    isNullable: bool = True
    isUnique: bool = False
    description: str = ""
    origin: Origin = "input"
    profile: ErAttributeProfile | None = None


class ErEntity(BaseModel):
    model_config = _LOOSE
    id: str = ""
    name: str = ""
    description: str = ""
    attributes: list[ErAttribute] = Field(default_factory=list)
    position: ErPosition | None = None
    origin: Origin = "input"
    kind: str = Field("", description="Reserved for model styles that give entities a role (a fact or a dimension in a snowflake model). Empty for 'er'")


class ErFanOutGroup(BaseModel):
    """For parents whose ``fanOutBy`` attribute equals ``value``: how many children each one gets (both ends included)."""
    model_config = _LOOSE
    value: Any = None
    minChildren: int = Field(1, ge=0, le=ER_FANOUT_MAX)
    maxChildren: int = Field(1, ge=0, le=ER_FANOUT_MAX)


class ErRelationship(BaseModel):
    """A link between two entities.

    ``minChildren`` / ``maxChildren`` (both or neither) say how many child rows each parent row gets, both ends included: 2 and 2 is
    "exactly two", 1 and 3 is "one to three". Without them the number of children follows the child entity's row count, spread unevenly.
    ``fanOutBy`` (an attribute of the parent) with ``fanOutGroups`` lets the answer depend on the parent: "prepaid customers have one
    subscription, postpaid have two to four". A parent whose value matches no group uses ``minChildren`` / ``maxChildren``.
    The child entity's row count is then the sum over its parents, so it is not asked for separately.
    """
    model_config = _LOOSE
    id: str = ""
    name: str = ""
    fromEntity: str = ""
    toEntity: str = ""
    fromAttribute: str | None = None
    toAttribute: str | None = None
    cardinality: Cardinality = "one_to_many"
    minChildren: int | None = Field(None, ge=0, le=ER_FANOUT_MAX)
    maxChildren: int | None = Field(None, ge=0, le=ER_FANOUT_MAX)
    fanOutBy: str | None = Field(None, description="Id of the parent's attribute that decides the number of children")
    fanOutGroups: list[ErFanOutGroup] = Field(default_factory=list, max_length=ER_FANOUT_MAX_GROUPS)


class ErModel(BaseModel):
    model_config = _LOOSE
    name: str = ""
    description: str = ""
    style: str = Field("er", description="The modelling style (see GET /er/styles). Only 'er' is available today")
    entities: list[ErEntity] = Field(default_factory=list)
    relationships: list[ErRelationship] = Field(default_factory=list)
    rules: list[ErBusinessRule] = Field(default_factory=list)
    scenarios: list[ErScenarioRef] = Field(default_factory=list, description="The catalog scenarios the model was drafted for, if any")


class ErIssue(BaseModel):
    severity: Severity
    message: str
    path: str = Field("", description="Where it is: 'entities[2].attributes[0]', 'relationships[1]', ...")
    entityId: str | None = None
    attributeId: str | None = None
    relationshipId: str | None = None


class ErSource(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str = Field("", max_length=255, description="The file name, or any label for pasted text")
    content: str = Field(..., description="The text of the CSV, JSON or SQL")


class ErGenerateRequest(BaseModel):
    """Draft an ER model from catalog scenarios, from uploaded files, or from both.

    * scenarios only: the model is designed for those scenarios (no files needed);
    * files only: the model is read from the files (``inputType`` says how);
    * both: the model is read from the files, with the scenarios telling it what the data is for.
    ``relationships`` is the person's own list of how the tables join (one per line); it is kept exactly as given.
    """
    model_config = ConfigDict(extra="ignore")
    inputType: InputType | None = Field(None, description="csv, json or sql; required when sources are sent")
    sources: list[ErSource] = Field(default_factory=list, max_length=ER_MAX_SOURCES)
    scenarioIds: list[str] = Field(default_factory=list, max_length=ER_SCENARIO_MAX_IDS, description="Catalog scenario ids")
    journeyIds: list[str] = Field(default_factory=list, max_length=ER_SCENARIO_MAX_IDS, description="Catalog journey ids (a journey covers all its scenarios)")
    relationships: str = Field("", max_length=ER_RELATIONSHIPS_MAX_CHARS, description="Declared relationships, one per line: 'orders.customer_id -> customers.customer_id'")
    rules: str = Field("", max_length=ER_RULES_MAX_CHARS, description="Business rules in words, one per line: 'loan amount is at most 10 times income'")
    modelStyle: str = Field("er", max_length=40, description="See GET /er/styles")
    modelName: str = Field("", max_length=120, description="A name for the model; the model proposes one when empty")
    notes: str = Field("", max_length=ER_NOTES_MAX_CHARS, description="Free-text hint: what the data is, which entities matter")

    @model_validator(mode="after")
    def _needs_something(self) -> "ErGenerateRequest":
        if not self.sources and not self.scenarioIds and not self.journeyIds:
            raise ValueError("Send at least one source file or one scenario.")
        if self.sources and self.inputType is None:
            raise ValueError("inputType (csv, json or sql) is required when sources are sent.")
        if len(self.scenarioIds) + len(self.journeyIds) > ER_SCENARIO_MAX_IDS:
            raise ValueError(f"At most {ER_SCENARIO_MAX_IDS} scenarios and journeys can be sent at once.")
        return self


class ErGenerateResponse(BaseModel):
    model: ErModel
    issues: list[ErIssue] = Field(default_factory=list)
    inputSummary: dict = Field(default_factory=dict, description="What was read from each source (tables, columns, rows), and which scenarios were used")
    generatedBy: str = Field("", description="The model that drafted it")


class ErValidateResponse(BaseModel):
    valid: bool = Field(..., description="True when there is no error (warnings do not count)")
    issues: list[ErIssue] = Field(default_factory=list)


def slug(value: str) -> str:
    """Lower-case letters and digits only: how two spellings of one name are compared ('Order_Items' == 'orderitems')."""
    return re.sub(r"[^a-z0-9]+", "", (value or "").lower())


def foreign_key_attribute_ids(model: ErModel) -> set[str]:
    """The ids of the attributes that act as a foreign key: the one named on the 'many' side of a relationship."""
    ids: set[str] = set()
    for rel in model.relationships:
        if rel.cardinality in ("one_to_many", "one_to_one") and rel.toAttribute:
            ids.add(rel.toAttribute)
        elif rel.cardinality == "many_to_one" and rel.fromAttribute:
            ids.add(rel.fromAttribute)
    return ids


def relationship_ends(rel: ErRelationship) -> tuple[str, str] | None:
    """(parent entity id, child entity id) of a relationship: the child holds the foreign key. None for many-to-many (no foreign key)."""
    if rel.cardinality in ("one_to_many", "one_to_one"):
        return rel.fromEntity, rel.toEntity
    if rel.cardinality == "many_to_one":
        return rel.toEntity, rel.fromEntity
    return None


def ensure_ids(model: ErModel) -> ErModel:
    """Give every entity, attribute and relationship an id that is unique within the model (existing ids are kept)."""
    used: set[str] = set()

    def take(current: str, prefix: str) -> str:
        candidate = (current or "").strip()
        if not candidate or candidate in used:
            number = len(used) + 1
            candidate = f"{prefix}_{number}"
            while candidate in used:
                number += 1
                candidate = f"{prefix}_{number}"
        used.add(candidate)
        return candidate

    for entity in model.entities:
        entity.id = take(entity.id, "ent")
    for entity in model.entities:
        for attribute in entity.attributes:
            attribute.id = take(attribute.id, "att")
    for rel in model.relationships:
        rel.id = take(rel.id, "rel")
    for rule in model.rules:
        rule.id = take(rule.id, "rule")
    return model


def validate_model(model: ErModel) -> list[ErIssue]:
    """Check a model, whoever wrote it (the LLM or a person editing). Errors make the model unusable; warnings are things to look at."""
    issues: list[ErIssue] = []

    def add(severity: Severity, message: str, path: str, *, entity: str | None = None, attribute: str | None = None,
            relationship: str | None = None) -> None:
        issues.append(ErIssue(severity=severity, message=message, path=path, entityId=entity, attributeId=attribute,
                              relationshipId=relationship))

    if not model.entities:
        add("error", "The model has no entities.", "entities")
        return issues
    if len(model.entities) > ER_MAX_ENTITIES:
        add("error", f"The model has {len(model.entities)} entities; the most allowed is {ER_MAX_ENTITIES}.", "entities")

    entity_by_id: dict[str, ErEntity] = {}
    seen_names: dict[str, str] = {}
    for i, entity in enumerate(model.entities):
        path = f"entities[{i}]"
        if not entity.id:
            add("error", "An entity has no id.", path)
        elif entity.id in entity_by_id:
            add("error", f"Two entities share the id '{entity.id}'.", path, entity=entity.id)
        else:
            entity_by_id[entity.id] = entity
        key = slug(entity.name)
        if not entity.name.strip():
            add("error", "An entity has no name.", path, entity=entity.id)
        elif key in seen_names:
            add("error", f"Two entities are both called '{entity.name.strip()}'.", path, entity=entity.id)
        else:
            seen_names[key] = entity.id

        if not entity.attributes:
            add("warning", f"'{entity.name or 'Unnamed'}' has no attributes.", path, entity=entity.id)
        if len(entity.attributes) > ER_MAX_ATTRIBUTES:
            add("error", f"'{entity.name}' has {len(entity.attributes)} attributes; the most allowed is {ER_MAX_ATTRIBUTES}.", path,
                entity=entity.id)
        attr_names: set[str] = set()
        attr_ids: set[str] = set()
        for j, attribute in enumerate(entity.attributes):
            apath = f"{path}.attributes[{j}]"
            if not attribute.id:
                add("error", "An attribute has no id.", apath, entity=entity.id)
            elif attribute.id in attr_ids:
                add("error", f"Two attributes of '{entity.name}' share the id '{attribute.id}'.", apath, entity=entity.id,
                    attribute=attribute.id)
            attr_ids.add(attribute.id)
            akey = slug(attribute.name)
            if not attribute.name.strip():
                add("error", f"An attribute of '{entity.name}' has no name.", apath, entity=entity.id, attribute=attribute.id)
            elif akey in attr_names:
                add("error", f"'{entity.name}' has two attributes called '{attribute.name.strip()}'.", apath, entity=entity.id,
                    attribute=attribute.id)
            attr_names.add(akey)
            if not attribute.dataType.strip():
                add("warning", f"'{entity.name}.{attribute.name}' has no data type.", apath, entity=entity.id, attribute=attribute.id)
        if entity.attributes and not any(a.isPrimaryKey for a in entity.attributes):
            add("warning", f"'{entity.name}' has no primary key.", path, entity=entity.id)

    all_attribute_ids = {a.id: (e, a) for e in model.entities for a in e.attributes if a.id}
    related: set[str] = set()
    seen_rel_ids: set[str] = set()
    for i, rel in enumerate(model.relationships):
        path = f"relationships[{i}]"
        if rel.id in seen_rel_ids:
            add("error", f"Two relationships share the id '{rel.id}'.", path, relationship=rel.id)
        seen_rel_ids.add(rel.id)
        source = entity_by_id.get(rel.fromEntity)
        target = entity_by_id.get(rel.toEntity)
        if source is None:
            add("error", "A relationship starts at an entity that does not exist.", path, relationship=rel.id)
        if target is None:
            add("error", "A relationship ends at an entity that does not exist.", path, relationship=rel.id)
        if source is None or target is None:
            continue
        related.update((source.id, target.id))
        label = rel.name.strip() or f"{source.name} → {target.name}"
        for side, attr_id, owner in (("from", rel.fromAttribute, source), ("to", rel.toAttribute, target)):
            if not attr_id:
                continue
            found = all_attribute_ids.get(attr_id)
            if found is None or found[0].id != owner.id:
                add("error", f"Relationship '{label}' names a '{side}' attribute that is not in '{owner.name}'.", path, relationship=rel.id)
        many_side_missing = (
            (rel.cardinality in ("one_to_many", "one_to_one") and not rel.toAttribute)
            or (rel.cardinality == "many_to_one" and not rel.fromAttribute)
        )
        if many_side_missing:
            add("warning", f"Relationship '{label}' does not say which attribute is the foreign key.", path, relationship=rel.id)
        if rel.cardinality == "many_to_many":
            add("warning", f"Relationship '{label}' is many-to-many; as tables it needs a junction entity.", path, relationship=rel.id)
        if rel.minChildren is not None or rel.maxChildren is not None or rel.fanOutBy or rel.fanOutGroups:
            if rel.cardinality in ("one_to_one", "many_to_many"):
                add("warning", f"Relationship '{label}': a number of children per parent only applies to one-to-many links, so it is ignored.", path, relationship=rel.id)
            else:
                parent_entity = source if rel.cardinality == "one_to_many" else target
                if (rel.minChildren is None) != (rel.maxChildren is None):
                    add("error", f"Relationship '{label}': set both the fewest and the most children per parent (the same number for exactly that many).", path, relationship=rel.id)
                elif rel.minChildren is not None and rel.maxChildren is not None and rel.minChildren > rel.maxChildren:
                    add("error", f"Relationship '{label}': the fewest children per parent ({rel.minChildren}) is more than the most ({rel.maxChildren}).", path, relationship=rel.id)
                if rel.fanOutBy or rel.fanOutGroups:
                    by = next((a for a in parent_entity.attributes if a.id == rel.fanOutBy), None) if rel.fanOutBy else None
                    if not rel.fanOutBy:
                        add("error", f"Relationship '{label}' has groups but no attribute of '{parent_entity.name}' to group by.", path, relationship=rel.id)
                    elif by is None:
                        add("error", f"Relationship '{label}' groups by an attribute that is not in '{parent_entity.name}'.", path, relationship=rel.id)
                    elif by.isPrimaryKey or by.id in foreign_key_attribute_ids(model):
                        add("error", f"Relationship '{label}' cannot group by '{by.name}': it is a key.", path, relationship=rel.id)
                    if rel.fanOutBy and not rel.fanOutGroups:
                        add("warning", f"Relationship '{label}' names an attribute to group by but no groups, so the group setting is ignored.", path, relationship=rel.id)
                    seen_values: set[str] = set()
                    for group in rel.fanOutGroups:
                        if group.value is None or str(group.value).strip() == "":
                            add("error", f"Relationship '{label}' has a group with no value.", path, relationship=rel.id)
                        elif str(group.value) in seen_values:
                            add("warning", f"Relationship '{label}' lists the value '{group.value}' twice; the first group is used.", path, relationship=rel.id)
                        else:
                            seen_values.add(str(group.value))
                        if group.minChildren > group.maxChildren:
                            add("error", f"Relationship '{label}': for '{group.value}' the fewest children ({group.minChildren}) is more than the most ({group.maxChildren}).", path, relationship=rel.id)
        fk_pair = all_attribute_ids.get(rel.fromAttribute or ""), all_attribute_ids.get(rel.toAttribute or "")
        if fk_pair[0] and fk_pair[1]:
            left, right = fk_pair[0][1].dataType.strip().lower(), fk_pair[1][1].dataType.strip().lower()
            if left and right and left != right:
                add("warning", f"Relationship '{label}' joins attributes of different types ({left} and {right}).", path,
                    relationship=rel.id)

    for entity in model.entities:
        if entity.id in entity_by_id and len(model.entities) > 1 and entity.id not in related:
            add("warning", f"'{entity.name}' has no relationship to any other entity.", "entities", entity=entity.id)

    if len(model.rules) > ER_MAX_RULES:
        add("error", f"The model has {len(model.rules)} business rules; the most allowed is {ER_MAX_RULES}.", "rules")
    keys = foreign_key_attribute_ids(model)
    for i, rule in enumerate(model.rules):
        path = f"rules[{i}]"
        label = rule.name.strip() or f"rule {i + 1}"
        entity = entity_by_id.get(rule.entityId)
        subject = next((a for a in entity.attributes if a.id == rule.attributeId), None) if entity else None
        if entity is None or subject is None:
            add("error", f"Business rule '{label}' names an attribute that is not in the model.", path, entity=rule.entityId or None)
            continue
        other = None
        if rule.sumOfAttributeIds:
            parts = [next((a for a in entity.attributes if a.id == pid), None) for pid in rule.sumOfAttributeIds]
            if any(part is None for part in parts):
                add("error", f"Business rule '{label}' adds up an attribute that is not in '{entity.name}'.", path, entity=entity.id, attribute=subject.id)
            elif len(set(rule.sumOfAttributeIds)) != len(rule.sumOfAttributeIds):
                add("error", f"Business rule '{label}' lists the same attribute twice in the sum.", path, entity=entity.id, attribute=subject.id)
            elif any(part.id == subject.id for part in parts if part):
                add("error", f"Business rule '{label}' makes '{subject.name}' equal to a sum that includes itself.", path, entity=entity.id, attribute=subject.id)
            elif subject.isPrimaryKey or subject.id in keys or any(part.isPrimaryKey or part.id in keys for part in parts if part):
                add("error", f"Business rule '{label}' involves a key; keys are generated unique and cannot carry a rule.", path, entity=entity.id, attribute=subject.id)
            continue
        if rule.viaRelationship:
            via = next((r for r in model.relationships if r.id == rule.viaRelationship), None)
            ends = relationship_ends(via) if via else None
            if via is None or ends is None or ends[1] != entity.id:
                add("error", f"Business rule '{label}' reaches across a relationship that does not lead from '{entity.name}' to its parent.", path, entity=entity.id)
                continue
            parent = entity_by_id.get(ends[0])
            other = next((a for a in parent.attributes if a.id == rule.otherAttributeId), None) if parent and rule.otherAttributeId else None
            if other is None:
                add("error", f"Business rule '{label}' compares with an attribute that is not in the parent '{parent.name if parent else '?'}'.", path, entity=entity.id)
                continue
        elif rule.otherAttributeId:
            other = next((a for a in entity.attributes if a.id == rule.otherAttributeId), None)
            if other is None:
                add("error", f"Business rule '{label}' compares with an attribute that is not in '{entity.name}'.", path, entity=entity.id)
                continue
        elif rule.value is None or (isinstance(rule.value, str) and not rule.value.strip()):
            add("error", f"Business rule '{label}' has nothing to compare with.", path, entity=entity.id, attribute=subject.id)
            continue
        if subject.isPrimaryKey or subject.id in keys or (other is not None and (other.isPrimaryKey or other.id in keys)):
            add("error", f"Business rule '{label}' involves a key; keys are generated unique and cannot carry a rule.", path, entity=entity.id, attribute=subject.id)
        if rule.op not in RULE_OPS:
            add("error", f"Business rule '{label}' has an operator that is not one of {', '.join(RULE_OPS)}.", path, entity=entity.id)
    return issues


def has_errors(issues: list[ErIssue]) -> bool:
    return any(issue.severity == "error" for issue in issues)
