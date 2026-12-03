"""Controlled experiments that show whether the generator really honours the ER model's relationships and constraints.

A generator can claim "relationship aware" and still produce counts that drift at random (one customer with no subscriptions, another with seven). The
way to tell is to ask for something exact and count what comes back, independently of the generator's own report. ``run_selfcheck`` does that on small
built-in models (named Account, Contract, Device and Event, because the point is the shape of the links, not an industry):

  exact children       100 parents, exactly 2 children each  ->  200 children, every parent has exactly 2
  hierarchy            1-3 children, exactly 1 grandchild each, 10-20 great-grandchildren each  ->  counts inside the ranges that follow, no orphans
  depends on parent    children per parent differ by a parent attribute (one group gets 1, another 2-4)
  date order           a child's date lies inside its parent's lifetime (a rule across a relationship)
  derived total        a total equals the sum of its parts in every row
  repeatable           the same seed gives the same rows

Nothing here calls the LLM or touches a database; it runs in well under a second and returns what it expected and what it found for each experiment.
"""
from __future__ import annotations

import time
from collections import Counter
from typing import Any

from pydantic import BaseModel, Field

from core.er_datagen import ErChoice, ErDataRequest, ErDataResponse, ErFieldRule, generate_data
from core.er_models import ErModel


class ErSelfCheckItem(BaseModel):
    id: str
    name: str
    expected: str
    found: str
    ok: bool


class ErSelfCheckResponse(BaseModel):
    ok: bool
    checks: list[ErSelfCheckItem]
    elapsedMs: float = Field(..., description="How long the experiments took")


def _attr(attr_id: str, name: str, data_type: str = "string", *, pk: bool = False, nullable: bool = True) -> dict[str, Any]:
    return {"id": attr_id, "name": name, "dataType": data_type, "isPrimaryKey": pk, "isNullable": nullable and not pk}


def _model(first_link: dict[str, Any], *, deeper: bool = False, rules: list[dict[str, Any]] | None = None) -> ErModel:
    entities = [
        {"id": "acc", "name": "Account", "attributes": [_attr("acc_id", "account_id", "integer", pk=True), _attr("acc_kind", "account_kind")]},
        {"id": "con", "name": "Contract", "attributes": [_attr("con_id", "contract_id", "integer", pk=True), _attr("con_acc", "account_id", "integer", nullable=False),
                                                         _attr("con_start", "start_date", "date"), _attr("con_end", "end_date", "date")]},
        {"id": "dev", "name": "Device", "attributes": [_attr("dev_id", "device_id", "integer", pk=True), _attr("dev_con", "contract_id", "integer", nullable=False),
                                                     _attr("dev_on", "activated_on", "date")]},
    ]
    relationships = [
        {"id": "r_acc_con", "name": "Account has Contracts", "fromEntity": "acc", "toEntity": "con", "fromAttribute": "acc_id", "toAttribute": "con_acc",
         "cardinality": "one_to_many", **first_link},
        {"id": "r_con_dev", "name": "Contract has Devices", "fromEntity": "con", "toEntity": "dev", "fromAttribute": "con_id", "toAttribute": "dev_con",
         "cardinality": "one_to_many", **({"minChildren": 1, "maxChildren": 1} if deeper else {})},
    ]
    if deeper:
        entities.append({"id": "evt", "name": "Event", "attributes": [_attr("evt_id", "event_id", "integer", pk=True), _attr("evt_dev", "device_id", "integer", nullable=False)]})
        relationships.append({"id": "r_dev_evt", "name": "Device has Events", "fromEntity": "dev", "toEntity": "evt", "fromAttribute": "dev_id", "toAttribute": "evt_dev",
                              "cardinality": "one_to_many", "minChildren": 10, "maxChildren": 20})
    return ErModel.model_validate({"name": "self-check", "entities": entities, "relationships": relationships, "rules": rules or []})


def _per_parent(result: ErDataResponse, child: str, column: str) -> Counter[Any]:
    table = next(t for t in result.tables if t.entityName == child)
    return Counter(r[column] for r in table.rows)


def _rows(result: ErDataResponse, name: str) -> list[dict[str, Any]]:
    return next(t for t in result.tables if t.entityName == name).rows


def _exact_children() -> ErSelfCheckItem:
    result = generate_data(ErDataRequest(model=_model({"minChildren": 2, "maxChildren": 2}), rowCounts={"acc": 100}, seed=1))
    counts = _per_parent(result, "Contract", "account_id")
    parents = len(_rows(result, "Account"))
    spread = sorted(Counter(counts.values()).items())
    contracts = len(_rows(result, "Contract"))
    ok = parents == 100 and contracts == 200 and len(counts) == 100 and set(counts.values()) == {2} and result.report is not None and result.report.ok
    return ErSelfCheckItem(id="exact-children", name="100 accounts, exactly 2 contracts each", expected="100 accounts, 200 contracts, every account has exactly 2",
                           found=f"{parents} accounts, {contracts} contracts; contracts per account {spread}", ok=ok)


def _hierarchy() -> ErSelfCheckItem:
    result = generate_data(ErDataRequest(model=_model({"minChildren": 1, "maxChildren": 3}, deeper=True), rowCounts={"acc": 50}, seed=2))
    contracts, devices, events = (len(_rows(result, n)) for n in ("Contract", "Device", "Event"))
    per_device = _per_parent(result, "Event", "device_id")
    contract_ids = {r["contract_id"] for r in _rows(result, "Contract")}
    device_ids = {r["device_id"] for r in _rows(result, "Device")}
    orphans = (sum(1 for r in _rows(result, "Device") if r["contract_id"] not in contract_ids)
               + sum(1 for r in _rows(result, "Event") if r["device_id"] not in device_ids))
    inside = (50 <= contracts <= 150 and devices == contracts and 10 * devices <= events <= 20 * devices
              and len(per_device) == devices and all(10 <= c <= 20 for c in per_device.values()))
    return ErSelfCheckItem(
        id="hierarchy", name="50 accounts, 1-3 contracts each, 1 device per contract, 10-20 events per device",
        expected="contracts 50-150, devices = contracts, events 10-20 per device, no orphans anywhere",
        found=f"{contracts} contracts, {devices} devices, {events} events; {orphans} orphans", ok=inside and orphans == 0 and result.report is not None and result.report.ok)


def _depends_on_parent() -> ErSelfCheckItem:
    link = {"minChildren": 1, "maxChildren": 1, "fanOutBy": "acc_kind", "fanOutGroups": [
        {"value": "single", "minChildren": 1, "maxChildren": 1}, {"value": "family", "minChildren": 2, "maxChildren": 4}]}
    kind_rule = ErFieldRule(entityId="acc", attributeId="acc_kind", kind="choice", choices=[ErChoice(value="single", weight=7), ErChoice(value="family", weight=3)])
    result = generate_data(ErDataRequest(model=_model(link), rowCounts={"acc": 200}, seed=3, rules=[kind_rule]))
    counts = _per_parent(result, "Contract", "account_id")
    by_kind: dict[str, list[int]] = {"single": [], "family": []}
    for r in _rows(result, "Account"):
        by_kind[r["account_kind"]].append(counts.get(r["account_id"], 0))
    ok = (all(c == 1 for c in by_kind["single"]) and all(2 <= c <= 4 for c in by_kind["family"]) and by_kind["single"] and by_kind["family"]
          and result.report is not None and result.report.ok)
    found = ", ".join(f"{k}: {len(v)} accounts, {min(v)}-{max(v)} contracts" for k, v in by_kind.items() if v)
    return ErSelfCheckItem(id="depends-on-parent", name="Contracts per account depend on the account's kind", expected="single: exactly 1 each; family: 2 to 4 each", found=found, ok=bool(ok))


def _date_order() -> ErSelfCheckItem:
    rules = [
        {"id": "rule_after_start", "name": "Device is activated on or after its contract starts", "entityId": "dev", "attributeId": "dev_on", "op": ">=",
         "otherAttributeId": "con_start", "viaRelationship": "r_con_dev"},
        {"id": "rule_before_end", "name": "Device is activated on or before its contract ends", "entityId": "dev", "attributeId": "dev_on", "op": "<=",
         "otherAttributeId": "con_end", "viaRelationship": "r_con_dev"},
    ]
    model = _model({"minChildren": 1, "maxChildren": 3}, deeper=True, rules=rules)
    result = generate_data(ErDataRequest(model=model, rowCounts={"acc": 80}, seed=4))
    contracts = {r["contract_id"]: r for r in _rows(result, "Contract")}
    devices = _rows(result, "Device")
    outside = sum(1 for d in devices if not (contracts[d["contract_id"]]["start_date"] <= d["activated_on"] <= contracts[d["contract_id"]]["end_date"]))
    ok = outside == 0 and len(devices) > 0 and result.report is not None and result.report.ok
    return ErSelfCheckItem(id="date-order", name="A device's date lies inside its contract's start and end", expected="0 devices outside their contract's dates",
                           found=f"{outside} of {len(devices)} devices outside", ok=ok)


def _derived_total() -> ErSelfCheckItem:
    model = ErModel.model_validate({
        "name": "self-check totals",
        "entities": [{"id": "inv", "name": "Invoice", "attributes": [_attr("inv_id", "invoice_id", "integer", pk=True), _attr("inv_base", "base_amount", "decimal"),
                                                                     _attr("inv_extra", "extra_amount", "decimal"), _attr("inv_tax", "tax_amount", "decimal"), _attr("inv_total", "total_amount", "decimal")]}],
        "rules": [{"id": "rule_total", "name": "Total is base + extra + tax", "entityId": "inv", "attributeId": "inv_total", "op": "=",
                   "sumOfAttributeIds": ["inv_base", "inv_extra", "inv_tax"]}],
    })
    result = generate_data(ErDataRequest(model=model, rowCounts={"inv": 150}, seed=6, nullRate=0.05))
    rows = _rows(result, "Invoice")
    wrong = 0
    for r in rows:
        parts = [r[k] for k in ("base_amount", "extra_amount", "tax_amount")]
        if r["total_amount"] is not None and any(p is not None for p in parts) and abs(r["total_amount"] - sum(p or 0 for p in parts)) > 0.005:
            wrong += 1
    return ErSelfCheckItem(id="derived-total", name="A total equals the sum of its parts", expected="0 invoices where total differs from base + extra + tax",
                           found=f"{wrong} of {len(rows)} invoices differ", ok=wrong == 0 and result.report is not None and result.report.ok)


def _repeatable() -> ErSelfCheckItem:
    request = ErDataRequest(model=_model({"minChildren": 1, "maxChildren": 3}), rowCounts={"acc": 40}, seed=5, asOf="2026-01-01T00:00:00Z")
    first, second = generate_data(request), generate_data(request)
    same = [t.rows for t in first.tables] == [t.rows for t in second.tables]
    return ErSelfCheckItem(id="repeatable", name="The same seed gives the same rows", expected="identical rows on a second run", found="identical" if same else "different", ok=same)


def run_selfcheck() -> ErSelfCheckResponse:
    started = time.perf_counter()
    checks: list[ErSelfCheckItem] = []
    for experiment in (_exact_children, _hierarchy, _depends_on_parent, _date_order, _derived_total, _repeatable):
        try:
            checks.append(experiment())
        except Exception as exc:                                                  # noqa: BLE001 - a crashed experiment is a failed one, with the reason
            checks.append(ErSelfCheckItem(id=experiment.__name__.strip("_").replace("_", "-"), name=experiment.__name__.strip("_").replace("_", " "),
                                          expected="the experiment runs", found=f"it raised {type(exc).__name__}", ok=False))
    return ErSelfCheckResponse(ok=all(c.ok for c in checks), checks=checks, elapsedMs=round((time.perf_counter() - started) * 1000, 1))
