"""What uploaded rows show about their own columns, and which columns point at which.

Two uses, both read-only and deterministic (no LLM):

  * ``profile_sources`` summarises every column of a CSV file or JSON collection: how often it is empty, how varied it is, its range, and for a
    low-variety column its most frequent values. A column that looks sensitive (an e-mail, phone, card or national id, a name, an address, a date
    of birth, a secret) keeps NO values and no range: only how often it was empty and how varied it was. Generated data then follows the
    shape of the input without carrying any of its personal values.
  * ``discover_links`` finds foreign keys the input does not declare: a column whose values are all found in another table's unique column,
    with a name that says so (``orders.customer_id`` against ``customers.customer_id``). Only strong evidence counts.
"""
from __future__ import annotations

import csv
import io
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from config.runtime import ER_PROFILE_MAX_ROWS, ER_PROFILE_MAX_VALUES
from core.er_models import ErAttributeProfile, ErModel, ErValueShare, slug

_NULLS = {"", "null", "none", "nan", "n/a", "na", "nil", "-"}
_SET_CAP = 50_000                                   # distinct values remembered per column, for the containment test

_SENSITIVE_TOKENS = frozenset({
    "email", "mail", "phone", "mobile", "msisdn", "tel", "ssn", "aadhaar", "aadhar", "pan", "passport", "dob", "birth", "birthday", "surname",
    "firstname", "lastname", "fullname", "givenname", "forename", "address", "street", "zip", "postal", "pincode", "postcode", "iban", "cvv", "pin",
    "password", "passwd", "secret", "token", "licence", "license", "taxid", "imei", "imsi", "swift", "ip", "latitude", "longitude",
})
_SENSITIVE_JOINED = ("accountnumber", "cardnumber", "creditcard", "debitcard", "nationalid", "socialsecurity", "dateofbirth", "bankaccount", "emailaddress", "phonenumber")
_PERSON_WORDS = ("customer", "user", "person", "employee", "patient", "member", "subscriber", "client", "contact", "student", "applicant", "guest", "staff", "holder", "owner")
_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$")
_PHONE = re.compile(r"^\+\d[\d\s().-]{7,17}\d$")
_SSN = re.compile(r"^\d{3}-\d{2}-\d{4}$|^\d{4}\s\d{4}\s\d{4}$")
_GENERIC = frozenset({"id", "code", "key", "name", "number", "no", "type", "status", "value", "description", "date"})


def _tokens(name: str) -> list[str]:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
    return [t for t in re.split(r"[^A-Za-z0-9]+", spaced.lower()) if t]


def _stem(name: str) -> str:
    base = re.sub(r"\.[A-Za-z0-9]{1,5}$", "", (name or "").strip().split("/")[-1].split("\\")[-1])
    return re.sub(r"[^A-Za-z0-9_]+", "_", base).strip("_") or "table"


def _singular(word: str) -> str:
    return word[:-3] + "y" if word.endswith("ies") and len(word) > 4 else word[:-1] if word.endswith("s") and not word.endswith("ss") and len(word) > 3 else word


def _luhn(digits: str) -> bool:
    total, flip = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if flip:
            d = d * 2 - 9 if d * 2 > 9 else d * 2
        total, flip = total + d, not flip
    return total % 10 == 0


def looks_sensitive(table: str, column: str, values: list[str]) -> bool:
    """By the column's name first, then by what its values look like."""
    tokens = _tokens(column)
    joined = "".join(tokens)
    if any(t in _SENSITIVE_TOKENS for t in tokens) or any(j in joined for j in _SENSITIVE_JOINED):
        return True
    if tokens and tokens[-1] == "name" and (len(tokens) > 1 and tokens[-2] in ("first", "last", "full", "middle", "given", "family", "maiden") or
                                            len(tokens) == 1 and any(p in slug(table) for p in _PERSON_WORDS)):
        return True
    sample = [v for v in values[:200] if v]
    if len(sample) >= 3:
        def share(test) -> float:
            return sum(1 for v in sample if test(v)) / len(sample)
        if share(lambda v: bool(_EMAIL.match(v))) >= 0.5 or share(lambda v: bool(_SSN.match(v))) >= 0.5 or share(lambda v: bool(_PHONE.match(v))) >= 0.5:
            return True
        if share(lambda v: v.replace(" ", "").replace("-", "").isdigit() and 13 <= len(v.replace(" ", "").replace("-", "")) <= 19 and _luhn(v.replace(" ", "").replace("-", ""))) >= 0.5:
            return True
    return False


@dataclass
class ColumnStats:
    name: str
    rows: int = 0
    nulls: int = 0
    distinct: int = 0
    numeric: bool = False
    low: float | None = None
    high: float | None = None
    sensitive: bool = False
    counts: Counter = field(default_factory=Counter)        # value -> how many, only kept while the column stays low-variety
    seen: set = field(default_factory=set)                  # distinct values (as text), capped
    capped: bool = False

    @property
    def present(self) -> int:
        return self.rows - self.nulls

    @property
    def unique(self) -> bool:
        return self.present > 0 and not self.capped and self.distinct == self.present


@dataclass
class TableStats:
    source: str
    table: str
    rows: int
    columns: dict[str, ColumnStats]


def _build(source: str, table: str, header: list[str], rows: list[list[Any]]) -> TableStats:
    columns: dict[str, ColumnStats] = {}
    for position, name in enumerate(header):
        if not name:
            continue
        stats = ColumnStats(name=name, rows=len(rows))
        texts: list[str] = []
        numbers: list[float] = []
        for row in rows:
            raw = row[position] if position < len(row) else None
            text = "" if raw is None else str(raw).strip()
            if text.lower() in _NULLS:
                stats.nulls += 1
                continue
            texts.append(text)
            if len(stats.seen) < _SET_CAP:
                stats.seen.add(text)
            else:
                stats.capped = True
        stats.distinct = len(set(texts)) if not stats.capped else len(stats.seen)
        stats.numeric = bool(texts) and all(_is_number(t) for t in texts) and not any(len(t) > 1 and t.startswith("0") and "." not in t for t in texts)
        if stats.numeric:
            numbers = [float(t) for t in texts]
            stats.low, stats.high = min(numbers), max(numbers)
        stats.sensitive = looks_sensitive(table, name, texts)
        if not stats.sensitive and texts and stats.distinct <= ER_PROFILE_MAX_VALUES and stats.distinct < max(2, int(len(texts) * 0.8)):
            stats.counts = Counter(texts)
        columns[name] = stats
    return TableStats(source=source, table=table, rows=len(rows), columns=columns)


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return text.lower() not in ("nan", "inf", "-inf", "infinity", "-infinity")


def _profile_csv(name: str, text: str) -> list[TableStats]:
    body = text.lstrip("﻿")
    try:
        delimiter = csv.Sniffer().sniff(body[:4096], delimiters=",;\t|").delimiter
    except csv.Error:
        delimiter = ","
    header: list[str] | None = None
    rows: list[list[Any]] = []
    for raw in csv.reader(io.StringIO(body, newline=""), delimiter=delimiter):
        if not any(c.strip() for c in raw):
            continue
        if header is None:
            header = [c.strip() for c in raw]
            continue
        rows.append(raw)
        if len(rows) >= ER_PROFILE_MAX_ROWS:
            break
    return [_build(name, _stem(name), header, rows)] if header and rows else []


def _profile_json(name: str, text: str) -> list[TableStats]:
    data = json.loads(text.lstrip("﻿"))
    collections: list[tuple[str, list]] = []
    if isinstance(data, list):
        collections.append((_stem(name), data))
    elif isinstance(data, dict):
        collections += [(k, v) for k, v in data.items() if isinstance(v, list)]
    tables: list[TableStats] = []
    for label, items in collections:
        objects = [i for i in items[:ER_PROFILE_MAX_ROWS] if isinstance(i, dict)]
        if len(objects) < 2:
            continue
        header: list[str] = []
        for obj in objects:
            for key, value in obj.items():
                if key not in header and not isinstance(value, (dict, list)):
                    header.append(key)
        rows = [[None if isinstance(o.get(h), (dict, list)) else o.get(h) for h in header] for o in objects]
        tables.append(_build(name, _stem(label) if label != _stem(name) else label, header, rows))
    return tables


def profile_sources(input_type: str | None, sources: list[tuple[str, str]]) -> list[TableStats]:
    """Profile what can be profiled (CSV files and flat JSON collections). Never raises: a source that cannot be read is skipped."""
    if input_type not in ("csv", "json"):
        return []
    out: list[TableStats] = []
    for name, text in sources:
        try:
            out += _profile_csv(name, text) if input_type == "csv" else _profile_json(name, text)
        except (ValueError, csv.Error, UnicodeError):
            continue
    return out


# ----------------------------------------------------------------------------------------------------------------------------------
# Giving the profile to the model
# ----------------------------------------------------------------------------------------------------------------------------------

def _share_values(stats: ColumnStats) -> list[ErValueShare]:
    out = []
    for text, count in stats.counts.most_common(ER_PROFILE_MAX_VALUES):
        if stats.numeric:
            number = float(text)
            value: Any = int(number) if number == int(number) and "." not in text else number
        else:
            value = text[:60]
        out.append(ErValueShare(value=value, weight=float(count)))
    return out


def attach_profiles(model: ErModel, tables: list[TableStats]) -> int:
    """Set ``profile`` on every attribute whose entity and column match a profiled table. Returns how many attributes got one."""
    from core.er_declared import find_entity

    attached = 0
    for table in tables:
        entity = find_entity(model, table.table)
        if entity is None:
            continue
        by_name = {slug(n): s for n, s in table.columns.items()}
        for attribute in entity.attributes:
            stats = by_name.get(slug(attribute.name))
            if stats is None or stats.present == 0:
                continue
            key_like = attribute.isPrimaryKey or attribute.isUnique or stats.unique
            attribute.profile = ErAttributeProfile(
                rows=table.rows, distinct=stats.distinct, nullRate=round(stats.nulls / stats.rows, 4) if stats.rows else None,
                min=None if stats.sensitive or stats.low is None else stats.low, max=None if stats.sensitive or stats.high is None else stats.high,
                values=[] if stats.sensitive or key_like else _share_values(stats), sensitive=stats.sensitive,
            )
            attached += 1
    return attached


# ----------------------------------------------------------------------------------------------------------------------------------
# Foreign keys nobody declared
# ----------------------------------------------------------------------------------------------------------------------------------

@dataclass
class DiscoveredLink:
    parent: str
    parent_col: str
    child: str
    child_col: str
    cardinality: str
    matched: int

    def text(self) -> str:
        return f"{self.child}.{self.child_col} -> {self.parent}.{self.parent_col}"


def _name_says_so(child_col: str, parent_table: str, parent_col: str) -> bool:
    c, p, table = slug(child_col), slug(parent_col), _singular(slug(parent_table))
    if c == p and p not in _GENERIC and p.endswith(("id", "code", "key", "no", "number")):               # the same identifier-like name on both sides
        return True
    return bool(table) and table in c and c.endswith(("id", "code", "key", "no", "number", p))


def discover_links(tables: list[TableStats]) -> list[DiscoveredLink]:
    """Columns whose values all appear in another table's unique column, under a name that says they point there."""
    found: list[DiscoveredLink] = []
    for parent in tables:
        for pcol in parent.columns.values():
            if not pcol.unique or pcol.present < 2 or pcol.sensitive:
                continue
            for child in tables:
                for ccol in child.columns.values():
                    if child is parent and ccol.name == pcol.name:
                        continue
                    if ccol.present < 3 or ccol.distinct < 2 or ccol.capped or ccol.numeric != pcol.numeric:
                        continue
                    if not _name_says_so(ccol.name, parent.table, pcol.name):
                        continue
                    if not ccol.seen <= pcol.seen:
                        continue
                    found.append(DiscoveredLink(parent.table, pcol.name, child.table, ccol.name, "one_to_one" if ccol.unique else "one_to_many", ccol.present))
    seen: set[tuple[str, str]] = set()
    unique: list[DiscoveredLink] = []
    for link in found:
        key = (slug(link.child), slug(link.child_col))
        if key not in seen:                                                  # a child column points at one parent: the first strong match
            seen.add(key)
            unique.append(link)
    return unique
