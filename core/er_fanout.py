"""How many child rows each parent row gets: the "children per parent" setting of a relationship.

Without it the generator spreads a child table's rows over its parents unevenly (a few parents get many, most get few), which is
realistic but not controllable. With ``minChildren`` / ``maxChildren`` on a relationship every parent gets a number inside that band, and
with ``fanOutBy`` + ``fanOutGroups`` the band depends on a parent attribute ("prepaid: 1, postpaid: 2 to 4").

This module only decides the numbers (``plan_children``) and answers "what band applies to this parent row" (``band_for``), which the data
report uses to check the output. It knows no industry, entity or column: it reads the relationship it is given.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from core.er_models import ErAttribute, ErIssue, ErModel


@dataclass
class FanOut:
    """The children-per-parent setting of one link. ``link`` is a ``core.er_datagen.Link`` (parent, child, relationship, key attributes)."""
    link: Any
    default: tuple[int, int]                              # (fewest, most) for a parent that no group matches
    by: ErAttribute | None = None                         # the parent attribute that decides the group
    groups: dict[str, tuple[int, int]] = field(default_factory=dict)
    explicit_default: bool = False                        # False when only groups were given: an unmatched parent then gets exactly one child


def plan_fanouts(model: ErModel, links: list[Any]) -> tuple[dict[str, FanOut], list[ErIssue]]:
    """The links that carry a children-per-parent setting, by child entity id (a child has at most one driving link)."""
    drivers: dict[str, FanOut] = {}
    issues: list[ErIssue] = []
    for link in links:
        rel = link.relationship
        has_band = rel.minChildren is not None and rel.maxChildren is not None
        has_groups = bool(rel.fanOutBy and rel.fanOutGroups)
        if not has_band and not has_groups:
            continue
        label = rel.name or rel.id
        if rel.cardinality not in ("one_to_many", "many_to_one"):
            continue
        if link.parent.id == link.child.id:
            issues.append(ErIssue(severity="warning", message=f"'{label}' links '{link.child.name}' to itself, so its children-per-parent setting is ignored.", relationshipId=rel.id))
            continue
        if link.child.id in drivers:
            first = drivers[link.child.id].link.relationship
            issues.append(ErIssue(severity="warning", message=f"'{link.child.name}' is the child of more than one relationship with a children-per-parent setting; only '{first.name or first.id}' is used.", relationshipId=rel.id))
            continue
        by = next((a for a in link.parent.attributes if a.id == rel.fanOutBy), None) if has_groups else None
        groups: dict[str, tuple[int, int]] = {}
        if by is not None:
            for group in rel.fanOutGroups:
                key = str(group.value)
                if key not in groups:
                    groups[key] = (group.minChildren, max(group.minChildren, group.maxChildren))
        default = (rel.minChildren, max(rel.minChildren, rel.maxChildren)) if has_band else (1, 1)
        drivers[link.child.id] = FanOut(link=link, default=default, by=by, groups=groups, explicit_default=has_band)
    return drivers, issues


def band_for(driver: FanOut, parent_row: dict[str, Any]) -> tuple[int, int]:
    """(fewest, most) children for this parent row: its group's band when its value matches one, else the relationship's own."""
    if driver.by is not None and driver.groups:
        value = parent_row.get(driver.by.name)
        if value is not None:
            found = driver.groups.get(str(value))
            if found is not None:
                return found
    return driver.default


def plan_children(driver: FanOut, parent_rows: list[dict[str, Any]], seed: int) -> list[tuple[dict[str, Any], int]]:
    """(parent row, how many children it gets), one entry per parent, drawn evenly from its band. The same seed gives the same numbers."""
    rng = random.Random(f"{seed}|{driver.link.relationship.id}|fanout")
    plan: list[tuple[dict[str, Any], int]] = []
    for row in parent_rows:
        low, high = band_for(driver, row)
        plan.append((row, rng.randint(low, high)))
    return plan
