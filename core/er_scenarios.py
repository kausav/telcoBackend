"""What the ER feature reads from the data-generation scenario catalog: one or several scenarios and journeys, as a briefing.

The briefing is DATA for the LLM (industry, sub-domain, use case, journey, scenario type, the business scenario in words, the entity key and the
kind of data). It is read from the catalog at the moment of the request; nothing about a scenario is written down in the code.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from config.runtime import ER_SCENARIO_BRIEF_MAX_CHARS
from core.er_models import ErScenarioRef

_MAX_LISTED_SCENARIOS = 30


class ErScenarioError(ValueError):
    """The scenarios asked for cannot be used (none chosen, or too many)."""


class ErScenarioNotFound(ErScenarioError):
    """A scenario or journey is not in the catalog."""


@dataclass
class ScenarioBrief:
    refs: list[ErScenarioRef] = field(default_factory=list)
    briefing: str = ""
    note: str = ""                 # a short, human sentence about what was chosen
    industry: str = ""
    journey: str = ""
    scenario_type: str = ""


def _clip(text, limit: int) -> str:
    value = " ".join(str(text or "").split())
    return value if len(value) <= limit else value[: limit - 1].rstrip() + "…"


def _scenario_block(d: dict) -> tuple[ErScenarioRef, str, str]:
    journey, industry = d["journey"], d["industry"]
    lines = [
        f"Industry: {industry['name']}", f"Sub-domain: {d['subDomain']['name']}", f"Use case: {d['useCase']['name']}",
        f"Journey: {journey['name']}" + (f" - {_clip(journey.get('description'), 240)}" if journey.get("description") else ""),
        f"Scenario {d['scenarioId']} ({d['scenarioType']}): {_clip(d.get('businessScenario'), 400)}",
    ]
    if d.get("description"):
        lines.append(f"In plain words: {_clip(d['description'], 400)}")
    lines.append(f"Data is kept as: {', '.join(journey.get('dataTypes') or [])}"
                 + (f"; one entity (customer, account...) is identified by '{journey['entityKey']}'" if journey.get("entityKey") else ""))
    ref = ErScenarioRef(id=d["scenarioId"], label=d["label"], kind="scenario")
    note = f"{industry['name']} / {journey['name']} / {d['scenarioType']}. " + _clip(d.get("description") or d.get("businessScenario"), 300)
    return ref, "\n".join(lines), note


def _journey_block(industry: dict, sub: dict, case: dict, journey: dict, limit: int) -> tuple[ErScenarioRef, str, str]:
    scenarios = journey["scenarios"]
    lines = [
        f"Industry: {industry['name']}", f"Sub-domain: {sub['name']}", f"Use case: {case['name']}",
        f"Journey: {journey['name']}" + (f" - {_clip(journey.get('description'), 240)}" if journey.get("description") else ""),
        f"Data is kept as: {', '.join(journey.get('dataTypes') or [])}" + (f"; one entity is identified by '{journey['entityKey']}'" if journey.get("entityKey") else ""),
        "The data must support ALL of these scenarios of the journey:",
    ]
    used = sum(len(l) + 1 for l in lines)
    listed = 0
    for s in scenarios[:_MAX_LISTED_SCENARIOS]:
        line = f"- {s['scenarioId']} ({s['scenarioType']}): {_clip(s.get('businessScenario') or s.get('description'), 200)}"
        if listed and used + len(line) + 60 > limit:                    # keep room for the "and N more" line
            break
        lines.append(line)
        used += len(line) + 1
        listed += 1
    if len(scenarios) > listed:
        lines.append(f"- ... and {len(scenarios) - listed} more of the same journey")
    ref = ErScenarioRef(id=journey["id"], label=f"All {len(scenarios)} scenarios of {journey['name']}", kind="journey")
    kinds = ", ".join(s["scenarioType"] for s in scenarios[:8])
    return ref, "\n".join(lines), f"{industry['name']} / {journey['name']}: covers {kinds}."


def resolve(scenario_ids: list[str] | None = None, journey_ids: list[str] | None = None) -> ScenarioBrief:
    """Read the chosen scenarios and journeys from the catalog. Raises ``ErScenarioNotFound`` when one is not there."""
    from core import catalog_store

    scenario_ids = list(dict.fromkeys(i.strip() for i in (scenario_ids or []) if i and i.strip()))
    journey_ids = list(dict.fromkeys(i.strip() for i in (journey_ids or []) if i and i.strip()))
    if not scenario_ids and not journey_ids:
        raise ErScenarioError("Choose a scenario or a journey.")
    refs: list[ErScenarioRef] = []
    blocks: list[str] = []
    notes: list[str] = []
    industry = journey_name = scenario_type = ""
    try:
        for sid in scenario_ids:
            ref, text, note = _scenario_block(catalog_store.scenario_detail(sid))
            refs.append(ref); blocks.append(text); notes.append(note)
            detail = catalog_store.scenario_detail(sid)
            industry, journey_name, scenario_type = industry or detail["industry"]["name"], journey_name or detail["journey"]["name"], scenario_type or detail["scenarioType"]
        if journey_ids:
            per_block = max(1500, ER_SCENARIO_BRIEF_MAX_CHARS // max(1, len(scenario_ids) + len(journey_ids)))
            wanted = set(journey_ids)
            found: set[str] = set()
            for ind in catalog_store.tree()["industries"]:
                for sub in ind["subDomains"]:
                    for case in sub["useCases"]:
                        for journey in case["journeys"]:
                            if journey["id"] in wanted:
                                ref, text, note = _journey_block(ind, sub, case, journey, per_block)
                                refs.append(ref); blocks.append(text); notes.append(note); found.add(journey["id"])
                                industry, journey_name, scenario_type = industry or ind["name"], journey_name or journey["name"], scenario_type or "All scenarios"
            missing = [j for j in journey_ids if j not in found]
            if missing:
                raise ErScenarioNotFound(f"journey '{missing[0]}' is not in the catalog")
    except LookupError as exc:                                                 # catalog_store.CatalogNotFound
        raise ErScenarioNotFound(str(exc)) from exc
    if len(blocks) == 1:
        briefing = blocks[0]
    else:
        briefing = "\n\n".join(f"--- Scenario set {i} of {len(blocks)} ---\n{b}" for i, b in enumerate(blocks, start=1))
        briefing = "ONE model must serve ALL of the following.\n" + briefing
    if len(briefing) > ER_SCENARIO_BRIEF_MAX_CHARS:
        briefing = briefing[: ER_SCENARIO_BRIEF_MAX_CHARS - 1].rstrip() + "…"
    return ScenarioBrief(refs=refs, briefing=briefing, note=" ".join(notes)[:600], industry=industry, journey=journey_name, scenario_type=scenario_type)
