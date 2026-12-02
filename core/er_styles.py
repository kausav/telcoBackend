"""The modelling styles the ER feature knows, and which of them can be used today.

Only ``er`` (a classic entity-relationship model: entities, attributes, relationships) is implemented. ``snowflake`` is registered so
the UI can show it and the API can answer clearly, but it is marked unavailable: nothing is generated for it yet. When it is built, it
needs three things and nothing else changes:
  1. ``available=True`` here, with its ``guidance`` (how the model should be drawn: a fact entity with measures, dimension entities,
     dimensions split into sub-dimensions);
  2. ``ErEntity.kind`` ('fact' / 'dimension') filled by the drafting prompt and checked in ``validate_model``;
  3. data generation reading ``kind`` (dimensions first, then the fact rows that point at them), which the foreign-key order already gives.
"""
from __future__ import annotations

from dataclasses import dataclass

DEFAULT_STYLE = "er"


class ErStyleUnavailable(ValueError):
    """The style is unknown, or known but not built yet (the message is safe to show)."""


@dataclass(frozen=True)
class ModelStyle:
    id: str
    label: str
    description: str
    available: bool
    guidance: str = ""            # added to the drafting prompt for this style


STYLES: dict[str, ModelStyle] = {
    "er": ModelStyle(
        id="er", label="Entity-relationship",
        description="Entities with attributes, joined by relationships with a cardinality. A good fit for source-system data and most inputs.",
        available=True,
        guidance="Draw a plain entity-relationship model: one entity per real-world thing, relationships between them, no fact or dimension roles.",
    ),
    "snowflake": ModelStyle(
        id="snowflake", label="Snowflake (dimensional)",
        description="A fact entity of measurable events surrounded by dimensions that are split into sub-dimensions. For analytic data with many levels.",
        available=False,
    ),
}


def list_styles() -> list[ModelStyle]:
    return list(STYLES.values())


def get_style(style_id: str | None) -> ModelStyle:
    """The style to draft with. Raises ``ErStyleUnavailable`` for an unknown style or one that is not built yet."""
    key = (style_id or DEFAULT_STYLE).strip().lower()
    style = STYLES.get(key)
    if style is None:
        raise ErStyleUnavailable(f"'{style_id}' is not a model style. Choose one of: {', '.join(STYLES)}.")
    if not style.available:
        raise ErStyleUnavailable(f"The {style.label} style is not available yet. Use '{DEFAULT_STYLE}' for now.")
    return style
