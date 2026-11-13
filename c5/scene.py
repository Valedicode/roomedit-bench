"""Pydantic v2 schemas shared by the whole experiment.

Conventions (see docs/conventions.md): metres; floor plane (x, z); yaw in degrees about +y
(= three.js ``rotation.y``); an object's front is its local +z. Degrees are converted to
radians in exactly one place (the geometry code, not here).

ASSUMPTION to confirm: the room occupies x in [0, width], z in [0, depth] (origin at a corner).
Box ``width`` is the extent along local x, ``depth`` the extent along local z.

LLM-facing models (TypedAction, PosePatch and everything they contain) declare every field
without a default (optional values are ``X | None``) so the exported JSON Schema can be used
with ``strict: true`` structured outputs.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


Wall = Literal["north", "south", "east", "west"]
Condition = Literal["A", "A+C", "B0", "B"]
Op = Literal["move", "rotate", "add", "delete", "swap", "undo", "nudge"]
Status = Literal["satisfied", "unsatisfied", "unknown"]
# Closed vocabulary from docs/relations.md.
Relation = Literal[
    "near",
    "beside",
    "left_of",
    "right_of",
    "in_front_of",
    "behind",
    "facing",
    "against_wall",
    "away_from",
    "toward",
]
# FeedbackRecord sources from docs/conventions.md.
FeedbackSource = Literal["collision", "bounds", "door_path", "intent", "monotonicity"]
AttemptKind = Literal["initial", "schema_repair", "checker_retry"]


class Door(_Model):
    id: str
    wall: Wall
    offset: float = Field(description="Centre of the door along its wall, in metres.")
    width: float = Field(gt=0)


class Room(_Model):
    id: str
    width: float = Field(gt=0, description="Extent along x, metres.")
    depth: float = Field(gt=0, description="Extent along z, metres.")
    doors: list[Door]


class Box(_Model):
    id: str
    category: str
    x: float
    z: float
    yaw_deg: float
    width: float = Field(gt=0)
    depth: float = Field(gt=0)


class Scene(_Model):
    room_id: str
    objects: list[Box]
    version: int = Field(ge=0)

    @model_validator(mode="after")
    def _unique_ids(self) -> Scene:
        ids = [o.id for o in self.objects]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate object ids in scene")
        return self


class TypedAction(_Model):
    """One typed edit (conditions B0 and B). Relation names are defined in docs/relations.md."""

    op: Op
    obj: str | None
    category: str | None = Field(description="Category of the object to add (add only).")
    relation: Relation | None
    anchor: str | None
    amount: float | None = Field(description="Metres for move/nudge, degrees for rotate.")


class CatalogueEntry(_Model):
    """Footprint of a category, used when a typed ``add`` places a new object."""

    category: str
    width: float = Field(gt=0)
    depth: float = Field(gt=0)


class RelationClaim(_Model):
    """A relation the model says its edit establishes (declared intent)."""

    subject: str
    relation: Relation
    anchor: str | None


class PoseUpdate(_Model):
    id: str
    x: float | None
    z: float | None
    yaw_deg: float | None


class PosePatch(_Model):
    """Direct pose edit (conditions A and A+C). ``intent`` is checked but never executed."""

    updates: list[PoseUpdate]
    adds: list[Box]
    deletes: list[str]
    intent: list[RelationClaim]


class FeedbackRecord(_Model):
    status: Status
    source: FeedbackSource
    matched_ids: list[str]
    failure_mode: str | None
    repair_hint: str | None


class TokenUsage(_Model):
    prompt: int = 0
    completion: int = 0


class Attempt(_Model):
    kind: AttemptKind
    raw: str
    parsed: TypedAction | PosePatch | None
    schema_valid: bool
    feedback: list[FeedbackRecord]
    tokens: TokenUsage
    cost: float
    latency: float


class TurnLog(_Model):
    dialogue_id: str
    turn_idx: int
    condition: Condition
    model: str
    seed: int
    attempts: list[Attempt]
    scene_after: Scene
    tokens: TokenUsage
    cost: float
    latency: float


class Turn(_Model):
    idx: int
    text: str
    type: str


class Dialogue(_Model):
    """A user dialogue. Gold constraints are deliberately not part of this model."""

    id: str
    room_id: str
    split: str
    turns: list[Turn]


# Models that are exported to JSON Schema / TypeScript for the web viewer.
EXPORTED_MODELS: list[type[BaseModel]] = [
    Room,
    Scene,
    TypedAction,
    PosePatch,
    FeedbackRecord,
    TurnLog,
    Dialogue,
]
