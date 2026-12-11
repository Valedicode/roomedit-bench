"""Pydantic v2 schemas shared by the whole experiment.

Conventions (see docs/conventions.md): metres; floor plane (x, z); yaw in degrees about +y
(= three.js ``rotation.y``); an object's front is its local +z. Degrees are converted to
radians in exactly one place (the geometry code, not here).

The room occupies x in [0, width], z in [0, depth], origin at the north-west corner (north is
z = 0). Box ``width`` is the extent along local x, ``depth`` the extent along local z.

LLM-facing models (TypedReply, PosePatch and everything they contain) declare every field
without a default (optional values are ``X | None``) so the exported JSON Schema can be used
with ``strict: true`` structured outputs.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


Wall = Literal["north", "south", "east", "west"]
# "oracle" marks replays of a dialogue's reference replies (realisability check), never a model.
# "A+S" is the exploratory repair control (c5/repair.py), outside the 2x2 design.
Condition = Literal["A", "A+C", "B0", "B", "A+S", "oracle"]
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
    "not_near",
    "not_beside",
    "not_in_front_of",
    "not_behind",
    "in_place_of",
]
NEGATION = "not_"  # not_X holds exactly when X does not
NEGATABLE = ("near", "beside", "in_front_of", "behind")
# FeedbackRecord sources from docs/conventions.md.
FeedbackSource = Literal["collision", "bounds", "door_path", "intent", "monotonicity"]
AttemptKind = Literal["initial", "schema_repair", "checker_retry"]
# One main type per dialogue turn (docs/gold-format.md, authoring rule 7). When several apply,
# the first in this order wins: undo > correction > reference > constraint > add, delete, swap
# > simple.
TurnType = Literal[
    "simple", "constraint", "reference", "correction", "undo", "add", "delete", "swap"
]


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
    """One typed edit, an element of a TypedReply. Relation names are in docs/relations.md."""

    op: Op
    obj: str | None
    category: str | None = Field(description="Category of the object to add (add only).")
    relation: Relation | None
    anchor: str | None
    amount: float | None = Field(description="Metres for move/nudge, degrees for rotate.")


MAX_TYPED_ACTIONS = 4


class TypedReply(_Model):
    """A typed reply (conditions B0 and B): 1 to MAX_TYPED_ACTIONS actions, applied in order.

    The count is checked here rather than in the JSON Schema (providers handle minItems and
    maxItems unevenly), so a wrong count is a schema error and gets the schema-repair retry.
    """

    actions: list[TypedAction] = Field(
        description=f"1 to {MAX_TYPED_ACTIONS} actions, applied in order."
    )

    @field_validator("actions")
    @classmethod
    def _count(cls, v: list[TypedAction]) -> list[TypedAction]:
        if not 1 <= len(v) <= MAX_TYPED_ACTIONS:
            raise ValueError(f"give 1 to {MAX_TYPED_ACTIONS} actions, got {len(v)}")
        return v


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
    parsed: TypedReply | PosePatch | None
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
    committed: int | None = Field(
        description="Index of the attempt whose edit became scene_after (the last schema-valid "
                    "one), or null when no attempt was valid and the turn is a no-op."
    )
    scene_after: Scene
    tokens: TokenUsage
    cost: float
    latency: float


class Turn(_Model):
    idx: int
    text: str
    type: TurnType


class Dialogue(_Model):
    """A user dialogue. Gold constraints are deliberately not part of this model."""

    id: str
    room_id: str
    split: str
    turns: list[Turn]


class Task(_Model):
    """A room, its starting scene, one dialogue and the size catalogue for adds.

    Unknown fields are refused, so a task file can never carry gold (that lives in
    tasks/gold/, read only by the evaluator).
    """

    room: Room
    scene: Scene
    dialogue: Dialogue
    catalogue: list[CatalogueEntry] = []


class OracleTurn(_Model):
    turn_idx: int
    reply: TypedReply | PosePatch


class OracleDialogue(_Model):
    """One valid reply per turn, used only to check that a dialogue's gold can be satisfied
    (docs/gold-format.md, section 7). It is not gold, and experiment runs never read it."""

    dialogue_id: str
    turns: list[OracleTurn]


# Models that are exported to JSON Schema / TypeScript for the web viewer.
EXPORTED_MODELS: list[type[BaseModel]] = [
    Room,
    Scene,
    TypedAction,
    TypedReply,
    PosePatch,
    FeedbackRecord,
    TurnLog,
    Dialogue,
    Task,
]
