"""Shared geometry helpers for drafting test dialogues (scratch tooling, not part of the repo).

Every check goes through c5.evaluate, the module that scores the runs, so a drafted turn is
feasible exactly when the evaluator would score its oracle reply as meeting the goal.
"""

from __future__ import annotations

import math
import random

import numpy as np

from c5 import evaluate as ev
from c5.scene import Box, Room, Scene

GRID = 0.05
WALLS = ("north", "south", "east", "west")
WALL_YAW = ev.INWARD_YAW  # yaw that faces into the room from each wall
CORNERS = {
    "north-west": ("north", "west"),
    "north-east": ("north", "east"),
    "south-west": ("south", "west"),
    "south-east": ("south", "east"),
}


def objs(scene: Scene) -> dict[str, Box]:
    return {o.id: o for o in scene.objects}


def with_box(scene: Scene, box: Box) -> Scene:
    out = [box if o.id == box.id else o for o in scene.objects]
    if box.id not in {o.id for o in scene.objects}:
        out.append(box)
    return scene.model_copy(update={"objects": out})


def without(scene: Scene, oid: str) -> Scene:
    return scene.model_copy(update={"objects": [o for o in scene.objects if o.id != oid]})


def half_extents(w: float, d: float, yaw: float) -> tuple[float, float]:
    t = math.radians(yaw)
    c, s = abs(math.cos(t)), abs(math.sin(t))
    return (w * c + d * s) / 2, (w * s + d * c) / 2


def facing_yaw(x: float, z: float, tx: float, tz: float) -> float:
    return math.degrees(math.atan2(tx - x, tz - z)) % 360.0


def anchor_point(anchor, room: Room) -> tuple[float, float]:
    return ev.wall_centre(anchor, room) if isinstance(anchor, str) else (anchor.x, anchor.z)


def quick_ok(room: Room, scene: Scene, cand: Box) -> bool:
    """Bounds and collisions of one box against the rest; the door path is checked later."""
    if ev.outside_by(cand, room) > ev.BOUNDS_M + ev.EPS:
        return False
    for o in scene.objects:
        if o.id != cand.id and ev.penetration(cand, o) > ev.COLLISION_M + ev.EPS:
            return False
    return True


def physical_ok(room: Room, scene: Scene) -> bool:
    return ev.physical(room, scene).ok


def candidates(room: Room, box: Box, yaw_options, rng: random.Random | None = None):
    """All grid poses for box: yaw_options(x, z) gives the yaws to try at each point."""
    xs = np.round(np.arange(0.0, room.width + 1e-9, GRID), 4)
    zs = np.round(np.arange(0.0, room.depth + 1e-9, GRID), 4)
    out = []
    for x in xs:
        for z in zs:
            for yaw in yaw_options(float(x), float(z)):
                ex, ez = half_extents(box.width, box.depth, yaw)
                if x - ex < -0.01 or x + ex > room.width + 0.01:
                    continue
                if z - ez < -0.01 or z + ez > room.depth + 0.01:
                    continue
                out.append((float(x), float(z), round(yaw % 360.0, 4)))
    return out
