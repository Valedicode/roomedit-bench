"""Room library and a seeded placer that lays out each room's starting scene."""

from __future__ import annotations

import random

from core import WALL_YAW, candidates, facing_yaw, physical_ok, quick_ok, with_box

from c5 import evaluate as ev
from c5.scene import Box, Door, Room, Scene

# (category, width, depth)
SIZE = {
    "bed": (1.6, 2.0),
    "single_bed": (0.9, 2.0),
    "nightstand": (0.45, 0.4),
    "wardrobe": (1.0, 0.6),
    "desk": (1.2, 0.6),
    "chair": (0.5, 0.5),
    "dresser": (1.0, 0.5),
    "lamp": (0.3, 0.3),
    "plant": (0.4, 0.4),
    "armchair": (0.85, 0.85),
    "sofa": (2.0, 0.9),
    "round_table": (0.8, 0.8),
    "coffee_table": (1.1, 0.6),
    "tv_stand": (1.6, 0.45),
    "side_table": (0.45, 0.45),
    "shelf": (0.9, 0.35),
    "cabinet": (0.6, 0.5),
    "dining_table": (1.8, 0.9),
    "sideboard": (1.4, 0.45),
    "bench": (1.2, 0.4),
    "toy_box": (0.8, 0.45),
    "beanbag": (0.8, 0.8),
    "shoe_rack": (0.9, 0.35),
    "coat_stand": (0.45, 0.45),
    "console_table": (1.0, 0.35),
    "stool": (0.4, 0.4),
    "meeting_table": (2.4, 1.0),
}


def obj(oid, cat, *cons, yaw="wall", size=None):
    """One object spec: id, category, constraints (pred, anchor), yaw rule."""
    return {
        "id": oid,
        "cat": "bed" if cat == "single_bed" else cat,
        "size": size or SIZE[cat],
        "cons": list(cons),
        "yaw": yaw,
    }


ROOMS = {
    "bedroom_c": dict(
        w=4.0,
        d=4.5,
        doors=[("south", 3.2)],
        catalogue=["chair", "lamp", "plant"],
        objs=[
            obj("bed_1", "bed", ("against_wall", "north")),
            obj("nightstand_1", "nightstand", ("against_wall", "north"), ("beside", "bed_1")),
            obj("nightstand_2", "nightstand", ("against_wall", "north"), ("beside", "bed_1")),
            obj("wardrobe_1", "wardrobe", ("against_wall", "west")),
            obj("desk_1", "desk", ("against_wall", "east")),
            obj(
                "chair_1", "chair", ("in_front_of", "desk_1"), ("near", "desk_1"), yaw="face:desk_1"
            ),
            obj("dresser_1", "dresser", ("against_wall", "south")),
            obj("lamp_1", "lamp", ("near", "nightstand_1"), yaw=[0]),
            obj("plant_1", "plant", ("near", "south"), ("near", "west"), yaw=[0]),
        ],
    ),
    "living_c": dict(
        w=6.0,
        d=4.5,
        doors=[("west", 1.0), ("north", 4.8)],
        catalogue=["chair", "lamp", "plant", "side_table"],
        objs=[
            obj("sofa_1", "sofa", ("against_wall", "south")),
            obj(
                "coffee_table_1",
                "coffee_table",
                ("in_front_of", "sofa_1"),
                ("near", "sofa_1"),
                yaw="face:sofa_1",
            ),
            obj("tv_stand_1", "tv_stand", ("against_wall", "north"), ("in_front_of", "sofa_1")),
            obj("armchair_1", "armchair", ("near", "coffee_table_1"), yaw="face:coffee_table_1"),
            obj("armchair_2", "armchair", ("near", "coffee_table_1"), yaw="face:coffee_table_1"),
            obj("side_table_1", "side_table", ("beside", "sofa_1"), yaw=[180]),
            obj("lamp_1", "lamp", ("near", "side_table_1"), yaw=[0]),
            obj("shelf_1", "shelf", ("against_wall", "east")),
            obj("plant_1", "plant", ("near", "north"), ("near", "west"), yaw=[0]),
            obj("plant_2", "plant", ("near", "south"), ("near", "east"), yaw=[0]),
        ],
    ),
    "office_c": dict(
        w=5.0,
        d=4.0,
        doors=[("east", 3.0)],
        catalogue=["chair", "lamp", "plant"],
        objs=[
            obj("desk_1", "desk", ("against_wall", "north")),
            obj("desk_2", "desk", ("against_wall", "north")),
            obj(
                "chair_1", "chair", ("in_front_of", "desk_1"), ("near", "desk_1"), yaw="face:desk_1"
            ),
            obj(
                "chair_2", "chair", ("in_front_of", "desk_2"), ("near", "desk_2"), yaw="face:desk_2"
            ),
            obj("cabinet_1", "cabinet", ("against_wall", "west")),
            obj("shelf_1", "shelf", ("against_wall", "south")),
            obj("round_table_1", "round_table", yaw=[0]),
            obj("chair_3", "chair", ("near", "round_table_1"), yaw="face:round_table_1"),
            obj("chair_4", "chair", ("near", "round_table_1"), yaw="face:round_table_1"),
            obj("plant_1", "plant", ("near", "south"), ("near", "west"), yaw=[0]),
            obj("lamp_1", "lamp", ("near", "cabinet_1"), yaw=[0]),
        ],
    ),
    "dining_c": dict(
        w=5.0,
        d=4.5,
        doors=[("south", 1.0)],
        catalogue=["chair", "lamp", "plant"],
        objs=[
            obj("dining_table_1", "dining_table", yaw=[0]),
            obj(
                "chair_1",
                "chair",
                ("behind", "dining_table_1"),
                ("near", "dining_table_1"),
                yaw="face:dining_table_1",
            ),
            obj(
                "chair_2",
                "chair",
                ("behind", "dining_table_1"),
                ("near", "dining_table_1"),
                yaw="face:dining_table_1",
            ),
            obj(
                "chair_3",
                "chair",
                ("in_front_of", "dining_table_1"),
                ("near", "dining_table_1"),
                yaw="face:dining_table_1",
            ),
            obj(
                "chair_4",
                "chair",
                ("in_front_of", "dining_table_1"),
                ("near", "dining_table_1"),
                yaw="face:dining_table_1",
            ),
            obj(
                "chair_5",
                "chair",
                ("left_of", "dining_table_1"),
                ("near", "dining_table_1"),
                yaw="face:dining_table_1",
            ),
            obj("sideboard_1", "sideboard", ("against_wall", "north")),
            obj("shelf_1", "shelf", ("against_wall", "west")),
            obj("plant_1", "plant", ("near", "south"), ("near", "east"), yaw=[0]),
            obj("lamp_1", "lamp", ("near", "sideboard_1"), yaw=[0]),
        ],
    ),
    "kids_room": dict(
        w=3.8,
        d=4.2,
        doors=[("north", 2.8)],
        catalogue=["chair", "lamp", "plant"],
        objs=[
            obj("bed_1", "single_bed", ("against_wall", "west")),
            obj("desk_1", "desk", ("against_wall", "east")),
            obj(
                "chair_1", "chair", ("in_front_of", "desk_1"), ("near", "desk_1"), yaw="face:desk_1"
            ),
            obj("toy_box_1", "toy_box", ("against_wall", "south")),
            obj("shelf_1", "shelf", ("against_wall", "north")),
            obj("beanbag_1", "beanbag", yaw=[0, 90, 180, 270]),
            obj("lamp_1", "lamp", ("near", "desk_1"), yaw=[0]),
            obj("plant_1", "plant", ("near", "south"), ("near", "east"), yaw=[0]),
        ],
    ),
    "hallway": dict(
        w=6.0,
        d=2.4,
        doors=[("west", 1.2), ("east", 1.2), ("south", 3.0)],
        catalogue=["chair", "lamp", "plant", "stool"],
        objs=[
            obj("bench_1", "bench", ("against_wall", "north")),
            obj("shoe_rack_1", "shoe_rack", ("against_wall", "north")),
            obj("console_table_1", "console_table", ("against_wall", "south")),
            obj("coat_stand_1", "coat_stand", ("near", "north"), ("near", "east"), yaw=[0]),
            obj("plant_1", "plant", ("near", "south"), ("near", "west"), yaw=[0]),
            obj("stool_1", "stool", ("near", "console_table_1"), yaw=[0]),
            obj("lamp_1", "lamp", ("near", "console_table_1"), yaw=[0]),
        ],
    ),
    "studio_c": dict(
        w=6.0,
        d=5.0,
        doors=[("south", 1.0)],
        catalogue=["chair", "lamp", "plant"],
        objs=[
            obj("bed_1", "bed", ("against_wall", "east")),
            obj("nightstand_1", "nightstand", ("against_wall", "east"), ("beside", "bed_1")),
            obj("sofa_1", "sofa", ("against_wall", "west")),
            obj("tv_stand_1", "tv_stand", ("in_front_of", "sofa_1"), yaw="face:sofa_1"),
            obj("round_table_1", "round_table", yaw=[0]),
            obj("chair_1", "chair", ("near", "round_table_1"), yaw="face:round_table_1"),
            obj("chair_2", "chair", ("near", "round_table_1"), yaw="face:round_table_1"),
            obj("desk_1", "desk", ("against_wall", "north")),
            obj(
                "chair_3", "chair", ("in_front_of", "desk_1"), ("near", "desk_1"), yaw="face:desk_1"
            ),
            obj("wardrobe_1", "wardrobe", ("against_wall", "south")),
            obj("plant_1", "plant", ("near", "north"), ("near", "west"), yaw=[0]),
            obj("lamp_1", "lamp", ("near", "nightstand_1"), yaw=[0]),
        ],
    ),
    "meeting_room": dict(
        w=6.0,
        d=4.0,
        doors=[("west", 2.0), ("east", 1.0)],
        catalogue=["chair", "lamp", "plant"],
        objs=[
            obj("meeting_table_1", "meeting_table", yaw=[0]),
            obj(
                "chair_1",
                "chair",
                ("behind", "meeting_table_1"),
                ("near", "meeting_table_1"),
                yaw="face:meeting_table_1",
            ),
            obj(
                "chair_2",
                "chair",
                ("behind", "meeting_table_1"),
                ("near", "meeting_table_1"),
                yaw="face:meeting_table_1",
            ),
            obj(
                "chair_3",
                "chair",
                ("behind", "meeting_table_1"),
                ("near", "meeting_table_1"),
                yaw="face:meeting_table_1",
            ),
            obj(
                "chair_4",
                "chair",
                ("in_front_of", "meeting_table_1"),
                ("near", "meeting_table_1"),
                yaw="face:meeting_table_1",
            ),
            obj(
                "chair_5",
                "chair",
                ("in_front_of", "meeting_table_1"),
                ("near", "meeting_table_1"),
                yaw="face:meeting_table_1",
            ),
            obj(
                "chair_6",
                "chair",
                ("in_front_of", "meeting_table_1"),
                ("near", "meeting_table_1"),
                yaw="face:meeting_table_1",
            ),
            obj("cabinet_1", "cabinet", ("against_wall", "north")),
            obj("tv_stand_1", "tv_stand", ("against_wall", "south")),
            obj("plant_1", "plant", ("near", "north"), ("near", "east"), yaw=[0]),
        ],
    ),
    "library": dict(
        w=4.5,
        d=4.5,
        doors=[("south", 3.4)],
        catalogue=["chair", "lamp", "plant"],
        objs=[
            obj("shelf_1", "shelf", ("against_wall", "north")),
            obj("shelf_2", "shelf", ("against_wall", "north")),
            obj("shelf_3", "shelf", ("against_wall", "west")),
            obj("round_table_1", "round_table", yaw=[0]),
            obj("armchair_1", "armchair", ("near", "round_table_1"), yaw="face:round_table_1"),
            obj("armchair_2", "armchair", ("near", "round_table_1"), yaw="face:round_table_1"),
            obj("lamp_1", "lamp", ("near", "armchair_1"), yaw=[0]),
            obj("lamp_2", "lamp", ("near", "armchair_2"), yaw=[0]),
            obj("desk_1", "desk", ("against_wall", "east")),
            obj(
                "chair_1", "chair", ("in_front_of", "desk_1"), ("near", "desk_1"), yaw="face:desk_1"
            ),
            obj("plant_1", "plant", ("near", "south"), ("near", "west"), yaw=[0]),
        ],
    ),
    # dev only: a layout that no test room shares
    "dev_study": dict(
        w=4.6,
        d=4.2,
        doors=[("west", 2.0)],
        catalogue=["chair", "lamp", "plant"],
        objs=[
            obj("desk_1", "desk", ("against_wall", "north")),
            obj(
                "chair_1", "chair", ("in_front_of", "desk_1"), ("near", "desk_1"), yaw="face:desk_1"
            ),
            obj("shelf_1", "shelf", ("against_wall", "east")),
            obj("shelf_2", "shelf", ("against_wall", "south")),
            obj("armchair_1", "armchair", ("against_wall", "south")),
            obj("side_table_1", "side_table", ("near", "armchair_1"), yaw=[0]),
            obj("lamp_1", "lamp", ("near", "desk_1"), yaw=[0]),
            obj("plant_1", "plant", ("near", "north"), ("near", "east"), yaw=[0]),
            obj("chair_2", "chair", ("near", "shelf_1"), yaw="face:desk_1"),
        ],
    ),
    "guest_room": dict(
        w=4.2,
        d=4.0,
        doors=[("north", 3.3), ("east", 3.0)],
        catalogue=["chair", "lamp", "plant"],
        objs=[
            obj("bed_1", "bed", ("against_wall", "south")),
            obj("nightstand_1", "nightstand", ("against_wall", "south"), ("beside", "bed_1")),
            obj("wardrobe_1", "wardrobe", ("against_wall", "west")),
            obj("desk_1", "desk", ("against_wall", "north")),
            obj(
                "chair_1", "chair", ("in_front_of", "desk_1"), ("near", "desk_1"), yaw="face:desk_1"
            ),
            obj("armchair_1", "armchair", yaw=[0, 90, 180, 270]),
            obj("bench_1", "bench", ("in_front_of", "bed_1"), ("near", "bed_1"), yaw="face:bed_1"),
            obj("plant_1", "plant", ("near", "north"), ("near", "west"), yaw=[0]),
            obj("lamp_1", "lamp", ("near", "nightstand_1"), yaw=[0]),
        ],
    ),
}


def make_room(rid: str) -> Room:
    spec = ROOMS[rid]
    doors = [
        Door(id=f"door_{i + 1}", wall=w, offset=o, width=0.9)
        for i, (w, o) in enumerate(spec["doors"])
    ]
    return Room(id=rid, width=spec["w"], depth=spec["d"], doors=doors)


def _holds(pred, cand, anchor, room):
    return ev.relation_holds(pred, cand, anchor, room)


def place_scene(rid: str, rng: random.Random, tries: int = 40) -> Scene | None:
    """A random valid starting scene for the room, or None."""
    room = make_room(rid)
    for _ in range(tries):
        scene = Scene(room_id=rid, objects=[], version=0)
        ok = True
        for spec in ROOMS[rid]["objs"]:
            box = _place_one(room, scene, spec, rng)
            if box is None:
                ok = False
                break
            scene = with_box(scene, box)
        if ok and physical_ok(room, scene):
            return scene
    return None


def _place_one(room, scene, spec, rng):
    w, d = spec["size"]
    cur = {o.id: o for o in scene.objects}
    anchors = [
        (p, a if a in ("north", "south", "east", "west") else cur.get(a)) for p, a in spec["cons"]
    ]
    if any(a is None for _, a in anchors):
        return None
    walls = [a for p, a in anchors if p == "against_wall"]
    yaw_rule = spec["yaw"]

    def yaws(x, z):
        if walls:
            return [WALL_YAW[walls[0]]]
        if isinstance(yaw_rule, str) and yaw_rule.startswith("face:"):
            t = cur[yaw_rule[5:]]
            return [round(facing_yaw(x, z, t.x, t.z) / 15) * 15.0]
        if yaw_rule == "wall":
            return [0.0]
        return [float(y) for y in yaw_rule]

    proto = Box(id=spec["id"], category=spec["cat"], x=0, z=0, yaw_deg=0, width=w, depth=d)
    cands = candidates(room, proto, yaws)
    rng.shuffle(cands)
    for x, z, yaw in cands:
        b = proto.model_copy(update={"x": x, "z": z, "yaw_deg": yaw})
        if not all(_holds(p, b, a, room) for p, a in anchors):
            continue
        # keep a little air between furniture so later edits have room to work with
        if any(
            ev.edge_distance(b, o) < 0.05 - 1e-9
            for o in scene.objects
            if not any(o is a for _, a in anchors)
        ):
            continue
        if not quick_ok(room, scene, b):
            continue
        if physical_ok(room, with_box(scene, b)):
            return b
    return None
