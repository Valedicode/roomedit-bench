"""Draft test dialogues.

Usage: python build.py <out_dir> <room>:<count> ... [--seed=N] [--start=N]

--start numbers the first dialogue of each room (default 1).
--split=dev marks the drafts as dev (default test). --need-forbid keeps only dialogues with at
least one forbid constraint.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

from dialogue import State, nm
from rooms import ROOMS, make_room, place_scene
from templates import BUILDERS, UNDO

from c5 import evaluate as ev
from c5.scene import Scene

TARGET = {
    "simple": 0.16,
    "constraint": 0.17,
    "reference": 0.17,
    "correction": 0.17,
    "add": 0.11,
    "delete": 0.07,
    "swap": 0.06,
    "undo": 0.09,
}
LEVEL_WANT = [(2, 0.45), (1, 0.40), (0, 0.15)]
RELATIONS = {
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
}


def legal(st, ty):
    if st.t == 0:
        return ty in ("simple", "constraint", "add", "swap", "delete")
    last = st.turns[-1]
    if last["type"] == "undo" and ty in ("reference", "correction", "undo"):
        return False
    if ty == "undo":
        return not last["gold"]["ends"] and last["type"] != "delete"
    return True


def choose_type(st, counts, rng, banned):
    n = sum(counts.values()) + 1
    opts = [
        (ty, max(0.05, TARGET[ty] * n - counts[ty] + 0.5))
        for ty in TARGET
        if ty not in banned and legal(st, ty)
    ]
    if not opts:
        return None
    r = rng.random() * sum(w for _, w in opts)
    for ty, w in opts:
        r -= w
        if r <= 0:
            return ty
    return opts[-1][0]


def want_level(rng):
    r = rng.random()
    for lvl, p in LEVEL_WANT:
        r -= p
        if r <= 0:
            return lvl
    return 1


def text_ok(st, p) -> bool:
    a = p["meta"].get("anchor")
    D = st.D()
    if a in D:
        n = nm(D[a].category)
        if f"by the {n}" in p["text"] and p["text"].count(n) >= 2:
            return False
    return "None" not in p["text"]


def accept(st, p):
    t = st.t
    st.history.append(st.scene)
    if "new" in p["meta"]:
        nid, cat = p["meta"]["new"]
        st.id2ref[nid] = f"+{cat}@{t}"
    gold_cons = []
    for c in p["cons"]:
        st.n += 1
        c["cid"], c["turn"] = f"c{st.n}", t
        g = {
            "id": c["cid"],
            "kind": c["kind"],
            "predicate": c["predicate"],
            "subject": st.ref(c["sid"]),
            "anchor": st.ref(c["aid"]),
        }
        if c["delta"] is not None:
            g["delta"] = c["delta"]
        gold_cons.append(g)
    removed = {c["sid"] for c in p["cons"] if c["predicate"] == "absent" and c["kind"] != "forbid"}
    st.standing = [
        c
        for c in st.standing
        if c["cid"] not in p["ends"] and c["sid"] not in removed and c["aid"] not in removed
    ]
    st.standing += [c for c in p["cons"] if c["predicate"] not in ev.ONE_TURN]
    A = p["after"]
    order = [o.id for o in st.scene.objects if o.id in A] + [b.id for b in p["adds"]]
    st.scene = Scene(room_id=st.room.id, objects=[A[i] for i in order], version=t + 1)
    intent = [
        {"subject": c["sid"], "relation": c["predicate"], "anchor": c["aid"]}
        for c in p["cons"]
        if c["kind"] != "forbid" and c["predicate"] in RELATIONS
    ]
    reply = {
        "updates": [
            {"id": i, "x": A[i].x, "z": A[i].z, "yaw_deg": A[i].yaw_deg} for i in p["moved"]
        ],
        "adds": [b.model_dump() for b in p["adds"]],
        "deletes": p["deletes"],
        "intent": intent,
    }
    for i in p["moved"] + [b.id for b in p["adds"]]:
        st.placed.append((t, i))
    p["gold"] = {
        "turn_idx": t,
        "targets": [st.ref(i) for i in p["targets"]],
        "constraints": gold_cons,
        "ends": sorted(p["ends"], key=lambda s: int(s[1:])),
    }
    p["reply"] = reply
    st.turns.append(p)


def accept_undo(st, text):
    t, k = st.t, st.t - 1
    st.history.append(st.scene)
    st.scene = st.history[k].model_copy(update={"version": t + 1})
    st.standing = [c for c in st.standing if c["turn"] != k]
    st.placed = [(u, i) for u, i in st.placed if u != k]
    p = {
        "type": "undo",
        "text": text,
        "targets": [],
        "cons": [],
        "ends": set(),
        "level": 0,
        "meta": {"anchor": None},
        "moved": [],
        "adds": [],
        "deletes": [],
        "gold": {"turn_idx": t, "targets": [], "constraints": [], "ends": [], "undoes": k},
        "reply": {
            "actions": [
                {
                    "op": "undo",
                    "obj": None,
                    "category": None,
                    "relation": None,
                    "anchor": None,
                    "amount": None,
                }
            ]
        },
    }
    st.turns.append(p)


def dialogue(rid, rng, counts, length):
    room = make_room(rid)
    scene = place_scene(rid, rng)
    if scene is None:
        return None
    st = State(room, scene, ROOMS[rid]["catalogue"], rng)
    st.history = []
    st.start = scene
    local = dict(counts)
    for _ in range(length):
        banned = set()
        done = False
        while not done:
            ty = choose_type(st, local, rng, banned)
            if ty is None:
                return None
            if ty == "undo":
                accept_undo(st, rng.choice(UNDO))
                local[ty] += 1
                done = True
                break
            props = []
            for _ in range(30):
                p = BUILDERS[ty](st)
                if p is not None and text_ok(st, p):
                    props.append(p)
                    if len(props) >= 4:
                        break
            if not props:
                banned.add(ty)
                continue
            want = want_level(rng)
            props.sort(key=lambda p: (abs(p["level"] - want), -p["level"]))
            accept(st, props[0])
            local[ty] += 1
            done = True
    return st, local


def write(st, did, out: Path):
    room = st.room
    task = {
        "room": room.model_dump(),
        "scene": st.start.model_dump(),
        "catalogue": [
            {"category": c, "width": w, "depth": d}
            for c, (w, d) in ((c, __import__("dialogue").CATALOGUE_SIZE[c]) for c in st.catalogue)
        ],
        "dialogue": {
            "id": did,
            "room_id": room.id,
            "split": SPLIT,
            "turns": [
                {"idx": i, "text": p["text"], "type": p["type"]} for i, p in enumerate(st.turns)
            ],
        },
    }
    (out / "gold").mkdir(parents=True, exist_ok=True)
    (out / "oracle").mkdir(parents=True, exist_ok=True)
    (out / f"{did}.task.json").write_text(json.dumps(task, indent=2) + "\n", newline="\n")
    gold = {"dialogue_id": did, "turns": [p["gold"] for p in st.turns]}
    (out / "gold" / f"gold_{did}.json").write_text(json.dumps(gold, indent=2) + "\n", newline="\n")
    oracle = {
        "dialogue_id": did,
        "turns": [{"turn_idx": i, "reply": p["reply"]} for i, p in enumerate(st.turns)],
    }
    (out / "oracle" / f"{did}.oracle.json").write_text(
        json.dumps(oracle, indent=2) + "\n", newline="\n"
    )
    meta = {
        "dialogue_id": did,
        "levels": [p["level"] for p in st.turns],
        "slack": [p["meta"].get("slack") for p in st.turns],
        "types": [p["type"] for p in st.turns],
    }
    (out / "meta").mkdir(exist_ok=True)
    (out / "meta" / f"{did}.json").write_text(json.dumps(meta) + "\n", newline="\n")


SPLIT = "test"


def main():
    global SPLIT
    out = Path(sys.argv[1])
    seed, start, need_forbid = 0, 1, False
    plan = []
    for a in sys.argv[2:]:
        if a.startswith("--seed="):
            seed = int(a.split("=")[1])
        elif a.startswith("--split="):
            SPLIT = a.split("=")[1]
        elif a == "--need-forbid":
            need_forbid = True
        elif a.startswith("--start="):
            start = int(a.split("=")[1])
        else:
            rid, n = a.split(":")
            plan.append((rid, int(n)))
    counts = {ty: 0 for ty in TARGET}
    for rid, n in plan:
        made = 0
        k = 0
        while made < n and k < n * 6:
            k += 1
            rng = random.Random(f"{seed}-{rid}-{k}")
            length = rng.choice([4, 5, 5, 5, 6])
            r = dialogue(rid, rng, counts, length)
            if r is None:
                continue
            st, local = r
            if sum(1 for p in st.turns if p["level"] == 2) < 2:
                continue
            if need_forbid and not any(
                c["kind"] == "forbid" for p in st.turns for c in p["gold"]["constraints"]
            ):
                continue
            made += 1
            counts = local
            did = f"{rid}_{start + made - 1:02d}"
            write(st, did, out)
            print(did, [(p["type"], p["level"]) for p in st.turns], flush=True)
    print("types", counts)


if __name__ == "__main__":
    main()
