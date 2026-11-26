"""Turn templates. Each builder returns a proposal dict or None."""

from __future__ import annotations

from core import CORNERS, WALLS
from dialogue import (
    BEHIND_OK,
    BESIDE_OK,
    CATALOGUE_SIZE,
    FACERS,
    FRONT_MOVERS,
    FRONT_OK,
    GROUP,
    MOVABLE,
    POS,
    SMALL,
    WALLABLE,
    adesc,
    cap,
    con,
    desc,
    met,
    nm,
    plural,
    search,
    slack_level,
)

from c5 import evaluate as ev
from c5.scene import Box

SIMPLE_MOVE = [
    "Move {x} next to {y}.",
    "Put {x} next to {y}.",
    "Can you move {x} next to {y}?",
    "I'd like {x} next to {y}.",
]
NEAR_MOVE = ["Move {x} near {y}.", "Put {x} close to {y}.", "Bring {x} over near {y}."]
WALL_MOVE = [
    "Put {x} against the {w} wall.",
    "Move {x} against the {w} wall.",
    "Push {x} against the {w} wall.",
]
FACE = ["Turn {x} to face {y}.", "Rotate {x} so that it faces {y}.", "Turn {x} towards {y}."]
CORNER = ["Move {x} into the {c} corner.", "Put {x} in the {c} corner."]
UNDO = ["Undo that.", "Undo the last change.", "Please undo that.", "Undo that, please."]


def P(ttype, text, targets, cons, ends, after, reply_ids, level, meta=None, adds=(), deletes=()):
    return {
        "type": ttype,
        "text": text,
        "targets": targets,
        "cons": cons,
        "ends": set(ends),
        "after": after,
        "moved": reply_ids,
        "adds": list(adds),
        "deletes": list(deletes),
        "level": max(0, min(2, level)),
        "meta": meta or {},
    }


def own_ends(st, oid, preds=None):
    """Standing constraints about oid that a new placement replaces."""
    preds = preds or (POS | {"facing"})
    return {c["cid"] for c in st.standing if c["sid"] == oid and c["predicate"] in preds}


def pick(st, pool, k=1):
    pool = list(pool)
    st.rng.shuffle(pool)
    return pool[:k] if k > 1 else (pool[0] if pool else None)


def movables(st):
    return [o for o in st.D().values() if o.category in MOVABLE]


def _move(
    st,
    ttype,
    x,
    cons,
    ends,
    text,
    bonus=0,
    meta_anchor=None,
    D_before=None,
    D_after=None,
    deletes=(),
    extra=None,
):
    D = st.D()
    proto = D[x] if x in D else None
    if proto is None:
        return None
    r = search(st, proto, cons, ends, D_before=D_before, D_after=D_after)
    if r is None:
        return None
    best, slack = r
    after = dict(D_after if D_after is not None else D)
    after[x] = best
    lvl = slack_level(slack) + bonus
    if ttype in ("simple", "reference") and any(c["predicate"] == "facing" for c in cons):
        cur = D[x]
        if abs(best.x - cur.x) + abs(best.z - cur.z) > 0.05:
            lvl += 1  # turning in place does not fit: it has to move as well
    meta = {"x": x, "anchor": meta_anchor, "slack": slack}
    if extra:
        meta.update(extra)
    return P(ttype, text, [x], cons, ends, after, [x], lvl, meta, deletes=deletes)


# ------------------------------------------------------------------ simple


def simple(st):
    D = st.D()
    kind = st.rng.choice(
        ["beside", "beside", "near", "wall", "face", "front", "corner", "compass", "behind"]
    )
    xs = movables(st)
    if not xs:
        return None
    x = pick(st, xs)
    dx = desc(st, x.id)
    if dx is None:
        return None
    others = [o for o in D.values() if o.id != x.id]
    if kind in ("beside", "near"):
        ys = [o for o in others if kind == "near" or o.category in BESIDE_OK]
        y = pick(st, ys)
        if y is None or (dy := desc(st, y.id)) is None:
            return None
        pred = "beside" if kind == "beside" else "near"
        tmpl = SIMPLE_MOVE if kind == "beside" else NEAR_MOVE
        text = cap(st.rng.choice(tmpl).format(x=dx, y=dy))
        return _move(
            st,
            "simple",
            x.id,
            [con("edit", pred, x.id, y.id)],
            own_ends(st, x.id),
            text,
            meta_anchor=y.id,
        )
    if kind == "wall":
        if x.category not in WALLABLE:
            return None
        w = st.rng.choice(WALLS)
        text = cap(st.rng.choice(WALL_MOVE).format(x=dx, w=w))
        return _move(
            st,
            "simple",
            x.id,
            [con("edit", "against_wall", x.id, w)],
            own_ends(st, x.id),
            text,
            meta_anchor=w,
        )
    if kind == "face":
        if x.category not in FACERS:
            return None
        y = pick(st, others)
        if y is None or (dy := desc(st, y.id)) is None:
            return None
        text = cap(st.rng.choice(FACE).format(x=dx, y=dy))
        return _move(
            st,
            "simple",
            x.id,
            [con("edit", "facing", x.id, y.id)],
            own_ends(st, x.id, {"facing", "against_wall"}),
            text,
            meta_anchor=None,
        )
    if kind == "front":
        if x.category not in FRONT_MOVERS:
            return None
        ys = [o for o in others if o.category in FRONT_OK]
        y = pick(st, ys)
        if y is None or (dy := desc(st, y.id)) is None:
            return None
        text = cap(
            st.rng.choice(["Put {x} in front of {y}.", "Move {x} in front of {y}."]).format(
                x=dx, y=dy
            )
        )
        cons = [con("edit", "in_front_of", x.id, y.id), con("edit", "near", x.id, y.id)]
        return _move(st, "simple", x.id, cons, own_ends(st, x.id), text, meta_anchor=y.id)
    if kind == "behind":
        ys = [o for o in others if o.category in BEHIND_OK]
        y = pick(st, ys)
        if y is None or (dy := desc(st, y.id)) is None:
            return None
        text = cap(
            st.rng.choice(["Put {x} behind {y}.", "Move {x} behind {y}."]).format(x=dx, y=dy)
        )
        cons = [con("edit", "behind", x.id, y.id), con("edit", "near", x.id, y.id)]
        return _move(st, "simple", x.id, cons, own_ends(st, x.id), text, bonus=1, meta_anchor=y.id)
    if kind == "corner":
        if x.category not in SMALL:
            return None
        c = st.rng.choice(list(CORNERS))
        w1, w2 = CORNERS[c]
        text = cap(st.rng.choice(CORNER).format(x=dx, c=c))
        cons = [con("edit", "near", x.id, w1), con("edit", "near", x.id, w2)]
        return _move(st, "simple", x.id, cons, own_ends(st, x.id), text, meta_anchor=w1)
    if kind == "compass":
        ys = [o for o in others if o.category in FRONT_OK and abs((o.yaw_deg + 1) % 90 - 1) < 0.5]
        y = pick(st, ys)
        if y is None or (dy := desc(st, y.id)) is None:
            return None
        side = st.rng.choice(WALLS)
        pred = compass_pred(y.yaw_deg, side)
        text = cap(
            st.rng.choice(
                ["Put {x} on the {s} side of {y}.", "Move {x} to the {s} side of {y}."]
            ).format(x=dx, s=side, y=dy)
        )
        cons = [con("edit", pred, x.id, y.id), con("edit", "near", x.id, y.id)]
        return _move(st, "simple", x.id, cons, own_ends(st, x.id), text, bonus=1, meta_anchor=y.id)
    return None


def compass_pred(yaw: float, side: str) -> str:
    """Which of the anchor's own sectors lies towards a compass side, for yaw in 0/90/180/270."""
    front = {0: "south", 90: "east", 180: "north", 270: "west"}[int(round(yaw)) % 360]
    order = ["south", "east", "north", "west"]  # turning from front towards the left
    k = (order.index(side) - order.index(front)) % 4
    return ["in_front_of", "left_of", "behind", "right_of"][k]


# ------------------------------------------------------------------ constraint


def constraint(st):
    D = st.D()
    kind = st.rng.choice(
        [
            "wall_face",
            "beside_notfront",
            "near_face",
            "wall_notnear",
            "keep_wall",
            "front_face",
            "beside_notnear",
        ]
    )
    x = pick(st, movables(st))
    if x is None or (dx := desc(st, x.id)) is None:
        return None
    others = [o for o in D.values() if o.id != x.id]
    if kind == "wall_face":
        if x.category not in (WALLABLE & FACERS):
            return None
        w = st.rng.choice(WALLS)
        y = pick(st, others)
        if (dy := desc(st, y.id)) is None:
            return None
        text = f"Put {dx} against the {w} wall, facing {dy}."
        cons = [con("edit", "against_wall", x.id, w), con("edit", "facing", x.id, y.id)]
        return _move(
            st, "constraint", x.id, cons, own_ends(st, x.id), cap(text), bonus=1, meta_anchor=w
        )
    if kind in ("beside_notfront", "beside_notnear"):
        ys = [o for o in others if o.category in BESIDE_OK]
        y = pick(st, ys)
        if y is None or (dy := desc(st, y.id)) is None:
            return None
        zs = [
            o
            for o in others
            if o.id != y.id
            and (o.category in FRONT_OK if kind == "beside_notfront" else True)
            and ev.edge_distance(o, y) < 1.2
        ]
        z = pick(st, zs)
        if z is None or (dz := desc(st, z.id)) is None:
            return None
        pred = "beside" if y.category not in ev.FRONTLESS else "near"
        fpred = "in_front_of" if kind == "beside_notfront" else "near"
        base = [con("edit", pred, x.id, y.id)]
        if not _forbid_matters(st, x.id, base, con("forbid", fpred, x.id, z.id)):
            return None
        phrase = "in front of" if fpred == "in_front_of" else "near"
        text = f"Move {dx} next to {dy}, but not {phrase} {dz}."
        return _move(
            st,
            "constraint",
            x.id,
            base + [con("forbid", fpred, x.id, z.id)],
            own_ends(st, x.id),
            cap(text),
            bonus=1,
            meta_anchor=y.id,
        )
    if kind == "near_face":
        if x.category not in FACERS:
            return None
        y = pick(st, others)
        if (dy := desc(st, y.id)) is None:
            return None
        same = st.rng.random() < 0.5
        z = y if same else pick(st, [o for o in others if o.id != y.id])
        if z is None or (dz := desc(st, z.id)) is None:
            return None
        text = f"Put {dx} near {dy}, facing it." if same else f"Put {dx} near {dy}, facing {dz}."
        cons = [con("edit", "near", x.id, y.id), con("edit", "facing", x.id, z.id)]
        return _move(
            st, "constraint", x.id, cons, own_ends(st, x.id), cap(text), bonus=1, meta_anchor=y.id
        )
    if kind == "wall_notnear":
        if x.category not in WALLABLE:
            return None
        w = st.rng.choice(WALLS)
        z = pick(st, [o for o in others if ev.near(o, w, st.room)])
        if z is None or (dz := desc(st, z.id)) is None:
            return None
        base = [con("edit", "against_wall", x.id, w)]
        if not _forbid_matters(st, x.id, base, con("forbid", "near", x.id, z.id)):
            return None
        text = f"Put {dx} against the {w} wall, but not near {dz}."
        return _move(
            st,
            "constraint",
            x.id,
            base + [con("forbid", "near", x.id, z.id)],
            own_ends(st, x.id),
            cap(text),
            bonus=1,
            meta_anchor=w,
        )
    if kind == "keep_wall":
        walls = [w for w in WALLS if ev.against_wall(x, st.room, w)]
        if not walls:
            return None
        w = walls[0]
        ys = [o for o in others if o.category in BESIDE_OK]
        y = pick(st, ys)
        if y is None or (dy := desc(st, y.id)) is None:
            return None
        pred = "beside" if y.category not in ev.FRONTLESS else "near"
        text = f"Move {dx} next to {dy}, but keep it against the {w} wall."
        cons = [con("edit", pred, x.id, y.id), con("preserve", "against_wall", x.id, w)]
        return _move(
            st, "constraint", x.id, cons, own_ends(st, x.id), cap(text), bonus=1, meta_anchor=y.id
        )
    if kind == "front_face":
        if x.category not in FACERS:
            return None
        ys = [o for o in others if o.category in FRONT_OK]
        y = pick(st, ys)
        if y is None or (dy := desc(st, y.id)) is None:
            return None
        text = f"Put {dx} in front of {dy}, facing it."
        cons = [
            con("edit", "in_front_of", x.id, y.id),
            con("edit", "near", x.id, y.id),
            con("edit", "facing", x.id, y.id),
        ]
        return _move(
            st, "constraint", x.id, cons, own_ends(st, x.id), cap(text), bonus=1, meta_anchor=y.id
        )
    return None


def _forbid_matters(st, x, base, forbid) -> bool:
    """The forbid rules out the pose the instruction would otherwise get."""
    r = search(st, st.D()[x], base, own_ends(st, x), count=False)
    if r is None:
        return False
    best, _ = r
    A = dict(st.D())
    A[x] = best
    return not met(forbid, st.D(), A, st.room)


# ------------------------------------------------------------------ reference


def reference(st):
    last = st.turns[-1] if st.turns else None
    kind = st.rng.choice(["it_move", "it_face", "earlier", "add_it", "other"])
    D = st.D()
    if kind in ("it_move", "it_face", "add_it", "other"):
        if not last or last["type"] in ("undo", "delete", "swap") or len(last["targets"]) != 1:
            return None
        x = last["targets"][0]
        if x not in D:
            return None
        X = D[x]
        others = [o for o in D.values() if o.id != x]
        if kind == "it_move":
            if X.category not in MOVABLE:
                return None
            ys = [
                o for o in others if o.category in BESIDE_OK and o.id != last["meta"].get("anchor")
            ]
            y = pick(st, ys)
            if y is None or (dy := desc(st, y.id)) is None:
                return None
            pred = "beside" if y.category not in ev.FRONTLESS else "near"
            text = st.rng.choice(
                [
                    f"Now move it next to {dy}.",
                    f"Now put it next to {dy}.",
                    f"Next, move it next to {dy}.",
                ]
            )
            return _move(
                st,
                "reference",
                x,
                [con("edit", pred, x, y.id)],
                own_ends(st, x),
                text,
                meta_anchor=y.id,
            )
        if kind == "it_face":
            if X.category not in FACERS:
                return None
            y = pick(st, others)
            if (dy := desc(st, y.id)) is None:
                return None
            text = st.rng.choice(
                [
                    f"Now turn it to face {dy}.",
                    f"Turn it towards {dy}.",
                    f"Rotate it so it faces {dy}.",
                ]
            )
            return _move(
                st,
                "reference",
                x,
                [con("edit", "facing", x, y.id)],
                own_ends(st, x, {"facing", "against_wall"}),
                text,
                meta_anchor=None,
            )
        if kind == "add_it":
            if X.category not in BESIDE_OK:
                return None
            cat = st.rng.choice(st.catalogue)
            pred = "beside" if X.category not in ev.FRONTLESS else "near"
            text = st.rng.choice(
                [f"Add a {nm(cat)} next to it.", f"Now add a {nm(cat)} next to it."]
            )
            return _add(st, "reference", cat, [("edit", pred, x)], text, anchor=x, bonus=1)
        if kind == "other":
            same = [o for o in others if o.category == X.category]
            if len(same) != 1 or X.category not in MOVABLE:
                return None
            prev = [
                c
                for c in last["cons"]
                if c["sid"] == x
                and c["kind"] != "forbid"
                and c["predicate"] not in ev.RELATIVE
                and c["predicate"] not in ev.STRUCTURAL
            ]
            if not prev or any(c["aid"] == same[0].id for c in prev):
                return None
            o = same[0]
            cons = [con(c["kind"], c["predicate"], o.id, c["aid"], c["delta"]) for c in prev]
            text = st.rng.choice(
                [
                    f"Now do the same with the other {nm(X.category)}.",
                    f"Do the same with the other {nm(X.category)}.",
                ]
            )
            return _move(
                st,
                "reference",
                o.id,
                cons,
                own_ends(st, o.id),
                text,
                bonus=1,
                meta_anchor=last["meta"].get("anchor"),
            )
    if kind == "earlier":
        if st.t < 2:
            return None
        recent = {i for _, i in st.placed[-1:]}
        cands = []
        for _turn, oid in st.placed:
            if oid in recent or oid not in D or oid in st.id2ref:
                continue
            if sum(1 for _, j in st.placed if j == oid) != 1:
                continue
            o = D[oid]
            same = [b for b in D.values() if b.category == o.category and b.id != oid]
            if not same or any(j == b.id for _, j in st.placed for b in same):
                continue
            cands.append(oid)
        x = pick(st, cands)
        if x is None:
            return None
        X = D[x]
        ys = [o for o in D.values() if o.id != x and o.category in BESIDE_OK]
        y = pick(st, ys)
        if y is None or (dy := desc(st, y.id)) is None:
            return None
        pred = "beside" if y.category not in ev.FRONTLESS else "near"
        text = f"Move the {nm(X.category)} you moved earlier next to {dy}."
        return _move(
            st,
            "reference",
            x,
            [con("edit", pred, x, y.id)],
            own_ends(st, x),
            text,
            bonus=1,
            meta_anchor=y.id,
        )
    return None


# ------------------------------------------------------------------ correction


def correction(st):
    last = st.turns[-1] if st.turns else None
    if not last or last["type"] in ("undo", "delete", "swap") or len(last["targets"]) != 1:
        return None
    x = last["targets"][0]
    D = st.D()
    if x not in D:
        return None
    a = last["meta"].get("anchor")
    kind = st.rng.choice(
        [
            "further",
            "further",
            "much",
            "cm_further",
            "closer",
            "cm_closer",
            "wall_closer",
            "instead_obj",
            "instead_wall",
        ]
    )
    if kind in ("further", "much", "cm_further", "closer", "cm_closer"):
        if a is None or (a not in WALLS and a not in D):
            return None
        da = adesc(st, a)
        if da is None:
            return None
        if kind in ("further", "much", "cm_further"):
            if kind == "further":
                delta, text = (
                    None,
                    st.rng.choice(
                        [
                            f"A bit further from {da}.",
                            f"Move it slightly further from {da}.",
                            f"Slightly further away from {da}, please.",
                        ]
                    ),
                )
            elif kind == "much":
                delta, text = (
                    0.30,
                    st.rng.choice(
                        [
                            f"Much further from {da}.",
                            f"Move it a good bit further from {da}.",
                            f"A lot further from {da}, please.",
                        ]
                    ),
                )
            else:
                n = st.rng.choice([20, 30, 40, 50])
                delta, text = n / 100, f"Move it {n} cm further from {da}."
            ends = {
                c["cid"]
                for c in st.standing
                if c["sid"] == x and c["aid"] == a and c["predicate"] in ("near", "beside")
            }
            cons = [con("edit", "away_from", x, a, delta)]
        else:
            if kind == "closer":
                delta, text = (
                    None,
                    st.rng.choice([f"A bit closer to {da}.", f"Move it slightly closer to {da}."]),
                )
            else:
                n = st.rng.choice([10, 20, 30])
                delta, text = n / 100, f"Move it {n} cm closer to {da}."
            ends = set()
            cons = [con("edit", "toward", x, a, delta)]
        bonus = 1 if delta and delta > 0.1 else 0
        return _move(st, "correction", x, cons, ends, text, bonus=bonus, meta_anchor=a)
    if kind == "wall_closer":
        w = st.rng.choice(WALLS)
        text = st.rng.choice(
            [f"A bit closer to the {w} wall.", f"Move it slightly towards the {w} wall."]
        )
        return _move(st, "correction", x, [con("edit", "toward", x, w)], set(), text, meta_anchor=w)
    if kind == "instead_obj":
        ys = [o for o in D.values() if o.id != x and o.id != a and o.category in BESIDE_OK]
        y = pick(st, ys)
        if y is None or (dy := desc(st, y.id)) is None:
            return None
        pred = "beside" if y.category not in ev.FRONTLESS else "near"
        text = st.rng.choice(
            [f"Actually, put it next to {dy} instead.", f"Actually, move it next to {dy} instead."]
        )
        return _move(
            st,
            "correction",
            x,
            [con("edit", pred, x, y.id)],
            own_ends(st, x),
            text,
            meta_anchor=y.id,
        )
    if kind == "instead_wall":
        if D[x].category not in WALLABLE:
            return None
        w = st.rng.choice([w for w in WALLS if w != a])
        text = f"Actually, put it against the {w} wall instead."
        return _move(
            st,
            "correction",
            x,
            [con("edit", "against_wall", x, w)],
            own_ends(st, x),
            text,
            meta_anchor=w,
        )
    return None


# ------------------------------------------------------------------ add, delete, swap


def _new_id(st, cat):
    D = st.D()
    used = {o.id for o in D.values()} | set(st.id2ref)
    k = 1
    while f"{cat}_{k}" in used:
        k += 1
    return f"{cat}_{k}"


def _add(st, ttype, cat, rels, text, anchor=None, bonus=0, ref_xy=None):
    nid = _new_id(st, cat)
    w, d = CATALOGUE_SIZE[cat]
    proto = Box(id=nid, category=cat, x=0, z=0, yaw_deg=0, width=w, depth=d)
    cons = [con("edit", "exists", nid)] + [con(k, p, nid, a) for k, p, a in rels]
    D = st.D()
    if ref_xy is None and anchor is not None:
        ref_xy = (D[anchor].x, D[anchor].z) if anchor in D else None
    yaws = [0.0] if cat in ("lamp", "plant", "stool", "side_table") else [0.0, 90.0, 180.0, 270.0]
    r = search(st, proto, cons, set(), ref=ref_xy, yaw_default=yaws, need_change=False)
    if r is None:
        return None
    best, slack = r
    after = dict(D)
    after[nid] = best
    return P(
        ttype,
        text,
        [nid],
        cons,
        set(),
        after,
        [],
        slack_level(slack) + bonus,
        {"x": nid, "anchor": anchor, "slack": slack, "new": (nid, cat)},
        adds=[best],
    )


def add(st):
    D = st.D()
    cat = st.rng.choice(st.catalogue)
    kind = st.rng.choice(["beside", "beside", "near", "corner", "front", "wall"])
    if kind in ("beside", "near", "front"):
        pool = [
            o
            for o in D.values()
            if (kind != "front" or o.category in FRONT_OK)
            and (kind != "beside" or o.category in BESIDE_OK)
        ]
        y = pick(st, pool)
        if y is None or (dy := desc(st, y.id)) is None:
            return None
        if kind == "beside":
            pred = "beside" if y.category not in ev.FRONTLESS else "near"
            text = st.rng.choice(
                [f"Add a {nm(cat)} next to {dy}.", f"Put a new {nm(cat)} next to {dy}."]
            )
            return _add(st, "add", cat, [("edit", pred, y.id)], text, anchor=y.id)
        if kind == "near":
            text = f"Add a {nm(cat)} near {dy}."
            return _add(st, "add", cat, [("edit", "near", y.id)], text, anchor=y.id)
        if cat != "chair":
            return None
        text = f"Add a {nm(cat)} in front of {dy}."
        return _add(
            st,
            "add",
            cat,
            [("edit", "in_front_of", y.id), ("edit", "near", y.id)],
            text,
            anchor=y.id,
            bonus=1,
        )
    if kind == "corner":
        c = st.rng.choice(list(CORNERS))
        w1, w2 = CORNERS[c]
        xy = {"north": 0.0, "south": st.room.depth, "west": 0.0, "east": st.room.width}
        ref = (xy[w2], xy[w1])
        text = f"Add a {nm(cat)} in the {c} corner."
        return _add(
            st,
            "add",
            cat,
            [("edit", "near", w1), ("edit", "near", w2)],
            text,
            anchor=w1,
            ref_xy=ref,
        )
    if kind == "wall":
        if cat != "chair":
            return None
        w = st.rng.choice(WALLS)
        text = f"Add a chair against the {w} wall."
        return _add(st, "add", cat, [("edit", "against_wall", w)], text, anchor=w)
    return None


def delete(st):
    D = st.D()
    kind = st.rng.choice(["plain", "plain", "remove_move", "in_its_place"])
    pool = [o for o in D.values() if o.category not in ("bed", "wardrobe", "sofa", "counter")]
    z = pick(st, pool)
    if z is None or (dz := desc(st, z.id)) is None:
        return None
    if kind == "plain":
        text = st.rng.choice([f"Remove {dz}.", f"Take {dz} out of the room.", f"Get rid of {dz}."])
        after = {i: o for i, o in D.items() if i != z.id}
        return P(
            "delete",
            cap(text),
            [z.id],
            [con("edit", "absent", z.id)],
            set(),
            after,
            [],
            0,
            {"x": None, "anchor": None},
            deletes=[z.id],
        )
    after_base = {i: o for i, o in D.items() if i != z.id}
    xs = [o for o in D.values() if o.id != z.id and o.category in MOVABLE]
    x = pick(st, xs)
    if x is None or (dx := desc(st, x.id)) is None:
        return None
    zinv = {c["cid"] for c in st.standing if z.id in (c["sid"], c["aid"])}
    if kind == "remove_move":
        ys = [
            o
            for o in D.values()
            if o.id not in (x.id, z.id) and o.category in BESIDE_OK and ev.edge_distance(o, z) < 1.0
        ]
        y = pick(st, ys)
        if y is None or (dy := desc(st, y.id)) is None:
            return None
        pred = "beside" if y.category not in ev.FRONTLESS else "near"
        text = f"Remove {dz} and move {dx} next to {dy}."
        cons = [con("edit", "absent", z.id), con("edit", pred, x.id, y.id)]
        p = _move(
            st,
            "delete",
            x.id,
            cons,
            own_ends(st, x.id) | zinv,
            cap(text),
            bonus=1,
            meta_anchor=y.id,
            D_after=after_base,
            deletes=[z.id],
        )
    else:
        if GROUP.get(x.category) is None or GROUP.get(x.category) != GROUP.get(z.category):
            return None
        text = f"Remove {dz} and put {dx} where the {nm(z.category)} was."
        cons = [con("edit", "absent", z.id), con("edit", "takes_place_of", x.id, z.id)]
        p = _move(
            st,
            "delete",
            x.id,
            cons,
            own_ends(st, x.id) | zinv,
            cap(text),
            bonus=1,
            meta_anchor=None,
            D_after=after_base,
            deletes=[z.id],
        )
    if p:
        p["targets"] = [z.id, x.id]
        p["ends"] = own_ends(st, x.id)
    return p


def swap(st):
    D = st.D()
    pool = [o for o in D.values() if o.category in MOVABLE]
    if len(pool) < 2:
        return None
    x, y = pick(st, pool, 2)
    if abs(x.x - y.x) + abs(x.z - y.z) < 0.3:
        return None
    if GROUP.get(x.category) is None or GROUP.get(x.category) != GROUP.get(y.category):
        return None
    same = [o for o in D.values() if o.category == x.category]
    if x.category == y.category and len(same) == 2:
        text = st.rng.choice(
            [
                f"Swap the two {plural(x.category)}.",
                f"Swap the places of the two {plural(x.category)}.",
            ]
        )
    else:
        dx, dy = desc(st, x.id), desc(st, y.id)
        if dx is None or dy is None:
            return None
        text = st.rng.choice([f"Swap {dx} and {dy}.", f"Switch {dx} and {dy} around."])
    nx = x.model_copy(update={"x": y.x, "z": y.z})
    ny = y.model_copy(update={"x": x.x, "z": x.z})
    after = dict(D)
    after[x.id], after[y.id] = nx, ny
    from c5.scene import Scene

    sc = Scene(room_id=st.room.id, objects=list(after.values()), version=0)
    from core import physical_ok

    if not physical_ok(st.room, sc):
        return None
    cons = [con("edit", "takes_place_of", x.id, y.id), con("edit", "takes_place_of", y.id, x.id)]
    if not all(met(c, D, after, st.room) for c in st.standing):
        return None
    return P(
        "swap",
        cap(text),
        [x.id, y.id],
        cons,
        set(),
        after,
        [x.id, y.id],
        1,
        {"x": None, "anchor": None},
    )


BUILDERS = {
    "simple": simple,
    "constraint": constraint,
    "reference": reference,
    "correction": correction,
    "add": add,
    "delete": delete,
    "swap": swap,
}
