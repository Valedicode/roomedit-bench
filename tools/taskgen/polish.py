"""Wording-only fixes on merged drafts; gold and oracle are untouched.

Usage: python polish.py <draft_dir> [--dry]
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from dialogue import nm

WALLS = {"north", "south", "east", "west"}


def anchor_of(turn_gold):
    for c in turn_gold["constraints"]:
        if c["kind"] == "edit" and c.get("anchor") and c["anchor"] not in WALLS:
            return c["anchor"]
    return None


def main():
    root = Path(sys.argv[1])
    dry = "--dry" in sys.argv
    for tp in sorted(root.glob("*.task.json")):
        t = json.loads(tp.read_text())
        did = t["dialogue"]["id"]
        gold = json.loads((root / "gold" / f"gold_{did}.json").read_text())["turns"]
        orc = json.loads((root / "oracle" / f"{did}.oracle.json").read_text())["turns"]
        cats = {o["id"]: o["category"] for o in t["scene"]["objects"]}
        for r in orc:
            for b in r["reply"].get("adds", []) or []:
                cats.setdefault(b["id"], b["category"])
        turns = t["dialogue"]["turns"]
        changed = False
        for i, turn in enumerate(turns):
            s = old = turn["text"]
            # 1. adding a second object of a category named as the anchor: "another"
            m = re.match(
                r"^(Add a|Now add a|Put a new) (.+?) (next to|near|in front of) (the .+|it)\.$", s
            )
            if m:
                cat = m.group(2)
                same = m.group(4).startswith(f"the {cat}")
                if m.group(4) == "it" and i > 0:
                    prev_ids = [u["id"] for u in orc[i - 1]["reply"].get("updates", [])] + [
                        b["id"] for b in orc[i - 1]["reply"].get("adds", [])
                    ]
                    same = any(nm(cats.get(p, "")) == cat for p in prev_ids)
                if same:
                    lead = (
                        "Now add another"
                        if m.group(1) == "Now add a"
                        else "Put another"
                        if m.group(1) == "Put a new"
                        else "Add another"
                    )
                    s = f"{lead} {cat} {m.group(3)} {m.group(4)}."
            # 2. clumsy near phrasing
            s = re.sub(r"^Move (.+) closer to (.+), near it\.$", r"Bring \1 over near \2.", s)
            # 3. take-the-place with two objects of one category
            m = re.match(
                r"^Remove (the (\w[\w ]*?)(?: that is| closest).*) and put "
                r"(the (.+?)(?: that is| closest).*) where the (.+) was\.$",
                s,
            )
            if m and m.group(2) == m.group(4) and not m.group(5).startswith("removed "):
                s = s[: s.rindex(" where the ")] + f" where the removed {m.group(5)} was."
            # 4. "do the same with the other X" right after an add: say what to do
            m = re.match(r"^(?:Now )?[Dd]o the same with the other (.+)\.$", s)
            if m and i > 0 and orc[i - 1]["reply"].get("adds"):
                s = f"Now move the other {m.group(1)} there as well."
            # 5. a correction that re-describes last turn's anchor differently: "that X"
            if turn["type"] == "correction" and i > 0:
                a, pa = anchor_of(gold[i]), anchor_of(gold[i - 1])
                m = re.search(r"(closer to|further from|further away from|towards) (the [^.,]+)", s)
                qualified = m and (" that is " in m.group(2) or " closest " in m.group(2))
                if a and a == pa and qualified and m.group(2) not in turns[i - 1]["text"]:
                    cat = cats.get(a) or a.split("@")[0].lstrip("+")
                    n = nm(cat)
                    prev_pred = next(
                        c["predicate"] for c in gold[i - 1]["constraints"] if c.get("anchor") == pa
                    )
                    if turns[i - 1]["text"].count(f"the {n}") > 1 and prev_pred in (
                        "beside",
                        "near",
                    ):
                        s = s.replace(m.group(2), f"the {n} it is next to")
                    else:
                        s = s.replace(m.group(2), f"that {n}")
            if s != old:
                print(f"{did} t{i}: {old}\n{'':>{len(did)}}  -> {s}")
                turn["text"] = s
                changed = True
        if changed and not dry:
            tp.write_text(json.dumps(t, indent=2) + "\n", newline="\n")


if __name__ == "__main__":
    main()
