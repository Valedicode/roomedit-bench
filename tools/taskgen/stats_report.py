import json
import sys
from collections import Counter
from pathlib import Path

g = Path(sys.argv[1])
tasks = Path(sys.argv[2])
old_rooms = {json.loads(p.read_text())["room"]["id"] for p in tasks.glob("*.task.json")}
old_ids = {p.name[:-10] for p in tasks.glob("*.task.json")}
new = [json.loads(p.read_text()) for p in g.glob("*.task.json")]
print(
    "room id clash:",
    sorted({t["room"]["id"] for t in new} & old_rooms),
    "dialogue id clash:",
    sorted({t["dialogue"]["id"] for t in new} & old_ids),
)
metas = [json.loads(p.read_text()) for p in (g / "meta").glob("*.json")]
tl = Counter(pair for m in metas for pair in zip(m["types"], m["levels"], strict=True))
types = ["simple", "constraint", "reference", "correction", "add", "delete", "swap", "undo"]
n = sum(tl.values())
print(f"{'type':12}{'E':>4}{'M':>4}{'H':>4}{'all':>5}")
for ty in types:
    e, m_, h = (tl[(ty, k)] for k in range(3))
    print(f"{ty:12}{e:>4}{m_:>4}{h:>4}{e + m_ + h:>5}  {100 * (e + m_ + h) / n:.0f}%")
lv = Counter(lvl for m in metas for lvl in m["levels"])
print(
    "levels E/M/H",
    lv[0],
    lv[1],
    lv[2],
    f"-> hard {100 * lv[2] / n:.0f}%, hard excl. undo {100 * lv[2] / (n - tl[('undo', 0)]):.0f}%",
)
print("turns/dialogue", Counter(len(m["types"]) for m in metas))
print("objects/scene", Counter(len(t["scene"]["objects"]) for t in new))
golds = [json.loads(p.read_text()) for p in (g / "gold").glob("*.json")]
cons = [c for gd in golds for t in gd["turns"] for c in t["constraints"]]
print(
    "constraints",
    Counter(c["kind"] for c in cons),
    "turns with >=2 constraints",
    sum(1 for gd in golds for t in gd["turns"] if len(t["constraints"]) >= 2),
    "turns with ends",
    sum(1 for gd in golds for t in gd["turns"] if t["ends"]),
)
print("predicates", dict(Counter(c["predicate"] for c in cons).most_common()))
