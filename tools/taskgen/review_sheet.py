import json
import sys
from pathlib import Path

g = Path(sys.argv[1])
out = []
lv = "EMH"


def fmt(c):
    s = (
        f"{c['kind']} {c['predicate']}({c['subject']}"
        + (f", {c['anchor']}" if c.get("anchor") else "")
        + ")"
    )
    return s + (f" delta={c['delta']}" if "delta" in c else "")


for p in sorted(g.glob("*.task.json")):
    t = json.loads(p.read_text())
    did = t["dialogue"]["id"]
    gd = json.loads((g / "gold" / f"gold_{did}.json").read_text())["turns"]
    m = json.loads((g / "meta" / f"{did}.json").read_text())
    objs = ", ".join(f"{o['id']}" for o in t["scene"]["objects"])
    out += [f"## {did}", f"Room {t['room']['width']}x{t['room']['depth']} m; objects: {objs}", ""]
    for turn, g1, lvl in zip(t["dialogue"]["turns"], gd, m["levels"], strict=True):
        out.append(f"{turn['idx']}. [{turn['type']}, {lv[lvl]}] {turn['text']}")
        bits = [f"{c['id']}: {fmt(c)}" for c in g1["constraints"]]
        if g1["ends"]:
            bits.append("ends " + ",".join(g1["ends"]))
        if "undoes" in g1:
            bits.append(f"undoes turn {g1['undoes']}")
        out.append(f"   targets {g1['targets']} | " + "; ".join(bits))
    out.append("")
(g.parent / "review.md").write_text("\n".join(out) + "\n", newline="\n")
print(len(out), "lines")
