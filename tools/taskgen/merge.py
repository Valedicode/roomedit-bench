"""Merge the per-room outputs, give rooms readable ids, and summarise: python merge.py <gen_dir>"""

from __future__ import annotations

import json
import shutil
import sys
from collections import Counter
from pathlib import Path

RENAME = {
    "bedroom_c": "bedroom_large",
    "living_c": "living_large",
    "office_c": "shared_office",
    "dining_c": "dining_large",
    "kids_room": "kids_room",
    "hallway": "hallway",
    "studio_c": "studio_large",
    "meeting_room": "meeting_room",
    "library": "library",
    "guest_room": "guest_room",
    "dev_study": "study_room",
}


def main():
    g = Path(sys.argv[1])
    out = g / "all"
    if out.exists():
        shutil.rmtree(out)
    for sub in ("gold", "oracle", "meta"):
        (out / sub).mkdir(parents=True)
    review = []
    for d in sorted(g.glob("out_*")):
        rid = d.name[4:]
        new = RENAME[rid]
        for task in sorted(d.glob("*.task.json")):
            old_id = task.name[: -len(".task.json")]
            did = new + old_id[len(rid) :]
            t = json.loads(task.read_text())
            t["room"]["id"] = t["scene"]["room_id"] = t["dialogue"]["room_id"] = new
            t["dialogue"]["id"] = did
            (out / f"{did}.task.json").write_text(json.dumps(t, indent=2) + "\n", newline="\n")
            gd = json.loads((d / "gold" / f"gold_{old_id}.json").read_text())
            gd["dialogue_id"] = did
            (out / "gold" / f"gold_{did}.json").write_text(
                json.dumps(gd, indent=2) + "\n", newline="\n"
            )
            od = json.loads((d / "oracle" / f"{old_id}.oracle.json").read_text())
            od["dialogue_id"] = did
            (out / "oracle" / f"{did}.oracle.json").write_text(
                json.dumps(od, indent=2) + "\n", newline="\n"
            )
            m = json.loads((d / "meta" / f"{old_id}.json").read_text())
            m["dialogue_id"] = did
            (out / "meta" / f"{did}.json").write_text(json.dumps(m) + "\n", newline="\n")
            lv = "EMH"
            review.append(f"## {did} ({len(t['scene']['objects'])} objects)")
            for turn, lvl in zip(t["dialogue"]["turns"], m["levels"], strict=True):
                review.append(f"- [{turn['type']}, {lv[lvl]}] {turn['text']}")
            review.append("")
    (g / "review.md").write_text("\n".join(review) + "\n", newline="\n")
    metas = [json.loads(p.read_text()) for p in (out / "meta").glob("*.json")]
    types = Counter(t for m in metas for t in m["types"])
    levels = Counter(lvl for m in metas for lvl in m["levels"])
    print("dialogues", len(metas), "turns", sum(types.values()))
    print("types", dict(types))
    print("levels E/M/H", levels[0], levels[1], levels[2])


if __name__ == "__main__":
    main()
