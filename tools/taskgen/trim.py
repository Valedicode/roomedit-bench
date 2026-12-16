"""Drop the last turn of a merged draft: python trim.py <tasks_dir> <dialogue_id>"""

import json
import sys
from pathlib import Path

root, did = Path(sys.argv[1]), sys.argv[2]
files = {
    "task": root / f"{did}.task.json",
    "gold": root / "gold" / f"gold_{did}.json",
    "oracle": root / "oracle" / f"{did}.oracle.json",
    "meta": root / "meta" / f"{did}.json",
}
d = {k: json.loads(p.read_text()) for k, p in files.items()}
d["task"]["dialogue"]["turns"].pop()
d["gold"]["turns"].pop()
d["oracle"]["turns"].pop()
for k in ("levels", "slack", "types"):
    d["meta"][k].pop()
for k, p in files.items():
    p.write_text(json.dumps(d[k], indent=None if k == "meta" else 2) + "\n", newline="\n")
print(did, "now", len(d["task"]["dialogue"]["turns"]), "turns")
