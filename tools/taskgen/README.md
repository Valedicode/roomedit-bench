# taskgen: drafting test dialogues

Seeded generator for the test batch 3 drafts (`tasks/` ids such as `bedroom_large_01`). It
writes drafts to an output folder; the author reviews the texts and gold, then copies the
files into `tasks/` by hand. It never reads or writes `tasks/gold/`.

## How a dialogue is drafted

1. `rooms.py` places a room's furniture with a seeded random placer: every object meets its
   layout rule (against a wall, beside an anchor, ...) and the scene is physically valid.
2. `build.py` picks each turn's type against target shares (simple, constraint, reference,
   correction, add, delete, swap, undo) and a wanted difficulty level.
3. `templates.py` proposes a turn (text, gold constraints, ends) and `dialogue.search` solves
   it on a 0.05 m grid with the predicates of `c5.evaluate`, keeping every constraint still
   standing from earlier turns. The best pose (least displacement, then least rotation) is the
   oracle reply, so every drafted gold is satisfiable by construction.
4. Difficulty is the slack: the number of physically valid poses that meet the turn and all
   standing constraints. At most 15 is hard, at most 80 medium, otherwise easy. A dialogue
   is kept only with at least two hard turns.
5. `merge.py` renames rooms to their final ids, `polish.py` applies wording-only fixes
   (gold and oracle untouched), and `review_sheet.py` lists each turn with its drafted gold.

After the drafts are copied into `tasks/`, `make check-gold` and an oracle replay
(`python -m c5.run --backend oracle --split test`, then `c5.evaluate score`) re-check them.

## Reproduce

```
bash tools/taskgen/make_test_set.sh <out_dir>
```

Generation is seeded (`random.Random(f"{seed}-{room}-{attempt}")`); the ten rooms run in
parallel and take roughly an hour in total.
