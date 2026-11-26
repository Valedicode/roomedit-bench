# Pre-registration

## Task set

The test split has 81 dialogues (418 turns) in 14 rooms. The dev split has 7 dialogues
(28 turns) in 4 rooms and is used only for the pilot. Task files, gold constraints and
oracle replies are in `tasks/`. The gold format and the authoring rules are in
`docs/gold-format.md`.

| Turn type | simple | constraint | reference | correction | add | delete | swap | undo |
|---|---|---|---|---|---|---|---|---|
| Test turns | 76 | 70 | 59 | 64 | 50 | 35 | 26 | 38 |

### Construction

- **Individually drafted dialogues (7):** `studio_01`, `studio_02`, `lounge_01`, `workroom_01`,
  `workroom_02`, `kitchen_01` and `kitchen_02`. Each was drafted one at a time on a
  separately designed room. They aim at hard turns: little free floor, several constraints still
  standing from earlier turns, and objects of the same category that must be told apart.
- **Generated dialogues (74):** the rest were drafted with the seeded generator in
  `tools/taskgen` (`tools/taskgen/README.md`; reproduce with `make_test_set.sh`). Ten rooms,
  7 to 12 objects each, several with two or three doors. Each dialogue is built in five
  steps:
  1. A seeded placer lays out the room. Every object meets its layout rule and the scene is
     physically valid.
  2. Each turn's type is drawn against target shares: simple .16, constraint .17,
     reference .17, correction .17, add .11, delete .07, swap .06, undo .09. Dialogues are
     4 to 6 turns long.
  3. Each proposed turn (text, gold constraints, `ends`) is solved on a 0.05 m grid with the
     predicates of `c5/evaluate.py`, keeping every constraint that still stands. Every gold
     is therefore satisfiable. The chosen pose (least displacement, then least rotation)
     becomes the oracle reply.
  4. Objects are referred to by unique descriptions ("the chair that is by the TV stand",
     "the lamp closest to the north wall").
  5. Wording-only fixes are applied afterwards; gold and oracle are unchanged. These cover:
     "another" for a second object of a named category, "where the removed X was" when two
     objects share a category, an explicit verb after an add ("move the other plant there as
     well"), and "that X" when a correction re-describes the previous anchor. One repeated
     final turn was dropped (`library_07`).
- **Gold:** the author saved the gold files in `tasks/gold/`.

### Difficulty

- **Slack:** the number of physically valid poses on the 0.05 m grid that meet the turn's
  constraints and every standing constraint. Above 80 such poses, physical validity is
  checked on a random sample of 80 and the share is scaled up. Hard is at most 15, medium at
  most 80, easy above 80.
- **Selection:** a generated dialogue is kept only if it has at least two hard turns.
- **Profile of the 74 generated dialogues (383 turns):** 173 hard (45%), 131 medium, 79 easy.
  36 of the easy turns are undo turns, which are easy by design. Without them, 50% of turns
  are hard.
- **Other pressure on the model:**
  - 216 turns carry two or more constraints.
  - 32 forbid a relation ("... but not near the lamp").
  - 80 end earlier constraints.
  - References reach back to earlier objects; corrections chain; deletes cancel the
    constraints that stood on the deleted object.

### Checks before the freeze

- `check-gold` reports no problems on all 88 task files.
- Each test dialogue's oracle replies were replayed through the executor and checker and
  scored with `c5/evaluate.py`. In all 418 test turns every goal is met, the scene is
  physically valid and every standing constraint is kept.
- **Test dialogues seen by a model before the freeze:** `studio_01`, `studio_02` and
  `lounge_01` were run in a mini-pilot (DeepSeek V4 Flash, all four conditions, 2 seeds).
  After seeing the results, the preamble gained the line that "next to" means beside, and
  the difficulty level of these three was kept for the rest of the test set. No other test
  dialogue was run on a model.
