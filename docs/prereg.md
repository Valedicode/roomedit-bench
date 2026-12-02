# Pre-registration

## Task set

The test split has 78 dialogues (403 turns) in 12 rooms. The dev split has 13 dialogues
(59 turns) in 7 rooms and is used only for piloting. Task files, gold constraints and
oracle replies are in `tasks/`. The gold format and the authoring rules are in
`docs/gold-format.md`.

| Turn type | simple | constraint | reference | correction | add | delete | swap | undo |
|---|---|---|---|---|---|---|---|---|
| Test turns | 71 | 68 | 56 | 62 | 49 | 35 | 25 | 37 |

### Construction

- **Individually drafted dialogues (4 in test):** `workroom_01`, `workroom_02`, `kitchen_01`
  and `kitchen_02`. Each was drafted one at a time on a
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

- `check-gold` reports no problems on all 91 task files (78 test, 13 dev).
- Each test dialogue's oracle replies were replayed through the executor and checker and
  scored with `c5/evaluate.py`. In all 403 test turns every goal is met, the scene is
  physically valid and every standing constraint is kept.
- **Moved from test to dev:** `studio_01`, `studio_02` and `lounge_01` (drafted like the
  four above) were run in a mini-pilot (DeepSeek V4 Flash, all four conditions, 2 seeds).
  After seeing the results, the preamble gained the line that "next to" means beside, and
  the difficulty level of these three was kept for the test set. They are therefore in dev.
  No test dialogue has been run on a model.
- **Dev dialogues added:** `study_room_01` to `study_room_03` (16 turns, one dev-only room)
  were generated with `--split=dev --need-forbid`, so the pilot also covers "but not"
  instructions.
- **Typed realisability:** `tools/typed_oracle.py` searches for typed replies that carry out
  every turn. With all changes below, it finds replies for all 91 dialogues (403 test and
  59 dev turns). Four test turns are reachable only if an earlier turn is answered differently
  from the first obvious reply: `kids_room_06` turn 4, `shared_office_02` turn 3,
  `studio_large_01` turn 4 and `studio_large_03` turn 1 (turns counted from 0).
- **Re-annotation:** 10 dialogues (seed 1130: `bedroom_large_03`, `kitchen_02`, `library_01`,
  `library_07`, `living_large_02`, `living_large_05`, `meeting_room_02`, `shared_office_01`,
  `studio_large_01`, `studio_large_04`) were annotated again from the task files alone.
  47 of 49 turns agree fully; all 83 constraints match. The two differences are in which
  earlier constraints a turn ends: `library_01` turn 3 and `meeting_room_02` turn 1.

### Changes made after the pilot

All of these were made before any test dialogue was run on a model.

- Negated relations (`not_near`, `not_beside`, `not_in_front_of`, `not_behind`) for both
  formats, so a "but not" instruction can be carried out in the typed format as well. Before
  this, 0 of 33 such turns could be carried out by the typed oracle.
- `in_place_of`, for a one-way replacement.
- Typed solver: a blocked nudge takes the smallest equal move; a move may turn to keep an
  earlier `facing`.
- Door rule: in a room with two or more doors, a door counts as open when its region is at
  least half the size of the largest (one door: the largest region, as before). The preamble
  states this.
- Model settings: no temperature or reasoning setting is sent; every model runs at its
  provider defaults.
- The test split cannot be run on a model before the `v-freeze` tag exists.
