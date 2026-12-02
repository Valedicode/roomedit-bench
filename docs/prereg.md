# Pre-registration

## Hypotheses

Taken from `docs/PLAN.md` §5.5. A is Direct pose patch, B0 is Typed action + solver, and
"feedback" is the checker with at most two retries (A+C, B).

- **H1:** B0 > A.
- **H2:** feedback helps both formats (A+C > A and B > B0).
- **H3:** the feedback gain is larger for Direct than for Typed.
- **H4:** the Typed advantage is largest on correction, undo and reference turns, with a lower
  unintended-change rate.

## Conditions

| Condition | Reply format | Checker feedback |
|---|---|---|
| A | Direct pose patch | off |
| A+C | Direct pose patch | on, at most 2 retries |
| B0 | Typed action + solver | off |
| B | Typed action + solver | on, at most 2 retries |

All four share the scene serialisation, history, preamble and retry budget; one schema-repair
retry is allowed in every condition. Feedback uses physical validity and the model's own
declared intent, never gold.

## Metrics

- **Primary:** dialogue success, the chain-AND over all turns of a dialogue (every goal met,
  scene physically valid, every standing constraint kept at each turn) plus a valid final scene.
- **Secondary, per turn:** turn All-Goal, goal fraction (GF), preservation rate (PR),
  unintended-change rate (UCR) and mean displacement of untargeted objects, retention of earlier
  constraints at the final turn, invalid placements (collision, out of bounds, blocked door),
  reference accuracy, turns to success, parse-failure rate, calls, tokens, latency and cost.
- Per-turn success is also reported by turn index and by turn type, next to chain success.
- Thresholds are in `docs/relations.md`; the metric definitions are implemented in
  `c5/evaluate.py` and described in `docs/gold-format.md` §6.

## Models and runs

Every model runs at its provider defaults: no temperature or reasoning setting is sent, and
each is pinned to its own provider with no fallback (`c5/models.py`).

| Short name | Tier | Slug | Provider pin |
|---|---|---|---|
| `haiku` | budget | `anthropic/claude-haiku-5.5` | anthropic |
| `luna` | budget | `openai/gpt-6-luna` | openai |
| `flash-lite` | budget | `google/gemini-3.5-flash-lite` | google-ai-studio |
| `sonnet` | everyday | `anthropic/claude-sonnet-5.5` | anthropic |
| `terra` | everyday | `openai/gpt-6.1-terra` | openai |
| `hydrogen` | everyday | `google/gemini-4-hydrogen` | google-ai-studio |
| `opus` | balanced | `anthropic/claude-opus-5.5` | anthropic |
| `sol` | balanced | `openai/gpt-6.2-sol` | openai |
| `neon` | balanced | `google/gemini-4-neon` | google-ai-studio |
| `fable` | frontier | `anthropic/claude-fable-5.2` | anthropic |
| `astra` | frontier | `openai/gpt-6.2-astra` | openai |
| `carbon` | frontier | `google/gemini-4-carbon` | google-ai-studio |
| `flash` (reference, pilot) | reference | `deepseek/deepseek-v4-flash-0731` | deepinfra/fp8 |

- The budget and everyday tiers are run first; balanced and frontier are run last, if credits
  allow. [Kevin to confirm which tiers are in the primary analysis.]
- **Seeds:** a seed is a repeated call, not a setting. A seed is sent only to models that accept
  one (not the Claude models); it is part of the cache key for every model. The test split is
  run only after the `v-freeze` tag. [Kevin to confirm the number of seeds per tier; the Plan
  proposes three, with two on the strongest models if cost requires.]

## Statistics

Taken from `docs/PLAN.md` §5.5 and the stats plan. The analysis code (`c5/stats.py`) is written from this section before any test run.

- **Primary analysis:** room-clustered paired bootstrap on dialogue success averaged over seeds,
  for the contrasts of H1 to H3 within each model, with confidence intervals. The 2×2
  interaction (format × feedback) is estimated the same way.
- **Secondary:** the same on turn-level success, by turn type (H4); McNemar's test on paired
  dialogue outcomes.
- The test split has 12 rooms, so confidence intervals are wide; with this size only large
  effects (roughly 15 to 20 percentage points) are expected to be clear. Results are reported
  with intervals, not only significance.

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
