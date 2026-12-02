# Gold format

Thresholds come only from `relations.md`, which also defines the structural checks in
section 4.

## 1. Files

```
tasks/<dialogue_id>.task.json          room, starting scene, dialogue, catalogue (read by the runner)
tasks/gold/gold_<dialogue_id>.json     gold constraints (read ONLY by evaluate.py)
tasks/oracle/<dialogue_id>.oracle.json reference typed replies, for the realisability check only
```

- The repository's read-deny rule for gold (`**/tasks/**/gold*`) covers both the `gold/` folder
  and file names starting with `gold`.
- The task file never contains gold (`Dialogue` has no gold field and `Task` forbids extra
  fields), so the runner cannot see it even by accident.
- The oracle file is not gold: it is one valid way to carry out each instruction, written as a
  typed reply per turn. It is read only by a dedicated `oracle` backend of the runner, never in
  experiment runs (section 7).

## 2. Example

The fixture dialogue, with turn 3 reworded to a single-step undo (authoring rule 1):

```json
{
  "dialogue_id": "fx_dialogue_1",
  "turns": [
    {"turn_idx": 0, "targets": ["chair_1"],
     "constraints": [
       {"id": "c1", "kind": "edit", "predicate": "beside", "subject": "chair_1", "anchor": "desk_1"}
     ]},
    {"turn_idx": 1, "targets": ["chair_1"],
     "constraints": [
       {"id": "c2", "kind": "edit", "predicate": "facing", "subject": "chair_1", "anchor": "desk_1"}
     ]},
    {"turn_idx": 2, "targets": ["chair_1"], "undoes": 1}
  ]
}
```

Dialogue text: "Move the chair next to the desk." / "Now turn it to face the desk." /
"Undo that."

After turn 2, the scene must match the run's own scene from before turn 1. `c2` ends because its
turn was undone, and `c1` (beside) still stands.

A second example covering add, delete, swap, correction and forbid:

```json
{
  "dialogue_id": "office_07",
  "turns": [
    {"turn_idx": 0, "targets": ["+lamp@0"],
     "constraints": [
       {"id": "c1", "kind": "edit", "predicate": "exists", "subject": "+lamp@0"},
       {"id": "c2", "kind": "edit", "predicate": "near", "subject": "+lamp@0", "anchor": "desk_1"}
     ]},
    {"turn_idx": 1, "targets": ["chair_1"],
     "constraints": [
       {"id": "c3", "kind": "edit", "predicate": "against_wall", "subject": "chair_1", "anchor": "west"},
       {"id": "c4", "kind": "forbid", "predicate": "in_front_of", "subject": "chair_1", "anchor": "shelf_1"}
     ]},
    {"turn_idx": 2, "targets": ["chair_1"],
     "constraints": [
       {"id": "c5", "kind": "edit", "predicate": "away_from", "subject": "chair_1", "anchor": "desk_1",
        "delta": 0.30}
     ]},
    {"turn_idx": 3, "targets": ["sofa_1", "armchair_1"],
     "constraints": [
       {"id": "c6", "kind": "edit", "predicate": "takes_place_of", "subject": "sofa_1", "anchor": "armchair_1"},
       {"id": "c7", "kind": "edit", "predicate": "takes_place_of", "subject": "armchair_1", "anchor": "sofa_1"}
     ]},
    {"turn_idx": 4, "targets": ["plant_1"],
     "constraints": [
       {"id": "c8", "kind": "edit", "predicate": "absent", "subject": "plant_1"}
     ]}
  ]
}
```

Dialogue text: "Add a lamp near the desk." / "Put the chair against the west wall, but not in
front of the shelf." / "Move it a good bit further from the desk." / "Swap the sofa and the
armchair." / "Remove the plant."

## 3. Fields

**GoldDialogue**
- `dialogue_id`: must match the task file.
- `turns`: one entry per dialogue turn, in order, with `turn_idx` equal to `Turn.idx`.

**GoldTurn**
- `turn_idx`: the turn.
- `targets`: the objects the instruction asks to change, including new objects (`+lamp@0`) and
  deleted ones. For a reference turn ("move it"), this is the referent. Every other object is
  implicitly preserved. Not used on undo turns: there the undo check covers every object,
  because what an undo must change depends on what the run did in the undone turn.
- `constraints`: what must be true after this turn (default `[]`).
- `ends`: ids of earlier constraints this instruction replaces, for example "actually, put it
  by the window instead" ends the earlier placement (default `[]`).
- `undoes`: for an undo turn, the index of the turn being undone (default `null`).

**Constraint**
- `id`: unique within the dialogue (`c1`, `c2`, ...).
- `kind`:
  - `edit`: the instruction asks for it. Must hold.
  - `preserve`: the instruction says to keep something that already holds ("but keep it facing
    the window"). Must hold.
  - `forbid`: the instruction says it must not happen. Must NOT hold.
- `predicate`: one of the ten relations, or one of the structural predicates in section 4.
- `subject`: an object reference (see below).
- `anchor`: an object reference, a wall (`north`, `south`, `east`, `west`) or `null` (only for
  `against_wall` with any wall, and for the one-object predicates).
- `delta`: metres, `away_from` and `toward` only. Default `null`, which means the 0.10 m in
  `relations.md`. Set it only from the fixed wording mapping in authoring rule 8.

The three kinds stay (decided 2026-11-19): `edit` and `preserve` are checked the same way, and
the label records whether the user asked for a change or for something to stay, so goals and
protections can be reported apart.

**Object references**
- An id from the starting scene, such as `chair_1`.
- `+<category>@<turn>` for the object of that category added in that turn, such as `+lamp@0`. The
  model chooses the new id, so gold never relies on it (conventions.md).
- Resolution happens once, at turn t: the object present after turn t and not before it, whose
  category equals `<category>`. From then on the reference follows that object's id. None or
  more than one match means unresolved, and every constraint that uses it fails.
- Exact category matching is safe because both arms can only add catalogue categories: the
  typed `add` needs the catalogue size, and the executor refuses a Direct add whose category is
  not in the catalogue (decided 2026-11-19; both prompts ask for catalogue categories).

## 4. Predicates beyond the ten relations

Their definitions live in `relations.md` ("Structural checks"), using its "moved" tolerance
(0.05 m, 5°). In short: `exists(a)` and `absent(a)` for adds and deletes, `takes_place_of(a, b)`
for swaps (a swap is two of these), and the undo check for `undoes: k`.

Undo compares with the run's own history, not with a gold pose: "undo" means "back to whatever
your scene was".

Accepted edge case (2026-11-19): if the run's turn k was a no-op, the scene before turn k equals
the scene after it, so the correct undo changes nothing. A typed `undo` then reverts an older
change instead (it reverts the last turn that changed anything) and fails the check. This is
rare and is reported as an ordinary failed turn.

## 5. What carries forward

Constraints accumulate over a dialogue. After turn t, a constraint from an earlier turn is
**standing** unless:

- a later turn lists it in `ends`;
- its turn was undone (`undoes`);
- it is one-turn only: `away_from`, `toward` and `takes_place_of` compare with the previous
  scene, so they are checked only in their own turn;
- its subject or anchor was removed by a later turn whose gold says `absent`.

Standing constraints are checked again after every later turn. `exists` and `absent` carry
forward: a deleted object should stay deleted.

One-turn checks are still protected afterwards: in later turns their object is not a target,
so moving it back counts as an unintended change. Carrying them forward would count the same
thing twice. (These carry-forward rules were accepted on 2026-11-19.)

Checker and gold may disagree on distances, by design: a model's declared `away_from` carries no
distance, so the checker tests the 0.10 m default, while gold can require 0.30 m from the
instruction's wording. The checker never sees gold (hard rule 4), so the model has to take the
distance from the instruction.

## 6. What the evaluator computes per turn

The evaluator replays s_0 (task scene) and s_t (`scene_after` of each committed turn) from the
logs. After each turn t it reports:

| Check set | Contents | Supports |
|---|---|---|
| goals | this turn's constraints, plus its undo check | Turn All-Goal, GF (partial credit) |
| standing | earlier constraints still in force | retention, PR |
| physical | collision, bounds, door path (`relations.md` thresholds) | invalid placements |
| unintended | non-targets moved by more than 0.05 m or 5°, or removed | UCR, mean stable displacement, objects removed |
| reference | for reference turns: did a target change, and no other object of the same category | reference accuracy |

UCR (unintended change rate, from MUSE) is the share of non-target objects that changed: moved by
more than 0.05 m, turned by more than 5°, or removed.

Chain success, turns-to-success, cost and parse failures come from the logs. The metric
definitions themselves belong to `prereg.md`; these two were decided on 2026-11-19 because the
format alone leaves them open:

- **Retention counts only constraints that held when they were introduced.** Otherwise a goal
  the model never achieved is counted again as a failure in every later turn, and one early
  miss dominates the whole dialogue; that failure is already counted in its own turn's goals.
  Retention is always reported with its count (for example 38/40 kept), since a model that
  fails more early has fewer constraints to keep.
- **A reference turn is correct when a target changed and no other object of the same category
  as a target changed.** This catches the real reference mistakes, moving the wrong chair or
  both chairs, while an unrelated change (also nudging the lamp) is left to UCR instead of
  being counted twice.

`evaluate.py` implements these predicates itself from `relations.md`. It must not import the
checker, solver or executor (hard rule 3).

**Agreement test (decided 2026-11-19).** Once the evaluator exists, a test in `tests/` (which may
import both) feeds many random scenes to the checker and the evaluator and compares their
verdicts on every relation and on physical validity. Agreement is evidence that both read
`relations.md` correctly. A disagreement is resolved by `relations.md` and recorded; the
evaluator is never simply changed to match the checker, because that would remove the
independence the test exists to protect.

## 7. Realisability check (oracle)

Before the freeze, **every** dialogue gets an oracle file (decided 2026-11-19): one reply per
turn that carries out the instruction. A reply is a typed reply or, where the solver's choices
get in the way, a pose patch with exact coordinates. The runner replays it through the real
executor with a scripted backend, and the evaluator scores the result. Every goal must pass;
a failure means the gold cannot be satisfied, and the task must be fixed before the freeze. An
unsatisfiable turn would fail in all four conditions and only add noise to the comparison.

**Drafted automatically.** `python -m c5.evaluate draft-oracle` (the only module allowed to read
gold) writes a draft oracle from each gold file, one obvious action per constraint:

| Gold | Drafted action |
|---|---|
| a relation on an existing object | `move` (or `rotate` for `facing`) |
| `exists(+cat@t)` with a relation | `add` with that relation |
| `absent(x)` | `delete` |
| `takes_place_of` both ways | `swap` |
| `takes_place_of` one way | `move` with `in_place_of`, after the other edits |
| a `forbid` constraint | `move` with the negated relation (`not_near`, `not_beside`, `not_in_front_of`, `not_behind`), after the edits |
| `away_from` / `toward` with `delta` | `nudge` with that amount |
| `undoes: k` | `undo` |

Only turns where the draft fails need writing by hand, so the effort is a handful of turns
rather than one line for every turn.

The oracle file holds no gold and the runner never reads gold, so hard rule 2 holds. The oracle
also serves as an end-to-end test of the evaluator. It proves that the gold can be satisfied,
not that the instruction text is unambiguous; the Plan's re-annotation of 10 dialogues after 48
hours checks the wording.

## 8. Authoring rules

1. Undo turns are single-step and worded so ("undo that", "undo the last change"); never "put
   it back where it was" when that could mean an older position.
2. At most one new object per category in a turn.
3. Starting scenes are physically valid: no collisions, everything inside, every door open.
   Otherwise the checker reports the same pre-existing problem every turn and burns retries.
   Keep every door's centre at least 0.45 m from the room's corners; closer than 0.40 m it is
   always blocked (`relations.md`, door path).
4. Directional relations (`left_of`, `right_of`, `in_front_of`, `behind`) never use a lamp,
   round table or wall as anchor.
5. Categories come from the task's catalogue, spelt as in the catalogue; frontless ones are
   exactly `lamp` and `round_table`.
6. Use `ends` whenever an instruction replaces an earlier request.
7. Each turn has one main `Turn.type` from the closed list in `scene.py` (decided 2026-11-19):

   | Type | Meaning | Example |
   |---|---|---|
   | `simple` | one direct edit of a named object | "Move the chair next to the desk." |
   | `constraint` | an edit with an extra condition | "...but not in front of the shelf." |
   | `reference` | refers to an earlier object indirectly | "Move it...", "the chair you just moved" |
   | `correction` | adjusts the previous edit | "A bit further.", "Actually, by the window instead." |
   | `undo` | takes back the last change | "Undo that." |
   | `add`, `delete`, `swap` | those operations | "Add a lamp...", "Remove the plant." |

   When a turn fits several types, the first in this order wins: undo > correction > reference
   > constraint > add, delete, swap > simple. So "move it a bit further" is a `correction` and
   "add a lamp next to it" a `reference`.
8. Distances in corrections follow one fixed mapping, so every dialogue means the same by the
   same words: "a bit", "slightly" or no amount = 0.10 m (the `relations.md` default, `delta`
   left out); "much", "a good bit" or "a lot" = 0.30 m. Exact amounts in the instruction ("40 cm
   further") are used as given.

`python -m c5.evaluate check-gold` will validate every gold file against these rules and its task
file: matching turns, known ids, resolvable new-object references, unique constraint ids, `ends`
pointing backwards, `undoes` earlier than its turn, no directional relation on a frontless
anchor, and a physically valid starting scene.

## 9. Schema sketch (implemented in the evaluator session)

```python
class Constraint(BaseModel):
    id: str
    kind: Literal["edit", "preserve", "forbid"]
    predicate: Relation | Literal["exists", "absent", "takes_place_of"]
    subject: str                  # object id or "+<category>@<turn>"
    anchor: str | None = None     # object ref, wall name, or None
    delta: float | None = None    # away_from / toward only

class GoldTurn(BaseModel):
    turn_idx: int
    targets: list[str]
    constraints: list[Constraint] = []
    ends: list[str] = []
    undoes: int | None = None

class GoldDialogue(BaseModel):
    dialogue_id: str
    turns: list[GoldTurn]
```
