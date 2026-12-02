# Conventions

## Units and frame

- Metres for lengths, degrees for yaw. Degrees become radians in exactly one place
  (`geometry.yaw_rad`).
- Floor plane is `(x, z)`; `y` is up. Same axes as three.js.
- **Room frame:** corner origin. The room spans `x ∈ [0, width]`, `z ∈ [0, depth]`.
- **Walls:** north is `z = 0`, south is `z = depth`, west is `x = 0`, east is `x = width`.
  A top-down view with +x to the right and +z down the screen shows north at the top.
- **Doors:** a door sits on one wall. `offset` is the position of its centre along that wall
  (the x coordinate on north/south walls, the z coordinate on east/west walls) and `width` is the
  opening width.

## Boxes and yaw

- A box's `width` is its extent along its local x axis and `depth` its extent along local z.
- Yaw is degrees about `+y`, equal to three.js `rotation.y`.
- **Front is local `+z`.** With front `+z` and `y` up, **local `+x` is the object's left**.
- World directions for yaw `t`: front `(sin t, cos t)`, left `(cos t, −sin t)`.
- Yaw values are compared modulo 360, as the smallest absolute angular difference.

## Other decisions recorded here

- `TypedAction.amount` is a nullable float: metres for `move` and `nudge`, degrees for `rotate`.
- `undo` is single-step: it restores the scene as it was before the last turn that changed it.
  Tasks avoid undo-of-undo and multi-step undo.
- Direct (A, A+C) is not blocked from moving objects it did not name; the unintended-change rate
  measures what that freedom costs. Deletion is still guarded: only an explicit delete (the typed
  `delete` op or a patch's `deletes`) may remove an object.
- A patch is all or nothing, like a typed reply: if any entry refers to an unknown id, has an
  empty id, reuses an id or adds a category that is not in the task's size catalogue (exact
  spelling, as for the typed `add`), nothing is applied and every faulty entry is reported.
  Direct still chooses a new object's width and depth.
- `swap(obj, anchor)` exchanges the two objects' centres; each keeps its own yaw. It removes
  nothing.
- A typed `add` names the new object's id (`obj`) and `category`; its width and depth come from
  the task's size catalogue. A patch's `adds` carry a full box, so Direct also chooses the size.
- Solver (typed arm): candidate poses lie on the 0.05 m grid and are ordered by displacement from
  the current pose, then yaw change, then x, then z. The first candidate where the relation holds
  and the result is physically valid is chosen. Yaw changes only when the relation needs it
  (`facing`, `against_wall`). If no candidate qualifies, the action is infeasible: the turn is a
  logged no-op and the reason is fed back (only conditions with feedback see it).
- A `nudge` takes the straight step when it is free. When something blocks it, it takes the
  smallest move in any direction that changes the gap as much.
- A `move` may also turn when it must keep an earlier `facing` and no pose at the current yaw
  exists.
- `rotate` turns in place when the turned object fits there. Otherwise it takes the smallest
  move, in the same candidate order, that lets it turn: a turn swings the corners out, so an
  object the solver placed touching a neighbour could otherwise never be turned.
- A typed reply (B0, B) is a list of 1 to 4 actions, applied in order. Each action is solved on
  the scene the previous ones left and must keep the relations declared by the earlier actions
  of the same reply. The reply is all or nothing, like a patch: if any action is infeasible, the
  turn is a logged no-op and that action's reason is fed back. `undo` must be the only action in
  its reply.
- A new object needs a non-empty id in both arms; the prompt asks for `<category>_<number>`, but
  the exact id is not required (gold should identify an added object by category and turn).
- Numerical tolerance: a value within 1e-9 (metres or degrees) of a threshold counts as exactly
  on it, so inclusive thresholds (≤, ≥) pass there and strict ones (<, >) fail there; a
  direction shorter than 1e-9 m is undefined (e.g. `facing` between coincident centres). The
  checker and the evaluator follow the same rule, and `tests/test_agreement.py` checks that
  their verdicts match on random scenes.
- Monotonicity (breaking an earlier declared intent) is a warning only and never triggers a
  retry by itself.
- Commit rule: a turn's scene is the edit of its last schema-valid attempt. When the checker
  retries run out, that is the last attempt, even if it still fails checks (no "best attempt"
  selection). Invalid JSON after a valid attempt does not discard it: that case only occurs
  after a checker retry, and discarding would leave A+C and B worse off than A and B0 for the
  same first reply. With no valid attempt the turn is a no-op. The log records the committed
  attempt.
- Model settings: no temperature or reasoning setting is sent; every model runs at its own
  default (`--temperature` sends one only when given). Each model has a provider pin in
  `c5/models.py`. A seed is sent only to models that accept one; it is part of the cache key
  either way, so seeds are repeated calls, not a setting. The pilot checks that different seeds
  give different outputs.
- Negated relations: `not_near`, `not_beside`, `not_in_front_of` and `not_behind` hold exactly
  when the relation without `not_` does not. They are for what an instruction rules out. Gold
  still writes this as `kind: forbid`; `check-gold` rejects `not_*` predicates in gold.
- `in_place_of(a, b)`: a's centre lies within 0.05 m of where b's centre was before the turn.
  The anchor must be deleted or moved by an earlier action of the same reply. Gold writes a
  one-way replacement as `takes_place_of`.
- `FeedbackRecord.source` is one of `collision`, `bounds`, `door_path`, `intent`, `monotonicity`.
  `repair_hint` always has the form "measured vs threshold, plus direction", identical for both
  format arms.
