# Relations and thresholds

This file is the only source of thresholds. Frame and axes: see `conventions.md`.
`a` is the subject, `b` the anchor. An anchor may also be a wall (`north`, `south`, `east`,
`west`). "Local frame of b" means b's own axes, never the camera's.

## Vocabulary (closed set)

`near`, `beside`, `left_of`, `right_of`, `in_front_of`, `behind`, `facing`, `against_wall`,
`away_from`, `toward`, and the five below: `not_near`, `not_beside`, `not_in_front_of`,
`not_behind` and `in_place_of`. Typed actions and declared intent use exactly these names.
`between` and `centered_on` are out of scope for v1.

## Position relations

Let `(lx, lz)` be a's centre in b's local frame (`lx` > 0 is b's left, `lz` > 0 is b's front).

| Relation | Holds when |
|---|---|
| `near(a, b)` | edge-to-edge distance between a and b is **< 0.50 m** |
| `left_of(a, b)` | `lx > 0` and `lx ≥ abs(lz)` (a lies in b's left 90° sector) |
| `right_of(a, b)` | `lx < 0` and `−lx ≥ abs(lz)` |
| `in_front_of(a, b)` | `lz > 0` and `lz > abs(lx)` |
| `behind(a, b)` | `lz < 0` and `−lz > abs(lx)` |
| `beside(a, b)` | (`left_of` or `right_of`) and `near` |

If b has no meaningful front (lamp, round table), `beside` reduces to `near` and tasks do not use
the directional relations with it.

## Orientation relations

| Relation | Holds when |
|---|---|
| `facing(a, b)` | the angle between a's front and the direction from a's centre to b's centre is **≤ 15°** |
| `against_wall(a)` | both back corners of a (local −z side) are **≤ 0.05 m** from one wall, and a's front is within **5°** of that wall's inward normal. Naming a wall restricts it to that wall |

## Relative relations (corrections)

Compared with the scene before the current turn. `δ` defaults to **0.10 m**.

| Relation | Holds when |
|---|---|
| `away_from(a, b)` | edge-to-edge distance (or distance to the wall plane) grew by **≥ δ** |
| `toward(a, b)` | the same distance shrank by **≥ δ** |

Gold for corrections uses these minimum changes plus the earlier constraints still holding, not an
exact target pose.

## Negated relations and replacement

| Relation | Holds when |
|---|---|
| `not_near(a, b)` | `near(a, b)` does not hold |
| `not_beside(a, b)` | `beside(a, b)` does not hold |
| `not_in_front_of(a, b)` | `in_front_of(a, b)` does not hold |
| `not_behind(a, b)` | `behind(a, b)` does not hold |
| `in_place_of(a, b)` | a's centre is within **0.05 m** of b's centre in the scene before the current turn |

The negations are for what an instruction rules out ("but not near the lamp"). They exist only
for these four relations. As for the positive relation, the directional ones are not used with an
anchor that has no front. In gold, a ruled-out relation is still written as `kind: forbid`, and a
one-way replacement as `takes_place_of`; the negations and `in_place_of` are the names a model
uses to carry them out. `in_place_of` has the same 0.05 m rule as `takes_place_of`; its anchor
is removed or moved by the same reply.

## Change and preservation

An object counts as **moved** if its centre shifted by **> 0.05 m** or its yaw changed by
**> 5°**. Unintended changes (UCR) are moved objects that the turn did not target. Also report mean
displacement of untargeted objects.

## Structural checks (gold only)

Used by the evaluator for adds, deletes, swaps and undo turns (see `gold-format.md`); the model
never declares them.

| Check | Holds when |
|---|---|
| `exists(a)` | a resolves to an object in the scene |
| `absent(a)` | no object with that id is in the scene; for a new-object reference, none of that category was added |
| `takes_place_of(a, b)` | a's centre is within **0.05 m** of b's centre in the scene before the current turn |
| undo of turn k | the scene has the same object ids as the run's scene before turn k, and every object is within **0.05 m** and **5°** of its pose there |

## Physical validity

| Check | Threshold |
|---|---|
| collision | interpenetration **> 0.02 m** between any two boxes |
| bounds | any corner more than **0.01 m** outside the room, measured as the straight-line distance from the corner to the room |
| door path | a **0.80 m** wide path on a **0.05 m** grid (details below) |

Door path in detail:
- The grid has a point every **0.05 m** in x and z, starting at the room's corner origin, with
  points on the walls included.
- A grid point is walkable when it is at least **0.40 m** (half the path width) from every wall
  and from every box, measured as the shortest distance to the box's footprint.
- Walkable points connect to their four neighbours (north, south, east, west).
- A door's start point is **0.50 m** into the room from the door's centre, along the wall's
  inward normal, snapped to the nearest grid point.
- A door is blocked when its start point is not walkable. In a room with one door, it is also blocked when the region it belongs to is smaller than the largest walkable region (equal-largest regions both count as largest). In a room with two or more doors, it is blocked when that region is less than half the size of the largest.
- Consequence: a door whose centre is less than 0.40 m from a room corner is always blocked.
