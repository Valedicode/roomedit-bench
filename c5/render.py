"""Top-down drawings of scenes for figures. Display only: nothing here feeds a score.

Geometry and problems come from ``c5.evaluate`` (box corners, collisions, bounds, blocked
doors), so a drawing shows exactly what was scored. North (z = 0) is at the top.

* ``storyboard``: one dialogue and seed, one row per condition and one column per turn; each
  cell is the scene after the turn with a pass or fail mark (the poster's turns x conditions
  matrix), with the objects each turn moved named. By default the dialogue whose conditions
  disagree on the most turns (seed 1).
* ``gallery``: failed turns, for each condition the first examples of different failure
  reasons (goal, standing constraint, physical), each with its instruction; dashed outlines
  show where moved objects stood before the turn.

``python -m c5.render runs/<run> [--tasks-dir tasks] [--dialogue ID] [--seed N]`` writes
``storyboard`` and ``gallery`` (PNG, PDF and a CSV of what is shown) to ``runs/<run>/figures/``.
"""

from __future__ import annotations

import argparse
import sys
import textwrap
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle

from c5 import evaluate as ev
from c5 import figures as fg
from c5.agents import CONDITIONS
from c5.explore import default_success, failure_reasons
from c5.scene import Box, Room, Scene, Task

PASS, FAIL = "#2e8540", "#c0392b"
OBJECT_FILL, BAD_FILL = "#e3e3e3", "#f6c9c4"
FRONTLESS = ev.FRONTLESS


# ------------------------------------------------------------------ one scene


def _moved(before: Scene | None, after: Scene) -> set[str]:
    if before is None:
        return set()
    old = {o.id: o for o in before.objects}
    return {o.id for o in after.objects
            if o.id not in old or (o.x, o.z, o.yaw_deg) != (old[o.id].x, old[o.id].z,
                                                           old[o.id].yaw_deg)}


def draw_scene(ax, room: Room, scene: Scene, before: Scene | None = None,
               labels: bool = False, blind: bool = False,
               label_problems: bool = True) -> ev.Physical:
    """Draw the room and ``scene`` on ``ax``; returns the scene's physical problems.

    Objects in a collision or out of bounds are red and hatched; a blocked door is red. Moved
    or added objects (against ``before``) have a dark outline, and their old pose is dashed.
    ``labels`` names the moved objects and, with ``label_problems``, those with a problem
    (small cells name only the moved ones, so labels of colliding objects do not pile up).

    ``blind`` (for human raters): no problem is highlighted, every object is named, and the
    walls' compass names and a 1 m scale bar are drawn.
    """
    phys = ev.physical(room, scene)
    bad = set() if blind else ({i for pair in phys.collisions for i in pair}
                               | set(phys.out_of_bounds))
    moved = _moved(before, scene)
    ax.add_patch(Rectangle((0, 0), room.width, room.depth, facecolor="white",
                           edgecolor=fg.INK, linewidth=1.2))
    for door in room.doors:
        _door(ax, room, door.wall, door.offset, door.width,
              FAIL if door.id in phys.blocked_doors and not blind else fg.INK_2)
    if before is not None:
        old = {o.id: o for o in before.objects}
        for oid in sorted(moved & set(old)):  # sorted: the PDF records drawing order
            ax.add_patch(Polygon(ev.corners(old[oid]), closed=True, fill=False,
                                 edgecolor=fg.INK_2, linewidth=0.7, linestyle=(0, (2, 2))))
    for o in scene.objects:
        _box(ax, o, o.id in bad, o.id in moved,
             blind or (labels and (o.id in moved or (label_problems and o.id in bad))))
    pad = 0.15
    if blind:
        pad = 0.45
        _compass_and_scale(ax, room)
    ax.set_xlim(-pad, room.width + pad)
    ax.set_ylim(room.depth + pad + 0.15 * blind, -pad)  # north (z = 0) at the top
    ax.set_aspect("equal")
    ax.axis("off")
    return phys


def _box(ax, b: Box, bad: bool, moved: bool, label: bool) -> None:
    pts = ev.corners(b)
    ax.add_patch(Polygon(pts, closed=True, facecolor=BAD_FILL if bad else OBJECT_FILL,
                         edgecolor=FAIL if bad else (fg.INK if moved else fg.INK_2),
                         linewidth=1.3 if (bad or moved) else 0.6,
                         hatch="////" if bad else None))
    if b.category not in FRONTLESS:  # front edge: front-left to front-right corner
        ax.plot(pts[2:, 0], pts[2:, 1], color=fg.INK, linewidth=1.6 if moved else 1.0,
                solid_capstyle="butt")
    if label:
        ax.text(b.x, b.z, b.id.replace("_", " "), ha="center", va="center", fontsize=5.5,
                color=fg.INK, fontweight="bold")


def _compass_and_scale(ax, room: Room) -> None:
    w, d = room.width, room.depth
    for text, x, z in (("N", w / 2, -0.2), ("S", w / 2, d + 0.2), ("W", -0.25, d / 2),
                       ("E", w + 0.25, d / 2)):
        ax.text(x, z, text, ha="center", va="center", fontsize=7, color=fg.INK_2,
                fontweight="bold")
    z = d + 0.45
    ax.plot([0, 1], [z, z], color=fg.INK, linewidth=1.5, solid_capstyle="butt")
    for x in (0, 1):
        ax.plot([x, x], [z - 0.06, z + 0.06], color=fg.INK, linewidth=1.2)
    ax.text(1.08, z, "1 m", ha="left", va="center", fontsize=6.5, color=fg.INK)


def _door(ax, room: Room, wall: str, offset: float, width: float, colour: str) -> None:
    a, b = offset - width / 2, offset + width / 2
    xs, zs = {"north": ([a, b], [0, 0]), "south": ([a, b], [room.depth, room.depth]),
              "west": ([0, 0], [a, b]), "east": ([room.width, room.width], [a, b])}[wall]
    ax.plot(xs, zs, color="white", linewidth=2.6, solid_capstyle="butt", zorder=2)
    ax.plot(xs, zs, color=colour, linewidth=1.0, linestyle=(0, (1, 1)), zorder=3)


def _mark(ax, ok: bool) -> None:
    ax.text(0.98, 0.98, "✓" if ok else "✗", transform=ax.transAxes, ha="right",
            va="top", fontsize=10, fontweight="bold", color=PASS if ok else FAIL)


# ------------------------------------------------------------------ cells


def score_cells(run_dir: Path, tasks: Mapping[str, Task], tasks_dir: Path, seed: int,
                dialogues: Iterable[str]) -> dict[tuple[str, str], ev.CellScore]:
    """(condition, dialogue) -> scored cell of ``seed``, for the given dialogues."""
    out = {}
    for d in dialogues:
        gold = ev.load_gold(tasks_dir, d)
        for c in CONDITIONS:
            paths = list(run_dir.glob(f"*__{c}__s{seed}__{d}.jsonl"))
            if len(paths) != 1:
                raise FileNotFoundError(f"{run_dir}: no single log for {c} seed {seed} {d}")
            out[c, d] = ev.score_cell(tasks[d], gold, ev.load_cell(paths[0]))
    return out


def most_contrasting(cells: Mapping[tuple[str, str], ev.CellScore], max_turns: int = 6) -> str:
    """The dialogue whose conditions disagree on the most turns (then fewer turns, then id)."""
    def key(d: str) -> tuple[int, int, str]:
        n = cells[CONDITIONS[0], d].n_turns
        split = sum(len({default_success(cells[c, d], t) for c in CONDITIONS}) > 1
                    for t in range(n))
        return (-split, n, d)

    ds = sorted({d for _, d in cells if cells[CONDITIONS[0], d].n_turns <= max_turns})
    return min(ds, key=key)


# ------------------------------------------------------------------ figures


def storyboard(cells: Mapping[tuple[str, str], ev.CellScore], task: Task, seed: int, model: str,
               out_dir: Path) -> None:
    d = task.dialogue.id
    n = len(task.dialogue.turns)
    fig, axes = plt.subplots(len(CONDITIONS), n + 1, figsize=(1.35 * (n + 1) + 0.6,
                                                              1.25 * len(CONDITIONS) + 1.1),
                             squeeze=False)
    table = []
    for r, c in enumerate(CONDITIONS):
        cell = cells[c, d]
        scenes = [task.scene, *(log.scene_after for log in cell.logs)]
        draw_scene(axes[r][0], task.room, task.scene)
        axes[r][0].text(-0.08, 0.5, fg.CONDITION_LABEL[c].replace(": ", "\n"),
                        transform=axes[r][0].transAxes, ha="right", va="center", fontsize=7.5,
                        color=fg.FORMAT_COLOUR[fg.CONDITION_STYLE[c][0]], fontweight="bold")
        for t in range(n):
            ok = default_success(cell, t)
            draw_scene(axes[r][t + 1], task.room, scenes[t + 1], scenes[t], labels=True,
                       label_problems=False)
            _mark(axes[r][t + 1], ok)
            table.append([d, seed, c, t, int(ok), "" if ok else failure_reasons(cell, t)])
    axes[0][0].set_title("start", fontsize=8, loc="left")
    for t, turn in enumerate(task.dialogue.turns):
        axes[0][t + 1].set_title(f"turn {t + 1}: {turn.type}", fontsize=8, loc="left")
    wrapped = [textwrap.shorten(f"{t + 1}. {turn.text}", 120)
               for t, turn in enumerate(task.dialogue.turns)]
    fig.text(0.01, 0.0, "\n".join(wrapped), fontsize=6.5, color=fg.INK_2, va="top")
    fig.suptitle(f"{d}, seed {seed} ({model}): scene after each turn; ✓ succeeds, ✗ fails; "
                 "dashed: old pose; red hatched: collision or out of bounds", fontsize=8.5,
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0.06, 0.0, 1, 0.97))
    fg._save(fig, out_dir, "storyboard", ["dialogue", "seed", "condition", "turn", "success",
                                          "reasons"], table)


def gallery_picks(cells: Mapping[tuple[str, str], ev.CellScore],
                  per_condition: int = 3) -> list[tuple[str, str, int, str]]:
    """(condition, dialogue, turn, reasons): per condition, the first failed turn of each
    failure reason in dialogue order, up to ``per_condition``."""
    picks = []
    for c in CONDITIONS:
        seen: set[str] = set()
        for (cc, d), cell in sorted(cells.items()):
            if cc != c or len(seen) >= per_condition:
                continue
            first = next((t for t in range(cell.n_turns) if not default_success(cell, t)), None)
            if first is None:
                continue
            reasons = failure_reasons(cell, first)
            if reasons not in seen:
                seen.add(reasons)
                picks.append((c, d, first, reasons))
    return picks


def gallery(cells: Mapping[tuple[str, str], ev.CellScore], tasks: Mapping[str, Task],
            seed: int, model: str, out_dir: Path, per_condition: int = 3) -> None:
    picks = gallery_picks(cells, per_condition)
    fig, axes = plt.subplots(len(CONDITIONS), per_condition,
                             figsize=(2.4 * per_condition + 0.8, 2.6 * len(CONDITIONS)),
                             squeeze=False)
    table = []
    filled = {c: 0 for c in CONDITIONS}
    for c, d, t, reasons in picks:
        r, k = CONDITIONS.index(c), filled[c]
        filled[c] += 1
        task, cell = tasks[d], cells[c, d]
        before = task.scene if t == 0 else cell.logs[t - 1].scene_after
        phys = draw_scene(axes[r][k], task.room, cell.logs[t].scene_after, before, labels=True)
        _mark(axes[r][k], False)
        detail = _detail(cell.turns[t], phys)
        text = textwrap.fill(f"“{task.dialogue.turns[t].text}”", 42)
        title = textwrap.fill(f"fails: {detail}", 44)
        axes[r][k].set_title(f"{d}, turn {t + 1}\n{title}", fontsize=6.5, loc="left")
        axes[r][k].text(0, -0.03, text, transform=axes[r][k].transAxes, va="top", fontsize=6,
                        color=fg.INK_2)
        table.append([c, d, seed, t, reasons, detail])
    for r, c in enumerate(CONDITIONS):
        axes[r][0].text(-0.06, 0.5, fg.CONDITION_LABEL[c].replace(": ", "\n"),
                        transform=axes[r][0].transAxes, ha="right", va="center", fontsize=8,
                        color=fg.FORMAT_COLOUR[fg.CONDITION_STYLE[c][0]], fontweight="bold")
        for k in range(filled[c], per_condition):
            axes[r][k].axis("off")
    fig.suptitle(f"First failed turns, by reason ({model}, seed {seed}); dashed: pose before "
                 "the turn; red hatched: collision or out of bounds", fontsize=8.5, x=0.01,
                 ha="left")
    fig.tight_layout(rect=(0.07, 0, 1, 0.97), h_pad=2.5)
    fg._save(fig, out_dir, "gallery", ["condition", "dialogue", "seed", "turn", "reasons",
                                       "detail"], table)


def _detail(s: ev.TurnScore, phys: ev.Physical) -> str:
    parts = []
    if not s.all_goal:
        parts.append(f"{s.goals_total - s.goals_met} of {s.goals_total} goals missed")
    if s.standing_kept < s.standing_total:
        parts.append(f"{s.standing_total - s.standing_kept} earlier constraint(s) broken")
    parts += [f"{a} × {b} collide" for a, b in phys.collisions[:2]]
    parts += [f"{o} out of bounds" for o in phys.out_of_bounds[:1]]
    parts += [f"{d} blocked" for d in phys.blocked_doors[:1]]
    return "; ".join(parts)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m c5.render", description=__doc__.split("\n")[0])
    p.add_argument("run_dir", type=Path)
    p.add_argument("--tasks-dir", type=Path, default=Path("tasks"))
    p.add_argument("--dialogue", help="storyboard dialogue (default: the most contrasting one)")
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args(argv)
    tasks = {t.dialogue.id: t for t in ev.load_tasks(args.tasks_dir)}
    run_ds = sorted({path.name.split("__")[-1].removesuffix(".jsonl")
                     for path in args.run_dir.glob("*.jsonl")})
    if not run_ds:
        print(f"{args.run_dir}: no logs", file=sys.stderr)
        return 1
    try:
        cells = score_cells(args.run_dir, tasks, args.tasks_dir, args.seed, run_ds)
    except (OSError, ValueError) as e:
        print(f"not drawn: {e}", file=sys.stderr)
        return 1
    model = next(iter(cells.values())).logs[0].model
    dialogue = args.dialogue or most_contrasting(cells)
    if (CONDITIONS[0], dialogue) not in cells:
        print(f"{args.run_dir}: no dialogue {dialogue!r}", file=sys.stderr)
        return 1
    out = args.run_dir / "figures"
    storyboard(cells, tasks[dialogue], args.seed, model, out)
    gallery(cells, tasks, args.seed, model, out)
    print(f"storyboard of {dialogue} (seed {args.seed}) and gallery written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
