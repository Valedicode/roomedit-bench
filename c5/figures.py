"""Figures of a scored run, drawn from the same quantities as ``c5.stats``.

``python -m c5.stats runs/<run> --figures`` writes them to ``runs/<run>/figures/`` (one
subfolder per model when a run holds several). Every figure is saved as PNG and PDF, next to a
CSV of exactly the numbers it plots:

* ``success``: dialogue and turn success per condition, with 95% room-clustered bootstrap
  intervals (the resampling of ``c5.stats``);
* ``contrasts``: the H1 to H3 contrasts with their intervals, confirmatory and sensitivity;
* ``turn_types``: turn success per turn type and condition;
* ``per_turn``: success at each turn position, and the share of dialogues still without a
  failed turn up to that position;
* ``components``: the three parts of turn success (goals met, physically valid, standing
  constraints kept) per condition.

Encoding, the same in every figure: colour is the edit format (Direct, Typed); checker feedback
is a solid line and filled mark when on, a dashed line and hollow mark when off.
"""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from c5.agents import CONDITIONS  # noqa: E402
from c5.stats import (  # noqa: E402
    BOOTSTRAP_SEED,
    CONTRASTS,
    RESAMPLES,
    Bootstrap,
    DialogueInfo,
    ModelRun,
    Row,
    interval,
)

# palette (validated for colour-vision deficiency on white; orange needs direct labels)
FORMAT_COLOUR = {"Direct": "#257de0", "Typed": "#f47230"}
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
# condition -> (format, checker feedback on)
CONDITION_STYLE: dict[str, tuple[str, bool]] = {
    "A": ("Direct", False), "A+C": ("Direct", True), "B0": ("Typed", False), "B": ("Typed", True),
}
CONDITION_LABEL = {"A": "A: Direct", "A+C": "A+C: Direct + checker", "B0": "B0: Typed",
                   "B": "B: Typed + checker"}
CONTRAST_LABEL = {
    "H1: B0 - A": "H1  Typed - Direct\n(B0 - A)",
    "H2: A+C - A": "H2  checker gain, Direct\n(A+C - A)",
    "H2: B - B0": "H2  checker gain, Typed\n(B - B0)",
    "H3: (A+C - A) - (B - B0)": "H3  Direct gain - Typed gain\n((A+C - A) - (B - B0))",
}
COMPONENTS = (("goals met", "all goals met"), ("physically valid", "physically valid scene"),
              ("standing kept", "standing constraints kept"))
FIGURES = ("success", "contrasts", "turn_types", "per_turn", "components")

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK_2, "axes.labelcolor": INK, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.color": INK_2, "ytick.color": INK_2,
    "text.color": INK, "legend.frameon": False, "savefig.dpi": 200, "pdf.fonttype": 42,
})


def _colour(condition: str) -> str:
    return FORMAT_COLOUR[CONDITION_STYLE[condition][0]]


def _marker(condition: str) -> dict:
    """Filled mark when feedback is on, hollow (white face) when off."""
    on = CONDITION_STYLE[condition][1]
    c = _colour(condition)
    return {"color": c, "markerfacecolor": c if on else "white", "markeredgecolor": c,
            "markersize": 6, "markeredgewidth": 1.5}


def _line(condition: str) -> dict:
    return {"linestyle": "-" if CONDITION_STYLE[condition][1] else (0, (4, 2)),
            "linewidth": 2}


def _grid(ax, axis: str = "y") -> None:
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig, out_dir: Path, name: str, header: Sequence[str],
          table: Sequence[Sequence[object]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.png", bbox_inches="tight", facecolor="white")
    # no creation date, so a rebuild gives the same bytes as the committed file
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight", facecolor="white",
                metadata={"CreationDate": None})
    plt.close(fig)
    with (out_dir / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows([[f"{v:.4f}" if isinstance(v, float) else v for v in r] for r in table])


def _spread(ys: Sequence[float], gap: float) -> list[float]:
    """Move label positions apart by at least ``gap``, keeping their order."""
    order = np.argsort(ys)
    out = np.asarray(ys, float).copy()
    for a, b in zip(order, order[1:], strict=False):
        out[b] = max(out[b], out[a] + gap)
    return out.tolist()


# ------------------------------------------------------------------ the figures


def success_figure(run: ModelRun, info: Mapping[str, DialogueInfo], out_dir: Path,
                   resamples: int = RESAMPLES, seed: int = BOOTSTRAP_SEED) -> None:
    dialogues = list(run.dialogues)
    turns = [(d, i) for d in dialogues for i in range(info[d].n_turns)]
    boot = Bootstrap([info[d].room for d in dialogues], resamples, seed)
    measures = {
        "dialogue success": ([info[d].room for d in dialogues],
                             {c: [run.dialogue_success(c, d) for d in dialogues]
                              for c in CONDITIONS}),
        "turn success": ([info[d].room for d, _ in turns],
                         {c: [run.turn_success(c, d, i) for d, i in turns] for c in CONDITIONS}),
    }
    table = []
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
    for ax, (measure, (rooms, values)) in zip(axes, measures.items(), strict=True):
        for fmt, (off, on) in (("Direct", ("A", "A+C")), ("Typed", ("B0", "B"))):
            xs, ys = [0, 1], []
            for x, c in zip(xs, (off, on), strict=True):
                est = float(np.mean(values[c]))
                low, high = interval(boot.means(values[c], rooms))
                ys.append(est)
                table.append([measure, c, est, low, high, len(values[c])])
                ax.errorbar(x, est, yerr=[[est - low], [high - est]], fmt="none",
                            ecolor=FORMAT_COLOUR[fmt], elinewidth=1.2, capsize=3)
                ax.plot(x, est, "o", **_marker(c), zorder=3)
            ax.plot(xs, ys, color=FORMAT_COLOUR[fmt], linewidth=2, zorder=2)
        # direct labels: value beside each point, format name after the right-hand value,
        # each column spread apart so close values stay readable
        mine = [r for r in table if r[0] == measure]
        for x, side in ((0, False), (1, True)):
            col = [r for r in mine if CONDITION_STYLE[r[1]][1] == side]
            for r, ly in zip(col, _spread([r[2] for r in col], 0.055), strict=True):
                ax.annotate(f"{r[2]:.2f}", (x, r[2]), xytext=(x - 0.1 if x == 0 else x + 0.1, ly),
                            textcoords="data", va="center", ha="right" if x == 0 else "left",
                            color=INK_2, fontsize=8)
                if side:
                    ax.annotate(CONDITION_STYLE[r[1]][0], (x, r[2]), xytext=(x + 0.33, ly),
                                textcoords="data", va="center", color=INK, fontweight="bold")
        ax.set_xticks([0, 1], ["checker off", "checker on"])
        ax.set_xlim(-0.5, 1.85)
        ax.set_ylim(0, 1.02)
        ax.set_title(measure.capitalize(), loc="left")
        _grid(ax)
    axes[0].set_ylabel("share succeeding (95% room-clustered CI)")
    fig.text(0.01, -0.03, f"{run.model}; {len(dialogues)} dialogues in "
             f"{len(boot.order)} rooms, {len(run.seeds)} seeds; turn success over "
             f"{len(turns)} turns.", color=INK_2, fontsize=7.5)
    fig.tight_layout()
    _save(fig, out_dir, "success", ["measure", "condition", "estimate", "ci_low", "ci_high",
                                    "n"], table)


def contrasts_figure(rows: Sequence[Row], out_dir: Path) -> None:
    found = {(r.analysis, r.quantity): r for r in rows if r.quantity in CONTRASTS}
    names = list(CONTRASTS)
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    table = []
    for k, (analysis, dy, filled) in enumerate((("confirmatory", -0.13, True),
                                                ("sensitivity", 0.13, False))):
        ys = []
        for i, name in enumerate(names):
            r = found.get((analysis, name))
            if r is None or r.estimate is None:
                continue
            y = i + dy
            ys.append(y)
            ax.plot([r.ci_low, r.ci_high], [y, y], color=INK if filled else INK_2,
                    linewidth=1.5, solid_capstyle="round")
            ax.plot(r.estimate, y, "o", color=INK if filled else INK_2, markersize=6,
                    markerfacecolor=INK if filled else "white", markeredgewidth=1.5)
            ax.annotate(f"{r.estimate:+.2f} [{r.ci_low:+.2f}, {r.ci_high:+.2f}]",
                        (r.ci_high, y), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=7.5, color=INK if filled else INK_2)
            table.append([analysis, name, r.estimate, r.ci_low, r.ci_high, r.n, r.note])
        if ys:
            ax.plot([], [], "o", color=INK if filled else INK_2,
                    markerfacecolor=INK if filled else "white", markeredgewidth=1.5,
                    label="all dialogues (confirmatory)" if k == 0 else
                    "without hindsight dialogues (sensitivity)")
    ax.axvline(0, color=INK_2, linewidth=1)
    ax.set_yticks(range(len(names)), [CONTRAST_LABEL[n] for n in names])
    ax.invert_yaxis()
    high = max([r[4] for r in table] + [0.1])
    low = min([r[3] for r in table] + [0.0])
    ax.set_xlim(min(low - 0.05, -0.05), high + 0.35)
    ax.set_xlabel("difference in dialogue success (95% room-clustered CI)")
    ax.set_title("Pre-registered contrasts", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.2), ncol=2, fontsize=7.5)
    _grid(ax, "x")
    fig.tight_layout()
    _save(fig, out_dir, "contrasts", ["analysis", "contrast", "estimate", "ci_low", "ci_high",
                                      "n_dialogues", "note"], table)


def turn_types_figure(run: ModelRun, info: Mapping[str, DialogueInfo], out_dir: Path) -> None:
    turns = [(d, i) for d in run.dialogues for i in range(info[d].n_turns)]
    by_type: dict[str, list[tuple[str, int]]] = {}
    for k in turns:
        by_type.setdefault(run.turn_type(*k), []).append(k)
    types = sorted(by_type, key=lambda t: (-len(by_type[t]), t))
    offsets = dict(zip(CONDITIONS, (-0.24, -0.08, 0.08, 0.24), strict=True))
    fig, ax = plt.subplots(figsize=(7.2, 0.5 * len(types) + 1.4))
    table = []
    for i, t in enumerate(types):
        for c in CONDITIONS:
            est = float(np.mean([run.turn_success(c, *k) for k in by_type[t]]))
            table.append([t, c, est, len(by_type[t])])
            ax.plot(est, i + offsets[c], "o", **_marker(c), zorder=3)
        lo = min(r[2] for r in table if r[0] == t)
        ax.plot([lo, 1], [i, i], color=GRID, linewidth=0.8, zorder=1)
    for c in CONDITIONS:
        ax.plot([], [], "o", **_marker(c), label=CONDITION_LABEL[c])
    ax.set_yticks(range(len(types)), [f"{t} ({len(by_type[t])})" for t in types])
    ax.invert_yaxis()
    ax.set_xlim(min(r[2] for r in table) - 0.05, 1.01)
    ax.set_xlabel("turn success (mean over seeds)")
    ax.set_title("Turn success by turn type (turns per type in brackets)", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, fontsize=7.5)
    _grid(ax, "x")
    fig.tight_layout()
    _save(fig, out_dir, "turn_types", ["turn_type", "condition", "turn_success", "n_turns"],
          table)


def per_turn_figure(run: ModelRun, info: Mapping[str, DialogueInfo], out_dir: Path) -> None:
    longest = max(info[d].n_turns for d in run.dialogues)
    positions = list(range(longest))
    reach = [[d for d in run.dialogues if info[d].n_turns > k] for k in positions]
    table = []
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
    for ax, measure in zip(axes, ("turn success", "no failed turn so far"), strict=True):
        ends = []
        for c in CONDITIONS:
            ys = []
            for k in positions:
                if measure == "turn success":
                    v = float(np.mean([run.turn_success(c, d, k) for d in reach[k]]))
                else:
                    v = float(np.mean([all(t.success for t in run.cells[c, d, s][: k + 1])
                                       for d in reach[k] for s in run.seeds]))
                ys.append(v)
                table.append([measure, c, k + 1, v, len(reach[k])])
            xs = [k + 1 for k in positions]
            ax.plot(xs, ys, color=_colour(c), **_line(c), zorder=2)
            ax.plot(xs, ys, "o", **_marker(c), zorder=3)
            ends.append((c, ys[-1]))
        for (c, _), ly in zip(ends, _spread([y for _, y in ends], 0.06), strict=True):
            ax.annotate(c, (longest, ly), xytext=(longest + 0.25, ly), va="center",
                        color=INK, fontsize=8, fontweight="bold")
        ax.set_xticks([k + 1 for k in positions],
                      [f"{k + 1}\n{len(reach[k])}" for k in positions])
        ax.set_xlim(0.6, longest + 1)
        ax.set_ylim(0, 1.02)
        ax.set_title(measure.capitalize(), loc="left")
        ax.set_xlabel("turn position\n(dialogues with that many turns)")
        _grid(ax)
    axes[0].set_ylabel("share of turns or dialogues")
    for c in CONDITIONS:
        axes[1].plot([], [], color=_colour(c), **_line(c), marker="o",
                     **{k: v for k, v in _marker(c).items() if k != "color"},
                     label=CONDITION_LABEL[c])
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.08), fontsize=7.5)
    fig.tight_layout()
    _save(fig, out_dir, "per_turn", ["measure", "condition", "turn_position", "value",
                                     "n_dialogues"], table)


def components_figure(score_rows: Sequence[Mapping[str, str]], model: str,
                      out_dir: Path) -> None:
    rows = [r for r in score_rows if r["model"] == model]
    rate: dict[tuple[str, str], tuple[float, int]] = {}
    for c in CONDITIONS:
        mine = [r for r in rows if r["condition"] == c]
        with_standing = [r for r in mine if int(r["standing_total"]) > 0]
        rate[c, "goals met"] = (float(np.mean([r["all_goal"] == "1" for r in mine])), len(mine))
        rate[c, "physically valid"] = (float(np.mean([r["physical_ok"] == "1" for r in mine])),
                                       len(mine))
        rate[c, "standing kept"] = (
            float(np.mean([int(r["standing_kept"]) == int(r["standing_total"])
                           for r in with_standing])) if with_standing else float("nan"),
            len(with_standing))
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    table = []
    for ax, (key, title) in zip(axes, COMPONENTS, strict=True):
        for i, c in enumerate(CONDITIONS):
            v, n = rate[c, key]
            table.append([key, c, v, n])
            on = CONDITION_STYLE[c][1]
            ax.barh(i, v, height=0.62, color=_colour(c) if on else "white",
                    edgecolor=_colour(c), linewidth=1.5, hatch=None if on else "////")
            ax.annotate(f"{v:.2f}", (v, i), xytext=(-4, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=8,
                        color="white" if on else INK,
                        bbox=None if on else {"boxstyle": "round,pad=0.15", "fc": "white",
                                              "ec": "none"})
        ax.set_xlim(0, 1)
        ax.set_title(title, loc="left", fontsize=9)
        _grid(ax, "x")
    axes[0].set_yticks(range(len(CONDITIONS)), [CONDITION_LABEL[c] for c in CONDITIONS])
    axes[0].invert_yaxis()
    fig.text(0.01, -0.04, "Share of turns, all seeds. A turn succeeds only when all three hold; "
             "standing constraints over turns that have any.", color=INK_2, fontsize=7.5)
    fig.tight_layout()
    _save(fig, out_dir, "components", ["component", "condition", "share", "n_turns"], table)


def write_figures(run: ModelRun, rows: Sequence[Row], info: Mapping[str, DialogueInfo],
                  score_rows: Sequence[Mapping[str, str]], out_dir: Path,
                  resamples: int = RESAMPLES, seed: int = BOOTSTRAP_SEED) -> list[Path]:
    """Every figure of one model; returns the PNG paths."""
    success_figure(run, info, out_dir, resamples, seed)
    contrasts_figure(rows, out_dir)
    turn_types_figure(run, info, out_dir)
    per_turn_figure(run, info, out_dir)
    components_figure(score_rows, run.model, out_dir)
    return [out_dir / f"{name}.png" for name in FIGURES]
