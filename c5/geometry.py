"""2D oriented-box geometry on the floor plane (x, z).

Pure primitives, no relation semantics. Every tolerance / clearance / cell size is a required
argument: thresholds come only from docs/relations.md, never from defaults here.

Conventions: metres; yaw in degrees about +y, equal to three.js ``rotation.y``; a box's front
is its local +z. A local offset (lx, lz) maps to the world as

    x' = lx*cos(t) + lz*sin(t)        z' = -lx*sin(t) + lz*cos(t)        (t = yaw in radians)

so the front vector is (sin t, cos t). Degrees become radians only in ``yaw_rad``.

ASSUMPTION (see scene.py): the room spans x in [0, width], z in [0, depth].
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from c5.scene import Box, Room

Array = NDArray[np.float64]


def yaw_rad(box: Box) -> float:
    """The single place where degrees are converted to radians."""
    return math.radians(box.yaw_deg)


def front_vector(box: Box) -> Array:
    t = yaw_rad(box)
    return np.array([math.sin(t), math.cos(t)])


def axes(box: Box) -> tuple[Array, Array]:
    """World-space unit vectors of the box's local x and z (front) axes.

    With front = +z and y up, local +x points to the object's *left*.
    """
    t = yaw_rad(box)
    c, s = math.cos(t), math.sin(t)
    return np.array([c, -s]), np.array([s, c])


def corners(box: Box) -> Array:
    """The four corners, counter-clockwise in local (x, z), shape (4, 2) in world (x, z)."""
    ax, az = axes(box)
    hw, hd = box.width / 2, box.depth / 2
    centre = np.array([box.x, box.z])
    return np.array(
        [
            centre - hw * ax - hd * az,
            centre + hw * ax - hd * az,
            centre + hw * ax + hd * az,
            centre - hw * ax + hd * az,
        ]
    )


def penetration(a: Box, b: Box) -> float:
    """Separating-axis overlap depth between two boxes, in metres.

    The smallest overlap of the two projections over the four edge-normal axes. Positive means
    the boxes overlap by that much along the cheapest way out; zero means touching; negative
    means a separating axis with that much clearance (a lower bound on the true gap).
    """
    pa, pb = corners(a), corners(b)
    best = math.inf
    for axis in (*axes(a), *axes(b)):
        ra, rb = pa @ axis, pb @ axis
        overlap = min(ra.max(), rb.max()) - max(ra.min(), rb.min())
        best = min(best, overlap)
    return float(best)


def _point_segment(p: Array, s0: Array, s1: Array) -> float:
    seg = s1 - s0
    t = float(np.clip((p - s0) @ seg / (seg @ seg), 0.0, 1.0))
    return float(np.linalg.norm(p - (s0 + t * seg)))


def distance(a: Box, b: Box) -> float:
    """Exact edge-to-edge distance between two boxes, in metres (0.0 if touching or overlapping)."""
    if penetration(a, b) >= 0:
        return 0.0
    pa, pb = corners(a), corners(b)
    best = math.inf
    for src, dst in ((pa, pb), (pb, pa)):
        for p in src:
            for i in range(4):
                best = min(best, _point_segment(p, dst[i], dst[(i + 1) % 4]))
    return best


def overlaps(a: Box, b: Box, tolerance: float) -> bool:
    """True when the boxes interpenetrate by more than ``tolerance`` metres."""
    return penetration(a, b) > tolerance


def out_of_bounds(box: Box, room: Room, tolerance: float) -> float:
    """How far the box pokes outside the room, in metres (0.0 if inside within tolerance)."""
    pts = corners(box)
    over = max(
        float((-pts[:, 0]).max()),
        float((pts[:, 0] - room.width).max()),
        float((-pts[:, 1]).max()),
        float((pts[:, 1] - room.depth).max()),
    )
    return over if over > tolerance else 0.0


def in_bounds(box: Box, room: Room, tolerance: float) -> bool:
    return out_of_bounds(box, room, tolerance) == 0.0


# ------------------------------------------------------------------ walkable grid


def grid_shape(room: Room, cell: float) -> tuple[int, int]:
    """(nx, nz) cells covering the room; cell (i, j) has centre ((i+.5)*cell, (j+.5)*cell)."""
    return math.ceil(room.width / cell), math.ceil(room.depth / cell)


def occupancy(room: Room, boxes: list[Box], cell: float) -> NDArray[np.bool_]:
    """Boolean (nx, nz) grid, True where a cell centre lies inside any box."""
    nx, nz = grid_shape(room, cell)
    gx, gz = np.meshgrid((np.arange(nx) + 0.5) * cell, (np.arange(nz) + 0.5) * cell, indexing="ij")
    occ = np.zeros((nx, nz), dtype=bool)
    for box in boxes:
        ax, az = axes(box)
        dx, dz = gx - box.x, gz - box.z
        lx = dx * ax[0] + dz * ax[1]
        lz = dx * az[0] + dz * az[1]
        occ |= (np.abs(lx) <= box.width / 2) & (np.abs(lz) <= box.depth / 2)
    return occ


def walkable(room: Room, boxes: list[Box], clearance: float, cell: float) -> NDArray[np.bool_]:
    """Cells where a disc of diameter ``clearance`` fits clear of boxes and walls.

    A cell is walkable when its centre is at least ``clearance / 2`` from every blocked cell
    centre and from the room walls. Accuracy is limited by ``cell``.
    """
    free = ~occupancy(room, boxes, cell)
    padded = np.pad(free, 1, constant_values=False)  # the walls are obstacles
    dist = ndimage.distance_transform_edt(padded)[1:-1, 1:-1] * cell
    return free & (dist >= clearance / 2)


def reachable(grid: NDArray[np.bool_], start: tuple[int, int]) -> NDArray[np.bool_]:
    """4-connected BFS flood fill over ``grid`` from ``start`` (empty if start is blocked)."""
    seen = np.zeros_like(grid)
    if not grid[start]:
        return seen
    seen[start] = True
    queue = deque([start])
    nx, nz = grid.shape
    while queue:
        i, j = queue.popleft()
        for ni, nj in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
            if 0 <= ni < nx and 0 <= nj < nz and grid[ni, nj] and not seen[ni, nj]:
                seen[ni, nj] = True
                queue.append((ni, nj))
    return seen


def cell_of(point: tuple[float, float], cell: float) -> tuple[int, int]:
    return int(point[0] // cell), int(point[1] // cell)


def path_exists(
    room: Room,
    boxes: list[Box],
    start: tuple[float, float],
    goal: tuple[float, float],
    clearance: float,
    cell: float,
) -> bool:
    """Whether a ``clearance``-wide path joins two floor points (x, z)."""
    grid = walkable(room, boxes, clearance, cell)
    s, g = cell_of(start, cell), cell_of(goal, cell)
    nx, nz = grid.shape
    if not (0 <= s[0] < nx and 0 <= s[1] < nz and 0 <= g[0] < nx and 0 <= g[1] < nz):
        return False
    return bool(reachable(grid, s)[g])
