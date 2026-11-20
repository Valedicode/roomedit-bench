import math

import numpy as np
from hypothesis import assume, given
from hypothesis import strategies as st
from scipy import ndimage

from c5 import geometry as g
from c5.scene import Box, Room

coord = st.floats(-20, 20, allow_nan=False, allow_infinity=False)
yaw = st.floats(-720, 720, allow_nan=False, allow_infinity=False)
size = st.floats(0.1, 5, allow_nan=False, allow_infinity=False)
boxes = st.builds(
    Box, id=st.just("b"), category=st.just("c"), x=coord, z=coord, yaw_deg=yaw, width=size,
    depth=size,
)

ROOM = Room(id="r", width=4, depth=5, doors=[])
SQUARE = Room(id="sq", width=4, depth=4, doors=[])


def box(x=0.0, z=0.0, yaw_deg=0.0, width=1.0, depth=1.0, id="b"):
    return Box(id=id, category="c", x=x, z=z, yaw_deg=yaw_deg, width=width, depth=depth)


def rigid(b: Box, angle_deg: float, dx: float, dz: float) -> Box:
    """Rotate a box about the origin (same yaw convention) then translate."""
    t = math.radians(angle_deg)
    x = b.x * math.cos(t) + b.z * math.sin(t)
    z = -b.x * math.sin(t) + b.z * math.cos(t)
    return b.model_copy(update={"x": x + dx, "z": z + dz, "yaw_deg": b.yaw_deg + angle_deg})


def shoelace(pts):
    x, z = pts[:, 0], pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(z, -1)) - np.dot(z, np.roll(x, -1)))


# ---------------------------------------------------------------- corners / axes


def test_yaw_convention_matches_threejs():
    # three.js rotation.y = +90 deg takes local +z (front) to world +x ...
    assert np.allclose(g.front_vector(box(yaw_deg=0)), [0, 1])
    assert np.allclose(g.front_vector(box(yaw_deg=90)), [1, 0], atol=1e-12)
    # ... and local +x (the object's left) to world -z
    assert np.allclose(g.axes(box(yaw_deg=90))[0], [0, -1], atol=1e-12)


def test_axis_aligned_corners():
    pts = g.corners(box(x=2, z=3, width=2, depth=4))
    assert sorted(map(tuple, pts.tolist())) == [(1, 1), (1, 5), (3, 1), (3, 5)]


@given(boxes)
def test_corners_area_and_radius(b):
    pts = g.corners(b)
    assert math.isclose(shoelace(pts), b.width * b.depth, rel_tol=1e-9)
    half_diag = math.hypot(b.width, b.depth) / 2
    assert np.allclose(np.hypot(pts[:, 0] - b.x, pts[:, 1] - b.z), half_diag)


@given(boxes)
def test_full_turn_is_identity(b):
    turned = b.model_copy(update={"yaw_deg": b.yaw_deg + 360})
    assert np.allclose(g.corners(b), g.corners(turned), atol=1e-9)


@given(boxes)
def test_axes_orthonormal_and_front_is_local_z(b):
    ax, az = g.axes(b)
    assert math.isclose(float(ax @ ax), 1) and math.isclose(float(az @ az), 1)
    assert abs(float(ax @ az)) < 1e-12
    assert np.allclose(g.front_vector(b), az)


# ---------------------------------------------------------------- SAT


@given(boxes, boxes)
def test_penetration_symmetric(a, b):
    assert math.isclose(g.penetration(a, b), g.penetration(b, a), abs_tol=1e-9)


@given(boxes, boxes, yaw, coord, coord)
def test_penetration_invariant_under_rigid_motion(a, b, angle, dx, dz):
    p0 = g.penetration(a, b)
    p1 = g.penetration(rigid(a, angle, dx, dz), rigid(b, angle, dx, dz))
    assert math.isclose(p0, p1, abs_tol=1e-7)


@given(boxes)
def test_identical_boxes_overlap_by_smaller_extent(b):
    assert math.isclose(g.penetration(b, b), min(b.width, b.depth), rel_tol=1e-9)


@given(boxes)
def test_far_apart_never_overlap(a):
    far = a.model_copy(update={"x": a.x + 100})
    assert g.penetration(a, far) < 0
    assert not g.overlaps(a, far, tolerance=0.0)


def test_touching_and_tolerance():
    a = box()
    assert not g.overlaps(a, box(x=1.0), tolerance=1e-9)  # sharing an edge
    deep = box(x=0.97)  # 3 cm deep
    assert g.overlaps(a, deep, tolerance=0.02)
    assert not g.overlaps(a, deep, tolerance=0.05)


def test_rotated_box_in_diagonal_gap_does_not_overlap():
    # bounding boxes intersect but the bodies do not
    a = box(width=2, depth=2)
    b = box(x=2.1, z=2.1, yaw_deg=45, width=1, depth=1)
    assert not g.overlaps(a, b, tolerance=0.0)


@given(boxes, boxes)
def test_overlap_monotone_in_tolerance(a, b):
    if g.overlaps(a, b, tolerance=0.1):
        assert g.overlaps(a, b, tolerance=0.01)


# ---------------------------------------------------------------- distance


def test_distance_known_cases():
    assert math.isclose(g.distance(box(), box(x=2.5)), 1.5)  # side by side, 1.5 m gap
    assert math.isclose(g.distance(box(), box(x=2, z=2)), math.sqrt(2))  # corner to corner
    assert g.distance(box(), box(x=1.0)) == 0.0  # touching
    assert g.distance(box(), box(x=0.3)) == 0.0  # overlapping
    # edge to edge, not centre to centre: centres are 3 m apart, edges 2 m
    assert math.isclose(g.distance(box(), box(z=3)), 2.0)


@given(boxes, boxes)
def test_distance_symmetric_and_bounded(a, b):
    d = g.distance(a, b)
    assert d >= 0
    assert math.isclose(d, g.distance(b, a), abs_tol=1e-9)
    assert d <= math.hypot(a.x - b.x, a.z - b.z) + 1e-9


@given(boxes, boxes, yaw, coord, coord)
def test_distance_invariant_under_rigid_motion(a, b, angle, dx, dz):
    d0 = g.distance(a, b)
    d1 = g.distance(rigid(a, angle, dx, dz), rigid(b, angle, dx, dz))
    assert math.isclose(d0, d1, abs_tol=1e-7)


@given(boxes, boxes)
def test_distance_consistent_with_sat(a, b):
    p = g.penetration(a, b)
    d = g.distance(a, b)
    assert (d == 0.0) == (p >= 0)
    if p < 0:
        assert d >= -p - 1e-9  # SAT separation is a lower bound on the true gap


# ---------------------------------------------------------------- bounds


def test_bounds_axis_aligned():
    assert g.in_bounds(box(x=2, z=2.5), ROOM, tolerance=0.0)
    assert math.isclose(g.out_of_bounds(box(x=0.2, z=2.5), ROOM, tolerance=0.0), 0.3)
    assert g.in_bounds(box(x=0.45, z=2.5), ROOM, tolerance=0.1)  # 5 cm out, 10 cm allowed
    assert not g.in_bounds(box(x=0.45, z=2.5), ROOM, tolerance=0.01)


def test_bounds_is_the_straight_line_distance_of_a_corner():
    # a corner 0.008 m past two walls at once is 0.0113 m from the room: out at 0.01 m
    corner = box(x=0.5 - 0.008, z=0.5 - 0.008)
    assert math.isclose(g.out_of_bounds(corner, ROOM, tolerance=0.0), math.hypot(0.008, 0.008))
    assert not g.in_bounds(corner, ROOM, tolerance=0.01)
    assert g.in_bounds(box(x=0.5 - 0.008, z=2.5), ROOM, tolerance=0.01)  # one wall only


def test_bounds_uses_rotated_corners():
    # a unit box 0.6 m from the wall fits axis-aligned but not turned 45 degrees
    assert g.in_bounds(box(x=0.6, z=2.5), ROOM, tolerance=0.0)
    assert not g.in_bounds(box(x=0.6, z=2.5, yaw_deg=45), ROOM, tolerance=0.0)


@given(st.floats(0.8, 3.2), st.floats(0.8, 4.2), yaw)
def test_box_far_from_walls_is_in_bounds_at_any_yaw(x, z, yaw_deg):
    assume(min(x, 4 - x, z, 5 - z) >= math.hypot(1, 1) / 2)
    assert g.in_bounds(box(x=x, z=z, yaw_deg=yaw_deg), ROOM, tolerance=0.0)


# ---------------------------------------------------------------- walkable grid


def test_grid_points_sit_on_multiples_of_the_cell_walls_included():
    assert g.grid_shape(SQUARE, 0.05) == (81, 81)
    px, pz = g.grid_points(SQUARE, 0.05)
    assert (px[0, 0], pz[0, 0], px[-1, 0], pz[0, -1]) == (0.0, 0.0, 4.0, 4.0)
    assert g.cell_of((2.02, 0.524), 0.05) == (40, 10)  # nearest grid point, not the cell below


def test_distance_to_box_is_the_shortest_distance_to_its_footprint():
    b = box(x=2, z=2, width=1, depth=1)  # spans 1.5..2.5 on both axes
    px, pz = np.array([2.0, 3.0, 3.0]), np.array([2.0, 2.0, 3.0])
    assert np.allclose(g.distance_to_box(px, pz, b), [0.0, 0.5, math.hypot(0.5, 0.5)])


def test_walkable_needs_half_the_clearance_from_each_box_inclusive():
    b = box(x=2, z=2, width=1, depth=1)  # east edge at x = 2.5
    w = g.walkable(SQUARE, [b], clearance=0.8, cell=0.05)
    assert w[58, 40]  # x = 2.90: exactly 0.40 m from the box
    assert not w[57, 40]  # x = 2.85: 0.35 m


def test_walkable_follows_yaw():
    along_x = g.walkable(SQUARE, [box(x=2, z=2, width=3, depth=0.2)], clearance=0.8, cell=0.05)
    turned = g.walkable(SQUARE, [box(x=2, z=2, yaw_deg=90, width=3, depth=0.2)], clearance=0.8,
                        cell=0.05)
    assert np.array_equal(along_x.T, turned)


def wall_with_gap(gap):
    """A wall at z=2 across the 4x4 room leaving a ``gap``-wide opening in the middle."""
    half = (4 - gap) / 2
    return [
        box(id="l", x=half / 2, z=2, width=half, depth=0.1),
        box(id="r", x=4 - half / 2, z=2, width=half, depth=0.1),
    ]


def test_path_through_gap_depends_on_clearance():
    kw = {"cell": 0.05, "start": (2.0, 0.5), "goal": (2.0, 3.5)}
    assert g.path_exists(SQUARE, wall_with_gap(1.0), clearance=0.8, **kw)
    assert not g.path_exists(SQUARE, wall_with_gap(1.0), clearance=1.2, **kw)


def test_a_gap_exactly_the_path_width_is_passable():
    kw = {"cell": 0.05, "start": (2.0, 0.5), "goal": (2.0, 3.5), "clearance": 0.8}
    assert g.path_exists(SQUARE, wall_with_gap(0.80), **kw)
    assert not g.path_exists(SQUARE, wall_with_gap(0.79), **kw)


def test_closed_wall_blocks_any_clearance():
    solid = [box(x=2, z=2, width=4, depth=0.1)]
    assert not g.path_exists(SQUARE, solid, (2, 0.5), (2, 3.5), clearance=0.1, cell=0.05)


def test_walkable_excludes_wall_margin():
    w = g.walkable(SQUARE, [], clearance=0.8, cell=0.05)
    assert w[40, 40] and not w[2, 40] and 0 < w.sum() < w.size


def test_path_outside_room_is_false():
    assert not g.path_exists(SQUARE, [], (-1, 1), (2, 2), clearance=0.1, cell=0.05)


@given(
    st.lists(st.lists(st.booleans(), min_size=8, max_size=8), min_size=8, max_size=8),
    st.integers(0, 7),
    st.integers(0, 7),
)
def test_bfs_matches_connected_components(rows, i, j):
    grid = np.array(rows)
    seen = g.reachable(grid, (i, j))
    labels, _ = ndimage.label(grid)  # default structure is 4-connected
    expected = labels == labels[i, j] if grid[i, j] else np.zeros_like(grid)
    assert np.array_equal(seen, expected)
