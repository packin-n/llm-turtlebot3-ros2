"""Geometry of the custom five-room house (single source of truth).

Contribution: Chen ZiHan and Qiu Yuxin (joint) - Task 1.iii.  Used by tools/generate_world.py (SDF world,
objects.yaml, reference map), by the mock robot and by the evaluation scripts
(ground-truth visibility / distances).  Pure Python - no ROS import.

World frame: x east, y north, metres.  The house is 10 m x 8 m, centred on the
origin, split into five rooms of different sizes.  Room 1 is L-shaped (a
hall alcove leads north to the study), the doors are off-centre and of
different widths, and the doors form two loops (1-2-3 and 1-4-5), so no room
looks like another one and there is more than one route between rooms.

  y=4  +------------------+-----------+--------------+
       |                  |           |              |
       |  Room 4          d  Room 5   |   Room 3     |
       |  (bedroom)       |  (study)  |  (dining     |
       |                  |           |   room)      |
  y=1.2|                  +----d------+              |
       |                  |  Room 1   d              |
  y=0  +---d--------------+  alcove   |              |
       |                              +-------d------+ y=-1
       |  Room 1 (living room)        |              |
       |                              d   Room 2     |
       |                              |  (kitchen)   |
  y=-4 +------------------------------+--------------+
      x=-5              x=-1.2       x=1.5          x=5        d = door
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

X_MIN, X_MAX = -5.0, 5.0     # outer wall centre lines
Y_MIN, Y_MAX = -4.0, 4.0
WALL_T = 0.15         # wall thickness
WALL_H = 1.5          # wall height

# `rects` = (x0, y0, x1, y1) rectangles whose union is the room (Room 1 is an L).
ROOMS = {
    1: dict(name='living room', aliases=['lounge', 'sitting room'],
            rects=[(X_MIN, Y_MIN, 1.5, 0.0), (-1.2, 0.0, 1.5, 1.2)], goal=(-2.0, -2.0, -2.8)),
    2: dict(name='kitchen', aliases=[],
            rects=[(1.5, Y_MIN, X_MAX, -1.0)], goal=(3.0, -2.3, -0.4)),
    3: dict(name='dining room', aliases=['dining area'],
            rects=[(1.5, -1.0, X_MAX, Y_MAX)], goal=(3.0, 0.8, 1.2)),
    4: dict(name='bedroom', aliases=['sleeping room'],
            rects=[(X_MIN, 0.0, -1.2, Y_MAX)], goal=(-3.0, 1.6, 2.0)),
    5: dict(name='study', aliases=['office', 'study room', 'library'],
            rects=[(-1.2, 1.2, 1.5, Y_MAX)], goal=(-0.2, 2.2, 0.5)),
}

SPAWN = (-2.0, -2.0, 0.0)   # robot spawn pose in the world (x, y, yaw)


@dataclass
class Box:
    """Axis-aligned box primitive: centre (x, y, z), size (sx, sy, sz)."""
    x: float
    y: float
    z: float
    sx: float
    sy: float
    sz: float
    color: tuple = (0.8, 0.8, 0.8)


@dataclass
class Cyl:
    x: float
    y: float
    z: float
    r: float
    h: float
    color: tuple = (0.8, 0.8, 0.8)


@dataclass
class Sph:
    x: float
    y: float
    z: float
    r: float
    color: tuple = (0.8, 0.8, 0.8)


# Realistic models from Gazebo Fuel, stored in the package (models/<dir>) so the
# world loads without internet.  Source (all Open Robotics / Google Research, see
# each model.config for licence and author):
FUEL_SOURCES = {
    'sofa': 'OpenRobotics/Sofa', 'cardboard_box': 'OpenRobotics/Cardboard box',
    'trash_bin': 'OpenRobotics/TrashBin', 'coffee_table': 'OpenRobotics/CoffeeTable',
    'wooden_chair': 'OpenRobotics/WoodenChair', 'normal_bed': 'OpenRobotics/NormalBed',
    'bedside_table': 'OpenRobotics/BedsideTable', 'blue_mug': 'GoogleResearch/Cole_Hardware_Mug_Classic_Blue',
}


@dataclass
class Thing:
    """A named model in the world (furniture or everyday object).

    `parts` are primitive shapes: they are rendered directly when `fuel` is
    None, and otherwise serve as the approximate geometry of the Fuel model
    for the lidar simulation, the mock robot and the ground truth.
    `radius` is the planar footprint radius used for ground-truth distance
    (surface gap = centre distance - radius).  `target` marks objects that
    are used as approach targets in the evaluation.
    `fuel` = (model directory in hri_robot/models, z, yaw): a realistic
    textured model originally from Gazebo Fuel (see FUEL_SOURCES).
    """
    name: str
    label: str                     # natural-language name, e.g. 'blue mug'
    room: int
    x: float
    y: float
    radius: float
    height: float
    parts: list = field(default_factory=list)
    synonyms: list = field(default_factory=list)
    target: bool = True
    footprint: tuple | None = None  # (sx, sy) of box-like things
    fuel: tuple | None = None


# Interior walls: (axis, fixed coordinate, start, end, [door gaps (lo, hi)]).
# 'x' = a wall running along x at y = c;  'y' = a wall running along y at x = c.
INTERIOR_WALLS = [
    ('x', 0.0, X_MIN, -1.2, [(-4.3, -3.2)]),                # living room | bedroom (1.1 m door)
    ('y', -1.2, 0.0, Y_MAX, [(2.6, 3.6)]),                  # bedroom | hall alcove + study (1.0 m)
    ('x', 1.2, -1.2, 1.5, [(0.2, 1.2)]),                    # hall alcove | study (1.0 m)
    ('y', 1.5, Y_MIN, Y_MAX, [(-3.3, -2.1), (-0.2, 0.9)]),  # living | kitchen (1.2 m), living | dining (1.1 m)
    ('x', -1.0, 1.5, X_MAX, [(3.6, 4.6)]),                  # kitchen | dining room (1.0 m)
]


def _walls():
    """Return wall boxes (outer + interior with door gaps).  Interior pieces
    that end on another wall are extended by half a wall thickness so that
    corners and T-junctions are closed."""
    t, z = WALL_T, WALL_H / 2
    col = (0.93, 0.91, 0.86)
    cx, cy = (X_MIN + X_MAX) / 2, (Y_MIN + Y_MAX) / 2
    lx, ly = X_MAX - X_MIN + t, Y_MAX - Y_MIN + t
    walls = [
        Box(cx, Y_MAX, z, lx, t, WALL_H, col),
        Box(cx, Y_MIN, z, lx, t, WALL_H, col),
        Box(X_MAX, cy, z, t, ly, WALL_H, col),
        Box(X_MIN, cy, z, t, ly, WALL_H, col),
    ]
    for axis, c, a, b, doors in INTERIOR_WALLS:
        cuts = [a] + [e for d in sorted(doors) for e in d] + [b]
        for lo, hi in zip(cuts[0::2], cuts[1::2]):
            lo -= t / 2 if lo == a else 0.0
            hi += t / 2 if hi == b else 0.0
            m, L = (lo + hi) / 2, hi - lo
            walls.append(Box(m, c, z, L, t, WALL_H, col) if axis == 'x' else Box(c, m, z, t, L, WALL_H, col))
    return walls


WALLS = _walls()

WOOD = (0.55, 0.35, 0.18)
DARK_WOOD = (0.35, 0.22, 0.12)
WHITE = (0.95, 0.95, 0.93)


def _legs(x, y, sx, sy, h, inset=0.05, w=0.05, color=DARK_WOOD):
    return [Box(x + dx * (sx / 2 - inset), y + dy * (sy / 2 - inset), h / 2, w, w, h, color)
            for dx in (-1, 1) for dy in (-1, 1)]


def _things():
    """Object placement.  Fuel model sizes were measured from their meshes:
    Sofa 1.04x1.8x0.94 (after its internal 90 deg turn), Cardboard box
    0.63x0.40x0.23, TrashBin 0.27x0.38x0.45, CoffeeTable 0.73x0.73x0.37,
    WoodenChair 0.40x0.36x0.79, NormalBed 2.0x1.04x0.65, BedsideTable
    0.5x0.58x0.9, Cole_Hardware_Mug_Classic_Blue 0.17x0.13x0.10.
    Orientations (yaw) of the furniture should be checked once in Gazebo."""
    T = []
    # ---- Room 1: living room (large L, SW + hall alcove) ------------------
    T.append(Thing('sofa', 'sofa', 1, -4.38, -2.2, 0.9, 0.94,
                   synonyms=['sofa', 'couch'], footprint=(1.04, 1.8),
                   fuel=('sofa', 0.0, 0.0), parts=[
                       Box(-4.38, -2.2, 0.3, 1.04, 1.8, 0.6, (0.45, 0.47, 0.5)),
                       Box(-4.78, -2.2, 0.7, 0.2, 1.8, 0.5, (0.4, 0.42, 0.45))]))
    T.append(Thing('cardboard_box', 'cardboard box', 1, -1.0, -3.55, 0.33, 0.23,
                   synonyms=['box', 'cardboard', 'carton', 'package', 'parcel'], footprint=(0.63, 0.4),
                   fuel=('cardboard_box', 0.0, 0.0), parts=[
                       Box(-1.0, -3.55, 0.115, 0.63, 0.4, 0.23, (0.72, 0.53, 0.33))]))
    T.append(Thing('tv', 'television', 1, -2.2, -0.33, 0.7, 1.15,
                   synonyms=['tv', 'television', 'screen', 'monitor'], footprint=(1.4, 0.4), target=False, parts=[
                       Box(-2.2, -0.33, 0.25, 1.4, 0.4, 0.5, DARK_WOOD),
                       Box(-2.2, -0.28, 0.83, 1.1, 0.06, 0.65, (0.05, 0.05, 0.06))]))
    # ---- Room 2: kitchen (SE, small) --------------------------------------
    T.append(Thing('kitchen_counter', 'kitchen counter', 2, 3.0, -3.6, 1.05, 0.9,
                   synonyms=['counter', 'cabinet', 'cupboard', 'worktop'],
                   footprint=(2.0, 0.6), target=False, parts=[
                       Box(3.0, -3.6, 0.43, 2.0, 0.6, 0.86, WHITE),
                       Box(3.0, -3.6, 0.88, 2.04, 0.64, 0.04, (0.2, 0.2, 0.22))]))
    T.append(Thing('fridge', 'fridge', 2, 4.55, -3.5, 0.45, 1.8,
                   synonyms=['fridge', 'refrigerator', 'freezer'], footprint=(0.7, 0.7), target=False, parts=[
                       Box(4.55, -3.5, 0.9, 0.7, 0.7, 1.8, (0.85, 0.87, 0.9))]))
    cone = [Box(4.4, -2.3, 0.015, 0.4, 0.4, 0.03, (1.0, 0.35, 0.0))]
    for i, (r, c) in enumerate([(0.15, (1.0, 0.35, 0.0)), (0.12, (1.0, 1.0, 1.0)),
                                (0.09, (1.0, 0.35, 0.0)), (0.06, (1.0, 0.35, 0.0))]):
        cone.append(Cyl(4.4, -2.3, 0.03 + 0.06 + i * 0.12, r, 0.12, c))
    T.append(Thing('traffic_cone', 'orange traffic cone', 2, 4.4, -2.3, 0.2, 0.51,
                   synonyms=['cone', 'traffic cone', 'pylon'], parts=cone))
    T.append(Thing('trash_bin', 'trash bin', 2, 2.0, -1.4, 0.22, 0.45,
                   synonyms=['bin', 'trash', 'garbage', 'rubbish', 'waste', 'dustbin', 'bucket'],
                   fuel=('trash_bin', 0.0, 0.0), parts=[
                       Box(2.0, -1.4, 0.225, 0.27, 0.38, 0.45, (0.3, 0.3, 0.3))]))
    # ---- Room 3: dining room (E, tall) --------------------------------------
    # Low coffee table (0.37 m) so that the mug stays inside the low camera's view.
    T.append(Thing('table', 'coffee table', 3, 3.9, 2.6, 0.45, 0.37,
                   synonyms=['table'], footprint=(0.73, 0.73),
                   fuel=('coffee_table', 0.0, 0.0), parts=[
                       Box(3.9, 2.6, 0.35, 0.73, 0.73, 0.04, WOOD), *_legs(3.9, 2.6, 0.73, 0.73, 0.33)]))
    T.append(Thing('blue_mug', 'blue mug', 3, 3.66, 2.38, 0.4, 0.1,
                   synonyms=['mug', 'cup'],
                   fuel=('blue_mug', 0.373, 0.0), parts=[
                       Cyl(3.66, 2.38, 0.42, 0.06, 0.095, (0.1, 0.3, 0.8))]))
    T.append(Thing('chair', 'wooden chair', 3, 3.0, 2.7, 0.3, 0.79,
                   synonyms=['chair', 'seat', 'stool'], footprint=(0.4, 0.36),
                   fuel=('wooden_chair', 0.0, 0.0), parts=[
                       Box(2.98, 2.7, 0.45, 0.4, 0.36, 0.04, WOOD), Box(2.8, 2.7, 0.65, 0.04, 0.36, 0.4, WOOD),
                       *_legs(2.98, 2.7, 0.4, 0.36, 0.43, inset=0.03, w=0.04)]))
    T.append(Thing('red_ball', 'red ball', 3, 2.0, 3.6, 0.13, 0.26,
                   synonyms=['ball', 'sphere'], parts=[Sph(2.0, 3.6, 0.13, 0.13, (0.9, 0.05, 0.05))]))
    # ---- Room 4: bedroom (NW) ---------------------------------------------
    T.append(Thing('bed', 'bed', 4, -3.9, 3.35, 1.05, 0.65, synonyms=['bed', 'mattress'],
                   footprint=(2.0, 1.04), fuel=('normal_bed', 0.0, 0.0), parts=[
                       Box(-3.9, 3.35, 0.25, 2.0, 1.04, 0.5, (0.95, 0.95, 0.95))]))
    T.append(Thing('bedside_table', 'bedside table', 4, -2.6, 3.6, 0.3, 0.9,
                   synonyms=['nightstand', 'bedside', 'drawer'], footprint=(0.5, 0.58), target=False,
                   fuel=('bedside_table', 0.0, 0.0), parts=[
                       Box(-2.6, 3.6, 0.45, 0.5, 0.58, 0.9, WOOD)]))
    T.append(Thing('wardrobe', 'wardrobe', 4, -4.6, 1.2, 0.65, 1.9,
                   synonyms=['wardrobe', 'closet', 'armoire'], footprint=(0.6, 1.2), target=False, parts=[
                       Box(-4.6, 1.2, 0.95, 0.6, 1.2, 1.9, (0.62, 0.45, 0.3))]))
    T.append(Thing('potted_plant', 'green potted plant', 4, -1.6, 0.45, 0.3, 0.8,
                   synonyms=['plant', 'pot', 'flower', 'tree', 'bush'], parts=[
                       Cyl(-1.6, 0.45, 0.15, 0.15, 0.3, (0.7, 0.35, 0.2)),
                       Sph(-1.6, 0.45, 0.55, 0.28, (0.15, 0.6, 0.15))]))
    # ---- Room 5: study (N centre, smallest) ---------------------------------
    T.append(Thing('desk', 'white desk', 5, 0.75, 3.55, 0.65, 0.75,
                   synonyms=['desk', 'workstation', 'writing table'], footprint=(1.2, 0.6), parts=[
                       Box(0.75, 3.55, 0.73, 1.2, 0.6, 0.04, WHITE),
                       *_legs(0.75, 3.55, 1.2, 0.6, 0.71, color=(0.6, 0.6, 0.62))]))
    shelf = [Box(1.22, 2.3, 0.8, 0.35, 0.9, 1.6, WOOD)]
    for i, c in enumerate([(0.8, 0.15, 0.15), (0.15, 0.35, 0.75), (0.9, 0.75, 0.1)]):
        shelf.append(Box(1.03, 2.3, 0.45 + 0.45 * i, 0.03, 0.75, 0.3, c))   # coloured book rows
    T.append(Thing('bookshelf', 'bookshelf', 5, 1.22, 2.3, 0.5, 1.6,
                   synonyms=['bookshelf', 'bookcase', 'shelf', 'books'], footprint=(0.35, 0.9), parts=shelf))
    T.append(Thing('floor_lamp', 'yellow floor lamp', 5, -0.85, 1.6, 0.18, 1.62,
                   synonyms=['lamp', 'light'], parts=[
                       Cyl(-0.85, 1.6, 0.015, 0.15, 0.03, (0.2, 0.2, 0.2)),
                       Cyl(-0.85, 1.6, 0.73, 0.02, 1.4, (0.2, 0.2, 0.2)),
                       Cyl(-0.85, 1.6, 1.5, 0.18, 0.25, (1.0, 0.85, 0.2))]))
    return T

THINGS = _things()
THINGS_BY_NAME = {t.name: t for t in THINGS}


# --------------------------------------------------------------------------
# Geometry helpers (ground truth for evaluation and the mock robot)
# --------------------------------------------------------------------------
def room_of(x: float, y: float) -> int | None:
    for n, r in ROOMS.items():
        for x0, y0, x1, y1 in r['rects']:
            if x0 <= x <= x1 and y0 <= y <= y1:
                return n
    return None


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _seg_box_hit(p, d, box, max_t):
    """Ray (p + t d) vs. 2-D AABB (slab method).  Returns entry t or None."""
    (cx, cy, sx, sy) = box
    tmin, tmax = 0.0, max_t
    for o, dd, c, s in ((p[0], d[0], cx, sx), (p[1], d[1], cy, sy)):
        lo, hi = c - s / 2, c + s / 2
        if abs(dd) < 1e-12:
            if o < lo or o > hi:
                return None
            continue
        t1, t2 = (lo - o) / dd, (hi - o) / dd
        if t1 > t2:
            t1, t2 = t2, t1
        tmin, tmax = max(tmin, t1), min(tmax, t2)
        if tmin > tmax:
            return None
    return tmin


def _ray_circle(p, d, c, r, max_t):
    fx, fy = p[0] - c[0], p[1] - c[1]
    b = fx * d[0] + fy * d[1]
    cc = fx * fx + fy * fy - r * r
    disc = b * b - cc
    if disc < 0:
        return None
    t = -b - math.sqrt(disc)
    if t < 0:
        t = -b + math.sqrt(disc)
        if t < 0:
            return None
        return 0.0
    return t if t <= max_t else None


def lidar_obstacles(scan_height=0.13):
    """2-D obstacles the lidar can hit: ('box', cx, cy, sx, sy) / ('circle', cx, cy, r)."""
    obs = [('box', w.x, w.y, w.sx, w.sy) for w in WALLS]
    for t in THINGS:
        for p in t.parts:
            if isinstance(p, Box) and p.z - p.sz / 2 <= scan_height <= p.z + p.sz / 2:
                obs.append(('box', p.x, p.y, p.sx, p.sy))
            elif isinstance(p, Cyl) and p.z - p.h / 2 <= scan_height <= p.z + p.h / 2:
                obs.append(('circle', p.x, p.y, p.r))
            elif isinstance(p, Sph) and abs(p.z - scan_height) < p.r:
                obs.append(('circle', p.x, p.y, math.sqrt(p.r ** 2 - (p.z - scan_height) ** 2)))
    return obs


def raycast(x, y, angle, max_range=3.5, obstacles=None):
    obstacles = obstacles if obstacles is not None else lidar_obstacles()
    d = (math.cos(angle), math.sin(angle))
    best = math.inf
    for o in obstacles:
        if o[0] == 'box':
            t = _seg_box_hit((x, y), d, o[1:], max_range)
        else:
            t = _ray_circle((x, y), d, (o[1], o[2]), o[3], max_range)
        if t is not None and t < best:
            best = t
    return best


def line_of_sight(x0, y0, x1, y1):
    """True if no wall blocks the planar segment between the two points."""
    ang = math.atan2(y1 - y0, x1 - x0)
    dist = math.hypot(x1 - x0, y1 - y0)
    walls = [('box', w.x, w.y, w.sx, w.sy) for w in WALLS]
    return raycast(x0, y0, ang, dist, walls) >= dist - 1e-6


def visible_things(x, y, yaw, hfov=1.0856, max_range=6.0, margin=0.03, targets_only=False):
    """Things whose centre lies inside the horizontal FOV and is not wall-occluded.

    Furniture occlusion is ignored (documented limitation); the lists are
    reviewed manually against the captured frames in the evaluation.
    """
    out = []
    for t in THINGS:
        if targets_only and not t.target:
            continue
        dx, dy = t.x - x, t.y - y
        dist = math.hypot(dx, dy)
        bearing = wrap(math.atan2(dy, dx) - yaw)
        if dist > max_range or abs(bearing) > hfov / 2 - margin:
            continue
        if not line_of_sight(x, y, t.x, t.y):
            continue
        out.append((t, dist, bearing))
    return out


def project_bbox(t: Thing, x, y, yaw, img_w=640, img_h=480, hfov=1.0856, cam_h=0.1):
    """Approximate pixel bbox of a thing (pinhole camera, level, at cam_h)."""
    dx, dy = t.x - x, t.y - y
    fwd = dx * math.cos(yaw) + dy * math.sin(yaw)
    left = -dx * math.sin(yaw) + dy * math.cos(yaw)
    if fwd <= 0.05:
        return None
    f = (img_w / 2) / math.tan(hfov / 2)
    if t.footprint is not None:
        half_w = max(t.footprint) / 2
    else:
        half_w = max((p.r if isinstance(p, (Cyl, Sph)) else max(p.sx, p.sy) / 2) for p in t.parts)
    half_w = min(half_w, 0.6)
    u_c = img_w / 2 - f * left / fwd
    u1, u2 = u_c - f * half_w / fwd, u_c + f * half_w / fwd
    zs = []
    for p in t.parts:
        if isinstance(p, Box):
            zs += [p.z - p.sz / 2, p.z + p.sz / 2]
        elif isinstance(p, Cyl):
            zs += [p.z - p.h / 2, p.z + p.h / 2]
        else:
            zs += [p.z - p.r, p.z + p.r]
    ztop, zbot = max(zs), min(zs)
    v1 = img_h / 2 - f * (ztop - cam_h) / fwd
    v2 = img_h / 2 - f * (zbot - cam_h) / fwd
    x1, x2 = max(0.0, u1), min(img_w - 1.0, u2)
    y1, y2 = max(0.0, v1), min(img_h - 1.0, v2)
    if x1 >= x2 or y1 >= y2:
        return None
    return (x1, y1, x2, y2)


def surface_distance(t: Thing, x, y):
    return max(0.0, math.hypot(t.x - x, t.y - y) - t.radius)


def find_thing(phrase: str):
    """Map a free-text object phrase ('the red cup') to a Thing (best effort)."""
    p = phrase.lower()
    best, score = None, 0
    for t in THINGS:
        s = 0
        for w in t.label.split():
            if w in p:
                s += 2
        for syn in t.synonyms:
            if syn in p:
                s += 1
        if s > score:
            best, score = t, s
    return best
