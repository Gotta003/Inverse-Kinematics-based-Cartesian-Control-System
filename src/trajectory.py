"""
trajectory.py
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from dataclasses import dataclass, field
import numpy as np
from src.forward_kinematics import SO_101_fk
from src.inverse_kinematics import inverse_kinematics, pitch_of
from src.utils.constants import (
    LOOP_HZ,
    REACH_TOL,
    SHAPE_CENTRE,
    SHAPE_CENTRE_VERTICAL,
    SHAPE_PITCH_DEG,
    SHAPE_SIZE,
    SHAPE_Z,
    SHAPE_Z_VERTICAL,
    TRAJ_A_MAX,
    TRAJ_APPROACH_T_MIN,
    TRAJ_DWELL,
    TRAJ_IK_ERR_MAX,
    TRAJ_IK_ITERS,
    TRAJ_IK_TOL,
    TRAJ_JOINT_A_MAX,
    TRAJ_JOINT_V_MAX,
    TRAJ_T_MIN,
    TRAJ_V_MAX,
)
from src.utils.limits import inv_kin_limits

SHAPES = (
    "square",
    "rectangle",
    "triangle",
    "circle",
    "polygon",
    "star",
    "ellipse",
    "figure8",
    "heart",
    "spiral",
    "helix",
)
PLANES = ("horizontal", "vertical")
TRANSITION = -1  # Index of joint-space transitions in JointPlan
QUINTIC_V_PEAK = 15.0 / 8.0
QUINTIC_A_PEAK = 10.0 / float(np.sqrt(3.0))

_TODO = "src/trajectory.py is a placeholder: TO IMPLEMENT"


def quintic(tau):
    """Rest-to-rest quintic time law s(tau) on [0, 1] and derivatives ds/dtau, d2s/dtau2."""
    u = np.clip(tau, 0.0, 1.0)
    u2 = u * u
    u3 = u2 * u
    s = u3 * (10.0 - 15.0 * u + 6.0 * u2)
    ds = 30.0 * u2 * (1.0 - 2.0 * u + u2)
    dds = 60.0 * u * (1.0 - 3.0 * u + 2.0 * u2)
    if np.ndim(tau) == 0:
        return float(s), float(ds), float(dds)
    return s, ds, dds


def quintic_duration(L, v_max=TRAJ_V_MAX, a_max=TRAJ_A_MAX, t_min=TRAJ_T_MIN):
    """Shortest duration T >= t_min keeping a rest-to-rest quintic of length L within v_max and a_max."""
    L = float(L)
    if L < 0.0:
        raise ValueError("Length L must be non-negative")
    if v_max <= 0.0 or a_max <= 0.0:
        raise ValueError("v_max and a_max must be positive")
    t_floor = 0.0 if t_min is None else float(t_min)
    if L == 0.0:
        return t_floor
    t_v = QUINTIC_V_PEAK * L / float(v_max)
    t_a = float(np.sqrt(QUINTIC_A_PEAK * L / float(a_max)))
    return float(max(t_floor, t_v, t_a))


def reached(p_tcp, p_target, tol=REACH_TOL):
    """True when p_tcp is within tol [m] of p_target."""
    return bool(
        np.linalg.norm(
            np.asarray(p_tcp, dtype=float) - np.asarray(p_target, dtype=float)
        )
        <= tol
    )


class PathPiece:
    """Common interface of a 3D Cartesian path piece parameterised by arc length l in [0, length]."""

    length: float = 0.0
    label: str = ""

    def tag(self, label):
        """Attach a segment label to this piece and return self."""
        self.label = str(label)
        return self

    def at(self, l):
        """Return (p, unit_tangent, d2p_dl2) at arc length l in [0, length]."""
        raise NotImplementedError

    def point(self, s):
        """Position p [m] at normalised progress s in [0, 1]."""
        return self.at(float(np.clip(s, 0.0, 1.0)) * self.length)[0]

    def tangent(self, s):
        """Unit tangent dp/dl at normalised progress s in [0, 1]."""
        return self.at(float(np.clip(s, 0.0, 1.0)) * self.length)[1]

    def curvature(self, s):
        """Scalar curvature kappa = |d2p/dl2| [1/m] at normalised progress s in [0, 1]."""
        return float(
            np.linalg.norm(self.at(float(np.clip(s, 0.0, 1.0)) * self.length)[2])
        )

    @property
    def start(self):
        return self.at(0.0)[0]

    @property
    def end(self):
        return self.at(self.length)[0]


class Line(PathPiece):
    """Straight 3D line segment from a to b."""

    def __init__(self, a, b):
        self.a = np.asarray(a, dtype=float).reshape(3)
        self.b = np.asarray(b, dtype=float).reshape(3)
        d = self.b - self.a
        self.length = float(np.linalg.norm(d))
        if self.length <= 1e-12:
            raise ValueError("Line endpoints must be distinct")
        self.u = d / self.length

    def at(self, l):
        lc = float(np.clip(l, 0.0, self.length))
        return self.a + self.u * lc, self.u.copy(), np.zeros(3)


class Arc(PathPiece):
    """Circular 3D arc: centre + R*(cos(theta)*u + sin(theta)*v), theta from theta0 by angle [rad]."""

    def __init__(self, centre, radius, u, v, angle=2.0 * np.pi, theta0=0.0):
        self.centre = np.asarray(centre, dtype=float).reshape(3)
        self.radius = float(radius)
        if self.radius <= 0.0:
            raise ValueError("Arc radius must be positive")
        self.angle = float(angle)
        if abs(self.angle) <= 1e-12:
            raise ValueError("Arc sweep angle must be non-zero")
        self.theta0 = float(theta0)
        u = np.asarray(u, dtype=float).reshape(3)
        v = np.asarray(v, dtype=float).reshape(3)
        nu = float(np.linalg.norm(u))
        if nu <= 1e-12:
            raise ValueError("Arc basis vector u must be non-zero")
        self.u = u / nu
        v_orth = v - float(v @ self.u) * self.u
        nv = float(np.linalg.norm(v_orth))
        if nv <= 1e-12:
            raise ValueError("Arc basis vectors u and v must be linearly independent")
        self.v = v_orth / nv
        self.sign = 1.0 if self.angle >= 0.0 else -1.0
        self.length = self.radius * abs(self.angle)

    @classmethod
    def through_points(cls, p0, p1, p2):
        """Circular arc starting at p0, passing through p1, and ending at p2."""
        p0 = np.asarray(p0, dtype=float).reshape(3)
        p1 = np.asarray(p1, dtype=float).reshape(3)
        p2 = np.asarray(p2, dtype=float).reshape(3)
        v1 = p1 - p0
        v2 = p2 - p0
        normal = np.cross(v1, v2)
        nn = float(np.linalg.norm(normal))
        if nn <= 1e-12:
            raise ValueError("Arc points must not be collinear")
        n_hat = normal / nn
        # Solve circumcentre in the plane of (p0, p1, p2)
        A = np.vstack((2.0 * v1, 2.0 * v2, n_hat))
        rhs = np.array([v1 @ v1, v2 @ v2, 0.0])
        offset = np.linalg.solve(A, rhs)
        centre = p0 + offset
        r_vec = p0 - centre
        radius = float(np.linalg.norm(r_vec))
        u = r_vec / radius
        v = np.cross(n_hat, u)
        a1 = float(np.arctan2((p1 - centre) @ v, (p1 - centre) @ u))
        a2 = float(np.arctan2((p2 - centre) @ v, (p2 - centre) @ u))
        # Positive CCW angle in [0, 2*pi); flip direction if p1 is not traversed along CCW
        ccw1 = a1 % (2.0 * np.pi)
        ccw2 = a2 % (2.0 * np.pi)
        angle = ccw2 if ccw1 < ccw2 else ccw2 - 2.0 * np.pi
        return cls(centre, radius, u, v, angle=angle, theta0=0.0)

    def at(self, l):
        lc = float(np.clip(l, 0.0, self.length))
        theta = self.theta0 + self.sign * (lc / self.radius)
        ct, st = float(np.cos(theta)), float(np.sin(theta))
        radial = ct * self.u + st * self.v
        p = self.centre + self.radius * radial
        t_hat = self.sign * (-st * self.u + ct * self.v)
        k_vec = -radial / self.radius
        return p, t_hat, k_vec


class Curve(PathPiece):
    """Arbitrary smooth 3D parametric curve fn(u) on [u0, u1], re-parameterised by arc length."""

    def __init__(self, fn, u0=0.0, u1=1.0, n_table=2000):
        self.fn = fn
        self.u0 = float(u0)
        self.u1 = float(u1)
        if self.u1 <= self.u0:
            raise ValueError("Curve parameter range requires u1 > u0")
        n_even = max(100, int(n_table))
        if n_even % 2 == 1:
            n_even += 1
        self._eps = 1e-4 * (self.u1 - self.u0)
        self._u_grid = np.linspace(self.u0, self.u1, n_even + 1)
        speeds = np.array([np.linalg.norm(self._derivs(u)[1]) for u in self._u_grid])
        # Composite Simpson integration on pairs + accurate cumulative table
        du = (self.u1 - self.u0) / n_even
        ds_trap = 0.5 * (speeds[:-1] + speeds[1:]) * du
        cum = np.concatenate(([0.0], np.cumsum(ds_trap)))
        simpson_len = float(
            (du / 3.0)
            * (
                speeds[0]
                + speeds[-1]
                + 4.0 * speeds[1:-1:2].sum()
                + 2.0 * speeds[2:-2:2].sum()
            )
        )
        if simpson_len <= 1e-12:
            raise ValueError("Curve has zero arc length")
        self._l_grid = cum * (simpson_len / cum[-1])
        self.length = simpson_len

    def _eval(self, u):
        return np.asarray(self.fn(float(u)), dtype=float).reshape(3)

    def _derivs(self, u):
        """Evaluate (p, dp/du, d2p/du2) staying strictly inside [u0, u1]."""
        e = self._eps
        p = self._eval(u)
        if u - e >= self.u0 and u + e <= self.u1:
            pm = self._eval(u - e)
            pp = self._eval(u + e)
            dp = (pp - pm) / (2.0 * e)
            ddp = (pp - 2.0 * p + pm) / (e * e)
        elif u - e < self.u0:
            p1 = self._eval(u + e)
            p2 = self._eval(u + 2.0 * e)
            p3 = self._eval(u + 3.0 * e)
            dp = (-3.0 * p + 4.0 * p1 - p2) / (2.0 * e)
            ddp = (2.0 * p - 5.0 * p1 + 4.0 * p2 - p3) / (e * e)
        else:
            p1 = self._eval(u - e)
            p2 = self._eval(u - 2.0 * e)
            p3 = self._eval(u - 3.0 * e)
            dp = (3.0 * p - 4.0 * p1 + p2) / (2.0 * e)
            ddp = (2.0 * p - 5.0 * p1 + 4.0 * p2 - p3) / (e * e)
        return p, dp, ddp

    def at(self, l):
        lc = float(np.clip(l, 0.0, self.length))
        u = float(np.interp(lc, self._l_grid, self._u_grid))
        p, dp, ddp = self._derivs(u)
        speed = float(np.linalg.norm(dp))
        if speed <= 1e-12:
            return p, np.zeros(3), np.zeros(3)
        t_hat = dp / speed
        ddp_perp = ddp - float(ddp @ t_hat) * t_hat
        k_vec = ddp_perp / (speed * speed)
        return p, t_hat, k_vec


def plane_frame(plane="horizontal", centre=None, z=None):
    """Return (origin, e_x, e_y, e_n) for the 'horizontal' table or 'vertical' front wall."""
    if plane not in PLANES:
        raise ValueError(f"Unknown plane '{plane}', expected one of {PLANES}")
    if plane == "horizontal":
        cx, cy = (
            SHAPE_CENTRE if centre is None else (float(centre[0]), float(centre[1]))
        )
        cz = SHAPE_Z if z is None else float(z)
        origin = np.array([cx, cy, cz], dtype=float)
        e_x = np.array([0.0, -1.0, 0.0])  # right in top view
        e_y = np.array([1.0, 0.0, 0.0])  # forward in top view
        e_n = np.array([0.0, 0.0, 1.0])  # upward away from table
    else:
        cx, cy = (
            SHAPE_CENTRE_VERTICAL
            if centre is None
            else (float(centre[0]), float(centre[1]))
        )
        cz = SHAPE_Z_VERTICAL if z is None else float(z)
        origin = np.array([cx, cy, cz], dtype=float)
        e_x = np.array([0.0, -1.0, 0.0])  # right in front view
        e_y = np.array([0.0, 0.0, 1.0])  # upright (+z)
        e_n = np.array([-1.0, 0.0, 0.0])  # towards the arm
    return origin, e_x, e_y, e_n


def _closed_polygon(vertices_3d, prefix="corner"):
    """Connect vertices_3d in a closed loop V0->V1->...->Vn-1->V0 as tagged Line pieces."""
    n = len(vertices_3d)
    pieces = []
    for i in range(n):
        a = vertices_3d[i]
        b = vertices_3d[(i + 1) % n]
        pieces.append(Line(a, b).tag(f"{prefix}_{i + 1}"))
    return pieces


def parse_waypoints(waypoints):
    """Parse waypoints from an (N, 3) array-like or 'x,y,z; x,y,z; ...' string."""
    if waypoints is None:
        raise ValueError("Waypoints cannot be None")
    if isinstance(waypoints, str):
        pts = []
        for chunk in waypoints.split(";"):
            chunk = chunk.strip()
            if not chunk:
                continue
            vals = [float(v) for v in chunk.replace(",", " ").split()]
            if len(vals) != 3:
                raise ValueError(
                    f"Each waypoint must have 3 coordinates (got '{chunk}')"
                )
            pts.append(vals)
        arr = np.asarray(pts, dtype=float)
    else:
        arr = np.asarray(waypoints, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError("Waypoints must have shape (N, 3)")
    return arr


def polyline(points):
    """Build Line pieces P1 -> P2 -> ... -> PN (validates >= 2 points and no consecutive duplicates)."""
    pts = parse_waypoints(points)
    if len(pts) < 2:
        raise ValueError("Polyline requires at least 2 waypoints")
    for i in range(len(pts) - 1):
        if np.linalg.norm(pts[i + 1] - pts[i]) <= 1e-9:
            raise ValueError(
                f"Duplicate consecutive waypoints at index {i} and {i + 1}"
            )
    return [Line(pts[i], pts[i + 1]).tag(f"wp_{i + 2}") for i in range(len(pts) - 1)]


def shape_path(
    kind="square",
    centre=None,
    size=SHAPE_SIZE,
    z=None,
    plane="horizontal",
    aspect=0.6,
    sides=6,
    turns=2.0,
    rise=0.06,
):
    """Return the list of PathPiece objects tracing a predefined geometric shape."""
    if kind not in SHAPES:
        raise ValueError(f"Unknown shape '{kind}', expected one of {SHAPES}")
    size = float(size)
    if size <= 0.0:
        raise ValueError("Shape size must be positive")
    c, ex, ey, en = plane_frame(plane, centre, z)
    half = 0.5 * size

    if kind == "square":
        pts2 = [(-half, -half), (half, -half), (half, half), (-half, half)]
        return _closed_polygon([c + x * ex + y * ey for x, y in pts2], "corner")

    if kind == "rectangle":
        if aspect <= 0.0:
            raise ValueError("Rectangle aspect must be positive")
        hy = half * float(aspect)
        pts2 = [(-half, -hy), (half, -hy), (half, hy), (-half, hy)]
        return _closed_polygon([c + x * ex + y * ey for x, y in pts2], "corner")

    if kind == "triangle":
        h = 0.5 * float(np.sqrt(3.0)) * size
        pts2 = [(-half, -h / 3.0), (half, -h / 3.0), (0.0, 2.0 * h / 3.0)]
        return _closed_polygon([c + x * ex + y * ey for x, y in pts2], "corner")

    if kind == "circle":
        return [Arc(c, half, ex, ey, angle=2.0 * np.pi).tag("circle")]

    if kind == "polygon":
        n = int(sides)
        if n < 3:
            raise ValueError("Polygon requires at least 3 sides")
        angles = np.pi / 2.0 + np.arange(n) * (2.0 * np.pi / n)
        verts = [
            c + half * (float(np.cos(a)) * ex + float(np.sin(a)) * ey) for a in angles
        ]
        return _closed_polygon(verts, "vertex")

    if kind == "star":
        n = int(sides)
        if n < 3:
            raise ValueError("Star requires at least 3 points")
        r_in = 0.42 * half
        verts = []
        for k in range(2 * n):
            r = half if k % 2 == 0 else r_in
            a = np.pi / 2.0 + k * (np.pi / n)
            verts.append(c + r * (float(np.cos(a)) * ex + float(np.sin(a)) * ey))
        return _closed_polygon(verts, "point")

    if kind == "ellipse":
        if aspect <= 0.0:
            raise ValueError("Ellipse aspect must be positive")
        b = half * float(aspect)
        return [
            Curve(
                lambda u: c + half * np.cos(u) * ex + b * np.sin(u) * ey,
                0.0,
                2.0 * np.pi,
            ).tag("ellipse")
        ]

    if kind == "figure8":
        b = half * float(aspect)
        return [
            Curve(
                lambda u: c + half * np.sin(u) * ex + b * np.sin(2.0 * u) * ey,
                0.0,
                2.0 * np.pi,
            ).tag("figure8")
        ]

    if kind == "heart":

        def _heart(u):
            xh = 16.0 * (np.sin(u) ** 3)
            yh = (
                13.0 * np.cos(u)
                - 5.0 * np.cos(2.0 * u)
                - 2.0 * np.cos(3.0 * u)
                - np.cos(4.0 * u)
                + 2.5435
            )
            scale = size / 32.0
            return c + scale * xh * ex + scale * yh * ey

        return [Curve(_heart, 0.0, 2.0 * np.pi).tag("heart")]

    if kind == "spiral":
        if turns <= 0.0:
            raise ValueError("Spiral turns must be positive")
        u_max = 2.0 * np.pi * float(turns)
        r0 = 0.15 * half
        return [
            Curve(
                lambda u: (
                    c
                    + (r0 + (half - r0) * (u / u_max))
                    * (np.cos(u) * ex + np.sin(u) * ey)
                ),
                0.0,
                u_max,
            ).tag("spiral")
        ]

    if kind == "helix":
        if turns <= 0.0:
            raise ValueError("Helix turns must be positive")
        u_max = 2.0 * np.pi * float(turns)
        rise = float(rise)
        return [
            Curve(
                lambda u: (
                    c
                    + half * (np.cos(u) * ex + np.sin(u) * ey)
                    + (rise * u / u_max) * en
                ),
                0.0,
                u_max,
            ).tag("helix")
        ]

    raise ValueError(f"Unhandled shape '{kind}'")


@dataclass
class JointPlan:
    """Joint trajectory sampled every 1/LOOP_HZ s"""

    t: np.ndarray  # (N,) [s]
    q: np.ndarray  # (N,5) [rad]
    p_des: np.ndarray  # (N,3) [m]
    seg: np.ndarray  # (N,)
    ik_err: np.ndarray  # (N,) planned |p_des-FK(q)| [m]
    traj: object = None
    retime: float = 1.0
    ok: bool = True
    problems: list = field(default_factory=list)
    pitch: object = None
    notes: list = field(default_factory=list)

    @property
    def duration(self):
        """Duration [s]"""
        return float(self.t[-1]) if len(self.t) else 0.0


@dataclass
class MotionSpec:
    """Everything that defines one demonstration motion"""

    kind: str = "square"
    plane: str = "horizontal"
    centre: tuple = None
    z: float = None
    size: float = SHAPE_SIZE
    pitch_deg: float = None
    mode: str = "pitch"
    aspect: float = 0.6
    sides: int = 6
    turns: float = 2.0
    rise: float = 0.06
    text: str = "IRM"
    waypoints: object = None
    pen_lift: float = 0.0
    v_max: float = TRAJ_V_MAX
    a_max: float = TRAJ_A_MAX
    dwell: float = TRAJ_DWELL

    @property
    def name(self):
        base = (
            f"text_{self.text.strip().replace(' ', '_')}"
            if self.kind == "text"
            else self.kind
        )
        return (
            base
            if self.plane == "horizontal" or self.kind == "waypoints"
            else f"{base}_vertical"
        )

    def describe(self):
        if self.kind == "waypoints":
            return "waypoints"
        what = f"'{self.text}'" if self.kind == "text" else self.kind
        return f"{what}, {self.plane}, size {self.size * 1000:.0f} mm"

    def pieces(self):
        """Build the list of PathPiece objects for this MotionSpec."""
        if self.kind == "waypoints":
            return polyline(self.waypoints)
        return shape_path(
            self.kind,
            centre=self.centre,
            size=self.size,
            z=self.z,
            plane=self.plane,
            aspect=self.aspect,
            sides=self.sides,
            turns=self.turns,
            rise=self.rise,
        )


@dataclass
class Segment:
    """One piece of a CartesianTrajectory"""

    piece: object
    label: str
    t0: float
    T: float
    dwell: float
    pen: bool = True


@dataclass
class MotionPlan:
    """Planned motion q_from -> first point -> path -> q_back"""

    spec: MotionSpec
    plan: JointPlan = None
    path: JointPlan = None
    t_path0: float = 0.0
    ok: bool = False
    problems: list = field(default_factory=list)


def _piece_duration(piece, v_max, a_max, t_min, n_grid=257):
    """Shortest rest-to-rest quintic duration T for one piece respecting v_max, a_max and v^2*kappa <= a_max/2."""
    L = float(piece.length)
    T = quintic_duration(L, v_max=v_max, a_max=a_max, t_min=t_min)
    if L <= 0.0 or isinstance(piece, Line):
        return T
    tau = np.linspace(0.0, 1.0, n_grid)
    s, ds, dds = quintic(tau)
    kappas = np.array([np.linalg.norm(piece.at(L * float(si))[2]) for si in s])
    # Centripetal constraint: (L/T * ds)^2 * kappa <= a_max / 2
    t_cent = float(np.max(L * ds * np.sqrt(2.0 * kappas / float(a_max))))
    # Total 3D acceleration constraint: sqrt(a_t^2 + a_c^2) <= a_max
    a_num = np.hypot(L * dds, (L * ds) ** 2 * kappas)
    t_acc = float(np.sqrt(np.max(a_num) / float(a_max)))
    return float(max(T, t_cent, t_acc))


class CartesianTrajectory:
    """Sequence of 3D path pieces, each traversed with a rest-to-rest quintic followed by a corner dwell."""

    def __init__(
        self,
        pieces,
        v_max=TRAJ_V_MAX,
        a_max=TRAJ_A_MAX,
        dwell=TRAJ_DWELL,
        t_min=None,
        time_scale=1.0,
    ):
        if not pieces:
            raise ValueError("CartesianTrajectory requires at least one piece")
        if v_max <= 0.0 or a_max <= 0.0:
            raise ValueError("v_max and a_max must be positive")
        if dwell < 0.0:
            raise ValueError("dwell must be non-negative")
        if time_scale <= 0.0:
            raise ValueError("time_scale must be positive")

        self.v_max = float(v_max)
        self.a_max = float(a_max)
        self.dwell = float(dwell)
        self.t_min = TRAJ_T_MIN if t_min is None else float(t_min)
        self.time_scale = float(time_scale)
        self._raw_pieces = list(pieces)

        self.segments = []
        t_cursor = 0.0
        for i, item in enumerate(self._raw_pieces):
            if isinstance(item, tuple):
                piece = item[0]
                label = str(item[1]) if len(item) > 1 else (piece.label or f"seg_{i + 1}")
                pen = bool(item[2]) if len(item) > 2 else True
            else:
                piece = item
                label = piece.label or f"seg_{i + 1}"
                pen = True
            T = self.time_scale * _piece_duration(piece, self.v_max, self.a_max, self.t_min)
            self.segments.append(
                Segment(piece=piece, label=label, t0=t_cursor, T=T, dwell=self.dwell, pen=pen)
            )
            t_cursor += T + self.dwell

    @property
    def duration(self):
        """Total duration [s] including all dwells."""
        last = self.segments[-1]
        return float(last.t0 + last.T + last.dwell)

    @property
    def length(self):
        """Total drawn arc length [m]."""
        return float(sum(sg.piece.length for sg in self.segments if sg.pen))

    def rescaled(self, factor):
        """Return a new CartesianTrajectory with motion durations stretched by factor."""
        return CartesianTrajectory(
            self._raw_pieces,
            v_max=self.v_max,
            a_max=self.a_max,
            dwell=self.dwell,
            t_min=self.t_min,
            time_scale=self.time_scale * float(factor),
        )

    def targets(self):
        """List of (label, p_end, t_arrive, t_end) for every segment."""
        return [
            (sg.label, sg.piece.end, sg.t0 + sg.T, sg.t0 + sg.T + sg.dwell)
            for sg in self.segments
        ]

    def sample(self, t):
        """Evaluate (p, v, a, seg_idx) at time t [s] in [0, duration]."""
        tc = float(np.clip(t, 0.0, self.duration))
        for idx, sg in enumerate(self.segments):
            if tc < sg.t0 + sg.T + sg.dwell or idx == len(self.segments) - 1:
                dt_loc = tc - sg.t0
                if dt_loc <= 0.0 or sg.T <= 0.0:
                    return sg.piece.start, np.zeros(3), np.zeros(3), idx
                if dt_loc >= sg.T:
                    return sg.piece.end, np.zeros(3), np.zeros(3), idx
                tau = dt_loc / sg.T
                s, ds, dds = quintic(tau)
                L = sg.piece.length
                p, t_hat, k_vec = sg.piece.at(L * s)
                dl = (L / sg.T) * ds
                ddl = (L / (sg.T * sg.T)) * dds
                v = t_hat * dl
                a = t_hat * ddl + k_vec * (dl * dl)
                return p, v, a, idx
        last = self.segments[-1]
        return last.piece.end, np.zeros(3), np.zeros(3), len(self.segments) - 1


def joint_quintic(
    q0,
    q1,
    v_max=TRAJ_JOINT_V_MAX,
    a_max=TRAJ_JOINT_A_MAX,
    dt=1.0 / LOOP_HZ,
    t_min=None,
):
    """Rest-to-rest quintic in joint space from q0 to q1 sampled every dt [s]. Returns (t, q)."""
    q0 = np.asarray(q0, dtype=float).reshape(-1)
    q1 = np.asarray(q1, dtype=float).reshape(-1)
    if q0.shape != q1.shape:
        raise ValueError("q0 and q1 must have the same shape")
    t_floor = TRAJ_APPROACH_T_MIN if t_min is None else float(t_min)
    dq_max = float(np.abs(q1 - q0).max())
    T_raw = quintic_duration(dq_max, v_max=v_max, a_max=a_max, t_min=t_floor)
    n_steps = max(1, int(np.ceil(T_raw / float(dt))))
    T = n_steps * float(dt)
    t = np.arange(n_steps + 1, dtype=float) * float(dt)
    s, _, _ = quintic(t / T)
    q = q0 + np.outer(s, q1 - q0)
    return t, q


def transition_plan(
    q0,
    q1,
    dt=1.0 / LOOP_HZ,
    t_min=None,
    v_max=TRAJ_JOINT_V_MAX,
    a_max=TRAJ_JOINT_A_MAX,
):
    """joint_quintic q0->q1 as JointPlan (p_des NaN, seg TRANSITION, ik_err 0)."""
    t, q = joint_quintic(q0, q1, v_max=v_max, a_max=a_max, dt=dt, t_min=t_min)
    return JointPlan(
        t=t,
        q=q,
        p_des=np.full((len(t), 3), np.nan),
        seg=np.full(len(t), TRANSITION, dtype=int),
        ik_err=np.zeros(len(t)),
    )


def plan_joint_trajectory(
    traj,
    q_first=None,
    pitch=None,
    mode="pitch",
    limits=None,
    dt=1.0 / LOOP_HZ,
    joint_v_max=TRAJ_JOINT_V_MAX,
    ik_err_max=TRAJ_IK_ERR_MAX,
    pos_tol=TRAJ_IK_TOL,
    max_retimes=4,
    max_retime_scale=8.0,
    hold_roll=True,
):
    """Sample a CartesianTrajectory at dt, solve warm-started IK, and retime if joints exceed joint_v_max."""
    lim = inv_kin_limits() if limits is None else np.asarray(limits, dtype=float).copy()
    if mode == "pitch" and pitch is None:
        if q_first is not None:
            pitch = pitch_of(SO_101_fk(q_first)[:3, :3])
        else:
            pitch = float(np.radians(SHAPE_PITCH_DEG["horizontal"]))

    lim_ik = lim.copy()
    if hold_roll and mode == "pitch":
        roll_val = 0.0 if q_first is None else float(np.clip(q_first[4], lim[4, 0], lim[4, 1]))
        lim_ik[4] = [roll_val, roll_val]

    scale = 1.0
    traj_cur = traj
    last_plan = None

    for attempt in range(int(max_retimes) + 1):
        n_steps = max(1, int(np.ceil(traj_cur.duration / float(dt))))
        t = np.arange(n_steps + 1, dtype=float) * float(dt)
        Q = np.zeros((len(t), 5), dtype=float)
        P = np.zeros((len(t), 3), dtype=float)
        seg = np.zeros(len(t), dtype=int)
        ik_err = np.zeros(len(t), dtype=float)
        ori_err_max = 0.0
        problems = []

        # First sample (allow restarts from q_first if q_first is not already on p0)
        p0, _, _, seg0 = traj_cur.sample(0.0)
        pitch0 = float(pitch(0.0)) if callable(pitch) else (None if pitch is None else float(pitch))
        r0 = inverse_kinematics(
            p0,
            q0=q_first,
            mode=mode,
            pitch=pitch0,
            limits=lim_ik,
            pos_tol=pos_tol,
        )
        Q[0] = r0.q
        P[0] = p0
        seg[0] = seg0
        ik_err[0] = r0.pos_err
        ori_err_max = max(ori_err_max, r0.ori_err)

        q_prev = r0.q
        failed_k = 0 if (r0.pos_err > ik_err_max or (mode == "pitch" and r0.ori_err > 1e-2)) else -1
        if failed_k == 0 and len(t) > 1:
            Q[1:] = r0.q
            P[1:] = p0
            seg[1:] = seg0
            ik_err[1:] = r0.pos_err
        else:
            for k in range(1, len(t)):
                pk, _, _, segk = traj_cur.sample(t[k])
                pitchk = (
                    float(pitch(min(t[k], traj_cur.duration)))
                    if callable(pitch)
                    else (None if pitch is None else float(pitch))
                )
                rk = inverse_kinematics(
                    pk,
                    q0=q_prev,
                    mode=mode,
                    pitch=pitchk,
                    limits=lim_ik,
                    restarts=0,
                    max_iterations=TRAJ_IK_ITERS,
                    pos_tol=pos_tol,
                )
                Q[k] = rk.q
                P[k] = pk
                seg[k] = segk
                ik_err[k] = rk.pos_err
                ori_err_max = max(ori_err_max, rk.ori_err)
                q_prev = rk.q
                if rk.pos_err > ik_err_max or (mode == "pitch" and rk.ori_err > 1e-2):
                    if k + 1 < len(t):
                        Q[k + 1 :] = rk.q
                        P[k + 1 :] = pk
                        seg[k + 1 :] = segk
                        ik_err[k + 1 :] = rk.pos_err
                    break

        max_pos = float(ik_err.max())
        ik_ok = max_pos <= ik_err_max and (mode != "pitch" or ori_err_max <= 1e-2)
        if not ik_ok:
            if max_pos > ik_err_max:
                problems.append(
                    f"IK cannot follow the path: max TCP error {max_pos * 1000:.2f} mm (limit {ik_err_max * 1000:.1f} mm)"
                )
            if mode == "pitch" and ori_err_max > 1e-2:
                problems.append(
                    f"IK cannot hold tool pitch: max pitch error {np.degrees(ori_err_max):.2f} deg"
                )
            return JointPlan(
                t=t,
                q=Q,
                p_des=P,
                seg=seg,
                ik_err=ik_err,
                traj=traj_cur,
                retime=scale,
                ok=False,
                problems=problems,
                pitch=None if callable(pitch) else pitch,
            )

        v_peak = float(np.abs(np.diff(Q, axis=0)).max() / float(dt)) if len(Q) > 1 else 0.0
        notes = [f"retimed x{scale:.2f}"] if scale > 1.0 + 1e-6 else []
        last_plan = JointPlan(
            t=t,
            q=Q,
            p_des=P,
            seg=seg,
            ik_err=ik_err,
            traj=traj_cur,
            retime=scale,
            ok=v_peak <= joint_v_max,
            problems=[],
            pitch=None if callable(pitch) else pitch,
            notes=notes,
        )
        if v_peak <= joint_v_max:
            return last_plan

        if attempt == int(max_retimes) or scale >= max_retime_scale - 1e-9:
            last_plan.ok = False
            last_plan.problems.append(
                f"joint speed {v_peak:.2f} rad/s exceeds limit {joint_v_max:.2f} rad/s after {attempt} retimings (x{scale:.2f})"
            )
            return last_plan

        step = min(max(1.1, 1.03 * v_peak / float(joint_v_max)), 2.5)
        new_scale = min(scale * step, float(max_retime_scale))
        factor = new_scale / scale
        scale = new_scale
        traj_cur = traj_cur.rescaled(factor)

    return last_plan


def _chain_plans(plans):
    """Concatenate non-empty JointPlans dropping shared boundary samples and shifting timestamps."""
    ts, qs, ps, segs, errs = [], [], [], [], []
    t_offset = 0.0
    for idx, pl in enumerate(plans):
        if pl is None or len(pl.t) == 0:
            continue
        start = 0 if not ts else 1
        if len(pl.t) <= start:
            continue
        if not ts:
            ts.append(pl.t.copy())
        else:
            ts.append(t_offset + pl.t[start:])
        qs.append(pl.q[start:])
        ps.append(pl.p_des[start:])
        segs.append(pl.seg[start:])
        errs.append(pl.ik_err[start:])
        t_offset = float(ts[-1][-1])
    return JointPlan(
        t=np.concatenate(ts),
        q=np.vstack(qs),
        p_des=np.vstack(ps),
        seg=np.concatenate(segs),
        ik_err=np.concatenate(errs),
    )


def full_plan(q_start, q_first, path_plan=None, q_end=None, dt=1.0 / LOOP_HZ):
    """Chain approach (q_start->q_first), Cartesian path_plan, and optional return (q_last->q_end)."""
    if isinstance(q_first, JointPlan):
        # Also accept 3-argument call full_plan(q_start, path_plan, q_end)
        q_end = path_plan
        path_plan = q_first
        q_first = path_plan.q[0]

    q_start = np.asarray(q_start, dtype=float).reshape(5)
    q_first = np.asarray(q_first, dtype=float).reshape(5)

    parts = []
    if float(np.abs(q_first - q_start).max()) > 1e-9:
        parts.append(transition_plan(q_start, q_first, dt=dt))
    if float(np.abs(path_plan.q[0] - q_first).max()) > 1e-9:
        parts.append(transition_plan(q_first, path_plan.q[0], dt=dt))
    parts.append(path_plan)
    if q_end is not None:
        q_end = np.asarray(q_end, dtype=float).reshape(5)
        if float(np.abs(q_end - path_plan.q[-1]).max()) > 1e-9:
            parts.append(transition_plan(path_plan.q[-1], q_end, dt=dt))

    combined = _chain_plans(parts)
    combined.traj = path_plan.traj
    combined.retime = path_plan.retime
    combined.ok = path_plan.ok
    combined.problems = list(path_plan.problems)
    combined.pitch = path_plan.pitch
    combined.notes = list(path_plan.notes)
    return combined


def plan_motion(spec, q_from, q_back=None, limits=None, dt=1.0 / LOOP_HZ):
    """Plan a MotionSpec from q_from"""
    raise NotImplementedError(_TODO)


def go_to_plan(
    q_now,
    p_target,
    pitch_target=None,
    mode="pitch",
    limits=None,
    v_max=TRAJ_V_MAX,
    a_max=TRAJ_A_MAX,
    dt=1.0 / LOOP_HZ,
    cartesian=True,
):
    """Cartesian command: straiight line from current TCP to p_target or joint space move to IK solution when line can't be followed. Return JointPlan"""
    raise NotImplementedError(_TODO)
