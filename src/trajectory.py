"""
trajectory.py - Cartesian paths, quintic time scaling, and joint-space planning.
"""

import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from src.forward_kinematics import SO_101_fk
from src.inverse_kinematics import inverse_kinematics, pitch_of
from src.utils.constants import (
    HOME_POSE_DEG,
    LOOP_HZ,
    PEN_LIFT,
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
    Z_SAFE,
)
from src.utils.font import ADVANCE, GLYPH_H, GLYPH_W, GLYPHS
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


# ---------------------------------------------------------------------------
# Time law
# ---------------------------------------------------------------------------

def quintic(tau):
    """Rest-to-rest quintic s(tau) on [0, 1] and derivatives ds/dtau, d2s/dtau2."""
    u = np.clip(tau, 0.0, 1.0)
    u2 = u * u
    s = u2 * u * (10.0 - 15.0 * u + 6.0 * u2)
    ds = 30.0 * u2 * (1.0 - 2.0 * u + u2)
    dds = 60.0 * u * (1.0 - 3.0 * u + 2.0 * u2)
    return (float(s), float(ds), float(dds)) if np.ndim(tau) == 0 else (s, ds, dds)


def quintic_duration(L, v_max=TRAJ_V_MAX, a_max=TRAJ_A_MAX, t_min=TRAJ_T_MIN):
    """Shortest duration T >= t_min keeping a rest-to-rest quintic of length L within v_max and a_max."""
    L = float(L)
    if L < 0.0 or v_max <= 0.0 or a_max <= 0.0:
        raise ValueError("Require L >= 0, v_max > 0, a_max > 0")
    t_floor = 0.0 if t_min is None else float(t_min)
    if L == 0.0:
        return t_floor
    return float(max(t_floor, QUINTIC_V_PEAK * L / v_max, np.sqrt(QUINTIC_A_PEAK * L / a_max)))


def reached(p_tcp, p_target, tol=REACH_TOL):
    """True when p_tcp is within tol [m] of p_target."""
    return bool(np.linalg.norm(np.asarray(p_tcp, float) - np.asarray(p_target, float)) <= tol)


# ---------------------------------------------------------------------------
# Geometric path pieces (parameterised by arc length l in [0, length])
# ---------------------------------------------------------------------------

class PathPiece:
    """Common interface of a 3D Cartesian path piece."""

    length: float = 0.0
    label: str = ""
    pen: bool=True
    dwell: float=None

    def up(self, label, dwell=0.0):
        """Mark as a pen-up move"""
        self.pen=False
        self.dwell=dwell
        return self.tag(label)

    def tag(self, label):
        self.label = str(label)
        return self

    def at(self, l):
        """Return (p, unit_tangent, d2p_dl2) at arc length l in [0, length]."""
        raise NotImplementedError

    def point(self, s):
        return self.at(float(np.clip(s, 0.0, 1.0)) * self.length)[0]

    def tangent(self, s):
        return self.at(float(np.clip(s, 0.0, 1.0)) * self.length)[1]

    def curvature(self, s):
        return float(np.linalg.norm(self.at(float(np.clip(s, 0.0, 1.0)) * self.length)[2]))

    @property
    def start(self):
        return self.at(0.0)[0]

    @property
    def end(self):
        return self.at(self.length)[0]


class Line(PathPiece):
    """Straight 3D line segment from a to b."""

    def __init__(self, a, b):
        self.a = np.asarray(a, float).reshape(3)
        self.b = np.asarray(b, float).reshape(3)
        d = self.b - self.a
        self.length = float(np.linalg.norm(d))
        if self.length <= 1e-12:
            raise ValueError("Line endpoints must be distinct")
        self.u = d / self.length

    def at(self, l):
        lc = float(np.clip(l, 0.0, self.length))
        return self.a + self.u * lc, self.u.copy(), np.zeros(3)


class Arc(PathPiece):
    """Circular 3D arc: centre + R*(cos(theta)*u + sin(theta)*v), swept by angle [rad] from theta0."""

    def __init__(self, centre, radius, u, v, angle=2.0 * np.pi, theta0=0.0):
        self.centre = np.asarray(centre, float).reshape(3)
        self.radius = float(radius)
        self.angle = float(angle)
        self.theta0 = float(theta0)
        if self.radius <= 0.0 or abs(self.angle) <= 1e-12:
            raise ValueError("Arc requires radius > 0 and non-zero angle")
        u = np.asarray(u, float).reshape(3)
        v = np.asarray(v, float).reshape(3)
        self.u = u / np.linalg.norm(u)
        v_orth = v - float(v @ self.u) * self.u
        if np.linalg.norm(v_orth) <= 1e-12:
            raise ValueError("Arc basis vectors u and v must be independent")
        self.v = v_orth / np.linalg.norm(v_orth)
        self.sign = 1.0 if self.angle >= 0.0 else -1.0
        self.length = self.radius * abs(self.angle)

    def at(self, l):
        lc = float(np.clip(l, 0.0, self.length))
        th = self.theta0 + self.sign * (lc / self.radius)
        radial = np.cos(th) * self.u + np.sin(th) * self.v
        t_hat = self.sign * (-np.sin(th) * self.u + np.cos(th) * self.v)
        return self.centre + self.radius * radial, t_hat, -radial / self.radius


class Curve(PathPiece):
    """Smooth 3D parametric curve fn(u) on [u0, u1], re-parameterised by arc length."""

    def __init__(self, fn, u0=0.0, u1=1.0, n_table=2000):
        self.fn = fn
        self.u0, self.u1 = float(u0), float(u1)
        if self.u1 <= self.u0:
            raise ValueError("Curve requires u1 > u0")
        n = max(100, int(n_table))
        n += n % 2
        self._n = n
        self._du = (self.u1 - self.u0) / n
        self._u = np.linspace(self.u0, self.u1, n + 1)
        P = np.array([fn(float(u)) for u in self._u], float).reshape(-1, 3)
        self._dP = np.gradient(P, self._du, axis=0, edge_order=2)
        self._ddP = np.gradient(self._dP, self._du, axis=0, edge_order=2)
        sp = np.linalg.norm(self._dP, axis=1)
        simpson = float((self._du / 3.0) * (sp[0] + sp[-1] + 4.0 * sp[1:-1:2].sum() + 2.0 * sp[2:-2:2].sum()))
        if simpson <= 1e-12:
            raise ValueError("Curve has zero arc length")
        cum = np.r_[0.0, np.cumsum(0.5 * (sp[:-1] + sp[1:]) * self._du)]
        self._l = cum * (simpson / cum[-1])
        self.length = simpson

    def at(self, l):
        lc = float(np.clip(l, 0.0, self.length))
        u = float(np.interp(lc, self._l, self._u))
        p = np.asarray(self.fn(u), float).reshape(3)
        f = np.clip((u - self.u0) / self._du, 0.0, self._n)
        i = min(int(f), self._n - 1)
        w = f - i
        dp = (1.0 - w) * self._dP[i] + w * self._dP[i + 1]
        ddp = (1.0 - w) * self._ddP[i] + w * self._ddP[i + 1]
        sp = float(np.linalg.norm(dp))
        if sp <= 1e-12:
            return p, np.zeros(3), np.zeros(3)
        t_hat = dp / sp
        k_vec = (ddp - float(ddp @ t_hat) * t_hat) / (sp * sp)
        return p, t_hat, k_vec


# ---------------------------------------------------------------------------
# Shapes (Option A) and waypoint polylines (Option B)
# ---------------------------------------------------------------------------

def plane_frame(plane="horizontal", centre=None, z=None):
    """Return (origin, e_x, e_y, e_n) for the 'horizontal' table or 'vertical' front wall."""
    if plane not in PLANES:
        raise ValueError(f"Unknown plane '{plane}', expected {PLANES}")
    if plane == "horizontal":
        cx, cy = SHAPE_CENTRE if centre is None else (float(centre[0]), float(centre[1]))
        cz = SHAPE_Z if z is None else float(z)
        return np.array([cx, cy, cz]), np.array([0.0, -1.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
    cx, cy = SHAPE_CENTRE_VERTICAL if centre is None else (float(centre[0]), float(centre[1]))
    cz = SHAPE_Z_VERTICAL if z is None else float(z)
    return np.array([cx, cy, cz]), np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([-1.0, 0.0, 0.0])


def _closed_polygon(verts, prefix="corner"):
    n = len(verts)
    return [Line(verts[i], verts[(i + 1) % n]).tag(f"{prefix}_{i + 1}") for i in range(n)]


def parse_waypoints(waypoints):
    """Parse waypoints from an (N, 3) array-like or 'x,y,z; x,y,z; ...' string."""
    if waypoints is None:
        raise ValueError("Waypoints cannot be None")
    if isinstance(waypoints, str):
        pts = [[float(v) for v in c.replace(",", " ").split()] for c in waypoints.split(";") if c.strip()]
        if any(len(p) != 3 for p in pts):
            raise ValueError("Each waypoint must have 3 coordinates")
        arr = np.asarray(pts, float)
    else:
        arr = np.asarray(waypoints, float)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError("Waypoints must have shape (N, 3)")
    return arr


def polyline(points):
    """Build Line pieces P1 -> P2 -> ... -> PN (validates >= 2 points and no duplicates)."""
    pts = parse_waypoints(points)
    if len(pts) < 2:
        raise ValueError("Polyline requires at least 2 waypoints")
    if np.any(np.linalg.norm(np.diff(pts, axis=0), axis=1) <= 1e-9):
        raise ValueError("Consecutive waypoints must be distinct")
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
    rise=0.04,
):
    """Return the list of PathPiece objects tracing a predefined geometric shape."""
    if kind not in SHAPES:
        raise ValueError(f"Unknown shape '{kind}', expected {SHAPES}")
    size, aspect, turns, rise, n = float(size), float(aspect), float(turns), float(rise), int(sides)
    if size <= 0.0 or aspect <= 0.0 or turns <= 0.0 or n < 3:
        raise ValueError("Invalid shape parameters")
    c, ex, ey, en = plane_frame(plane, centre, z)
    h = 0.5 * size

    if kind == "square":
        return _closed_polygon([c + x * ex + y * ey for x, y in ((-h, -h), (h, -h), (h, h), (-h, h))])
    if kind == "rectangle":
        hy = h * aspect
        return _closed_polygon([c + x * ex + y * ey for x, y in ((-h, -hy), (h, -hy), (h, hy), (-h, hy))])
    if kind == "triangle":
        ht = 0.5 * float(np.sqrt(3.0)) * size
        return _closed_polygon([c + x * ex + y * ey for x, y in ((-h, -ht / 3.0), (h, -ht / 3.0), (0.0, 2.0 * ht / 3.0))])
    if kind == "circle":
        return [Arc(c, h, ex, ey, angle=2.0 * np.pi).tag("circle")]
    if kind == "polygon":
        ang = np.pi / 2.0 + np.arange(n) * (2.0 * np.pi / n)
        return _closed_polygon([c + h * (np.cos(a) * ex + np.sin(a) * ey) for a in ang], "vertex")
    if kind == "star":
        ang = np.pi / 2.0 + np.arange(2 * n) * (np.pi / n)
        rad = np.where(np.arange(2 * n) % 2 == 0, h, 0.42 * h)
        return _closed_polygon([c + r * (np.cos(a) * ex + np.sin(a) * ey) for r, a in zip(rad, ang)], "point")
    if kind == "ellipse":
        return [Curve(lambda u: c + h * np.cos(u) * ex + (h * aspect) * np.sin(u) * ey, 0.0, 2.0 * np.pi).tag("ellipse")]
    if kind == "figure8":
        return [Curve(lambda u: c + h * np.sin(u) * ex + (h * aspect) * np.sin(2.0 * u) * ey, 0.0, 2.0 * np.pi).tag("figure8")]
    if kind == "heart":
        s = size / 32.0

        def _heart(u):
            xh = 16.0 * np.sin(u) ** 3
            yh = 13.0 * np.cos(u) - 5.0 * np.cos(2.0 * u) - 2.0 * np.cos(3.0 * u) - np.cos(4.0 * u) + 2.5435
            return c + (s * xh) * ex + (s * yh) * ey

        return [
            Curve(_heart, 0.0, np.pi).tag("heart_1"),
            Curve(_heart, np.pi, 2.0 * np.pi).tag("heart_2"),
        ]
    u_max = 2.0 * np.pi * turns
    if kind == "spiral":
        r0 = 0.15 * h
        return [Curve(lambda u: c + (r0 + (h - r0) * (u / u_max)) * (np.cos(u) * ex + np.sin(u) * ey), 0.0, u_max).tag("spiral")]
    return [Curve(lambda u: c + h * (np.cos(u) * ex + np.sin(u) * ey) + (rise * u / u_max) * en, 0.0, u_max).tag("helix")]

def text_path(text, centre=None, size=0.04, z=None, plane="horizontal", pen_lift=0.0):
    """Pieces writing a text with the single-stroke font from utils/font.py"""
    text=str(text).upper().strip()
    if not text:
        raise ValueError("Text is empty")
    bad=sorted(set(text)-set(GLYPHS))
    if bad:
        raise ValueError(f"Characters not in the font: {''.join(bad)!r} (use A-Z 0-9 space)")
    size=float(size)
    if size<=0.0:
        raise ValueError("Text size must be >0")
    lift=float(pen_lift) if pen_lift and pen_lift>0.0 else PEN_LIFT
    c, ex, ey, en=plane_frame(plane, centre, z)
    unit=size/GLYPH_H
    width=(len(text)-1)*ADVANCE+GLYPH_W
    x0=-0.5*width
    y0=-0.5*GLYPH_H
    
    def at(x, y):
        return c+((x0+x)*unit)*ex+((y0+y)*unit)*ey
    
    strokes=[]
    for i, ch in enumerate(text):
        for st in GLYPHS[ch]:
            strokes.append((ch, [at(i*ADVANCE+x, y) for x, y in st]))
    if not strokes:
        return ValueError("Text has no strokes")
    pieces=[]
    up=lift*en
    for n, (ch, pts) in enumerate(strokes):
        if n==0:
            pieces.append(Line(pts[0]+up, pts[0]).up("pen_down"))
        else:
            prev=strokes[n-1][1][-1]
            pieces.append(Line(prev, prev+up).up("pen_up"))
            if np.linalg.norm(pts[0]-prev)>1e-9:
                pieces.append(Line(prev+up, pts[0]+up).up("travel"))
            pieces.append(Line(pts[0]+up, pts[0]).up("pen_down"))
        for k in range(len(pts)-1):
            pieces.append(Line(pts[k], pts[k+1]).tag(f"{ch}{n+1}_{k+1}"))
    last=strokes[-1][1][-1]
    pieces.append(Line(last, last+up).up("pen_up"))
    return pieces

# ---------------------------------------------------------------------------
# Trajectory dataclasses and CartesianTrajectory
# ---------------------------------------------------------------------------

@dataclass
class JointPlan:
    """Joint trajectory sampled every 1/LOOP_HZ s."""

    t: np.ndarray       # (N,) [s]
    q: np.ndarray       # (N, 5) [rad]
    p_des: np.ndarray   # (N, 3) [m]
    seg: np.ndarray     # (N,)
    ik_err: np.ndarray  # (N,) planned |p_des - FK(q)| [m]
    traj: object = None
    retime: float = 1.0
    ok: bool = True
    problems: list = field(default_factory=list)
    pitch: object = None
    notes: list = field(default_factory=list)

    @property
    def duration(self):
        return float(self.t[-1]) if len(self.t) else 0.0


@dataclass
class MotionSpec:
    """Everything that defines one demonstration motion."""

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
    rise: float = 0.04
    text: str = "IRM"
    waypoints: object = None
    pen_lift: float = 0.0
    v_max: float = TRAJ_V_MAX
    a_max: float = TRAJ_A_MAX
    dwell: float = TRAJ_DWELL

    @property
    def name(self):
        base = f"text_{self.text.strip().replace(' ', '_')}" if self.kind == "text" else self.kind
        return base if self.plane == "horizontal" or self.kind == "waypoints" else f"{base}_vertical"

    def describe(self):
        if self.kind == "waypoints":
            return "waypoints"
        what = f"'{self.text}'" if self.kind == "text" else self.kind
        return f"{what}, {self.plane}, size {self.size * 1000:.0f} mm"

    def pieces(self):
        if self.kind == "waypoints":
            return polyline(self.waypoints)
        if self.kind=="text":
            return text_path(self.text, self.centre, self.size, self.z, self.plane, self.pen_lift)
        return shape_path(
            self.kind, self.centre, self.size, self.z, self.plane,
            self.aspect, self.sides, self.turns, self.rise,
        )


@dataclass
class Segment:
    """One piece of a CartesianTrajectory."""

    piece: object
    label: str
    t0: float
    T: float
    dwell: float
    pen: bool = True


@dataclass
class MotionPlan:
    """Planned motion q_from -> first point -> path -> q_back."""

    spec: MotionSpec
    plan: JointPlan = None
    path: JointPlan = None
    t_path0: float = 0.0
    ok: bool = False
    problems: list = field(default_factory=list)


def _piece_duration(piece, v_max, a_max, t_min, n_grid=257):
    """Shortest quintic duration respecting v_max, a_max, and centripetal v^2*kappa <= a_max/2."""
    L = float(piece.length)
    T = quintic_duration(L, v_max=v_max, a_max=a_max, t_min=t_min)
    if L <= 0.0 or isinstance(piece, Line):
        return T
    s, ds, dds = quintic(np.linspace(0.0, 1.0, n_grid))
    kappas = np.array([np.linalg.norm(piece.at(L * float(si))[2]) for si in s])
    t_cent = float(np.max(L * ds * np.sqrt(2.0 * kappas / a_max)))
    t_acc = float(np.sqrt(np.max(np.hypot(L * dds, (L * ds) ** 2 * kappas)) / a_max))
    return float(max(T, t_cent, t_acc))


class CartesianTrajectory:
    """Sequence of 3D path pieces, each with its own rest-to-rest quintic and corner dwell."""

    def __init__(self, pieces, v_max=TRAJ_V_MAX, a_max=TRAJ_A_MAX, dwell=TRAJ_DWELL, t_min=None, time_scale=1.0):
        if not pieces or v_max <= 0.0 or a_max <= 0.0 or dwell < 0.0 or time_scale <= 0.0:
            raise ValueError("Invalid CartesianTrajectory parameters")
        self.v_max, self.a_max, self.dwell = float(v_max), float(a_max), float(dwell)
        self.t_min = TRAJ_T_MIN if t_min is None else float(t_min)
        self.time_scale = float(time_scale)
        self._pieces = list(pieces)
        self.segments = []
        t0 = 0.0
        for i, p in enumerate(self._pieces):
            T = self.time_scale * _piece_duration(p, self.v_max, self.a_max, self.t_min)
            dw=self.dwell if getattr(p, "dwell", None) is None else float(p.dwell)
            self.segments.append(Segment(p, p.label or f"seg_{i + 1}", t0, T, dw, getattr(p, "pen", True)))
            t0+=T+dw

    @property
    def duration(self):
        last = self.segments[-1]
        return float(last.t0 + last.T + last.dwell)

    @property
    def length(self):
        return float(sum(sg.piece.length for sg in self.segments if sg.pen))

    def rescaled(self, factor):
        return CartesianTrajectory(self._pieces, self.v_max, self.a_max, self.dwell, self.t_min, self.time_scale * factor)

    def targets(self):
        return [(sg.label, sg.piece.end, sg.t0 + sg.T, sg.t0 + sg.T + sg.dwell) for sg in self.segments]

    def sample(self, t):
        """Return (p, v, a, seg_idx) at time t [s]."""
        tc = float(np.clip(t, 0.0, self.duration))
        for idx, sg in enumerate(self.segments):
            if tc < sg.t0 + sg.T + sg.dwell or idx == len(self.segments) - 1:
                dt_loc = tc - sg.t0
                if dt_loc <= 0.0 or sg.T <= 0.0:
                    return sg.piece.start, np.zeros(3), np.zeros(3), idx
                if dt_loc >= sg.T:
                    return sg.piece.end, np.zeros(3), np.zeros(3), idx
                s, ds, dds = quintic(dt_loc / sg.T)
                L = sg.piece.length
                p, t_hat, k_vec = sg.piece.at(L * s)
                dl, ddl = (L / sg.T) * ds, (L / (sg.T * sg.T)) * dds
                return p, t_hat * dl, t_hat * ddl + k_vec * (dl * dl), idx
        return self.segments[-1].piece.end, np.zeros(3), np.zeros(3), len(self.segments) - 1


# ---------------------------------------------------------------------------
# Joint-space planning, warm-started IK tracking, and retiming
# ---------------------------------------------------------------------------

def joint_quintic(q0, q1, v_max=TRAJ_JOINT_V_MAX, a_max=TRAJ_JOINT_A_MAX, dt=1.0 / LOOP_HZ, t_min=None):
    """Rest-to-rest quintic in joint space from q0 to q1 sampled every dt [s]. Returns (t, q)."""
    q0, q1 = np.asarray(q0, float).reshape(-1), np.asarray(q1, float).reshape(-1)
    t_floor = TRAJ_APPROACH_T_MIN if t_min is None else float(t_min)
    T_raw = quintic_duration(float(np.abs(q1 - q0).max()), v_max=v_max, a_max=a_max, t_min=t_floor)
    n_steps = max(1, int(np.ceil(T_raw / dt)))
    t = np.arange(n_steps + 1, dtype=float) * float(dt)
    s, _, _ = quintic(t / (n_steps * float(dt)))
    return t, q0 + np.outer(s, q1 - q0)


def transition_plan(q0, q1, dt=1.0 / LOOP_HZ, t_min=None, v_max=TRAJ_JOINT_V_MAX, a_max=TRAJ_JOINT_A_MAX):
    """joint_quintic q0->q1 as JointPlan (p_des NaN, seg TRANSITION, ik_err 0)."""
    t, q = joint_quintic(q0, q1, v_max=v_max, a_max=a_max, dt=dt, t_min=t_min)
    return JointPlan(t, q, np.full((len(t), 3), np.nan), np.full(len(t), TRANSITION, int), np.zeros(len(t)))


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
    start_restarts=None,
):
    """Sample a CartesianTrajectory at dt, solve warm-started IK, and retime if joints exceed joint_v_max."""
    lim = inv_kin_limits() if limits is None else np.asarray(limits, float).copy()
    if mode == "pitch" and pitch is None:
        pitch = pitch_of(SO_101_fk(q_first)[:3, :3]) if q_first is not None else float(np.radians(SHAPE_PITCH_DEG["horizontal"]))
    lim_ik = lim.copy()
    if hold_roll and mode == "pitch":
        roll = 0.0 if q_first is None else float(np.clip(q_first[4], lim[4, 0], lim[4, 1]))
        lim_ik[4] = [roll, roll]

    scale, traj_cur, plan = 1.0, traj, None
    pitch_meta = pitch[1] if isinstance(pitch, tuple) else pitch

    for attempt in range(int(max_retimes) + 1):
        t = np.arange(max(1, int(np.ceil(traj_cur.duration / dt))) + 1, dtype=float) * float(dt)
        Q, P = np.zeros((len(t), 5)), np.zeros((len(t), 3))
        seg, ik_err = np.zeros(len(t), int), np.zeros(len(t))
        ori_max, q_prev = 0.0, q_first

        for k, tk in enumerate(t):
            pk, _, _, segk = traj_cur.sample(tk)
            if isinstance(pitch, tuple):
                T0 = max(traj_cur.segments[0].T, 1e-9)
                dp = (pitch[1] - pitch[0] + np.pi) % (2.0 * np.pi) - np.pi
                pitchk = float(pitch[0] + quintic(min(tk, T0) / T0)[0] * dp)
            else:
                pitchk = None if pitch is None else float(pitch)

            if k == 0:
                kw = {} if start_restarts is None else {"restarts": int(start_restarts)}
            else:
                kw = {"restarts": 0, "max_iterations": TRAJ_IK_ITERS}
            rk = inverse_kinematics(pk, q0=q_prev, mode=mode, pitch=pitchk, limits=lim_ik, pos_tol=pos_tol, **kw)
            Q[k], P[k], seg[k], ik_err[k] = rk.q, pk, segk, rk.pos_err
            ori_max, q_prev = max(ori_max, rk.ori_err), rk.q
            if rk.pos_err > ik_err_max or (mode == "pitch" and rk.ori_err > 1e-2):
                Q[k + 1 :] = rk.q
                P[k + 1 :] = pk
                seg[k + 1 :] = segk
                ik_err[k + 1 :] = rk.pos_err
                break

        max_pos = float(ik_err.max())
        problems = []
        if max_pos > ik_err_max:
            problems.append(f"IK cannot follow the path: max TCP error {max_pos * 1000:.2f} mm (limit {ik_err_max * 1000:.1f} mm)")
        if mode == "pitch" and ori_max > 1e-2:
            problems.append(f"IK cannot hold tool pitch: max pitch error {np.degrees(ori_max):.2f} deg")
        v_peak = float(np.abs(np.diff(Q, axis=0)).max() / dt) if len(Q) > 1 else 0.0
        notes = [f"retimed x{scale:.2f}"] if scale > 1.0 + 1e-6 else []
        plan = JointPlan(
            t=t, q=Q, p_des=P, seg=seg, ik_err=ik_err,
            traj=traj_cur, retime=scale, ok=not problems and v_peak <= joint_v_max,
            problems=problems, pitch=pitch_meta, notes=notes,
        )

        if problems or v_peak <= joint_v_max:
            return plan
        if attempt == int(max_retimes) or scale >= max_retime_scale - 1e-9:
            plan.problems.append(f"joint speed {v_peak:.2f} rad/s exceeds limit {joint_v_max:.2f} rad/s after {attempt} retimings (x{scale:.2f})")
            return plan

        step = min(max(1.1, 1.03 * v_peak / joint_v_max), 2.5)
        new_scale = min(scale * step, float(max_retime_scale))
        traj_cur = traj_cur.rescaled(new_scale / scale)
        scale = new_scale

    return plan


def full_plan(q_start, q_first, path_plan, q_end=None, dt=1.0 / LOOP_HZ):
    """Chain approach (q_start -> q_first), Cartesian path_plan, and optional return (q_last -> q_end)."""
    q_start, q_first = np.asarray(q_start, float).reshape(5), np.asarray(q_first, float).reshape(5)
    parts = []
    if float(np.abs(q_first - q_start).max()) > 1e-9:
        parts.append(transition_plan(q_start, q_first, dt=dt))
    parts.append(path_plan)
    if q_end is not None and q_end is not False:
        q_end = np.asarray(q_end, float).reshape(5)
        if float(np.abs(q_end - path_plan.q[-1]).max()) > 1e-9:
            parts.append(transition_plan(path_plan.q[-1], q_end, dt=dt))

    ts, qs, ps, segs, errs = [], [], [], [], []
    for pl in parts:
        if not ts:
            ts.append(pl.t.copy())
            qs.append(pl.q.copy())
            ps.append(pl.p_des.copy())
            segs.append(pl.seg.copy())
            errs.append(pl.ik_err.copy())
        else:
            if segs[-1][-1] < 0 and pl.seg[0] >= 0:
                qs[-1][-1] = pl.q[0]
                ps[-1][-1] = pl.p_des[0]
                segs[-1][-1] = pl.seg[0]
                errs[-1][-1] = pl.ik_err[0]
            if len(pl.t) > 1:
                ts.append(float(ts[-1][-1]) + pl.t[1:])
                qs.append(pl.q[1:])
                ps.append(pl.p_des[1:])
                segs.append(pl.seg[1:])
                errs.append(pl.ik_err[1:])
    return JointPlan(
        t=np.concatenate(ts), q=np.vstack(qs), p_des=np.vstack(ps),
        seg=np.concatenate(segs), ik_err=np.concatenate(errs),
        traj=path_plan.traj, retime=path_plan.retime, ok=path_plan.ok,
        problems=list(path_plan.problems), pitch=path_plan.pitch, notes=list(path_plan.notes),
    )


def plan_motion(spec, q_from, q_back=None, limits=None, dt=1.0 / LOOP_HZ):
    """Plan a full MotionSpec: q_from -> first point -> Cartesian path -> q_back."""
    q_from = np.asarray(q_from, float).reshape(5)
    try:
        pieces = spec.pieces()
    except ValueError as e:
        return MotionPlan(spec=spec, ok=False, problems=[str(e)])

    deg = SHAPE_PITCH_DEG.get(spec.plane, 45.0) if spec.pitch_deg is None else float(spec.pitch_deg)
    pitch = float(np.radians(deg)) if spec.mode == "pitch" else None
    traj = CartesianTrajectory(pieces, v_max=spec.v_max, a_max=spec.a_max, dwell=spec.dwell)
    path_plan = plan_joint_trajectory(traj, q_first=q_from, pitch=pitch, mode=spec.mode, limits=limits, dt=dt)
    if not path_plan.ok:
        return MotionPlan(spec=spec, plan=path_plan, path=path_plan, ok=False, problems=list(path_plan.problems))

    combined = full_plan(q_from, path_plan.q[0], path_plan, q_end=q_back, dt=dt)
    on_idx = np.where(combined.seg >= 0)[0]
    t_path0 = float(combined.t[on_idx[0]]) if len(on_idx) else 0.0
    return MotionPlan(spec=spec, plan=combined, path=path_plan, t_path0=t_path0, ok=True)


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
    """Cartesian command: straight line from current TCP to p_target, or joint-space fallback when line cannot be followed."""
    q_now, p_target = np.asarray(q_now, float).reshape(5), np.asarray(p_target, float).reshape(3)
    lim = inv_kin_limits() if limits is None else np.asarray(limits, float)
    if pitch_target is None and mode == "pitch":
        mode = "position"

    T_now = SO_101_fk(q_now)
    p_now, pitch_now = T_now[:3, 3], pitch_of(T_now[:3, :3])
    dist = float(np.linalg.norm(p_target - p_now))

    in_limits = np.all(q_now >= lim[:, 0] - 1e-6) and np.all(q_now <= lim[:, 1] + 1e-6)
    if cartesian and dist > 1e-5 and in_limits:
        traj = CartesianTrajectory([Line(p_now, p_target).tag("goto")], v_max=v_max, a_max=a_max, dwell=0.2)
        pitch_arg = (pitch_now, float(pitch_target)) if mode == "pitch" else None
        lp = plan_joint_trajectory(
            traj, q_first=q_now, pitch=pitch_arg, mode=mode, limits=lim,
            dt=dt, hold_roll=(mode == "pitch"), start_restarts=0,
        )
        no_start_jump = float(np.abs(lp.q[0] - q_now).max()) <= TRAJ_JOINT_V_MAX * dt
        above_table = all(SO_101_fk(qk)[2, 3] >= Z_SAFE for qk in lp.q[::2])
        if lp.ok and no_start_jump and above_table:
            lp.notes.insert(0, f"Cartesian straight line ({dist * 1000:.1f} mm)")
            return lp

    r = inverse_kinematics(p_target, q0=q_now, mode=mode, pitch=pitch_target, limits=lim, pos_tol=TRAJ_IK_TOL)
    plan = transition_plan(q_now, r.q, dt=dt)
    if not r.success or r.pos_err > TRAJ_IK_ERR_MAX:
        plan.ok = False
        plan.problems.append(f"target not reachable: IK {r.status}, error {r.pos_err * 1000:.1f} mm")
    else:
        plan.notes.append("joint-space fallback (straight Cartesian line not feasible)" if cartesian else "joint-space move")
    return plan


if __name__ == "__main__":
    q_home = np.radians(HOME_POSE_DEG)
    spec = MotionSpec("square")
    mp = plan_motion(spec, q_home, q_home)
    tr = mp.path.traj
    ts = np.linspace(0.0, tr.duration, 1000)
    v_tcp = max(float(np.linalg.norm(tr.sample(t)[1])) for t in ts)
    a_tcp = max(float(np.linalg.norm(tr.sample(t)[2])) for t in ts)
    v_jnt = float(np.abs(np.diff(mp.plan.q, axis=0)).max() * LOOP_HZ)
    print(f"Motion:        {spec.describe()} (ok={mp.ok}, retime=x{mp.path.retime:.2f})")
    print(f"Path length:   {tr.length * 100:.1f} cm across {len(tr.segments)} segments")
    print(f"Durations:     path {mp.path.duration:.2f} s, full session {mp.plan.duration:.2f} s")
    print(f"Peak speeds:   TCP {v_tcp * 1000:.1f} mm/s ({a_tcp * 1000:.1f} mm/s^2), joint {v_jnt:.3f} rad/s")
    print(f"Planned IK:    mean {mp.path.ik_err.mean() * 1e6:.2f} um, max {mp.path.ik_err.max() * 1e6:.2f} um")
