"""
trajectory.py
"""
import sys
from pathlib import Path

REPO_ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from dataclasses import dataclass, field
import numpy as np
from src.utils.constants import LOOP_HZ, TRAJ_V_MAX, TRAJ_A_MAX, TRAJ_DWELL, SHAPE_SIZE

SHAPES=("square", "rectangle", "triangle", "circle") #TODO: extra shapes
PLANES=("horizontal", "vertical")
TRANSITION=-1 #Index of joint-space transitions in JointPlan

_TODO="src/trajectory.py is a placeholder: TO IMPLEMENT"

@dataclass
class JointPlan:
    """Joint trajectory sampled every 1/LOOP_HZ s"""
    t: np.ndarray       # (N,) [s]
    q: np.ndarray       # (N,5) [rad]
    p_des: np.ndarray  # (N,3) [m]
    seg: np.ndarray     # (N,)
    ik_err: np.ndarray  # (N,) planned |p_des-FK(q)| [m]
    traj: object=None
    retime: float=1.0
    ok: bool=True
    problems: list=field(default_factory=list)
    pitch: object=None
    notes: list=field(default_factory=list)
    
    @property
    def duration(self):
        """Duration [s]"""
        return float(self.t[-1]) if len(self.t) else 0.0

@dataclass
class MotionSpec:
    """Everything that defines one demonstration motion"""
    kind: str="square"
    plane: str="horizontal"
    centre: tuple=None
    z: float=None
    size: float=SHAPE_SIZE
    pitch_deg: float=None
    mode: str="pitch"
    aspect: float=0.6
    sides: int=6
    turns: float=2.0
    rise: float=0.06
    text: str="IRM"
    waypoints: object=None
    pen_lift: float=0.0
    v_max: float=TRAJ_V_MAX
    a_max: float=TRAJ_A_MAX
    dwell: float=TRAJ_DWELL
    
    @property
    def name(self):
        base=f"text_{self.text.strip().replace(' ', '_')}" if self.kind=="text" else self.kind
        return base if self.plane=="horizontal" or self.kind=="waypoints" else f"{base}_vertical"
    
    def describe(self):
        if self.kind=="waypoints":
            return "waypoints"
        what=f"'{self.text}'" if self.kind=="text" else self.kind
        return f"{what}, {self.plane}, size {self.size*1000:.0f} mm"
    
    def pieces(self):
        raise NotImplementedError(_TODO)
    
@dataclass
class Segment:
    """One piece of a CartesianTrajectory"""
    piece: object
    label: str
    t0: float
    T: float
    dwell: float
    pen: bool=True
    
@dataclass
class MotionPlan:
    """Planned motion q_from -> first point -> path -> q_back"""
    spec: MotionSpec
    plan: JointPlan=None
    path: JointPlan=None
    t_path0: float=0.0
    ok: bool=False
    problems: list=field(default_factory=list)
    
class CartesianTrajectory:
    """Pieces in sequence each with its own rest-to-rest quintic, then a dwell at the end point. TODO."""
    def __init__(self, pieces, v_max=TRAJ_V_MAX, a_max=TRAJ_A_MAX, dwell=TRAJ_DWELL, t_min=None, time_scale=1.0):
        raise NotImplementedError(_TODO)

def transition_plan(q0, q1, dt=1.0/LOOP_HZ, t_min=None):
    """joint_quintic q0->q1 as JointPlan (p_des NaN, seq TRANSITION, ik_err 0)"""
    raise NotImplementedError(_TODO)

def plan_motion(spec, q_from, q_back=None, limits=None, dt=1.0/LOOP_HZ):
    """Plan a MotionSpec from q_from"""
    raise NotImplementedError(_TODO)

def go_to_plan(q_now, p_target, pitch_target=None, mode="pitch", limits=None, v_max=TRAJ_V_MAX, a_max=TRAJ_A_MAX, dt=1.0/LOOP_HZ, cartesian=True):
    """Cartesian command: straiight line from current TCP to p_target or joint space move to IK solution when line can't be followed. Return JointPlan"""
    raise NotImplementedError(_TODO)