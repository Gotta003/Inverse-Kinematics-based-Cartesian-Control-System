"""
session.py
State of a control session: execs of src/robot_control.py
"""
import numpy as np
from src.robot_control import SimExecutor, RealExecutor
from src.utils.constants import HOME_POSE_DEG, REST_POSE_DEG, JOINT_NAMES
from .coords import tcp_pose, rel

HOME=np.radians(HOME_POSE_DEG)
REST=np.radians(REST_POSE_DEG)

class Session:
    """Executors, target, rest state, pending plan"""
    def __init__(self, viewer=False, sim_factory=SimExecutor, real_factory=RealExecutor):
        self.sim=sim_factory(REST, viewer=viewer, realtime=True)
        self.real=None
        self.real_factory=real_factory
        self.target="sim"
        self.at_rest=True
        self.pending=None #PlanResult waiting 
        
    @property
    def executor(self):
        return self.real if self.target=="real" and self.real is not None else self.sim
        
    @property
    def hardware(self):
        return self.executor is self.real    
    
    def set_target(self, target):
        """Select 'sim' or 'real'"""
        if target=="real" and self.real is None:
            self.target="sim"
            return "Connect to the real arm first."
        self.target=target
        ex=self.executor
        self.at_rest=bool(np.abs(ex.q-ex.q_start).max()<np.radians(5.0))
        self.pending=None
        return None
    
    def q(self):
        """Curent joints of selected target"""
        return np.asarray(self.executor.q, dtype=float)
    
    
    def snapshot(self):
        """Status panel shows: target, joints, TCP, pitch"""
        q=self.q()
        p, pitch=tcp_pose(q)
        return {
            "target": "real arm" if self.hardware else "MuJoCo",
            "joints": dict(zip(JOINT_NAMES, np.degrees(q))),
            "tcp_mm": rel(p),
            "pitch_deg": float(np.degrees(pitch)),
            "at_rest": self.at_rest
        }
        