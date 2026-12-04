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
SAME_POSE=np.radians(2.0)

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
        
    def connect_real(self, port, robot):
        """Connect to real arm and select it"""
        self.real=self.real_factory(port, robot)
        self.target="real"
        self.at_rest=True
        self.pending=None

    def plan_is_current(self, plan):
        """True if the plan starts where the arm is now"""
        return bool(np.abs(self.q()-plan.q[0]).max()<=SAME_POSE)
    
    def at_home(self):
        """True if the arm is at HOME"""
        return bool(np.abs(self.q()-HOME).max()<SAME_POSE)
    
    def close(self):
        """Close the simulation and real arm"""
        self.sim.close()
        if self.real is not None:
            self.real.close()
            
    def after_run(self, run):
        """Update the state after an execution (RunResult)"""
        self.pending=None
        self.at_rest=run.back_at_start