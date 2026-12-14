""" 
jobs.py 
The only place where GUI calls the robot code. Every job is a plain function, run in background by worker.py
"""
import time
from dataclasses import dataclass, field
import numpy as np
from src.inverse_kinematics import inverse_kinematics
from src.robot_control import (TO_HOME, TO_START, all_passed, append_summary, check_plan, metrics, plot_run, save_run, session_plan)
from src.trajectory import TRANSITION, go_to_plan, plan_motion, transition_plan
from src.utils.constants import HOME_POSE_DEG

from .coords import tcp_pose
HOME=np.radians(HOME_POSE_DEG)
PLANNER_TODO="src/trajectory.py is not implemented yet"

@dataclass
class PlanResult:
    """A planned and checked motion, ready to run if ok"""
    label: str
    plan: object=None       #JointPlan
    motion: object=None     #MotionPlan
    checks: list=field(default_factory=list) #[(name, ok, [lines])]
    notes: list=field(default_factory=list)
    seconds: float=0.0
    error: str=None
    auto_run: bool=False
    target: np.ndarray=None #commanded TCP position [m] of go-to
    
    @property
    def ok(self):
        """True if there is a plan and every check passed"""
        return self.plan is not None and self.error is None and all_passed(self.checks)

@dataclass
class RunResult:
    """Executed Motion"""
    label: str
    plan: object
    motion: object=None
    measured: np.ndarray=None #(N,5)
    contacts: set=field(default_factory=set)
    hardware: bool=False
    error: str=None
    target: np.ndarray=None #commanded TCP
    sent: np.ndarray=None
    
    @property
    def stopped(self):
        "True if motion did not reach last sample"
        return self.measured is None or len(self.measured)<len(self.plan.q)
    
    @property
    def back_at_start(self):
        """True if motion ended at start pose"""
        return self.plan is not None and int(self.plan.seg[-1])==TO_START and not self.stopped

    def final_pose(self):
        """Target is the commanded position of a go-to or the last Cartesian point when the motion ends on the path"""
        if self.measured is None or not len(self.measured):
            return None
        p, pitch=tcp_pose(self.measured[-1])
        target=None
        if not self.stopped:
            if self.target is not None:
                target=self.target
            elif int(self.plan.seg[-1])>=0:
                target=self.plan.p_des[-1]
        return p, pitch, None if target is None else float(np.linalg.norm(p-target))

def execute(executor, result, on_sample=None, stop=None):
    """Run a PlanResult on an executor"""
    meas, seen=executor.run(result.plan, on_sample, stop)
    return RunResult(
        result.label,
        result.plan,
        result.motion,
        meas,
        set(seen),
        hardware=type(executor).__name__=="RealExecutor",
        target=result.target,
        sent=getattr(executor, "sent", None)
    )
    
def _checked(label, make, executor, auto_run=False, target=None):
    """Run a planning function make() -> (plan, motion) and check and plan with robot_control.check_plan"""
    t0=time.perf_counter()
    try:
        plan, motion=make()
    except NotImplementedError:
        return PlanResult(label, error=PLANNER_TODO)
    if plan is None:
        return PlanResult(label, motion=motion, error="; ".join(getattr(motion, "problems", [])) or "no plan", seconds=time.perf_counter()-t0)
    checks, notes=check_plan(plan, executor.q_start, executor.gripper)
    return PlanResult(label, plan, motion, checks, list(getattr(plan, "notes", []))+list(notes), time.perf_counter()-t0, auto_run=auto_run, target=target)
    
def plan_home(q0, from_rest, executor):
    """Joint-space move to HOME"""
    phase=TO_HOME if from_rest else TRANSITION
    return _checked("start -> HOME" if from_rest else "HOME", lambda: (session_plan(q0, HOME, phase), None), executor, True) 

def plan_rest(q0, executor):
    """HOME -> start (rest) pose"""
    return _checked("HOME->start", lambda: (session_plan(q0, executor.q_start, TO_START), None), executor, True)

def plan_goto(p, pitch, q0, cartesian, executor, label=None, auto_run=False):
    """Cartesian command to p: straight line (go_to_plan) or joint-space move to IK solution"""
    mode="position" if pitch is None else "pitch"
    
    def make():
        """Plan the go-to"""
        if cartesian:
            return go_to_plan(q0, p, pitch, mode=mode), None
        r=inverse_kinematics(p, q0=q0, mode=mode, pitch=pitch)
        plan=transition_plan(q0, r.q)
        if not r.success:
            plan.ok=False
            plan.problems.append(f"target not reachable: IK {r.status}, error {r.pos_err*1000:.1f} mm")
        return plan, None
    return _checked(label or "go to", make, executor, auto_run, np.asarray(p, dtype=float))

def plan_shape(spec, q0, back_home, executor):
    """Shape/text/waypoints from q0, back to HOME"""
    def make():
        """Plan motion"""
        mp=plan_motion(spec, q0, HOME if back_home else False)
        return mp.plan, mp
    return _checked(spec.describe(), make, executor)

def save_results(run):
    """Errors of an executed shape (robot_control.metrics) and the CSV, figure and summary"""
    if run.motion is None or run.stopped:
        return None, []
    row, ev=metrics(run.motion, run.measured, run.contacts)
    where="hw" if run.hardware else "sim"
    name=f"{run.motion.spec.name}_{where}"
    paths=[
        save_run(name, run.motion, run.measured, ev, run.sent),
        plot_run(name, run.motion, run.measured, ev, "real arm" if run.hardware else "MuJoCo"),
        append_summary({**row, 'where': where})
    ]
    return row, paths