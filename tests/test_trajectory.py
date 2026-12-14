"""
test_trajectory.py

Check robot control and trajectory generation

Robot control:
    TestCheckPath   contacts and TCP height along a joint traj
    TestcheckPlan   PASS/FAIL checks
    TestExecutors   MuJoCo executor, real-arm exec
    TestMeasures    reached, distance to path
    TestWithPlanner evaluate/metrics of exec shape, move_t, demo session

Trajectory generation:
    TODO: Complete parts at the end
    
Run:
    pytest tests/test_trajectory.py -v
"""
import sys
from pathlib import Path

REPO_ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import mujoco
import numpy as np
import pytest

from src.forward_kinematics import SO_101_fk
from src.robot_control import HOME, REST, check_path, check_plan, TO_HOME, TO_START, all_passed, SimExecutor, RealExecutor, reached, Compensator
from src.trajectory import TRANSITION, JointPlan, MotionSpec, transition_plan, plan_motion, text_path
from src.utils.constants import LOOP_HZ, Z_SAFE, POSES, SHAPE_Z
from src.utils.limits import inv_kin_limits
from src.utils.sim_checks import contacts

DT=1.0/LOOP_HZ
LIM=inv_kin_limits()

def planner_ready():
    """True when src/trajectory.py is implemented"""
    try:
        transition_plan(np.zeros(5), np.zeros(5))
        return True
    except NotImplementedError:
        return False

PLANNER=planner_ready()
needs_planner=pytest.mark.skipif(not PLANNER, reason="src/trajectory.py is still a placeholder")

def model():
    """MuJoCo scene"""
    m=mujoco.MjModel.from_xml_path(str(REPO_ROOT/"model_files"/"scene.xml"))
    return m, mujoco.MjData(m)

def smooth_plan(q0, q1, T=3.0, seg=TRANSITION, p_des=None, fit=True):
    """Joint plan built here without planner: cosine blend q0->q1 sampled at LOOP_HZ so the peak joint speed (pi/2*largest motion/T) stays below 0.9 rad/s"""
    q0, q1=np.asarray(q0, dtype=float), np.asarray(q1, dtype=float)
    if fit:
        T=max(T, np.pi/2*float(np.abs(q1-q0).max())/0.9)
    t=np.arange(int(np.ceil(T/DT))+1)*DT
    s=0.5-0.5*np.cos(np.pi*np.clip(t/T, 0.0, 1.0))
    q=q0+np.outer(s, q1-q0)
    P=np.full((len(t), 3), np.nan) if p_des is None else np.array([SO_101_fk(x)[:3, 3] for x in q])
    return JointPlan(t=t, q=q, p_des=P, seg=np.full(len(t), seg), ik_err=np.zeros(len(t)))

def checks_by_name(plan, q_start):
    checks, _=check_plan(plan, q_start)
    return {name: ok for name, ok, _ in checks}

class TestCheckPath: #sim_checks.check_path
    def test_rest_pose_has_contacts_and_home_none(self):
        m, d=model()
        assert contacts(m, d, REST)
        assert not contacts(m, d, HOME)
        
    def test_contacts_and_height_along_a_path(self):
        m, d=model()
        Q=REST+np.outer(np.linspace(0, 1, 40), HOME-REST)
        new, z=check_path(m, d, Q)
        assert new and min(new.values())==0
        assert len(z)==len(Q) and z[0]==pytest.approx(SO_101_fk(REST)[2,3]) and z[-1]==pytest.approx(SO_101_fk(HOME)[2, 3])
        new, _=check_path(m, d, Q, allowed=contacts(m, d, REST))
        assert not new
        
    def test_every_still_checks_the_last_sample(self):
        m, d=model()
        Q=HOME+np.outer(np.linspace(0, 1, 11), REST-HOME)
        new, _=check_path(m, d, Q, every=7)
        assert new and max(new.values())==10
        
class TestCheckPlan: #robot_control.check_path
    def test_home_pose_is_safe(self):
        assert np.all(HOME>=LIM[:,0]) and np.all(HOME<=LIM[:,1])
        
    def test_rest_to_home_and_back_accepted(self):
        for plan in (smooth_plan(REST, HOME, seg=TO_HOME), smooth_plan(HOME, REST, seg=TO_START)):
            checks, notes=check_plan(plan, REST)
            assert all_passed(checks), checks
            assert any("outside the IK limits" in n for n in notes)
            
    def test_same_move_without_the_start_phase_is_rejected(self):
        ok=checks_by_name(smooth_plan(REST, HOME, seg=TRANSITION), REST)
        assert not ok["joint limits"] and not ok["collisions (MuJoCo)"] and not ok["TCP height"]
        
    def test_start_transition_may_not_go_further_out(self):
        beyond=REST.copy()
        beyond[1]-=np.radians(4.0)
        ok=checks_by_name(smooth_plan(HOME, beyond, seg=TO_START), REST)
        assert not ok["joint limits"]
        
    def test_path_sample_outside_limits_fails_with_details(self):
        q1=HOME.copy()
        q1[0]=LIM[0,1]+0.1
        checks, _=check_plan(smooth_plan(HOME, q1), HOME)
        lim=[c for c in checks if c[0]=="joint limits"][0]
        assert not lim[1] and "shoulder_pan" in lim[2][0] and "beyond" in lim[2][0]
        
    def test_low_path_fails_height(self):
        low=np.radians([0.0, 30.0, 40.0, 60.0, 0.0])
        assert SO_101_fk(low)[2,3]<Z_SAFE
        plan=smooth_plan(np.asarray(POSES["zero"], dtype=float), low, seg=0, p_des=True)
        ok=checks_by_name(plan, HOME)
        assert not ok["TCP height"]
        
    def test_too_fast_plan_fails_joint_speed(self):
        plan=smooth_plan(HOME, np.zeros(5), T=0.3, fit=False)
        ok=checks_by_name(plan, HOME)
        assert not ok["joint speed"]
        
    def test_planner_problems_are_reported(self):
        plan=smooth_plan(HOME, np.zeros(5))
        plan.ok=False
        plan.problems.append("IK cannot follow the path: test")
        checks, _=check_plan(plan, HOME)
        assert not checks[0][1] and "IK cannot follow" in " ".join(checks[0][2])
        
    def test_large_planned_ik_error_fails(self):
        plan=smooth_plan(HOME, np.zeros(5), seg=0, p_des=True)
        plan.ik_err[10]=0.005
        assert not checks_by_name(plan, HOME)["planner/IK along the path"]
        
class TestExecutors: #SimExecutor and RealExecutor
    def test_sim_executor_follows_a_plan(self):
        q1=np.asarray(POSES["zero"], dtype=float)
        ex=SimExecutor(HOME, realtime=False)
        plan=smooth_plan(HOME, q1, T=3.0)
        calls=[]
        meas, seen=ex.run(plan, on_sample=lambda k, q: calls.append(k))
        assert meas.shape==plan.q.shape and calls==list(range(len(plan.q)))
        assert np.abs(meas[-1]-q1).max()<np.radians(1.0)
        assert np.abs(meas-plan.q).max()<np.radians(3.0)
        assert not seen and np.allclose(ex.q, meas[-1])
        
    def test_sim_executor_stop_holds_the_arm(self):
        ex=SimExecutor(HOME, realtime=False)
        plan=smooth_plan(HOME, np.asarray(POSES["zero"], dtype=float))
        done=[]
        meas, _=ex.run(plan, on_sample=lambda k, q: done.append(q), stop=lambda: len(done)>=20)
        assert len(meas)==20
        q_stop=ex.q.copy()
        ex.run(smooth_plan(q_stop, q_stop, T=0.5))
        assert np.abs(ex.q-q_stop).max()<np.radians(0.5)
        
    def test_sim_executor_rest_contacts_are_not_new(self):
        ex=SimExecutor(REST, realtime=False)
        _, seen=ex.run(smooth_plan(REST, HOME, T=4.0, seg=TO_HOME))
        assert not seen
        
    def test_real_executor_with_a_fake_arm(self):
        class FakeArm:
            """Records writes, answers reads with the last command, counts freezes"""
            def __init__(self):
                self.state={**dict(zip(["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"], HOME)), "gripper": 30.0}
                self.writes=[]
                self.frozen=0
                self.closed=False
            
            def read(self):
                return dict(self.state)
        
            def write(self, cmd):
                self.writes.append(dict(cmd))
                self.state.update(cmd)
                
            def freeze(self):
                self.frozen+=1
                
            def close(self):
                self.closed=True
                
        arm=FakeArm()
        ex=RealExecutor(None, arm=arm, compensator=Compensator(tau=0.0, ki=0.0, kick=0.0))
        assert np.allclose(ex.q_start, HOME) and ex.gripper==30.0
        plan=smooth_plan(HOME, np.zeros(5), T=0.2, fit=False)
        meas, seen=ex.run(plan)
        assert len(arm.writes)==len(plan.q) and all(w["gripper"]==30.0 for w in arm.writes)
        assert np.allclose(meas, plan.q) and seen==set()
        meas, _=ex.run(smooth_plan(np.zeros(5), HOME, T=0.2, fit=False), stop=lambda: True)
        assert len(meas)==0 and arm.frozen==1
        ex.close()
        assert arm.closed and arm.frozen==2

class LaggyArm:
    """Fake servos"""
    NAMES=["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
    def __init__(self, q0, tau=0.12, sag_deg=(0.0, 1.5, -1.5, 0.5, 0.0), deadband_deg=0.0):
        self.q=np.asarray(q0, dtype=float).copy()
        self.a=1-np.exp(-DT/tau)
        self.sag=np.radians(sag_deg)
        self.db=np.radians(deadband_deg)
        self.frozen=0
    def read(self):
        return {**dict(zip(self.NAMES, self.q)), "gripper": 0.0}
    def write(self, cmd):
        e=np.array([cmd[j] for j in self.NAMES])-self.sag-self.q
        self.q=self.q+np.sign(e)*np.maximum(np.abs(e)-self.db, 0.0)*self.a
    def freeze(self):
        self.frozen+=1
    def close(self):
        pass
    
def run_on_laggy(plan, comp, settle=True, **arm):
    """Tracking error of a plan executed on LaggyArm with a compensator"""
    import src.robot_control as rc
    real_sleep=rc.time.sleep
    rc.time.sleep=lambda s: None
    try:
        ex=RealExecutor(None, arm=LaggyArm(plan.q[0], **arm), compensator=comp)
        if settle:
            ex.run(smooth_plan(plan.q[0], plan.q[0], T=2.0, fit=False))
        meas, _=ex.run(plan)
    finally:
        rc.time.sleep=real_sleep
    return np.abs(meas-plan.q), ex

class TestCompensator:
    def test_correction_removes_lag_and_sag(self):
        plan=smooth_plan(HOME, np.asarray(POSES["zero"], dtype=float), T=4.0)
        err_off, _=run_on_laggy(plan, Compensator(tau=0.0, ki=0.0, kick=0.0))
        err_on, ex=run_on_laggy(plan, Compensator(tau=0.12, kick=0.0))
        assert err_off[-1].max()>np.radians(1.0)
        assert err_on[-1].max()<np.radians(0.1)
        assert err_on.max()<0.5*err_off.max()
        assert ex.sent.shape==plan.q.shape
        
    def test_start_pose_moves_are_not_corrected(self):
        plan=smooth_plan(REST, HOME, seg=TO_HOME)
        comp=Compensator(tau=0.12)
        comp.b[:]=0.05
        qd, active=comp.prepare(plan)
        assert not active.any()
        assert np.allclose(comp.command(plan.q[10], qd[10], False), plan.q[10])
        comp.update(plan.q[10], plan.q[10]+0.1, False)
        assert np.allclose(comp.b, 0.0)
        
    def test_correction_is_bounded_and_inside_the_limits(self):
        comp=Compensator(tau=0.0, ki=1000.0)
        for _ in range(100):
            comp.update(np.zeros(5), np.full(5, -1.0), True)
        assert np.allclose(np.abs(comp.b), comp.b_max)
        q_edge=LIM[:, 1].copy()
        cmd=comp.command(q_edge, np.zeros(5), True)
        assert np.all(cmd<=LIM[:,1]+1e-12)
        
    
    def test_deadband_kick_removes_the_stick_slip(self):
        plan=smooth_plan(HOME, np.asarray(POSES["zero"], dtype=float), T=4.0)
        db=(0.0, 0.8, 0.8, 0.8, 0.0)
        arm={"tau": 0.035, "sag_deg": 0.0, "deadband_deg": db}
        comp=lambda kick: Compensator(tau=0.035, ki=0.0, kick=kick, deadband=np.radians(db)) 
        err_no, _=run_on_laggy(plan, comp(0.0), **arm)
        err_kick, _=run_on_laggy(plan, comp(1.0), **arm)
        assert np.abs(err_no[:, 1:4]).max()>np.radians(0.7)                
        assert np.abs(err_kick[:, 1:4]).max()<np.radians(0.2)
        
class TestMeasures: #Measures
    def test_reached(self):
        assert reached([0.2, 0, 0.1], [0.2, 0.004, 0.1], 0.005)
        assert not reached([0.2, 0, 0.1], [0.2, 0.006, 0.1], 0.005)
        
    def test_distance_to_path(self):
        from src.robot_control import distance_to_path as dist
        class Line:
            """Straight piece for test"""
            def __init__(self, a, b):
                self.a=np.array(a, float)
                self.b=np.array(b, float)
                self.length=float(np.linalg.norm(self.b-self.a))
            
            def at(self, l):
                u=(self.b-self.a)/self.length
                return self.a+u*l, u, np.zeros(3)
            
        class Seg:
            """Segment for the test"""
            def __init__(self, piece, pen):
                self.piece=piece
                self.pen=pen
                
        class Traj:
            """Trajectory for the test"""
            segments=[Seg(Line([0, 0, 0], [0.1, 0, 0]), True), Seg(Line([0.1, 0, 0], [0.1, 0.1, 0]), False)]
            
        d=dist(np.array([[0.05, 0.003, 0.0], [0.1, 0.05, 0.0], [0.0331, -0.002, 0.004]]), Traj())
        assert d[0]==pytest.approx(0.003, abs=1e-9)
        assert d[1]==pytest.approx(0.05, abs=1e-9)                            # pen-up line does not count
        assert d[2]==pytest.approx(np.hypot(0.002, 0.004), abs=1e-9)
        
@needs_planner #with the planner
class TestWithPlanner:
    def test_executed_square_is_measured(self):
        from src.robot_control import metrics
        from src.trajectory import plan_motion
        mp=plan_motion(MotionSpec("square"), HOME, HOME)
        assert mp.ok, mp.problems
        assert all_passed(check_plan(mp.plan, HOME)[0])
        ex=SimExecutor(HOME, realtime=False)
        meas, seen=ex.run(mp.plan)
        row, (tcp, track, to_path, rows)=metrics(mp, meas, seen)
        assert row["reached"]=="4/4" and not seen
        assert row["track_max_mm"]<2.0 and row["path_max_mm"]<1.0
        ideal=metrics(mp, mp.plan.q)[0]
        assert ideal["path_max_mm"]<0.01 and ideal["corner_err_max_mm"]<0.01
        
    def test_move_to(self):
        from src.robot_control import move_to
        ex=SimExecutor(HOME, realtime=False)
        res=move_to(ex, [0.25, 0.05, 0.12], np.radians(45)) # from HOME
        assert res["executed"] and res["reached"] and res["error"]<0.002
        res=move_to(ex, [0.28, -0.03, 0.15], np.radians(30)) # straight Cartesian line
        assert res["executed"] and res["reached"] and "Cartesian" in res["plan"].notes[0]
        res=move_to(ex, [0.6, 0.0, 0.1], 0.0) # unreachable
        assert not res["executed"]
        res=move_to(ex, [0.25, 0.0, 0.15], None, confirm=lambda plan, checks: False) #not executed
        assert not res["executed"]
        
    def test_demo_dry_run_moves_nothing(self, capsys):
        import importlib.util
        spec=importlib.util.spec_from_file_location("trajectory_demo", REPO_ROOT/"hardware"/"trajectory_demo.py")
        demo=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(demo)
        demo.main(["--shape", "triangle", "--dry-run"])
        out=capsys.readouterr().out
        assert out.count("All checks passed.")==3 and "Results" not in out
        
    def test_demo_one_shot_in_simulation(self, capsys):
        import importlib.util
        spec=importlib.util.spec_from_file_location("trajectory_demo", REPO_ROOT/"hardware"/"trajectory_demo.py")
        demo=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(demo)
        demo.main(["--shape", "triangle", "--size", "0.05", "--no-viewer"])
        out=capsys.readouterr().out
        assert "targets reached 3/3" in out and out.count("All checks passed.")==3
        
def test_demo_parses_negative_angles():
    import importlib.util
    spec=importlib.util.spec_from_file_location("trajectory_demo", REPO_ROOT/"hardware"/"trajectory_demo.py")
    demo=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    for argv in (["--start", "-0.3,-102.5,95.9,75,-5.2"], ["--start=-0.3,-102.5,95.9,75,-5.2"], ["--start", "rest"]):
        assert np.allclose(demo.parse_q(demo.args_parse(argv).start), REST)

class TestText:
    def test_text_pieces_lift_between_strokes(self):
        pieces=text_path("IT", size=0.03, pen_lift=0.01)
        drawn=[p for p in pieces if p.pen]
        moves=[p for p in pieces if not p.pen]
        assert len(drawn)==5
        assert {p.label for p in moves}=={"pen_down", "pen_up", "travel"}
        assert all(p.start[2]==pytest.approx(SHAPE_Z) and p.end[2]==pytest.approx(SHAPE_Z) for p in drawn)
        assert pieces[0].start[2]==pytest.approx(SHAPE_Z+0.01)
        assert pieces[-1].end[2]==pytest.approx(SHAPE_Z+0.01)
        heights=[p.end[2] for p in drawn]+[p.start[2] for p in drawn]
        assert max(heights)-min(heights)<1e-12

    def test_text_rejects_unknown_characters(self):
        with pytest.raises(ValueError, match="not in the font"):
            text_path("IRM!")
        mp=plan_motion(MotionSpec(kind="text", text="a?"), HOME, HOME)
        assert not mp.ok and "not in the font" in mp.problems[0]

    def test_text_is_planned_and_passes_the_checks(self):
        mp=plan_motion(MotionSpec(kind="text", text="IRM", plane="vertical", size=0.03), HOME, HOME)
        assert mp.ok
        checks, _=check_plan(mp.plan, HOME)
        assert all_passed(checks)
        assert mp.spec.name=="text_IRM_vertical"


#Trajectory generation (TODO: src/trajectory.py)
