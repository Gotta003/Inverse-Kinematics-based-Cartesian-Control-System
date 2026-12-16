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
    TestQuintic             rest-to-rest time law, shortest duration under v_max/a_max
    TestPathPieces          Line, Arc, Curve (arc length, tangent, curvature)
    TestShapes              plane frames, predefined shapes, waypoints/polyline, text
    TestMotionSpec          names, descriptions, pieces
    TestCartesianTrajectory timing, sampling, velocity/acceleration bounds, rescaling
    TestJointQuintic        joint-space quintic and transition plans
    TestPlanJoint           warm-started IK tracking, pitch/roll hold, retiming, failures
    TestFullPlan            chaining approach + path + return, plan_motion
    TestGoTo                Cartesian line, joint-space fallback, unreachable targets
    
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
from src.inverse_kinematics import pitch_of
from src.trajectory import TRANSITION, JointPlan, MotionSpec, transition_plan, plan_motion, text_path
from src.trajectory import (
    PLANES,
    QUINTIC_A_PEAK,
    QUINTIC_V_PEAK,
    SHAPES,
    Arc,
    CartesianTrajectory,
    Curve,
    Line,
    full_plan,
    go_to_plan,
    joint_quintic,
    parse_waypoints,
    plan_joint_trajectory,
    plane_frame,
    polyline,
    quintic,
    quintic_duration,
    shape_path,
)
from src.trajectory import reached as traj_reached
from src.utils.constants import LOOP_HZ, Z_SAFE, POSES, SHAPE_Z
from src.utils.constants import (
    PEN_LIFT,
    SHAPE_CENTRE,
    SHAPE_CENTRE_VERTICAL,
    SHAPE_PITCH_DEG,
    SHAPE_SIZE,
    SHAPE_Z_VERTICAL,
    TRAJ_A_MAX,
    TRAJ_APPROACH_T_MIN,
    TRAJ_DWELL,
    TRAJ_IK_ERR_MAX,
    TRAJ_JOINT_A_MAX,
    TRAJ_JOINT_V_MAX,
    TRAJ_T_MIN,
    TRAJ_V_MAX,
)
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


#Trajectory generation (src/trajectory.py)
CLOSED=("square", "rectangle", "triangle", "circle", "polygon", "star", "ellipse", "figure8", "heart")
FD_T=1e-4 #s, central-difference step in time

def samples(piece, n=200):
    """Points of a piece at n evenly spaced arc-length fractions"""
    return np.array([piece.point(s) for s in np.linspace(0.0, 1.0, n)])

def traj_profile(traj, n=3000):
    """|v| and |a| sampled on a uniform time grid"""
    ts=np.linspace(0.0, traj.duration, n)
    out=[traj.sample(t) for t in ts]
    return np.array([np.linalg.norm(o[1]) for o in out]), np.array([np.linalg.norm(o[2]) for o in out])

def joint_speed(plan, dt=DT):
    return float(np.abs(np.diff(plan.q, axis=0)).max()/dt)

def dist_to_segment(p, a, b):
    u=(b-a)/np.linalg.norm(b-a)
    l=np.clip((p-a)@u, 0.0, np.linalg.norm(b-a))
    return float(np.linalg.norm(p-(a+l*u)))

class TestQuintic: #quintic, quintic_duration, reached
    def test_boundary_conditions(self):
        assert quintic(0.0)==(0.0, 0.0, 0.0)
        assert quintic(1.0)==pytest.approx((1.0, 0.0, 0.0), abs=1e-12)
        assert quintic(0.5)[0]==pytest.approx(0.5)

    def test_clipped_outside_unit_interval(self):
        assert quintic(-0.3)==quintic(0.0)
        assert quintic(1.7)==quintic(1.0)

    def test_scalar_and_array_inputs(self):
        s=quintic(0.3)
        assert all(isinstance(x, float) for x in s)
        tau=np.linspace(0, 1, 11)
        S, dS, ddS=quintic(tau)
        assert S.shape==dS.shape==ddS.shape==tau.shape
        assert np.all(np.diff(S)>=0.0) #monotonic
        assert S[3]==pytest.approx(quintic(tau[3])[0])

    def test_derivatives_match_finite_differences(self):
        h=1e-6
        for u in np.linspace(0.05, 0.95, 10):
            s0, ds, dds=quintic(u)
            assert ds==pytest.approx((quintic(u+h)[0]-quintic(u-h)[0])/(2*h), abs=1e-6)
            assert dds==pytest.approx((quintic(u+h)[1]-quintic(u-h)[1])/(2*h), abs=1e-5)

    def test_peaks(self):
        assert quintic(0.5)[1]==pytest.approx(QUINTIC_V_PEAK)
        assert quintic((3.0-np.sqrt(3.0))/6.0)[2]==pytest.approx(QUINTIC_A_PEAK)
        _, dS, ddS=quintic(np.linspace(0, 1, 10001))
        assert dS.max()==pytest.approx(QUINTIC_V_PEAK, rel=1e-6)
        assert np.abs(ddS).max()==pytest.approx(QUINTIC_A_PEAK, rel=1e-6)

    @pytest.mark.parametrize("L", [0.001, 0.01, 0.08, 0.5])
    def test_duration_respects_limits(self, L):
        T=quintic_duration(L, TRAJ_V_MAX, TRAJ_A_MAX, TRAJ_T_MIN)
        v=QUINTIC_V_PEAK*L/T
        a=QUINTIC_A_PEAK*L/T**2
        assert T>=TRAJ_T_MIN and v<=TRAJ_V_MAX+1e-12 and a<=TRAJ_A_MAX+1e-12
        assert max(v/TRAJ_V_MAX, a/TRAJ_A_MAX, TRAJ_T_MIN/T)==pytest.approx(1.0) #shortest: one bound is active

    def test_duration_special_cases(self):
        assert quintic_duration(0.0)==TRAJ_T_MIN
        assert quintic_duration(0.0, t_min=None)==0.0
        assert quintic_duration(1e-6, t_min=None)>0.0
        assert quintic_duration(0.08, t_min=100.0)==100.0

    @pytest.mark.parametrize("args", [(-0.1, 0.04, 0.2), (0.1, 0.0, 0.2), (0.1, 0.04, -1.0)])
    def test_duration_invalid(self, args):
        with pytest.raises(ValueError):
            quintic_duration(*args)

    def test_reached(self):
        assert traj_reached([0.2, 0, 0.1], [0.2, 0.004, 0.1], 0.005)
        assert not traj_reached([0.2, 0, 0.1], [0.2, 0.006, 0.1], 0.005)
        assert isinstance(traj_reached(np.zeros(3), np.zeros(3)), bool)

class TestPathPieces: #Line, Arc, Curve
    def test_line(self):
        ln=Line([0.2, 0.0, 0.1], [0.2, 0.03, 0.14])
        assert ln.length==pytest.approx(0.05)
        assert np.allclose(ln.start, [0.2, 0.0, 0.1]) and np.allclose(ln.end, [0.2, 0.03, 0.14])
        p, t, k=ln.at(0.025)
        assert np.allclose(p, [0.2, 0.015, 0.12]) and np.allclose(t, [0.0, 0.6, 0.8]) and np.allclose(k, 0.0)
        assert np.allclose(ln.at(1.0)[0], ln.end) and np.allclose(ln.at(-1.0)[0], ln.start) #clipped
        assert np.allclose(ln.point(0.5), p) and np.allclose(ln.tangent(2.0), t) and ln.curvature(0.3)==0.0

    def test_line_tangent_is_a_copy(self):
        ln=Line([0, 0, 0], [1, 0, 0])
        ln.at(0.5)[1][:]=0.0
        assert np.allclose(ln.u, [1, 0, 0])

    def test_line_degenerate(self):
        with pytest.raises(ValueError):
            Line([0.1, 0.2, 0.3], [0.1, 0.2, 0.3])

    def test_arc_geometry(self):
        c=np.array([0.24, 0.0, 0.1])
        arc=Arc(c, 0.04, [1, 0, 0], [0, 1, 0], angle=np.pi/2)
        assert arc.length==pytest.approx(0.04*np.pi/2)
        assert np.allclose(arc.start, c+[0.04, 0, 0]) and np.allclose(arc.end, c+[0, 0.04, 0])
        for s in np.linspace(0, 1, 9):
            p, t, k=arc.at(s*arc.length)
            r=p-c
            assert np.linalg.norm(r)==pytest.approx(0.04)
            assert np.linalg.norm(t)==pytest.approx(1.0) and abs(t@r)<1e-12
            assert np.allclose(k, -r/0.04**2) and arc.curvature(s)==pytest.approx(25.0)

    def test_arc_negative_angle_and_basis_orthogonalised(self):
        arc=Arc([0, 0, 0], 1.0, [1, 0, 0], [1, 1, 0], angle=-np.pi/2) #v made orthogonal to u
        assert np.allclose(arc.v, [0, 1, 0])
        assert np.allclose(arc.tangent(0.0), [0, -1, 0]) #clockwise
        assert np.allclose(arc.end, [0, -1, 0]) and arc.length==pytest.approx(np.pi/2)

    def test_full_circle_closes(self):
        arc=Arc([0.2, 0.1, 0.1], 0.03, [0, 1, 0], [0, 0, 1])
        assert np.allclose(arc.start, arc.end) and arc.length==pytest.approx(2*np.pi*0.03)

    @pytest.mark.parametrize("kw", [{"radius": 0.0}, {"radius": -0.1}, {"angle": 0.0}, {"v": [2, 0, 0]}])
    def test_arc_invalid(self, kw):
        args={"centre": np.zeros(3), "radius": 0.1, "u": [1, 0, 0], "v": [0, 1, 0], "angle": np.pi, **kw}
        with pytest.raises(ValueError):
            Arc(**args)

    def test_curve_circle_matches_arc(self):
        c, R=np.array([0.24, 0.0, 0.1]), 0.05
        cv=Curve(lambda u: c+R*np.array([np.cos(u), np.sin(u), 0.0]), 0.0, 2*np.pi)
        arc=Arc(c, R, [1, 0, 0], [0, 1, 0])
        assert cv.length==pytest.approx(arc.length, rel=1e-5)
        for s in np.linspace(0.02, 0.98, 13):
            p, t, k=cv.at(s*cv.length)
            pa, ta, ka=arc.at(s*arc.length)
            assert np.allclose(p, pa, atol=1e-6) and np.allclose(t, ta, atol=1e-5)
            assert np.allclose(k, ka, rtol=1e-3, atol=1e-2)

    def test_curve_is_arc_length_parameterised(self):
        cv=Curve(lambda u: np.array([u, u**2, 0.0]), 0.0, 1.0) #non-uniform speed in u
        P=samples(cv, 401)
        steps=np.linalg.norm(np.diff(P, axis=0), axis=1)
        assert np.allclose(steps, cv.length/400, rtol=1e-3)
        exact=0.5*np.sqrt(5)+0.25*np.arcsinh(2)
        assert cv.length==pytest.approx(exact, rel=1e-7)

    def test_curve_invalid(self):
        with pytest.raises(ValueError):
            Curve(lambda u: np.array([u, 0, 0]), 1.0, 1.0)
        with pytest.raises(ValueError):
            Curve(lambda u: np.array([0.1, 0.2, 0.3]), 0.0, 1.0)

    def test_tag_and_up(self):
        ln=Line([0, 0, 0], [1, 0, 0])
        assert ln.pen and ln.dwell is None and ln.label==""
        assert ln.tag("edge") is ln and ln.label=="edge"
        assert ln.up("travel", 0.1) is ln
        assert not ln.pen and ln.dwell==0.1 and ln.label=="travel"

class TestShapes: #plane_frame, shape_path, parse_waypoints, polyline, text_path
    @pytest.mark.parametrize("plane", PLANES)
    def test_plane_frame_right_handed(self, plane):
        c, ex, ey, en=plane_frame(plane)
        F=np.column_stack([ex, ey, en])
        assert np.allclose(F.T@F, np.eye(3)) and np.linalg.det(F)==pytest.approx(1.0)

    def test_plane_frame_defaults_and_overrides(self):
        assert np.allclose(plane_frame("horizontal")[0], [*SHAPE_CENTRE, SHAPE_Z])
        assert np.allclose(plane_frame("vertical")[0], [*SHAPE_CENTRE_VERTICAL, SHAPE_Z_VERTICAL])
        assert np.allclose(plane_frame("horizontal", (0.2, 0.05), 0.12)[0], [0.2, 0.05, 0.12])
        assert np.allclose(plane_frame("horizontal")[3], [0, 0, 1])
        with pytest.raises(ValueError, match="Unknown plane"):
            plane_frame("diagonal")

    @pytest.mark.parametrize("plane", PLANES)
    @pytest.mark.parametrize("kind", SHAPES)
    def test_shapes_are_continuous_and_on_the_plane(self, kind, plane):
        pieces=shape_path(kind, plane=plane)
        c, _, _, en=plane_frame(plane)
        assert pieces and all(p.label for p in pieces)
        for a, b in zip(pieces[:-1], pieces[1:]):
            assert np.allclose(a.end, b.start, atol=1e-9)
        P=np.vstack([samples(p) for p in pieces])
        h=np.sum((P-c)*en, axis=1)
        if kind=="helix":
            assert h.min()==pytest.approx(0.0, abs=1e-9) and h.max()==pytest.approx(0.04, abs=1e-6)
        else:
            assert np.abs(h).max()<1e-9
        assert np.linalg.norm(P-c, axis=1).max()<0.75*SHAPE_SIZE
        if kind in CLOSED:
            assert np.allclose(pieces[-1].end, pieces[0].start, atol=1e-9)

    @pytest.mark.parametrize("kind, n, perimeter", [
        ("square", 4, 4*SHAPE_SIZE),
        ("rectangle", 4, 2*SHAPE_SIZE*(1+0.6)),
        ("triangle", 3, 3*SHAPE_SIZE),
        ("circle", 1, np.pi*SHAPE_SIZE),
        ("polygon", 6, 6*SHAPE_SIZE*np.sin(np.pi/6)),
        ("star", 12, None),
    ])
    def test_shape_sizes(self, kind, n, perimeter):
        pieces=shape_path(kind)
        assert len(pieces)==n
        if perimeter is not None:
            assert sum(p.length for p in pieces)==pytest.approx(perimeter)

    def test_shape_parameters(self):
        assert len(shape_path("polygon", sides=5))==5 and len(shape_path("star", sides=5))==10
        assert [p.label for p in shape_path("square")]==["corner_1", "corner_2", "corner_3", "corner_4"]
        e=shape_path("ellipse", size=0.06, aspect=0.5)[0]
        assert np.allclose(e.start, [*SHAPE_CENTRE, SHAPE_Z]+np.array([0, -0.03, 0]))
        h=shape_path("helix", rise=0.02, turns=3)[0]
        assert np.allclose(h.end-h.start, [0, 0, 0.02], atol=1e-9)
        sp=shape_path("spiral")[0]
        c=np.array([*SHAPE_CENTRE, SHAPE_Z])
        assert np.linalg.norm(sp.start-c)<np.linalg.norm(sp.end-c)==pytest.approx(0.5*SHAPE_SIZE)

    @pytest.mark.parametrize("kw", [{"kind": "blob"}, {"size": 0.0}, {"aspect": 0.0}, {"turns": -1.0}, {"kind": "polygon", "sides": 2}, {"plane": "wall"}])
    def test_shape_invalid(self, kw):
        with pytest.raises(ValueError):
            shape_path(**{"kind": "square", **kw})

    def test_parse_waypoints(self):
        arr=parse_waypoints("0.2,0,0.1; 0.25 0.05 0.1;")
        assert np.allclose(arr, [[0.2, 0, 0.1], [0.25, 0.05, 0.1]])
        assert parse_waypoints([[1, 2, 3]]).shape==(1, 3)
        for bad in (None, "1,2; 3,4,5", [[1, 2]], [1, 2, 3]):
            with pytest.raises(ValueError):
                parse_waypoints(bad)

    def test_polyline(self):
        pts=[[0.2, 0, 0.1], [0.25, 0, 0.1], [0.25, 0.05, 0.1]]
        pieces=polyline(pts)
        assert [p.label for p in pieces]==["wp_2", "wp_3"]
        assert np.allclose(pieces[0].start, pts[0]) and np.allclose(pieces[-1].end, pts[-1])
        with pytest.raises(ValueError, match="at least 2"):
            polyline([[0.2, 0, 0.1]])
        with pytest.raises(ValueError, match="distinct"):
            polyline([[0.2, 0, 0.1], [0.2, 0, 0.1], [0.3, 0, 0.1]])

    def test_text_is_centred_and_case_insensitive(self):
        c, ex, ey, _=plane_frame("horizontal")
        drawn=[p for p in text_path("H", size=0.03) if p.pen]
        P=np.vstack([[p.start, p.end] for p in drawn])
        x, y=(P-c)@ex, (P-c)@ey
        assert x.min()==pytest.approx(-x.max()) and y.min()==pytest.approx(-y.max())
        assert y.max()-y.min()==pytest.approx(0.03)
        lo=text_path("it", size=0.03)
        up=text_path("IT", size=0.03)
        assert [p.label for p in lo]==[p.label for p in up]
        assert all(np.allclose(a.start, b.start) for a, b in zip(lo, up))

    def test_text_default_lift_and_vertical_plane(self):
        pieces=text_path("L", plane="vertical")
        _, _, _, en=plane_frame("vertical")
        assert np.allclose(pieces[0].start-pieces[0].end, PEN_LIFT*en)
        assert all(p.start[0]==pytest.approx(SHAPE_CENTRE_VERTICAL[0]) for p in pieces if p.pen)
        assert all(p.dwell==0.0 for p in pieces if not p.pen)

    @pytest.mark.parametrize("text, size", [("", 0.04), ("   ", 0.04), ("IRM", 0.0)])
    def test_text_invalid(self, text, size):
        with pytest.raises(ValueError):
            text_path(text, size=size)

class TestMotionSpec: #MotionSpec
    def test_names(self):
        assert MotionSpec("square").name=="square"
        assert MotionSpec("circle", plane="vertical").name=="circle_vertical"
        assert MotionSpec("text", text=" HELLO WORLD ").name=="text_HELLO_WORLD"
        assert MotionSpec("waypoints", plane="vertical").name=="waypoints"

    def test_describe(self):
        assert MotionSpec("square").describe()==f"square, horizontal, size {SHAPE_SIZE*1000:.0f} mm"
        assert MotionSpec("text", text="IRM", size=0.03).describe()=="'IRM', horizontal, size 30 mm"
        assert MotionSpec("waypoints").describe()=="waypoints"

    def test_pieces(self):
        assert len(MotionSpec("star", sides=4).pieces())==8
        assert len(MotionSpec("waypoints", waypoints="0.2,0,0.1; 0.25,0,0.1").pieces())==1
        assert any(not p.pen for p in MotionSpec("text", text="A").pieces())
        with pytest.raises(ValueError):
            MotionSpec("waypoints").pieces()

class TestCartesianTrajectory: #CartesianTrajectory
    def test_invalid_parameters(self):
        pieces=shape_path("square")
        for kw in ({"v_max": 0.0}, {"a_max": -1.0}, {"dwell": -0.1}, {"time_scale": 0.0}):
            with pytest.raises(ValueError):
                CartesianTrajectory(pieces, **kw)
        with pytest.raises(ValueError):
            CartesianTrajectory([])

    def test_segment_timing(self):
        tr=CartesianTrajectory(shape_path("square"))
        assert len(tr.segments)==4 and tr.segments[0].t0==0.0
        for a, b in zip(tr.segments[:-1], tr.segments[1:]):
            assert b.t0==pytest.approx(a.t0+a.T+a.dwell)
        for sg in tr.segments:
            assert sg.T==pytest.approx(quintic_duration(SHAPE_SIZE)) and sg.dwell==TRAJ_DWELL and sg.pen
        assert tr.duration==pytest.approx(4*(quintic_duration(SHAPE_SIZE)+TRAJ_DWELL))
        assert tr.length==pytest.approx(4*SHAPE_SIZE)

    def test_labels_targets_and_pen_up_pieces(self):
        tr=CartesianTrajectory([Line([0.2, 0, 0.1], [0.25, 0, 0.1]), Line([0.25, 0, 0.1], [0.25, 0, 0.12]).up("lift")])
        assert [sg.label for sg in tr.segments]==["seg_1", "lift"]
        assert tr.segments[1].dwell==0.0 and not tr.segments[1].pen
        assert tr.length==pytest.approx(0.05) #pen-up does not count
        tg=tr.targets()
        assert [t[0] for t in tg]==["seg_1", "lift"] and np.allclose(tg[1][1], [0.25, 0, 0.12])
        assert tg[0][2]==pytest.approx(tr.segments[0].T) and tg[0][3]==pytest.approx(tr.segments[1].t0)
        assert tg[-1][3]==pytest.approx(tr.duration)

    def test_sample_at_rest_points(self):
        tr=CartesianTrajectory(shape_path("triangle"))
        for t in (-1.0, 0.0):
            p, v, a, idx=tr.sample(t)
            assert np.allclose(p, tr.segments[0].piece.start) and idx==0 and not v.any() and not a.any()
        for i, sg in enumerate(tr.segments):
            p, v, a, idx=tr.sample(sg.t0+sg.T+0.5*sg.dwell) #corner dwell
            assert idx==i and np.allclose(p, sg.piece.end) and not v.any() and not a.any()
        p, v, _, idx=tr.sample(tr.duration+5.0)
        assert idx==2 and np.allclose(p, tr.segments[-1].piece.end) and not v.any()

    def test_line_mid_speed(self):
        tr=CartesianTrajectory([Line([0.2, 0, 0.1], [0.2, 0.06, 0.1])])
        sg=tr.segments[0]
        p, v, a, _=tr.sample(sg.T/2)
        assert np.allclose(p, [0.2, 0.03, 0.1])
        assert np.allclose(v, [0, QUINTIC_V_PEAK*0.06/sg.T, 0]) and np.allclose(a, 0.0, atol=1e-12)

    @pytest.mark.parametrize("kind", ["square", "circle", "ellipse"])
    def test_velocity_and_acceleration_match_finite_differences(self, kind):
        tr=CartesianTrajectory(shape_path(kind))
        sg=tr.segments[0]
        for f in np.linspace(0.1, 0.9, 9):
            t=sg.t0+f*sg.T
            p0, v0, a0, _=tr.sample(t)
            pp, vp, _, _=tr.sample(t+FD_T)
            pm, vm, _, _=tr.sample(t-FD_T)
            assert np.allclose((pp-pm)/(2*FD_T), v0, atol=1e-5)
            assert np.allclose((vp-vm)/(2*FD_T), a0, atol=2e-3*TRAJ_A_MAX)

    @pytest.mark.parametrize("kind", SHAPES)
    def test_speed_and_acceleration_within_limits(self, kind):
        tr=CartesianTrajectory(shape_path(kind))
        v, a=traj_profile(tr)
        assert v.max()<=TRAJ_V_MAX*(1+1e-9)
        assert a.max()<=TRAJ_A_MAX*1.02

    def test_centripetal_limit_on_tight_circle(self):
        tr=CartesianTrajectory([Arc([0.24, 0, 0.1], 0.005, [1, 0, 0], [0, 1, 0])])
        v, a=traj_profile(tr)
        assert (v**2).max()/0.005<=0.5*TRAJ_A_MAX*(1+1e-3) #v^2*kappa<=a_max/2
        assert a.max()<=TRAJ_A_MAX*(1+1e-3)
        assert tr.segments[0].T>quintic_duration(tr.segments[0].piece.length) #slower than a straight line

    def test_rescaled(self):
        tr=CartesianTrajectory(shape_path("square"))
        tr2=tr.rescaled(2.0)
        assert tr2.time_scale==2.0 and tr.time_scale==1.0
        assert all(b.T==pytest.approx(2*a.T) and b.dwell==a.dwell for a, b in zip(tr.segments, tr2.segments))
        assert traj_profile(tr2)[0].max()==pytest.approx(0.5*traj_profile(tr)[0].max(), rel=1e-3)
        sg, sg2=tr.segments[1], tr2.segments[1]
        assert np.allclose(tr.sample(sg.t0+0.3*sg.T)[0], tr2.sample(sg2.t0+0.3*sg2.T)[0]) #same geometry

class TestJointQuintic: #joint_quintic, transition_plan
    def test_endpoints_and_sampling(self):
        q1=HOME+np.array([0.5, -0.3, 0.2, 0.1, -0.4])
        t, q=joint_quintic(HOME, q1)
        assert np.allclose(np.diff(t), DT) and t[0]==0.0
        assert np.allclose(q[0], HOME) and np.allclose(q[-1], q1)
        assert t[-1]>=quintic_duration(0.5, TRAJ_JOINT_V_MAX, TRAJ_JOINT_A_MAX, TRAJ_APPROACH_T_MIN)-1e-12
        assert t[-1]<quintic_duration(0.5, TRAJ_JOINT_V_MAX, TRAJ_JOINT_A_MAX, TRAJ_APPROACH_T_MIN)+DT

    @pytest.mark.parametrize("dq", [0.05, 0.5, 2.0])
    def test_joint_limits_respected(self, dq):
        q1=HOME.copy()
        q1[0]+=dq
        t, q=joint_quintic(HOME, q1)
        assert np.abs(np.diff(q, axis=0)).max()/DT<=TRAJ_JOINT_V_MAX*(1+1e-9)
        assert np.abs(np.diff(q, n=2, axis=0)).max()/DT**2<=TRAJ_JOINT_A_MAX*1.01

    def test_no_motion_and_t_min(self):
        t, q=joint_quintic(HOME, HOME)
        assert t[-1]==pytest.approx(TRAJ_APPROACH_T_MIN) and np.allclose(q, HOME)
        t, _=joint_quintic(HOME, HOME, t_min=0.0)
        assert len(t)==2
        t, _=joint_quintic(HOME, HOME+0.01, t_min=3.0)
        assert t[-1]==pytest.approx(3.0)

    def test_transition_plan(self):
        pl=transition_plan(HOME, np.zeros(5))
        assert isinstance(pl, JointPlan) and pl.ok and not pl.problems
        assert np.all(pl.seg==TRANSITION) and np.all(np.isnan(pl.p_des)) and not pl.ik_err.any()
        assert pl.q.shape==(len(pl.t), 5) and pl.duration==pytest.approx(pl.t[-1])
        assert np.allclose(pl.q[-1], 0.0)

@pytest.fixture(scope="module")
def square_motion():
    mp=plan_motion(MotionSpec("square"), HOME, HOME)
    assert mp.ok, mp.problems
    return mp

def short_line(dx=(0.02, 0.02, 0.0), q=HOME):
    p0=SO_101_fk(q)[:3, 3]
    return CartesianTrajectory([Line(p0, p0+np.array(dx))])

@needs_planner
class TestPlanJoint: #plan_joint_trajectory
    def test_square_is_followed(self, square_motion):
        pl=square_motion.path
        assert pl.ok and not pl.problems and pl.retime>=1.0
        assert np.allclose(np.diff(pl.t), DT) and pl.duration>=pl.traj.duration
        assert pl.ik_err.max()<=TRAJ_IK_ERR_MAX
        fk=np.array([SO_101_fk(q)[:3, 3] for q in pl.q])
        assert np.linalg.norm(fk-pl.p_des, axis=1).max()<=TRAJ_IK_ERR_MAX
        assert joint_speed(pl)<=TRAJ_JOINT_V_MAX+1e-9
        assert np.all(pl.q>=LIM[:, 0]-1e-9) and np.all(pl.q<=LIM[:, 1]+1e-9)

    def test_samples_follow_the_cartesian_trajectory(self, square_motion):
        pl=square_motion.path
        for k in range(0, len(pl.t), 37):
            p, _, _, idx=pl.traj.sample(pl.t[k])
            assert np.allclose(pl.p_des[k], p) and pl.seg[k]==idx
        assert np.all(np.diff(pl.seg)>=0) and set(pl.seg)=={0, 1, 2, 3}

    def test_pitch_and_roll_are_held(self, square_motion):
        pl=square_motion.path
        assert pl.pitch==pytest.approx(np.radians(SHAPE_PITCH_DEG["horizontal"]))
        pitches=np.array([pitch_of(SO_101_fk(q)[:3, :3]) for q in pl.q[::5]])
        assert np.abs(pitches-pl.pitch).max()<1e-2
        assert np.ptp(pl.q[:, 4])<1e-12 and pl.q[0, 4]==pytest.approx(np.clip(HOME[4], LIM[4, 0], LIM[4, 1]))

    def test_position_mode_has_no_pitch(self):
        pl=plan_joint_trajectory(short_line(), q_first=HOME, mode="position")
        assert pl.ok and pl.pitch is None and pl.ik_err.max()<=TRAJ_IK_ERR_MAX

    def test_default_pitch_from_q_first(self):
        pl=plan_joint_trajectory(short_line(), q_first=HOME)
        assert pl.ok and pl.pitch==pytest.approx(pitch_of(SO_101_fk(HOME)[:3, :3]))

    def test_retiming_slows_down_until_joints_are_within_limits(self):
        tr=short_line((0.0, 0.05, 0.0))
        free=plan_joint_trajectory(tr, q_first=HOME, joint_v_max=100.0)
        assert free.ok and free.retime==1.0 and not free.notes
        v_lim=joint_speed(free)/1.5
        pl=plan_joint_trajectory(tr, q_first=HOME, joint_v_max=v_lim)
        assert pl.ok and pl.retime>1.0 and pl.notes[0].startswith("retimed")
        assert joint_speed(pl)<=v_lim+1e-9 and pl.traj.time_scale==pytest.approx(pl.retime)
        assert pl.duration>free.duration

    def test_retiming_gives_up(self):
        tr=short_line((0.0, 0.05, 0.0))
        pl=plan_joint_trajectory(tr, q_first=HOME, joint_v_max=1e-4, max_retimes=1)
        assert not pl.ok and any("joint speed" in p for p in pl.problems)

    def test_unreachable_path_fails(self):
        tr=short_line((0.4, 0.0, 0.0))
        pl=plan_joint_trajectory(tr, q_first=HOME, mode="position")
        assert not pl.ok and any("IK cannot follow" in p for p in pl.problems)
        assert pl.q.shape==(len(pl.t), 5) and np.all(np.isfinite(pl.q))

@needs_planner
class TestFullPlan: #full_plan, plan_motion
    def test_motion_structure(self, square_motion):
        mp=square_motion
        pl, path=mp.plan, mp.path
        assert np.allclose(np.diff(pl.t), DT) and pl.t[0]==0.0
        assert np.allclose(pl.q[0], HOME) and np.allclose(pl.q[-1], HOME)
        assert pl.seg[0]==TRANSITION and pl.seg[-1]==TRANSITION
        on=np.where(pl.seg>=0)[0]
        assert np.all(np.diff(on)==1) and len(on)==len(path.t) #one contiguous block
        assert np.allclose(pl.q[on], path.q) and np.allclose(pl.p_des[on], path.p_des)
        assert mp.t_path0==pytest.approx(pl.t[on[0]])
        assert pl.traj is path.traj and pl.ok
        assert joint_speed(pl)<=TRAJ_JOINT_V_MAX+1e-9

    def test_full_plan_matches_plan_motion(self, square_motion):
        pl=full_plan(HOME, square_motion.path.q[0], square_motion.path, q_end=HOME)
        assert np.allclose(pl.t, square_motion.plan.t) and np.allclose(pl.q, square_motion.plan.q)

    def test_full_plan_without_approach_or_return(self, square_motion):
        path=square_motion.path
        pl=full_plan(path.q[0], path.q[0], path)
        assert np.allclose(pl.t, path.t) and np.allclose(pl.q, path.q) and np.all(pl.seg==path.seg)
        pl=full_plan(HOME, path.q[0], path, q_end=False)
        assert pl.seg[0]==TRANSITION and pl.seg[-1]==path.seg[-1] and np.allclose(pl.q[-1], path.q[-1])

    def test_invalid_spec_reports_problem(self):
        mp=plan_motion(MotionSpec("blob"), HOME)
        assert not mp.ok and "Unknown shape" in mp.problems[0] and mp.plan is None
        mp=plan_motion(MotionSpec("waypoints", waypoints=[[0.2, 0, 0.1]]), HOME)
        assert not mp.ok and "at least 2" in mp.problems[0]

    def test_unreachable_spec_fails(self):
        mp=plan_motion(MotionSpec("waypoints", waypoints=[[0.25, 0, 0.1], [0.6, 0, 0.1]], mode="position"), HOME)
        assert not mp.ok and mp.problems and mp.path is not None

    def test_custom_pitch_and_waypoints(self):
        spec=MotionSpec("waypoints", waypoints="0.22,-0.02,0.1; 0.26,-0.02,0.1; 0.26,0.02,0.1", pitch_deg=30.0)
        mp=plan_motion(spec, HOME)
        assert mp.ok, mp.problems
        assert mp.path.pitch==pytest.approx(np.radians(30.0))
        assert np.allclose(SO_101_fk(mp.plan.q[-1])[:3, 3], [0.26, 0.02, 0.1], atol=TRAJ_IK_ERR_MAX)

@needs_planner
class TestGoTo: #go_to_plan
    def test_cartesian_straight_line(self):
        T=SO_101_fk(HOME)
        p0, pitch0=T[:3, 3], pitch_of(T[:3, :3])
        target=p0+np.array([0.02, 0.02, -0.01])
        pl=go_to_plan(HOME, target, pitch0)
        assert pl.ok and pl.notes[0].startswith("Cartesian straight line")
        assert np.allclose(pl.q[0], HOME, atol=TRAJ_JOINT_V_MAX*DT)
        fk=np.array([SO_101_fk(q)[:3, 3] for q in pl.q])
        assert max(dist_to_segment(p, p0, target) for p in fk)<=TRAJ_IK_ERR_MAX
        assert np.linalg.norm(fk[-1]-target)<=TRAJ_IK_ERR_MAX

    def test_pitch_is_blended_to_the_target(self):
        T=SO_101_fk(HOME)
        p0, pitch0=T[:3, 3], pitch_of(T[:3, :3])
        pl=go_to_plan(HOME, p0+np.array([0.0, 0.03, 0.0]), pitch0+np.radians(10.0))
        assert pl.ok and "Cartesian" in pl.notes[0]
        assert pitch_of(SO_101_fk(pl.q[0])[:3, :3])==pytest.approx(pitch0, abs=1e-2)
        assert pitch_of(SO_101_fk(pl.q[-1])[:3, :3])==pytest.approx(pitch0+np.radians(10.0), abs=1e-2)

    def test_no_pitch_uses_position_mode(self):
        p0=SO_101_fk(HOME)[:3, 3]
        pl=go_to_plan(HOME, p0+np.array([0.02, 0.0, 0.0]))
        assert pl.ok and pl.pitch is None

    def test_joint_space_move(self):
        target=[0.25, 0.0, 0.15]
        pl=go_to_plan(HOME, target, np.radians(45), cartesian=False)
        assert pl.ok and "joint-space move" in pl.notes and np.all(pl.seg==TRANSITION)
        assert np.allclose(pl.q[0], HOME) and np.linalg.norm(SO_101_fk(pl.q[-1])[:3, 3]-target)<=TRAJ_IK_ERR_MAX

    def test_zero_distance_falls_back_to_joint_space(self):
        pl=go_to_plan(HOME, SO_101_fk(HOME)[:3, 3])
        assert pl.ok and any("fallback" in n for n in pl.notes)
        assert pl.duration==pytest.approx(TRAJ_APPROACH_T_MIN, abs=DT)

    def test_unreachable_target(self):
        pl=go_to_plan(HOME, [0.6, 0.0, 0.1], 0.0)
        assert not pl.ok and "target not reachable" in pl.problems[0]
