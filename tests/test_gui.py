"""
test_gui.py 
Tests of the model of the control GUI 
    TestCoords      pan-foot mm <-> base frame m
    TestForms       ShapeForm -> MotionSpec, GotoForm, Jog, input errors
    TestWorker      background jobs, results, errors, stop
    TestSession     execs, target, rest state
    TestJobs        planning /exec jobs

Run:
    pytest tests/test_gui.py -v 
"""
import sys
import time
from pathlib import Path

REPO_ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pytest

from gui.model import jobs
from gui.model.coords import PAN_FOOT, base, joints_points, rel, tcp_pose
from gui.model.forms import (
    Defaults,
    FormError,
    GotoForm,
    Jog,
    ShapeForm,
    format_point_mm,
    parse_waypoints_mm,
    plane_defaults_mm,
)
from gui.model.session import HOME, REST, Session
from gui.model.worker import Worker
from src.forward_kinematics import SO_101_fk
from src.trajectory import transition_plan
from src.utils.constants import (
    SHAPE_CENTRE,
    SHAPE_CENTRE_VERTICAL,
    SHAPE_Z,
    SHAPE_Z_VERTICAL,
)

def planner_ready():
    try:
        transition_plan(np.zeros(5), np.zeros(5))
        return True
    except NotImplementedError:
        return False
    
PLANNER=planner_ready()
needs_planner=pytest.mark.skipif(not PLANNER, reason="src/trajectory.py is placeholder")

def wait(worker, timeout=60.0):
    """Results of the worker once its job is done"""
    t0=time.time()
    while time.time()-t0<timeout:
        out=worker.poll_results()
        if out:
            return out
        time.sleep(0.01)
    raise TimeoutError

class TestCoords:
    def test_round_trip(self):
        p=np.array([0.24, -0.03, 0.12])
        assert np.allclose(base(rel(p)), p)
        assert np.allclose(rel(PAN_FOOT), 0.0)
        assert np.allclose(rel(np.vstack([p, p])), np.vstack([rel(p), rel(p)]))

    def test_joint_points_end_at_the_tcp(self):
        for q in (HOME, REST, np.zeros(5)):
            pts=joints_points(q)
            assert pts.shape==(7, 3)
            assert np.allclose(pts[-1], SO_101_fk(q)[:3, 3])
            assert np.allclose(pts[0], PAN_FOOT)
        p, pitch=tcp_pose(np.zeros(5))
        assert p.shape==(3,) and np.isfinite(pitch)

class TestForms: #forms
    def test_shape_form_to_spec(self):
        f=ShapeForm(kind="square", plane="horizontal", cx="200", cy="-10", cz="100", size="80", pitch="45", vmax="40")
        s=f.to_spec()
        c=base([200, -10, 100])
        assert s.centre==pytest.approx((c[0], c[1])) and s.z==pytest.approx(0.1)
        assert s.size==pytest.approx(0.08) and s.v_max==pytest.approx(0.04) and s.pitch_deg==45.0 and s.mode=="pitch"
        
    def test_pitch_free_and_comma_decimals(self):
        s=ShapeForm(kind="circle", cx="200,5", cy="0", cz="100", pitch="x", pitch_free=True).to_spec()
        assert s.mode=="position" and s.pitch_deg is None
        assert s.centre[0]==pytest.approx(base([200.5, 0, 0])[0])
        
    def test_input_errors(self):
        with pytest.raises(FormError, match="size"):
            ShapeForm(cx="200", cy="0", cz="100", size="abc", pitch="45").to_spec()
        with pytest.raises(FormError, match="speed"):
            ShapeForm(cx="200", cy="0", cz="100", pitch="45", vmax="500").to_spec()
        with pytest.raises(FormError, match="at least 2"):
            ShapeForm(kind="waypoints", pitch="45", waypoints="200, 0, 100").to_spec()
        with pytest.raises(FormError, match="x, y, z"):
            parse_waypoints_mm("200, 0\n210, 0, 100")
            
    def test_waypoints(self):
        pts=parse_waypoints_mm("181, 60, 100\n241; 0; 140".replace("; ", " ").replace(";", " ")+"\n181, -60, 100")
        assert len(pts)==3 and np.allclose(pts[0], base([181, 60, 100]))
        s=ShapeForm(kind="waypoints", pitch="45", waypoints="181, 60, 100; 241, 0, 140").to_spec()
        assert len(s.waypoints)==2
        assert format_point_mm(base([12.3, -4.5, 67.8]))=="12.3, -4.5, 67.8"
        
    def test_fields_used(self):
        assert ShapeForm(kind="text").fields_used()["text"] and not ShapeForm(kind="square").fields_used()["text"]
        assert ShapeForm(kind="star").fields_used()["sides"]
        used=ShapeForm(kind="waypoints").fields_used()
        assert used["waypoints"] and not used["cx"] and not used["size"]
        
    def test_plane_defalts(self):
        h, v=plane_defaults_mm("horizontal"), plane_defaults_mm("vertical")
        assert np.allclose(base([float(h["cx"]), float(h["cy"]), float(h["cz"])]), [*SHAPE_CENTRE, SHAPE_Z], atol=1e-4)
        assert np.allclose(base([float(v["cx"]), float(v["cy"]), float(v["cz"])]), [*SHAPE_CENTRE_VERTICAL, SHAPE_Z_VERTICAL], atol=1e-4)
        d=Defaults()
        assert d.shape.cx==h["cx"] and d.shape.to_spec().kind=="square"
        
    def test_goto_and_jog(self):
        p, pitch=GotoForm(x="200", y="10", z="150", pitch="30").target()
        assert np.allclose(p, base([200, 10, 150])) and pitch==pytest.approx(np.radians(30))
        assert GotoForm(pitch_free=True).target()[1] is None
        f=GotoForm.from_pose(p, pitch)
        assert np.allclose(f.target()[0], p, atol=1e-4) and f.target()[1]==pytest.approx(pitch, abs=1e-3)
        q, qp=Jog((0, 1, 0), 0, 10).target(p, pitch)
        assert np.allclose(q-p, [0, 0.01, 0]) and qp==pitch
        assert Jog((0, 0, 0), -1, 10).target(p, pitch)[1]==pytest.approx(pitch-np.radians(5))
        assert Jog((0, 0, -1), 0, 5).describe()=="jog z -5 mm"
        
class TestWorker: #worker
    def test_result_and_busy(self):
        w=Worker()
        assert w.submit("job", lambda a, b: a+b, 2, 3)
        assert w.busy and not w.submit("other", lambda: 0)
        assert wait(w)==[("job", 5, None)]
        assert not w.busy

    def test_exception_is_reported(self):
        w=Worker()
        w.submit("job", lambda: 1/0)
        name, result, error=wait(w)[0]
        assert name=="job" and result is None and isinstance(error, ZeroDivisionError)
        
    def test_samples_and_stop(self):
        w=Worker()
        
        def job():
            """Emit samples until a stop is required"""
            k=0
            while not w.stop_requested() and k<1000:
                w.on_sample(k, np.zeros(5))
                k+=1
                time.sleep(0.001)
            return k
        w.submit("run", job)
        time.sleep(0.05)
        w.request_stop()
        k=wait(w)[0][1]
        assert 0<k<1000 and len(w.poll_samples())==k
        
class FakeExecutor: #session
    """Executor with the interface of robot control"""
    def __init__(self, q_start, *args, **kw):
        self.q_start=np.asarray(q_start, dtype=float)
        self.q=self.q_start.copy()
        self.gripper=0.0
        self.viewer=None
        self.closed=False
    def run(self, plan, on_sample=None, stop=None):
        for k, q in enumerate(plan.q):
            self.q=q
            if on_sample:
                on_sample(k, q)
        return np.array(plan.q), set()
    def close(self):
        self.closed=True

class TestSession: #session tests
    def test_start_target_and_connect(self):
        s=Session(sim_factory=FakeExecutor, real_factory=lambda port, robot: FakeExecutor(HOME))
        assert s.at_rest and np.allclose(s.q(), REST) and not s.hardware
        assert s.set_target("real")=="Connect to the real arm first." and s.target=="sim"
        s.connect_real("/dev/null", "jarvis")
        assert s.hardware and s.at_rest and np.allclose(s.q(), HOME) and s.at_home
        snap=s.snapshot()
        assert snap["target"]=="real arm" and len(snap["joints"])==5 and snap["tcp_mm"].shape==(3,)
        s.close()
        assert s.sim.closed and s.real.closed
        
    def test_after_run_rest_state(self):
        from src.robot_control import TO_START
        from src.trajectory import JointPlan
        s=Session(sim_factory=FakeExecutor)
        q=np.vstack([HOME, REST])
        plan=JointPlan(np.array([0.0, 0.02]), q, np.full((2, 3), np.nan), np.array([TO_START, TO_START]), np.zeros(2))
        run=jobs.RunResult("rest", plan, measured=q)
        s.after_run(run)
        assert s.at_rest and s.pending is None
        s.after_run(jobs.RunResult("stopped", plan, measured=q[:1]))
        assert not s.at_rest
        
class TestJobs:
    def test_home_from_rest(self):
        ex=FakeExecutor(REST)
        r=jobs.plan_home(REST, True, ex)
        if not PLANNER:
            assert r.error==jobs.PLANNER_TODO and not r.ok
            return
        assert r.ok and r.auto_run and r.label=="start -> HOME"
        assert not jobs.plan_home(REST, False, ex).ok
        
    @needs_planner
    def test_shape_plan_run_and_save(self, tmp_path, monkeypatch):
        import src.robot_control as rc
        monkeypatch.setattr(rc, "DATA_DIR", tmp_path)
        monkeypatch.setattr(rc, "FIG_DIR", tmp_path)
        from src.robot_control import SimExecutor
        ex=SimExecutor(HOME, realtime=False)
        spec=ShapeForm(**plane_defaults_mm("horizontal"), kind="triangle", size="50").to_spec()
        r=jobs.plan_shape(spec, HOME, True, ex)
        assert r.ok, r.checks
        run=jobs.execute(ex, r)
        assert not run.stopped and not run.hardware
        row, paths=jobs.save_results(run)
        assert row["reached"]=="3/3" and len(paths)==3 and all(p.exists() for p in paths)
        assert run.final_pose()[2] is None 
        
    @needs_planner
    def test_goto_reports_distance(self):
        from src.robot_control import SimExecutor
        ex=SimExecutor(HOME, realtime=False)
        r=jobs.plan_goto(base([210, 20, 130]), np.radians(45), HOME, True, ex)
        assert r.ok
        run=jobs.execute(ex, r)
        assert run.final_pose()[2]<0.002
        assert jobs.save_results(run)==(None, [])
        
    def test_unreachable_goto_is_rejected(self):
        r=jobs.plan_goto(base([600, 0, 100]), 0.0, HOME, False, FakeExecutor(HOME))
        assert not r.ok